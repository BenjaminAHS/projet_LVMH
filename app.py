# app.py
# ============================================================
# AI Projects Footprint — Single-file Streamlit App (Complete)
# Inspired by your POC, but "complete" in one file:
# - Page 1: Inputs (Training / Inference / Infra / Storage+Network) + assumptions
# - Page 2: KPIs (breakdown + score + recommendations) + save snapshot
# - Page 3: Compare (ranking table + A vs B + charts) + delete + export
# - Page 4: Assumptions (global JSON) versioned
#
# Run:
#   pip install streamlit pandas numpy plotly pydantic
#   streamlit run app.py
#
# Storage:
#   ./data/projects.csv
#   ./data/assumptions.json
# ============================================================

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from pydantic import BaseModel, Field, ValidationError, field_validator

# -----------------------------
# Constants / Defaults
# -----------------------------

APP_TITLE = "AI Projects Footprint"

DATA_DIR = Path("./data")
DATA_DIR.mkdir(parents=True, exist_ok=True)
PROJECTS_CSV = DATA_DIR / "projects.csv"
ASSUMPTIONS_JSON = DATA_DIR / "assumptions.json"

DEFAULT_GRID_INTENSITY_G_PER_KWH = {
    "France (FR)": 60,
    "EU (avg)": 300,
    "US (avg)": 450,
    "UK": 180,
    "India": 700,
    "Singapore": 450,
    "Other / Unknown": 350,
}

DEFAULT_PUE = 1.4

# Water (m3 per MWh) used if training water not provided
DEFAULT_WATER_M3_PER_MWH = 0.5

# Token-based inference proxy (gCO2 per 100 tokens) – editable
DEFAULT_GCO2_PER_100_TOKENS = 0.02

# Network (gCO2 per GB transferred) – editable
DEFAULT_GCO2_PER_GB_TRANSFER = 5.0

# Storage energy (kWh per GB-year) – editable
DEFAULT_KWH_PER_GB_YEAR_STORAGE = 1.2e-3

# Hardware typical IT power at load (kW per accelerator) – MVP approximation
GPU_TPU_KW = {
    "NVIDIA A100 (80GB)": 0.40,
    "NVIDIA H100": 0.70,
    "NVIDIA L40S": 0.35,
    "NVIDIA T4": 0.07,
    "NVIDIA V100": 0.30,
    "TPU v4": 0.45,
    "TPU v5e": 0.30,
    "Other / Unknown": 0.50,
}

TOOL_TYPES = [
    "LLM (text generation)",
    "Gen Image",
    "Gen Video",
    "Gen Audio",
    "Computer Vision",
    "Classical ML / Analytics",
    "Other",
]

# -----------------------------
# Models (Pydantic)
# -----------------------------

class Assumptions(BaseModel):
    water_m3_per_mwh: float = Field(default=DEFAULT_WATER_M3_PER_MWH, ge=0.0)
    default_gco2_per_100_tokens: float = Field(default=DEFAULT_GCO2_PER_100_TOKENS, ge=0.0)
    default_gco2_per_gb_transfer: float = Field(default=DEFAULT_GCO2_PER_GB_TRANSFER, ge=0.0)
    default_kwh_per_gb_year_storage: float = Field(default=DEFAULT_KWH_PER_GB_YEAR_STORAGE, ge=0.0)
    version: str = Field(default="v1")

class TrainingInputs(BaseModel):
    tool_type: str = Field(default="LLM (text generation)")
    hardware_model: str = Field(default="NVIDIA A100 (80GB)")
    hardware_count: int = Field(default=1, ge=1, le=1024)
    train_hours: float = Field(default=10.0, ge=0.0)
    model_params_m: float = Field(default=7000.0, ge=0.0)  # millions params (context)
    water_m3: float = Field(default=0.0, ge=0.0)          # if > 0 overrides estimate
    include_training: bool = True

    @field_validator("tool_type")
    @classmethod
    def tool_type_nonempty(cls, v: str) -> str:
        return v.strip() or "Other"

class InferenceInputs(BaseModel):
    include_inference: bool = True
    req_per_day: int = Field(default=1000, ge=0)
    tokens_per_req: int = Field(default=800, ge=0)
    gco2_per_100_tokens: float = Field(default=DEFAULT_GCO2_PER_100_TOKENS, ge=0.0)

class InfraInputs(BaseModel):
    region: str = Field(default="EU (avg)")
    grid_intensity_g_per_kwh: float = Field(default=DEFAULT_GRID_INTENSITY_G_PER_KWH["EU (avg)"], ge=0.0)
    pue: float = Field(default=DEFAULT_PUE, ge=1.0, le=3.0)
    embodied_kgco2: float = Field(default=0.0, ge=0.0)  # optional amortized embodied

class StorageNetworkInputs(BaseModel):
    include_storage_network: bool = True
    dataset_gb: float = Field(default=50.0, ge=0.0)
    storage_kwh_per_gb_year: float = Field(default=DEFAULT_KWH_PER_GB_YEAR_STORAGE, ge=0.0)
    transfer_gb_per_day: float = Field(default=1.0, ge=0.0)
    transfer_gco2_per_gb: float = Field(default=DEFAULT_GCO2_PER_GB_TRANSFER, ge=0.0)

class ProjectInputs(BaseModel):
    project_name: str = Field(default="My AI Project")
    owner: str = Field(default="Team")
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))

    training: TrainingInputs = TrainingInputs()
    inference: InferenceInputs = InferenceInputs()
    infra: InfraInputs = InfraInputs()
    storage_network: StorageNetworkInputs = StorageNetworkInputs()

    @field_validator("project_name")
    @classmethod
    def name_not_empty(cls, v: str) -> str:
        v2 = v.strip()
        return v2 if v2 else "Unnamed Project"

# -----------------------------
# Calculation Engine
# -----------------------------

@dataclass
class FootprintBreakdown:
    # CO2 (kg)
    co2_train_kg: float
    co2_infer_kg_year: float
    co2_storage_kg_year: float
    co2_transfer_kg_year: float
    co2_embodied_kg: float
    co2_total_kg_year: float

    # Energy (kWh)
    energy_train_kwh: float
    energy_storage_kwh_year: float

    # Water (m3)
    water_m3_total: float

def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))

def it_power_kw(hardware_model: str, count: int) -> float:
    kw = GPU_TPU_KW.get(hardware_model, GPU_TPU_KW["Other / Unknown"])
    return kw * max(1, int(count))

def training_energy_kwh(train_hours: float, hardware_model: str, hardware_count: int, pue: float) -> float:
    # IT energy = power(kW)*hours; facility energy includes PUE
    power = it_power_kw(hardware_model, hardware_count)
    it_energy = power * max(0.0, train_hours)
    return it_energy * max(1.0, pue)

def co2_from_energy_kwh(energy_kwh: float, grid_g_per_kwh: float) -> float:
    return (max(0.0, energy_kwh) * max(0.0, grid_g_per_kwh)) / 1000.0  # g -> kg

def inference_co2_kg_year(req_per_day: int, tokens_per_req: int, gco2_per_100_tokens: float) -> float:
    # Token-based proxy (annual):
    daily_g = max(0, req_per_day) * max(0, tokens_per_req) * (max(0.0, gco2_per_100_tokens) / 100.0)
    return (daily_g * 365.0) / 1000.0

def storage_energy_kwh_year(dataset_gb: float, storage_kwh_per_gb_year: float, pue: float) -> float:
    it_kwh = max(0.0, dataset_gb) * max(0.0, storage_kwh_per_gb_year)
    return it_kwh * max(1.0, pue)

def transfer_co2_kg_year(transfer_gb_per_day: float, transfer_gco2_per_gb: float) -> float:
    daily_g = max(0.0, transfer_gb_per_day) * max(0.0, transfer_gco2_per_gb)
    return (daily_g * 365.0) / 1000.0

def water_m3_from_energy(energy_kwh: float, water_m3_per_mwh: float) -> float:
    mwh = max(0.0, energy_kwh) / 1000.0
    return mwh * max(0.0, water_m3_per_mwh)

def compute_footprint(inputs: ProjectInputs, assumptions: Assumptions) -> FootprintBreakdown:
    grid = inputs.infra.grid_intensity_g_per_kwh
    pue = inputs.infra.pue

    # Training (one-shot)
    energy_train_kwh = 0.0
    co2_train = 0.0
    water_train = 0.0
    if inputs.training.include_training:
        energy_train_kwh = training_energy_kwh(
            inputs.training.train_hours,
            inputs.training.hardware_model,
            inputs.training.hardware_count,
            pue
        )
        co2_train = co2_from_energy_kwh(energy_train_kwh, grid)
        if inputs.training.water_m3 > 0:
            water_train = inputs.training.water_m3
        else:
            water_train = water_m3_from_energy(energy_train_kwh, assumptions.water_m3_per_mwh)

    # Inference (annual)
    co2_infer = 0.0
    if inputs.inference.include_inference:
        co2_infer = inference_co2_kg_year(
            inputs.inference.req_per_day,
            inputs.inference.tokens_per_req,
            inputs.inference.gco2_per_100_tokens,
        )

    # Storage + network (annual)
    energy_storage_kwh_year = 0.0
    co2_storage = 0.0
    co2_transfer = 0.0
    if inputs.storage_network.include_storage_network:
        energy_storage_kwh_year = storage_energy_kwh_year(
            inputs.storage_network.dataset_gb,
            inputs.storage_network.storage_kwh_per_gb_year,
            pue
        )
        co2_storage = co2_from_energy_kwh(energy_storage_kwh_year, grid)
        co2_transfer = transfer_co2_kg_year(
            inputs.storage_network.transfer_gb_per_day,
            inputs.storage_network.transfer_gco2_per_gb,
        )

    co2_embodied = max(0.0, inputs.infra.embodied_kgco2)

    total = co2_train + co2_infer + co2_storage + co2_transfer + co2_embodied
    water_total = water_train  # MVP: water only for training (extend later if needed)

    return FootprintBreakdown(
        co2_train_kg=co2_train,
        co2_infer_kg_year=co2_infer,
        co2_storage_kg_year=co2_storage,
        co2_transfer_kg_year=co2_transfer,
        co2_embodied_kg=co2_embodied,
        co2_total_kg_year=total,
        energy_train_kwh=energy_train_kwh,
        energy_storage_kwh_year=energy_storage_kwh_year,
        water_m3_total=water_total,
    )

def compute_kpis(inputs: ProjectInputs, fp: FootprintBreakdown) -> Dict[str, Optional[float]]:
    # Add "operational" KPIs and intensities.
    req_per_year = inputs.inference.req_per_day * 365 if inputs.inference.include_inference else 0

    gco2_per_req = None
    ml_per_req = None
    if req_per_year > 0:
        gco2_per_req = (fp.co2_total_kg_year * 1000.0) / req_per_year
        ml_per_req = (fp.water_m3_total * 1_000_000.0) / req_per_year  # m3 -> mL

    # Training per hour & per accelerator (useful operational metrics)
    co2_train_per_hour = None
    if inputs.training.include_training and inputs.training.train_hours > 0:
        co2_train_per_hour = fp.co2_train_kg / inputs.training.train_hours

    co2_train_per_acc = None
    if inputs.training.include_training and inputs.training.hardware_count > 0:
        co2_train_per_acc = fp.co2_train_kg / inputs.training.hardware_count

    return {
        "co2_total_kg_year": fp.co2_total_kg_year,
        "co2_train_kg": fp.co2_train_kg,
        "co2_infer_kg_year": fp.co2_infer_kg_year,
        "co2_storage_kg_year": fp.co2_storage_kg_year,
        "co2_transfer_kg_year": fp.co2_transfer_kg_year,
        "co2_embodied_kg": fp.co2_embodied_kg,
        "energy_train_kwh": fp.energy_train_kwh,
        "energy_storage_kwh_year": fp.energy_storage_kwh_year,
        "water_m3_total": fp.water_m3_total,
        "gco2_per_request": gco2_per_req,
        "ml_water_per_request": ml_per_req,
        "co2_train_per_hour": co2_train_per_hour,
        "co2_train_per_accelerator": co2_train_per_acc,
    }

# -----------------------------
# Scoring
# -----------------------------

@dataclass
class ScoreResult:
    score_0_100: int
    letter: str
    rationale: str

def letter_from_score(score: int) -> str:
    if score >= 85: return "A"
    if score >= 70: return "B"
    if score >= 55: return "C"
    if score >= 40: return "D"
    return "E"

def score_from_footprint(co2_total_kg_year: float, water_m3: float, weights=(0.75, 0.25)) -> ScoreResult:
    w_co2, w_water = weights

    co2 = max(0.0, co2_total_kg_year)
    # log scale thresholds tuned for demo:
    # 1kg ~100, 10 ~85, 100 ~65, 1000 ~40, 10000 ~20
    co2_norm = 1.0 - (math.log10(co2 + 1.0) / math.log10(10000.0 + 1.0))
    co2_score = int(round(clamp(co2_norm, 0.0, 1.0) * 100))

    water = max(0.0, water_m3)
    water_norm = 1.0 - (math.log10(water + 1.0) / math.log10(10.0 + 1.0))
    water_score = int(round(clamp(water_norm, 0.0, 1.0) * 100))

    final = int(round(w_co2 * co2_score + w_water * water_score))
    final = int(clamp(final, 0, 100))
    letter = letter_from_score(final)

    rationale = (
        f"CO₂ score={co2_score}/100 (log-scaled from {co2:.1f} kgCO₂e/an), "
        f"Water score={water_score}/100 (from {water:.3f} m³). "
        f"Weights: CO₂ {int(w_co2*100)}% / Water {int(w_water*100)}%."
    )
    return ScoreResult(score_0_100=final, letter=letter, rationale=rationale)

# -----------------------------
# Recommendations (rule-based)
# -----------------------------

@dataclass
class Recommendation:
    title: str
    why: str
    expected_impact: str
    difficulty: str

def build_recommendations(inputs: ProjectInputs, fp: FootprintBreakdown) -> List[Recommendation]:
    recos: List[Recommendation] = []
    grid = inputs.infra.grid_intensity_g_per_kwh
    pue = inputs.infra.pue

    if inputs.inference.include_inference and inputs.inference.tokens_per_req >= 1500:
        recos.append(Recommendation(
            title="Réduire le contexte / tokens (RAG, compression, caching)",
            why=f"Tokens par requête élevés ({inputs.inference.tokens_per_req}).",
            expected_impact="Élevé (réduction directe de l’empreinte inférence).",
            difficulty="Moyen"
        ))

    if inputs.inference.include_inference and inputs.inference.req_per_day >= 10000:
        recos.append(Recommendation(
            title="Batching + cache + rate limiting",
            why=f"Volume d’usage élevé ({inputs.inference.req_per_day} req/jour).",
            expected_impact="Élevé (moins de requêtes / meilleur coût).",
            difficulty="Moyen"
        ))

    if inputs.training.include_training and inputs.training.hardware_model in ["NVIDIA H100", "Other / Unknown"]:
        recos.append(Recommendation(
            title="Tester quantization / distillation / modèle plus petit",
            why=f"Hardware/modèle potentiellement surdimensionné ({inputs.training.hardware_model}).",
            expected_impact="Moyen à élevé (moins de compute).",
            difficulty="Moyen"
        ))

    if pue >= 1.6:
        recos.append(Recommendation(
            title="Choisir une région / datacenter plus efficient (PUE plus bas)",
            why=f"PUE relativement élevé ({pue:.2f}).",
            expected_impact="Moyen (réduction énergie facility).",
            difficulty="Faible à moyen"
        ))

    if grid >= 450:
        recos.append(Recommendation(
            title="Déplacer les workloads vers une région moins carbonée",
            why=f"Mix énergétique carboné ({grid:.0f} gCO₂/kWh).",
            expected_impact="Élevé (réduction CO₂ par kWh).",
            difficulty="Moyen"
        ))

    if inputs.storage_network.include_storage_network and inputs.storage_network.dataset_gb >= 500:
        recos.append(Recommendation(
            title="Optimiser stockage (tiering, compression, pruning dataset)",
            why=f"Dataset volumineux ({inputs.storage_network.dataset_gb:.0f} GB).",
            expected_impact="Faible à moyen (selon durée).",
            difficulty="Faible"
        ))

    if inputs.storage_network.include_storage_network and inputs.storage_network.transfer_gb_per_day >= 20:
        recos.append(Recommendation(
            title="Réduire transferts réseau (CDN, caching, formats plus compacts)",
            why=f"Transferts importants ({inputs.storage_network.transfer_gb_per_day:.1f} GB/jour).",
            expected_impact="Moyen.",
            difficulty="Faible à moyen"
        ))

    if fp.co2_infer_kg_year > fp.co2_train_kg * 3 and inputs.inference.include_inference:
        recos.append(Recommendation(
            title="Prioriser optimisations côté inférence (usage quotidien)",
            why="L’empreinte inférence domine l’empreinte training.",
            expected_impact="Élevé.",
            difficulty="Faible"
        ))

    if fp.co2_train_kg > fp.co2_infer_kg_year * 2 and inputs.training.include_training:
        recos.append(Recommendation(
            title="Prioriser optimisations côté entraînement (compute/heure, schedule, hardware)",
            why="L’empreinte training domine l’empreinte annuelle.",
            expected_impact="Élevé.",
            difficulty="Moyen"
        ))

    if fp.water_m3_total >= 1.0:
        recos.append(Recommendation(
            title="Réduire la consommation d’eau (sites moins water-stressed, refroidissement efficient)",
            why=f"Consommation d’eau notable ({fp.water_m3_total:.2f} m³).",
            expected_impact="Moyen.",
            difficulty="Moyen"
        ))

    if not recos:
        recos.append(Recommendation(
            title="Instrumenter l’usage & documenter les hypothèses",
            why="Améliore précision et traçabilité (GO/NO-GO).",
            expected_impact="Faible (court terme) / Élevé (long terme).",
            difficulty="Faible"
        ))

    return recos

# -----------------------------
# Persistence
# -----------------------------

def ensure_projects_csv_exists() -> None:
    if not PROJECTS_CSV.exists():
        pd.DataFrame().to_csv(PROJECTS_CSV, index=False)

def load_projects() -> pd.DataFrame:
    ensure_projects_csv_exists()
    try:
        df = pd.read_csv(PROJECTS_CSV)
        return df
    except Exception:
        return pd.DataFrame()

def save_project(inputs: ProjectInputs, assumptions: Assumptions, fp: FootprintBreakdown, score: ScoreResult, kpis: Dict[str, Any]) -> str:
    ensure_projects_csv_exists()
    df = load_projects()

    project_id = f"prj_{int(time.time())}_{abs(hash(inputs.project_name))%9999:04d}"

    row: Dict[str, Any] = {
        "project_id": project_id,
        "project_name": inputs.project_name,
        "owner": inputs.owner,
        "created_at_utc": inputs.created_at,

        "assumptions_version": assumptions.version,
        "assumptions_water_m3_per_mwh": assumptions.water_m3_per_mwh,
        "assumptions_default_gco2_per_100_tokens": assumptions.default_gco2_per_100_tokens,
        "assumptions_default_gco2_per_gb_transfer": assumptions.default_gco2_per_gb_transfer,
        "assumptions_default_kwh_per_gb_year_storage": assumptions.default_kwh_per_gb_year_storage,
    }

    # Flatten inputs + results
    for k, v in inputs.model_dump().items():
        if isinstance(v, dict):
            for k2, v2 in v.items():
                row[f"in_{k}_{k2}"] = v2
        else:
            row[f"in_{k}"] = v

    for k, v in asdict(fp).items():
        row[f"fp_{k}"] = v

    for k, v in kpis.items():
        row[f"kpi_{k}"] = v

    row["score_0_100"] = score.score_0_100
    row["letter"] = score.letter

    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df.to_csv(PROJECTS_CSV, index=False)
    return project_id

def delete_project(project_id: str) -> None:
    df = load_projects()
    if df.empty:
        return
    df = df[df["project_id"] != project_id].copy()
    df.to_csv(PROJECTS_CSV, index=False)

def load_assumptions() -> Assumptions:
    if ASSUMPTIONS_JSON.exists():
        try:
            return Assumptions(**json.loads(ASSUMPTIONS_JSON.read_text(encoding="utf-8")))
        except Exception:
            return Assumptions()
    return Assumptions()

def save_assumptions(a: Assumptions) -> None:
    ASSUMPTIONS_JSON.write_text(json.dumps(a.model_dump(), indent=2), encoding="utf-8")

# -----------------------------
# UI Helpers
# -----------------------------

def fmt_kg(x: float) -> str:
    return f"{x/1000:.2f} t" if x >= 1000 else f"{x:.1f} kg"

def fmt_m3(x: float) -> str:
    return f"{x:.1f} m³" if x >= 10 else f"{x:.3f} m³"

def metric_or_na(label: str, value: Optional[float], fmt: str = "{:.3f}") -> None:
    if value is None or (isinstance(value, float) and (np.isnan(value) or np.isinf(value))):
        st.metric(label, "N/A")
    else:
        st.metric(label, fmt.format(value))

def section(title: str, subtitle: str = "") -> None:
    st.markdown(f"### {title}")
    if subtitle:
        st.caption(subtitle)

# -----------------------------
# Streamlit App
# -----------------------------

st.set_page_config(page_title=APP_TITLE, layout="wide")
st.title(APP_TITLE)

# Sidebar navigation
with st.sidebar:
    st.header("Navigation")
    page = st.radio("Page", ["1) Inputs", "2) KPIs", "3) Compare", "4) Assumptions"], index=0)
    st.divider()

# Load assumptions globally
assumptions = load_assumptions()

# -----------------------------
# PAGE 4 — Assumptions
# -----------------------------
if page == "4) Assumptions":
    st.subheader("4) Global Assumptions (JSON)")
    st.write("Hypothèses utilisées par défaut si l’utilisateur ne renseigne pas une valeur spécifique.")
    st.info("Astuce démo: indique la version (v1/v2) pour la traçabilité GO/NO-GO.")

    a = assumptions

    c1, c2 = st.columns(2)
    with c1:
        water = st.number_input("Water intensity (m³/MWh)", min_value=0.0, value=float(a.water_m3_per_mwh), step=0.05)
        g_tok = st.number_input("Default gCO2 / 100 tokens", min_value=0.0, value=float(a.default_gco2_per_100_tokens), step=0.005, format="%.3f")
    with c2:
        g_gb = st.number_input("Default gCO2 / GB transfer", min_value=0.0, value=float(a.default_gco2_per_gb_transfer), step=0.5)
        kwh_gb = st.number_input("Default kWh / GB / year (storage)", min_value=0.0, value=float(a.default_kwh_per_gb_year_storage), step=0.0001, format="%.6f")
        version = st.text_input("Assumptions version", value=a.version)

    if st.button("💾 Save assumptions", type="primary"):
        new_a = Assumptions(
            water_m3_per_mwh=float(water),
            default_gco2_per_100_tokens=float(g_tok),
            default_gco2_per_gb_transfer=float(g_gb),
            default_kwh_per_gb_year_storage=float(kwh_gb),
            version=version.strip() or "v1"
        )
        save_assumptions(new_a)
        st.success("Assumptions saved ✅")
        st.rerun()

    with st.expander("View assumptions.json"):
        if ASSUMPTIONS_JSON.exists():
            st.code(ASSUMPTIONS_JSON.read_text(encoding="utf-8"), language="json")
        else:
            st.info("No assumptions.json yet.")

# -----------------------------
# PAGE 1 — Inputs
# -----------------------------
elif page == "1) Inputs":
    section("Les Variables d'entrées", "Renseignez les variables et stockez-les en session (elles seront utilisées ensuite pour le calculs des KPIs).")

    with st.sidebar:
        st.subheader("Hypothèses de calcul (actives)")

        st.metric(
            label="Eau pour le refroidissement",
            value=f"{assumptions.water_m3_per_mwh} m³ / MWh",
            help="Consommation d’eau estimée par MWh d’électricité consommée, utilisée si aucune valeur spécifique n’est fournie."
        )

        st.metric(
            label="CO₂ par inférence (LLM)",
            value=f"{assumptions.default_gco2_per_100_tokens} gCO₂e / 100 tokens",
            help="Valeur moyenne issue de la littérature pour estimer l’impact carbone d’une inférence LLM."
        )

        st.metric(
            label="CO₂ réseau",
            value=f"{assumptions.default_gco2_per_gb_transfer} gCO₂e / GB",
            help="Estimation moyenne de l’empreinte carbone liée aux transferts de données."
        )

        st.metric(
            label="Énergie stockage",
            value=f"{assumptions.default_kwh_per_gb_year_storage} kWh / GB / an",
            help="Consommation énergétique annuelle pour stocker 1 GB de données."
        )


    # Project meta
    cmeta1, cmeta2 = st.columns(2)
    with cmeta1:
        project_name = st.text_input("Nom du projet", value=st.session_state.get("project_name", "LVMH — AI Project"))
    with cmeta2:
        owner = st.text_input("Owner / équipe", value=st.session_state.get("owner", "Data/AI"))

    colA, colB = st.columns(2)

    with colA:
        section("Training", "MVP power via table GPU/TPU. Inclut PUE.")
        include_training = st.toggle("Inclure training", value=st.session_state.get("include_training", True))

        tool_type = st.selectbox("Type d’outil", TOOL_TYPES, index=TOOL_TYPES.index(st.session_state.get("tool_type", TOOL_TYPES[0])) if st.session_state.get("tool_type") in TOOL_TYPES else 0)
        hardware_model = st.selectbox("Hardware (GPU/TPU)", list(GPU_TPU_KW.keys()), index=list(GPU_TPU_KW.keys()).index(st.session_state.get("hardware_model", "NVIDIA A100 (80GB)")) if st.session_state.get("hardware_model") in GPU_TPU_KW else 0)
        hardware_count = st.number_input("Nb accélérateurs", min_value=1, max_value=1024, value=int(st.session_state.get("hardware_count", 1)), step=1)
        train_hours = st.number_input("Heures training", min_value=0.0, value=float(st.session_state.get("train_hours", 10.0)), step=1.0)
        model_params_m = st.number_input("Taille modèle (M params)", min_value=0.0, value=float(st.session_state.get("model_params_m", 7000.0)), step=100.0)
        water_m3 = st.number_input("Eau training (m³) optionnel (sinon estimée)", min_value=0.0, value=float(st.session_state.get("water_m3", 0.0)), step=0.1)

        st.caption(f"Puissance IT supposée: {it_power_kw(hardware_model, hardware_count):.2f} kW (table MVP)")

    with colB:
        section("Inference", "Estimation annualisée token-based (proxy), paramétrable.")
        include_inference = st.toggle("Inclure inférence", value=st.session_state.get("include_inference", True))
        req_per_day = st.number_input("Requêtes / jour", min_value=0, value=int(st.session_state.get("req_per_day", 1000)), step=100)
        tokens_per_req = st.number_input("Tokens / requête", min_value=0, value=int(st.session_state.get("tokens_per_req", 800)), step=50)
        gco2_per_100_tokens = st.number_input(
            "gCO2 / 100 tokens",
            min_value=0.0,
            value=float(st.session_state.get("gco2_per_100_tokens", assumptions.default_gco2_per_100_tokens)),
            step=0.005,
            format="%.3f",
        )

        section("Infrastructure", "Région, mix énergétique, PUE.")
        region = st.selectbox("Région", list(DEFAULT_GRID_INTENSITY_G_PER_KWH.keys()),
                             index=list(DEFAULT_GRID_INTENSITY_G_PER_KWH.keys()).index(st.session_state.get("region", "EU (avg)")) if st.session_state.get("region") in DEFAULT_GRID_INTENSITY_G_PER_KWH else 1)
        grid_intensity = st.number_input(
            "Intensité carbone (gCO2/kWh)",
            min_value=0.0,
            value=float(st.session_state.get("grid_intensity", DEFAULT_GRID_INTENSITY_G_PER_KWH.get(region, 350))),
            step=10.0
        )
        pue = st.number_input("PUE", min_value=1.0, max_value=3.0, value=float(st.session_state.get("pue", DEFAULT_PUE)), step=0.05)
        embodied_kgco2 = st.number_input("Embodied amorti (kgCO2e) optionnel", min_value=0.0, value=float(st.session_state.get("embodied_kgco2", 0.0)), step=10.0)

        section("Storage & Network", "Optionnel, mais utile pour cadrage.")
        include_storage_network = st.toggle("Inclure stockage & réseau", value=st.session_state.get("include_storage_network", True))
        dataset_gb = st.number_input("Dataset (GB)", min_value=0.0, value=float(st.session_state.get("dataset_gb", 50.0)), step=10.0)
        storage_kwh_per_gb_year = st.number_input(
            "kWh/GB/an (stockage)",
            min_value=0.0,
            value=float(st.session_state.get("storage_kwh_per_gb_year", assumptions.default_kwh_per_gb_year_storage)),
            step=0.0001,
            format="%.6f"
        )
        transfer_gb_per_day = st.number_input("Transferts (GB/j)", min_value=0.0, value=float(st.session_state.get("transfer_gb_per_day", 1.0)), step=0.5)
        transfer_gco2_per_gb = st.number_input(
            "gCO2/GB (réseau)",
            min_value=0.0,
            value=float(st.session_state.get("transfer_gco2_per_gb", assumptions.default_gco2_per_gb_transfer)),
            step=0.5
        )

    st.divider()
    st.info(
        "MVP philosophy: comparabilité + transparence > précision parfaite. "
        "Toutes les hypothèses sont paramétrables et versionnées."
    )

    # Build validated inputs
    try:
        inputs = ProjectInputs(
            project_name=project_name,
            owner=owner,
            training=TrainingInputs(
                tool_type=tool_type,
                hardware_model=hardware_model,
                hardware_count=int(hardware_count),
                train_hours=float(train_hours),
                model_params_m=float(model_params_m),
                water_m3=float(water_m3),
                include_training=bool(include_training),
            ),
            inference=InferenceInputs(
                include_inference=bool(include_inference),
                req_per_day=int(req_per_day),
                tokens_per_req=int(tokens_per_req),
                gco2_per_100_tokens=float(gco2_per_100_tokens),
            ),
            infra=InfraInputs(
                region=region,
                grid_intensity_g_per_kwh=float(grid_intensity),
                pue=float(pue),
                embodied_kgco2=float(embodied_kgco2),
            ),
            storage_network=StorageNetworkInputs(
                include_storage_network=bool(include_storage_network),
                dataset_gb=float(dataset_gb),
                storage_kwh_per_gb_year=float(storage_kwh_per_gb_year),
                transfer_gb_per_day=float(transfer_gb_per_day),
                transfer_gco2_per_gb=float(transfer_gco2_per_gb),
            ),
        )

        st.success("Inputs valides ✅")
        # Save into session state for next pages
        st.session_state["inputs"] = inputs.model_dump()
        st.session_state["assumptions"] = assumptions.model_dump()

        # Also store UI defaults
        st.session_state.update({
            "project_name": project_name, "owner": owner,
            "include_training": include_training, "tool_type": tool_type,
            "hardware_model": hardware_model, "hardware_count": int(hardware_count),
            "train_hours": float(train_hours), "model_params_m": float(model_params_m), "water_m3": float(water_m3),
            "include_inference": include_inference, "req_per_day": int(req_per_day),
            "tokens_per_req": int(tokens_per_req), "gco2_per_100_tokens": float(gco2_per_100_tokens),
            "region": region, "grid_intensity": float(grid_intensity), "pue": float(pue), "embodied_kgco2": float(embodied_kgco2),
            "include_storage_network": include_storage_network, "dataset_gb": float(dataset_gb),
            "storage_kwh_per_gb_year": float(storage_kwh_per_gb_year),
            "transfer_gb_per_day": float(transfer_gb_per_day), "transfer_gco2_per_gb": float(transfer_gco2_per_gb),
        })

        st.info("➡️ Rdv sur la deuxième page pour calculer et sauvegarder.")
    except ValidationError as e:
        st.error("Erreur de validation des inputs")
        st.code(e.json(), language="json")

# -----------------------------
# PAGE 2 — KPIs
# -----------------------------
elif page == "2) KPIs":
    section("2) KPIs & Score", "Calcul, breakdown, recommandations, sauvegarde.")

    if "inputs" not in st.session_state:
        st.warning("Aucun input en session. Va sur **1) Inputs**.")
        st.stop()

    inputs = ProjectInputs(**st.session_state["inputs"])
    assumptions = Assumptions(**st.session_state.get("assumptions", load_assumptions().model_dump()))

    fp = compute_footprint(inputs, assumptions)
    kpis = compute_kpis(inputs, fp)
    score = score_from_footprint(fp.co2_total_kg_year, fp.water_m3_total)

    topL, topR = st.columns([1.1, 0.9])

    with topL:
        st.subheader("KPIs principaux")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("CO₂ training (one-shot)", fmt_kg(fp.co2_train_kg))
        k2.metric("CO₂ inférence (annuel)", fmt_kg(fp.co2_infer_kg_year))
        k3.metric("CO₂ total (annuel)", fmt_kg(fp.co2_total_kg_year))
        k4.metric("Eau training (m³)", fmt_m3(fp.water_m3_total))

        st.subheader("Score")
        st.markdown(
            f"""
            <div style="padding:14px;border-radius:12px;border:1px solid #ddd;">
                <div style="font-size:18px;">Score global</div>
                <div style="font-size:46px; font-weight:800; line-height:1;">
                    {score.letter} <span style="font-size:20px;font-weight:600;">({score.score_0_100}/100)</span>
                </div>
                <div style="color:#555;margin-top:8px;font-size:13px;">{score.rationale}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.divider()
        st.subheader("KPIs détaillés")
        df_k = pd.DataFrame([kpis]).T.rename(columns={0: "value"})
        st.dataframe(df_k, use_container_width=True)

    with topR:
        st.subheader("Répartition CO₂ (annuel)")
        parts = pd.DataFrame({
            "Poste": ["Training", "Inference (annual)", "Storage (annual)", "Network transfer (annual)", "Embodied (amortized)"],
            "kgCO2e": [fp.co2_train_kg, fp.co2_infer_kg_year, fp.co2_storage_kg_year, fp.co2_transfer_kg_year, fp.co2_embodied_kg],
        })
        parts = parts[parts["kgCO2e"] > 0].copy()
        if parts.empty:
            st.info("Aucune composante > 0 (vérifie les toggles).")
        else:
            st.plotly_chart(px.pie(parts, values="kgCO2e", names="Poste"), use_container_width=True)

        st.subheader("Recommandations")
        recos = build_recommendations(inputs, fp)
        for r in recos[:8]:
            st.markdown(f"**{r.title}**")
            st.caption(f"Pourquoi: {r.why}")
            st.caption(f"Impact: {r.expected_impact} — Difficulté: {r.difficulty}")
            st.divider()

    st.divider()

    with st.expander("Transparence: Footprint breakdown (debug)"):
        st.json(asdict(fp))

    # Save + Export snapshot
    col_save, col_snap = st.columns([1, 2])
    with col_save:
        if st.button("💾 Sauvegarder ce projet (CSV)", type="primary"):
            pid = save_project(inputs, assumptions, fp, score, kpis)
            st.success(f"Sauvegardé ✅ project_id = {pid}")
            st.session_state["last_saved_project_id"] = pid

    with col_snap:
        snap = {"inputs": inputs.model_dump(), "assumptions": assumptions.model_dump(), "footprint": asdict(fp), "kpis": kpis, "score": asdict(score)}
        st.download_button(
            "⬇️ Télécharger snapshot JSON (inputs+assumptions+results)",
            data=json.dumps(snap, indent=2).encode("utf-8"),
            file_name="project_snapshot.json",
            mime="application/json",
        )

# -----------------------------
# PAGE 3 — Compare
# -----------------------------
elif page == "3) Compare":
    section("3) Compare / Ranking", "Comparer projets sauvegardés, A vs B, graphiques, export.")

    df = load_projects()
    if df.empty:
        st.info("Aucun projet sauvegardé. Va sur **2) KPIs** et clique Sauvegarder.")
        st.stop()

    # Ensure numeric columns
    num_cols = [
        "fp_co2_total_kg_year",
        "fp_water_m3_total",
        "score_0_100",
        "fp_co2_train_kg",
        "fp_co2_infer_kg_year",
        "fp_co2_storage_kg_year",
        "fp_co2_transfer_kg_year",
        "fp_co2_embodied_kg",
    ]
    for c in num_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # Filters
    colF1, colF2, colF3 = st.columns(3)
    with colF1:
        tool_vals = sorted(df.get("in_training_tool_type", pd.Series(dtype=str)).dropna().unique().tolist()) if "in_training_tool_type" in df.columns else []
        f_tool = st.multiselect("Filtrer Tool type", tool_vals, default=[])
    with colF2:
        region_vals = sorted(df.get("in_infra_region", pd.Series(dtype=str)).dropna().unique().tolist()) if "in_infra_region" in df.columns else []
        f_region = st.multiselect("Filtrer Région", region_vals, default=[])
    with colF3:
        sort_by = st.selectbox("Trier par", ["Score (desc)", "CO2 total (asc)", "Date (desc)"], index=0)

    dff = df.copy()
    if f_tool and "in_training_tool_type" in dff.columns:
        dff = dff[dff["in_training_tool_type"].isin(f_tool)]
    if f_region and "in_infra_region" in dff.columns:
        dff = dff[dff["in_infra_region"].isin(f_region)]

    if sort_by == "Score (desc)":
        if "score_0_100" in dff.columns:
            dff = dff.sort_values(["score_0_100", "fp_co2_total_kg_year"], ascending=[False, True])
    elif sort_by == "CO2 total (asc)":
        if "fp_co2_total_kg_year" in dff.columns:
            dff = dff.sort_values(["fp_co2_total_kg_year", "score_0_100"], ascending=[True, False])
    else:
        if "created_at_utc" in dff.columns:
            dff = dff.sort_values(["created_at_utc"], ascending=[False])

    st.subheader("Table projets")
    cols_show = [c for c in [
        "project_id",
        "project_name",
        "owner",
        "in_training_tool_type",
        "in_training_hardware_model",
        "in_infra_region",
        "in_infra_pue",
        "fp_co2_total_kg_year",
        "fp_water_m3_total",
        "score_0_100",
        "letter",
        "created_at_utc",
        "assumptions_version",
    ] if c in dff.columns]
    st.dataframe(dff[cols_show], use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Compare A vs B")

    ids = dff["project_id"].tolist()
    if len(ids) < 2:
        st.info("Il faut au moins 2 projets sauvegardés.")
        st.stop()

    c1, c2, c3 = st.columns([1, 1, 1])
    with c1:
        a = st.selectbox("Projet A", ids, index=0)
    with c2:
        b = st.selectbox("Projet B", ids, index=1)
    with c3:
        del_id = st.selectbox("Supprimer un projet", [""] + ids)
        if del_id and st.button("🗑️ Confirmer suppression"):
            delete_project(del_id)
            st.success(f"Supprimé: {del_id}")
            st.rerun()

    row_a = dff[dff["project_id"] == a].iloc[0]
    row_b = dff[dff["project_id"] == b].iloc[0]

    metrics = [
        ("CO2 total (kg/an)", "fp_co2_total_kg_year"),
        ("Score", "score_0_100"),
        ("Eau (m3)", "fp_water_m3_total"),
        ("CO2 training (kg)", "fp_co2_train_kg"),
        ("CO2 inference (kg/an)", "fp_co2_infer_kg_year"),
        ("CO2 storage (kg/an)", "fp_co2_storage_kg_year"),
        ("CO2 network (kg/an)", "fp_co2_transfer_kg_year"),
        ("CO2 embodied (kg)", "fp_co2_embodied_kg"),
        ("gCO2 / req", "kpi_gco2_per_request"),
        ("mL eau / req", "kpi_ml_water_per_request"),
    ]

    rows = []
    for label, col in metrics:
        if col not in dff.columns:
            continue
        A = row_a.get(col)
        B = row_b.get(col)
        d = None if pd.isna(A) or pd.isna(B) else (B - A)
        pct = None if d is None or A in (0, None) or pd.isna(A) or A == 0 else (d / A) * 100.0
        rows.append({"KPI": label, "A": A, "B": B, "Δ (B-A)": d, "Δ% vs A": pct})

    st.dataframe(pd.DataFrame(rows), use_container_width=True)

    st.divider()
    st.subheader("Graphiques")
    if "fp_co2_total_kg_year" in dff.columns and "score_0_100" in dff.columns:
        plot_df = dff.dropna(subset=["fp_co2_total_kg_year", "score_0_100"]).copy()
        if not plot_df.empty:
            st.plotly_chart(
                px.scatter(
                    plot_df,
                    x="fp_co2_total_kg_year",
                    y="score_0_100",
                    hover_data=[
                        "project_name",
                        "owner",
                        "in_training_tool_type",
                        "in_infra_region",
                        "in_infra_pue",
                        "assumptions_version",
                    ] if all(c in plot_df.columns for c in ["project_name","owner","in_training_tool_type","in_infra_region","in_infra_pue","assumptions_version"]) else None,
                    log_x=True,
                ),
                use_container_width=True
            )

    chart_cols = [c for c in ["fp_co2_total_kg_year", "fp_water_m3_total", "score_0_100"] if c in dff.columns]
    if chart_cols and "created_at_utc" in dff.columns:
        df_ts = dff.copy()
        df_ts["created_at_utc"] = pd.to_datetime(df_ts["created_at_utc"], errors="coerce")
        df_ts = df_ts.dropna(subset=["created_at_utc"]).sort_values("created_at_utc")
        if not df_ts.empty:
            st.line_chart(df_ts.set_index("created_at_utc")[chart_cols])

    st.divider()
    st.subheader("Export")
    st.download_button(
        "⬇️ Télécharger projects.csv",
        data=PROJECTS_CSV.read_bytes(),
        file_name="projects.csv",
        mime="text/csv",
    )

# -----------------------------
# PAGE fallback
# -----------------------------
else:
    st.info("Choisis une page dans la sidebar.")
