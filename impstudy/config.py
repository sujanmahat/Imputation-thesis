"""Central configuration. Every design decision of the study lives here,
so it can be cited in the thesis and changed in exactly one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
EDA_DIR = RESULTS_DIR / "eda"
FIG_DIR = ROOT / "figures"

TARGET = "income"

# Column names after cleaning (hyphens -> underscores).
NUMERIC_COLS = ["age", "fnlwgt", "education_num", "capital_gain",
                "capital_loss", "hours_per_week"]
CATEGORICAL_COLS = ["workclass", "education", "marital_status", "occupation",
                    "relationship", "race", "sex", "native_country"]

# fnlwgt is a census sampling weight, not a person attribute -> dropped by default.
# Decision to justify in the thesis.
DROP_COLS = ("fnlwgt",)

# ---- Experimental design (proposal, section 3) ----
MISSING_RATES = (0.0, 0.10, 0.20, 0.40)   # 0.0 = original missingness only
N_SEEDS = 20                               # repeats per configuration
BASE_SEED = 2026
TEST_SIZE = 0.2

# ---- Frozen design decisions (agreed defaults) ----
# Injection arms: where missingness is injected. "all" = every predictor, "numeric" = numeric predictors only.
INJECTION_ARMS = ("all_columns", "numeric_only")
KNN_K = 5                  # neighbours for KNNImputer (fixed, not tuned)
RF_TREES = 200             # Random Forest size (fixed, not tuned)
MIN_TRAIN_ROWS = 100       # below this (or one class only) a run is recorded as failed
# Models use library defaults (no tuning, no class weights) so differences come from imputation only.
RF_N_JOBS = 1             # single-threaded models: parallelism is across runs, and runtimes stay comparable
RF_N_JOBS = 1              # parallelism is across experimental units, not inside the forest
