"""All settings live here, so every experiment choice is in one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_FILE = REPORTS_DIR / "metrics.json"

SEED = 42                 # one seed, used everywhere, so results can be reproduced

# 70% train / 15% validation / 15% test
VAL_SIZE = 0.15
TEST_SIZE = 0.15

MAX_WORDS = 300           # only the first 300 words of an article are used
MIN_WORDS = 5             # shorter rows are empty shells such as "আরো সংবাদ ..."

# The raw files say 1 = authentic, 0 = fake. Fake news is what we want to DETECT,
# so inside this project the positive class is fake: is_fake = 1.
AUTHENTIC_FILE = "Authentic-48K.csv"
FAKE_FILE = "Fake-1K.csv"
LABELED_FAKE_FILE = "LabeledFake-1K.csv"      # only used for the type of fake news
REQUIRED_COLUMNS = ["articleID", "domain", "date", "category", "headline", "content", "label"]

MODEL_NAMES = {
    "logreg": "Logistic Regression (baseline)",
    "nb": "Multinomial Naive Bayes",
    "svm": "Linear SVM",
    "lgbm": "LightGBM",
}
