from pathlib import Path

# Rutas base (compatibles con WSL / Linux)
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_PATH = ROOT_DIR / "data" / "raw" / "yelp_business_chunk.csv"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
FIGURES_DIR = ROOT_DIR / "reports" / "figures"
STAGE2_DIR = ROOT_DIR / "reports" / "stage2"

# Reproducibilidad y partición
RANDOM_STATE = 42
TEST_SIZE = 0.20
N_SPLITS = 5

# Variable objetivo y trazabilidad
STARS_THRESHOLD = 4.0
TARGET_COL = "excelencia"
ID_COL = "business_id"
GROUP_COL = "name_clean"

# Columnas excluidas de predictores para prevenir fuga o memorización de IDs
DROP_FROM_FEATURES = ["stars", "name", "name_clean", "address", ID_COL, TARGET_COL]

# Set A ("Nuevo Negocio"): excluye review_count e is_open
SET_A_FEATURES = [
    "city_clean",
    "state",
    "postal_code",
    "latitude",
    "longitude",
    "attributes",
    "categories",
    "hours",
]

# Set B ("Modelo Completo"): incluye review_count e is_open
SET_B_FEATURES = SET_A_FEATURES + ["review_count", "is_open"]