import pandas as pd

from src.config import DATA_PROCESSED_DIR, GROUP_COL, TARGET_COL
from src.features import get_feature_columns

SETS = {"set_a": "Set A (Nuevo Negocio)", "set_b": "Set B (Modelo Completo)"}


def load_split(split: str):
    """Carga X/y del split ('train' o 'test') generado por src.cleaning, con postal_code como texto."""
    X = pd.read_csv(DATA_PROCESSED_DIR / f"X_{split}.csv", index_col=0, dtype={"postal_code": str})
    y = pd.read_csv(DATA_PROCESSED_DIR / f"y_{split}.csv", index_col=0)[TARGET_COL]
    return X, y


def features_and_groups(X: pd.DataFrame, feature_set: str):
    """Columnas de entrada del Set A o B, y los grupos (cadena) para la CV agrupada."""
    return X[get_feature_columns(feature_set)], X[GROUP_COL]
