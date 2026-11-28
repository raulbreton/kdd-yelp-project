import pandas as pd
from sklearn.model_selection import train_test_split
from src.config import (
    DATA_PROCESSED_DIR,
    DATA_RAW_PATH,
    ID_COL,
    RANDOM_STATE,
    STARS_THRESHOLD,
    TARGET_COL,
    TEST_SIZE,
)


def load_and_clean_base(csv_path=DATA_RAW_PATH) -> pd.DataFrame:
    df = pd.read_csv(csv_path, dtype={"postal_code": str})

    # Normalizar espacios en blanco iniciales/finales
    df["name_clean"] = df["name"].astype(str).str.strip()
    df["city_clean"] = df["city"].astype(str).str.strip()

    # Target binario: Excelencia = 1 si stars >= 4.0, en caso contrario 0
    df[TARGET_COL] = (df["stars"] >= STARS_THRESHOLD).astype(int)

    # Conservar business_id como índice de trazabilidad
    df = df.set_index(ID_COL)
    return df


def make_stratified_split(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
):
    X = df.drop(columns=["stars", TARGET_COL])
    y = df[TARGET_COL]

    return train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )


def save_splits(X_train, X_test, y_train, y_test, out_dir=DATA_PROCESSED_DIR):
    out_dir.mkdir(parents=True, exist_ok=True)
    X_train.to_csv(out_dir / "X_train.csv")
    X_test.to_csv(out_dir / "X_test.csv")
    y_train.to_csv(out_dir / "y_train.csv", header=True)
    y_test.to_csv(out_dir / "y_test.csv", header=True)


if __name__ == "__main__":
    df_clean = load_and_clean_base()
    X_tr, X_te, y_tr, y_te = make_stratified_split(df_clean)
    save_splits(X_tr, X_te, y_tr, y_te)

    print(f"Total registros: {len(df_clean)}")
    print(f"Train: {len(X_tr)} ({y_tr.mean():.2%} excelencia)")
    print(f"Test:  {len(X_te)} ({y_te.mean():.2%} excelencia)")