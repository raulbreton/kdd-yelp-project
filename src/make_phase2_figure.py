import ast
import re

import matplotlib.pyplot as plt
import pandas as pd

from src.config import DATA_PROCESSED_DIR, FIGURES_DIR
from src.features import TOP_N_CATEGORIES, TopNCategoriesEncoder


def _safe_parse_dict(val) -> dict:
    if not isinstance(val, str) or not val.strip():
        return {}
    try:
        parsed = ast.literal_eval(val)
        return parsed if isinstance(parsed, dict) else {}
    except (ValueError, SyntaxError):
        return {}


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    X_train = pd.read_csv(DATA_PROCESSED_DIR / "X_train.csv", index_col=0)

    # 1. Frecuencia de las Top-N categorías sobre X_train
    encoder = TopNCategoriesEncoder(top_n=TOP_N_CATEGORIES).fit(X_train)
    cat_counts: dict[str, int] = {}
    for raw in X_train.get("categories", pd.Series(index=X_train.index, dtype=object)):
        if isinstance(raw, str) and raw.strip():
            for c in (item.strip() for item in raw.split(",") if item.strip()):
                cat_counts[c] = cat_counts.get(c, 0) + 1

    top_series = pd.Series(
        {cat: cat_counts.get(cat, 0) for cat in encoder.top_categories_}
    ).sort_values(ascending=True)

    # 2. Presencia del patrón '0:0-0:0' en hours sobre X_train
    pattern_0_0 = re.compile(r"^\s*0:0\s*-\s*0:0\s*$")
    rows_with_0_0 = 0
    for raw in X_train.get("hours", pd.Series(index=X_train.index, dtype=object)):
        d = _safe_parse_dict(raw)
        if any(
            isinstance(v, str) and pattern_0_0.match(v.strip())
            for v in d.values()
        ):
            rows_with_0_0 += 1

    pct_0_0 = (rows_with_0_0 / len(X_train)) * 100 if len(X_train) else 0.0

    # 3. Generar gráfico en reports/figures/
    fig, ax = plt.subplots(figsize=(9, 5.5))
    top_series.plot(kind="barh", ax=ax, color="#1F3864")
    ax.set_title(
        f"Top-{TOP_N_CATEGORIES} categorías en Train (n={len(X_train)}) | "
        f"Patrón '0:0-0:0' en {rows_with_0_0} filas ({pct_0_0:.1f}%)",
        fontsize=11,
    )
    ax.set_xlabel("Número de negocios (X_train)")
    ax.set_ylabel("Categoría")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()

    out_fig = FIGURES_DIR / "phase2_top_categories_and_hours00.png"
    plt.savefig(out_fig, dpi=150)
    plt.close(fig)

    # Resumen rápido para pegar o consultar en el borrador del Stage 2
    print(f"Figura guardada en: {out_fig}")
    print(f"Filas en X_train con al menos un '0:0-0:0': {rows_with_0_0}/{len(X_train)} ({pct_0_0:.2f}%)")
    print("\nTop categorías (de mayor a menor):")
    print(top_series.sort_values(ascending=False).to_string())


if __name__ == "__main__":
    main()
