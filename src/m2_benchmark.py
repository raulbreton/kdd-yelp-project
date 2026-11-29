"""M2: benchmark + 4 familias de algoritmos, Set A vs Set B, con CV estratificada y agrupada por cadena.

Uso:  python -m src.m2_benchmark
Salidas: reports/tables/m2_cv_results.csv, m2_cv_folds.csv, m2_grouping_effect.csv, reports/figures/m2_*.png
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_validate

from src.config import FIGURES_DIR, ROOT_DIR
from src.data import SETS, features_and_groups, load_split
from src.models import MODEL_SPECS, SCORING, group_cv, make_pipeline, plain_cv

TABLES_DIR = ROOT_DIR / "reports" / "tables"


def run_cv(X, y, cv):
    rows, folds = [], []
    for fs, fs_label in SETS.items():
        Xf, g = features_and_groups(X, fs)
        for name, est, scale in MODEL_SPECS:
            scores = cross_validate(make_pipeline(est, fs, scale), Xf, y, groups=g, cv=cv, scoring=SCORING, n_jobs=-1)
            row = {"feature_set": fs_label, "model": name}
            for m in SCORING:
                row[f"{m}_mean"] = scores[f"test_{m}"].mean()
                row[f"{m}_std"] = scores[f"test_{m}"].std()
            row["fit_time_s"] = scores["fit_time"].mean()
            rows.append(row)
            for k in range(len(scores["test_accuracy"])):
                folds.append({"feature_set": fs_label, "model": name, "fold": k,
                              **{m: scores[f"test_{m}"][k] for m in SCORING}})
            print(f"{fs_label:26s} {name:22s} acc={row['accuracy_mean']:.3f}±{row['accuracy_std']:.3f} "
                  f"auc={row['roc_auc_mean']:.3f}±{row['roc_auc_std']:.3f}")
    return pd.DataFrame(rows), pd.DataFrame(folds)


def plot_cv(folds: pd.DataFrame):
    order = [n for n, _, _ in MODEL_SPECS]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    for ax, metric in zip(axes, ["accuracy", "roc_auc"]):
        for i, (fs_label, color) in enumerate(zip(SETS.values(), ["#4c72b0", "#dd8452"])):
            sub = folds[folds.feature_set == fs_label]
            data = [sub[sub.model == m][metric].values for m in order]
            pos = np.arange(len(order)) + (i - 0.5) * 0.36
            bp = ax.boxplot(data, positions=pos, widths=0.32, orientation="horizontal", patch_artist=True, showfliers=False)
            for patch in bp["boxes"]:
                patch.set_facecolor(color); patch.set_alpha(0.75)
            ax.plot([], [], color=color, lw=8, alpha=0.75, label=fs_label)
        ax.axvline(0.5, ls="--", c="grey", lw=1)
        ax.set_yticks(np.arange(len(order))); ax.set_yticklabels(order)
        ax.set_title(f"{metric} — CV 5-fold estratificada y agrupada por cadena"); ax.grid(axis="x", alpha=0.3)
    axes[0].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "m2_cv_comparison.png", dpi=160)
    plt.close(fig)


def main():
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    X, y = load_split("train")

    results, folds = run_cv(X, y, group_cv())
    results.to_csv(TABLES_DIR / "m2_cv_results.csv", index=False, float_format="%.4f")
    folds.to_csv(TABLES_DIR / "m2_cv_folds.csv", index=False, float_format="%.4f")
    plot_cv(folds)

    # ¿Cuánto inflan las métricas las cadenas repetidas si no se agrupa? (solo para los modelos de árboles)
    effect = []
    for fs, fs_label in SETS.items():
        Xf, g = features_and_groups(X, fs)
        for name, est, scale in MODEL_SPECS:
            if name not in ("Random Forest", "HistGradientBoosting"):
                continue
            for cv_name, cv, groups in [("agrupada", group_cv(), g), ("sin agrupar", plain_cv(), None)]:
                s = cross_validate(make_pipeline(est, fs, scale), Xf, y, groups=groups, cv=cv, scoring=["accuracy", "roc_auc"], n_jobs=-1)
                effect.append({"feature_set": fs_label, "model": name, "cv": cv_name,
                               "accuracy_mean": s["test_accuracy"].mean(), "roc_auc_mean": s["test_roc_auc"].mean()})
    pd.DataFrame(effect).to_csv(TABLES_DIR / "m2_grouping_effect.csv", index=False, float_format="%.4f")
    print(pd.DataFrame(effect).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
