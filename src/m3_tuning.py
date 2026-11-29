"""M3: búsqueda de hiperparámetros con CV agrupada, comparación iterativa, evaluación única en test e importancia.

Uso:  python -m src.m3_tuning      (requiere haber ejecutado src.cleaning y src.m2_benchmark)
Salidas: reports/tables/m3_*.csv, reports/tables/m3_results.json, reports/figures/m3_*.png
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import loguniform, ttest_rel
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import RandomizedSearchCV

from src.config import FIGURES_DIR, GROUP_COL, N_SPLITS, RANDOM_STATE, ROOT_DIR
from src.data import SETS, features_and_groups, load_split
from src.models import group_cv, make_pipeline

TABLES_DIR = ROOT_DIR / "reports" / "tables"
N_ITER = 20

SEARCHES = {
    "Logistic Regression": (LogisticRegression(max_iter=3000), True,
                            {"clf__C": loguniform(1e-3, 1e2)}),
    # n_jobs=1: la búsqueda ya paraleliza por candidatos/folds; anidar paralelismo solo genera avisos y sobrecarga
    "Random Forest": (RandomForestClassifier(n_jobs=1, random_state=RANDOM_STATE), False,
                      {"clf__n_estimators": [300, 500], "clf__max_depth": [None, 10, 20, 30],
                       "clf__min_samples_leaf": [1, 2, 5, 10], "clf__max_features": ["sqrt", 0.3, 0.5]}),
    "HistGradientBoosting": (HistGradientBoostingClassifier(random_state=RANDOM_STATE), False,
                             {"clf__learning_rate": [0.03, 0.05, 0.1, 0.2], "clf__max_leaf_nodes": [15, 31, 63],
                              "clf__min_samples_leaf": [10, 20, 50], "clf__l2_regularization": [0.0, 0.1, 1.0],
                              "clf__max_iter": [100, 200, 400]}),
}


def fold_scores(cv_results, idx, metric):
    return np.array([cv_results[f"split{k}_test_{metric}"][idx] for k in range(N_SPLITS)])


def tune(X, y):
    rows, best = [], {}
    m2_folds = pd.read_csv(TABLES_DIR / "m2_cv_folds.csv")
    for fs, fs_label in SETS.items():
        Xf, g = features_and_groups(X, fs)
        bench = m2_folds[(m2_folds.feature_set == fs_label) & (m2_folds.model == "Dummy (most_frequent)")]
        for name, (est, scale, space) in SEARCHES.items():
            search = RandomizedSearchCV(make_pipeline(est, fs, scale), space, n_iter=N_ITER, cv=group_cv(),
                                        scoring={"roc_auc": "roc_auc", "accuracy": "accuracy", "f1": "f1"},
                                        refit="roc_auc", n_jobs=-1, random_state=RANDOM_STATE)
            search.fit(Xf, y, groups=g)
            i = search.best_index_
            auc, acc = fold_scores(search.cv_results_, i, "roc_auc"), fold_scores(search.cv_results_, i, "accuracy")
            default = m2_folds[(m2_folds.feature_set == fs_label) & (m2_folds.model == name)]
            # mismos folds (misma semilla y datos) -> comparación pareada
            rows.append({
                "feature_set": fs_label, "model": name,
                "default_roc_auc": default.roc_auc.mean(), "tuned_roc_auc": auc.mean(), "tuned_roc_auc_std": auc.std(),
                "default_accuracy": default.accuracy.mean(), "tuned_accuracy": acc.mean(), "tuned_accuracy_std": acc.std(),
                "tuned_f1": fold_scores(search.cv_results_, i, "f1").mean(),
                "p_vs_default_auc": ttest_rel(auc, default.roc_auc.values).pvalue,
                "p_vs_benchmark_acc": ttest_rel(acc, bench.accuracy.values).pvalue,
                "best_params": json.dumps({k.replace("clf__", ""): (v.item() if hasattr(v, "item") else v)
                                           for k, v in search.best_params_.items()}),
            })
            best[(fs, name)] = search
            print(f"{fs_label:26s} {name:22s} AUC {default.roc_auc.mean():.3f} -> {auc.mean():.3f}±{auc.std():.3f} "
                  f"| acc {default.accuracy.mean():.3f} -> {acc.mean():.3f} | {rows[-1]['best_params']}")
    return pd.DataFrame(rows), best


def bootstrap_diff(y, p_a, p_b, n=2000, seed=RANDOM_STATE):
    """IC 95 % de AUC(B) - AUC(A) sobre el mismo test (bootstrap pareado)."""
    rng, y = np.random.default_rng(seed), np.asarray(y)
    diffs = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        diffs.append(roc_auc_score(y[idx], p_b[idx]) - roc_auc_score(y[idx], p_a[idx]))
    return float(np.mean(diffs)), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def main():
    X, y = load_split("train")
    X_test, y_test = load_split("test")
    tuned, searches = tune(X, y)
    tuned.to_csv(TABLES_DIR / "m3_tuning_results.csv", index=False, float_format="%.4f")

    # Tabla de evolución iterativa: benchmark -> mejor modelo por defecto (M2) -> mejor modelo ajustado (M3)
    m2 = pd.read_csv(TABLES_DIR / "m2_cv_results.csv")
    evo, final = [], {}
    for fs, fs_label in SETS.items():
        b = m2[(m2.feature_set == fs_label) & (m2.model == "Dummy (most_frequent)")].iloc[0]
        d = m2[(m2.feature_set == fs_label) & ~m2.model.str.startswith("Dummy")].sort_values("roc_auc_mean").iloc[-1]
        t = tuned[tuned.feature_set == fs_label].sort_values("tuned_roc_auc").iloc[-1]
        evo += [{"feature_set": fs_label, "iteration": "0. Benchmark (Dummy most_frequent)", "model": b.model,
                 "accuracy": b.accuracy_mean, "accuracy_std": b.accuracy_std, "roc_auc": b.roc_auc_mean, "roc_auc_std": b.roc_auc_std},
                {"feature_set": fs_label, "iteration": "1. Mejor modelo con parámetros por defecto (M2)", "model": d.model,
                 "accuracy": d.accuracy_mean, "accuracy_std": d.accuracy_std, "roc_auc": d.roc_auc_mean, "roc_auc_std": d.roc_auc_std},
                {"feature_set": fs_label, "iteration": "2. Mejor modelo ajustado (M3)", "model": t.model,
                 "accuracy": t.tuned_accuracy, "accuracy_std": t.tuned_accuracy_std, "roc_auc": t.tuned_roc_auc, "roc_auc_std": t.tuned_roc_auc_std}]
        final[fs] = searches[(fs, t.model)].best_estimator_
    pd.DataFrame(evo).to_csv(TABLES_DIR / "m3_iterations.csv", index=False, float_format="%.4f")

    # Evaluación única en el test reservado (2.000 negocios), con el mejor modelo de cada set reentrenado en todo el train
    test_rows, proba = [], {}
    seen_chains = set(X[GROUP_COL])
    unseen = ~X_test[GROUP_COL].isin(seen_chains)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    for k, (fs, fs_label) in enumerate(SETS.items()):
        model = final[fs]
        Xt, _ = features_and_groups(X_test, fs)
        pred, p = model.predict(Xt), model.predict_proba(Xt)[:, 1]
        proba[fs] = p
        test_rows.append({"feature_set": fs_label, "model": type(model.named_steps["clf"]).__name__,
                          "accuracy": accuracy_score(y_test, pred), "precision": precision_score(y_test, pred),
                          "recall": recall_score(y_test, pred), "f1": f1_score(y_test, pred), "roc_auc": roc_auc_score(y_test, p),
                          "accuracy_unseen_chains": accuracy_score(y_test[unseen], pred[unseen]),
                          "accuracy_seen_chains": accuracy_score(y_test[~unseen], pred[~unseen])})
        ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=["No excelencia", "Excelencia"], cmap="Blues",
                                                ax=axes[k], colorbar=False)
        axes[k].set_title(f"{fs_label}\nmatriz de confusión (test)"); axes[k].grid(False)
        RocCurveDisplay.from_predictions(y_test, p, name=fs_label, ax=axes[2])
    axes[2].plot([0, 1], [0, 1], "k--", lw=1); axes[2].set_title("Curvas ROC (test)")
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "m3_test_evaluation.png", dpi=160); plt.close(fig)
    test_df = pd.DataFrame(test_rows)
    test_df.to_csv(TABLES_DIR / "m3_test_results.csv", index=False, float_format="%.4f")
    diff, lo, hi = bootstrap_diff(y_test, proba["set_a"], proba["set_b"])

    # Importancia por permutación en el test, sobre las variables ya transformadas (caída de ROC-AUC)
    importances = {}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for ax, (fs, fs_label) in zip(axes, SETS.items()):
        model = final[fs]
        Xt, _ = features_and_groups(X_test, fs)
        Z = model.named_steps["prep"].transform(Xt)
        names = [n.split("__", 1)[-1] for n in model.named_steps["prep"].named_steps["preprocess"].get_feature_names_out()]
        pi = permutation_importance(model.named_steps["clf"], Z, y_test, scoring="roc_auc", n_repeats=10,
                                    random_state=RANDOM_STATE, n_jobs=-1)
        imp = pd.DataFrame({"feature": names, "importance_mean": pi.importances_mean, "importance_std": pi.importances_std})
        imp = imp.sort_values("importance_mean", ascending=False)
        imp.to_csv(TABLES_DIR / f"m3_permutation_importance_{fs}.csv", index=False, float_format="%.5f")
        importances[fs] = imp.head(10).to_dict(orient="records")
        top = imp.head(15).iloc[::-1]
        ax.barh(top.feature, top.importance_mean, xerr=top.importance_std, color="#4c72b0")
        ax.set_title(f"{fs_label}\nimportancia por permutación (test)"); ax.set_xlabel("Caída de ROC-AUC")
        ax.grid(axis="x", alpha=0.3)
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "m3_permutation_importance.png", dpi=160); plt.close(fig)

    summary = {
        "n_train": len(X), "n_test": len(X_test), "cv": f"StratifiedGroupKFold({N_SPLITS}) por {GROUP_COL}",
        "n_iter_random_search": N_ITER,
        "test_results": test_df.to_dict(orient="records"),
        "test_auc_diff_setB_minus_setA": {"mean": diff, "ci95_low": lo, "ci95_high": hi},
        "test_unseen_chain_rows": int(unseen.sum()),
        "top_importances": importances,
    }
    (TABLES_DIR / "m3_results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(test_df.round(4).to_string(index=False))
    print(f"AUC(B)-AUC(A) en test: {diff:.4f} [IC95 {lo:.4f}, {hi:.4f}]; filas de test con cadena no vista: {int(unseen.sum())}")
    for fs in SETS:
        print(fs, [(r["feature"], round(r["importance_mean"], 4)) for r in importances[fs][:8]])


if __name__ == "__main__":
    main()
