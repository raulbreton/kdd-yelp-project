import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.config import RANDOM_STATE, SET_A_FEATURES, SET_B_FEATURES
from src.parsers import MVPAttributesHoursParser

TOP_N_CATEGORIES = 15


class TopNCategoriesEncoder(BaseEstimator, TransformerMixin):
    """Codifica las Top-N categorías aprendidas exclusivamente en fit()."""

    def __init__(self, top_n: int = TOP_N_CATEGORIES):
        self.top_n = top_n
        self.top_categories_: list[str] = []

    def _split_cats(self, val) -> list[str]:
        if not isinstance(val, str) or not val.strip():
            return []
        return [c.strip() for c in val.split(",") if c.strip()]

    def fit(self, X: pd.DataFrame, y=None):
        counts: dict[str, int] = {}
        series = X.get("categories", pd.Series(index=X.index, dtype=object))
        for raw in series:
            for cat in self._split_cats(raw):
                counts[cat] = counts.get(cat, 0) + 1

        ranked = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
        self.top_categories_ = [cat for cat, _ in ranked[: self.top_n]]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=X.index)
        series = X.get("categories", pd.Series(index=X.index, dtype=object))

        parsed_rows = [set(self._split_cats(raw)) for raw in series]
        for cat in self.top_categories_:
            col_name = f"cat_{cat.lower().replace(' ', '_').replace('&', 'and')}"
            out[col_name] = [1 if cat in row_set else 0 for row_set in parsed_rows]

        top_set = set(self.top_categories_)
        out["cat_has_other"] = [
            1 if (len(row_set - top_set) > 0) else 0 for row_set in parsed_rows
        ]
        return out


class MVPFeatureAssembler(BaseEstimator, TransformerMixin):
    """Combina parsers MVP + Top-N categorías + variables base según Set A o Set B."""

    def __init__(self, feature_set: str = "set_a", top_n: int = TOP_N_CATEGORIES):
        self.feature_set = feature_set
        self.top_n = top_n
        self.attr_hours_parser_ = MVPAttributesHoursParser()
        self.cat_encoder_ = TopNCategoriesEncoder(top_n=top_n)

    def fit(self, X: pd.DataFrame, y=None):
        self.attr_hours_parser_.fit(X, y)
        self.cat_encoder_.fit(X, y)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        parts = [
            self.attr_hours_parser_.transform(X),
            self.cat_encoder_.transform(X),
        ]

        # Variables numéricas y geográficas base
        num_cols = [c for c in ["latitude", "longitude", "state"] if c in X.columns]
        if num_cols:
            parts.append(X[num_cols].copy())

        if self.feature_set == "set_b":
            if "review_count" in X.columns:
                rc = pd.to_numeric(X["review_count"], errors="coerce").fillna(0).clip(lower=0)
                parts.append(pd.DataFrame({"log_review_count": np.log1p(rc)}, index=X.index))
            if "is_open" in X.columns:
                parts.append(
                    pd.DataFrame(
                        {"is_open": pd.to_numeric(X["is_open"], errors="coerce").fillna(0)},
                        index=X.index,
                    )
                )

        return pd.concat(parts, axis=1)


def build_preprocessor(feature_set: str = "set_a", scale_numeric: bool = False) -> Pipeline:
    """Construye el Pipeline de transformación MVP sin fuga de datos."""
    cat_cols = ["price_range", "wifi", "delivery", "accepts_credit", "parking_any", "state"]
    num_cols = ["latitude", "longitude", "has_attributes", "has_hours", "hours_days_count", "hours_0_0_count"]
    if feature_set == "set_b":
        num_cols.append("log_review_count")

    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    col_transformer = ColumnTransformer(
        transformers=[
            ("num", Pipeline(steps=num_steps), num_cols),
            ("cat", cat_pipeline, cat_cols),
        ],
        remainder="passthrough",  # Conserva indicadores binarios cat_* y has_attributes/has_hours
    )

    return Pipeline(
        steps=[
            ("assemble", MVPFeatureAssembler(feature_set=feature_set, top_n=TOP_N_CATEGORIES)),
            ("preprocess", col_transformer),
        ]
    )


def get_feature_columns(feature_set: str) -> list[str]:
    if feature_set == "set_a":
        return SET_A_FEATURES
    if feature_set == "set_b":
        return SET_B_FEATURES
    raise ValueError(f"Conjunto desconocido: {feature_set} (usa 'set_a' o 'set_b')")