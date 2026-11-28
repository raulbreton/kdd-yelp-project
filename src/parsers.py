import ast
import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


def _safe_parse_dict(val: Any) -> dict[str, Any]:
    if not isinstance(val, str) or not val.strip():
        return {}
    try:
        parsed = ast.literal_eval(val)
        return parsed if isinstance(parsed, dict) else {}
    except (ValueError, SyntaxError):
        return {}


def _clean_attr_val(val: Any) -> str:
    if val is None:
        return "missing"
    s = str(val).strip()
    # Limpiar prefijos tipo "u'free'" o "'free'"
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
        s = s[1:-1].strip()
    if s.lower() in ("none", "nan", ""):
        return "missing"
    return s.lower()


def _extract_parking_flag(parking_raw: Any) -> str:
    if isinstance(parking_raw, str):
        parsed = _safe_parse_dict(parking_raw)
    elif isinstance(parking_raw, dict):
        parsed = parking_raw
    else:
        parsed = {}

    if not parsed:
        return "missing"
    for v in parsed.values():
        if _clean_attr_val(v) == "true":
            return "yes"
    return "no"


class MVPAttributesHoursParser(BaseEstimator, TransformerMixin):
    """Extractor ligero (MVP) para 'attributes' y 'hours' sin fuga de datos."""

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=X.index)

        # 1. Atributos clave MVP
        price_list, wifi_list, delivery_list, credit_list, parking_list, has_attr_list = (
            [],
            [],
            [],
            [],
            [],
            [],
        )

        for raw in X.get("attributes", pd.Series(index=X.index, dtype=object)):
            d = _safe_parse_dict(raw)
            has_attr_list.append(1 if d else 0)
            price_list.append(_clean_attr_val(d.get("RestaurantsPriceRange2")))
            wifi_list.append(_clean_attr_val(d.get("WiFi")))
            delivery_list.append(_clean_attr_val(d.get("RestaurantsDelivery")))
            credit_list.append(_clean_attr_val(d.get("BusinessAcceptsCreditCards")))
            parking_list.append(_extract_parking_flag(d.get("BusinessParking")))

        out["has_attributes"] = has_attr_list
        out["price_range"] = price_list
        out["wifi"] = wifi_list
        out["delivery"] = delivery_list
        out["accepts_credit"] = credit_list
        out["parking_any"] = parking_list

        # 2. Horarios MVP (incluyendo tratamiento explícito y documentado de '0:0-0:0')
        days_count_list, zero_pattern_count_list, has_hours_list = [], [], []
        pattern_0_0 = re.compile(r"^\s*0:0\s*-\s*0:0\s*$")

        for raw in X.get("hours", pd.Series(index=X.index, dtype=object)):
            d = _safe_parse_dict(raw)
            if not d:
                has_hours_list.append(0)
                days_count_list.append(0)
                zero_pattern_count_list.append(0)
                continue

            has_hours_list.append(1)
            active_days = 0
            zero_hits = 0
            for v in d.values():
                s_val = str(v).strip()
                if s_val and s_val.lower() != "none":
                    active_days += 1
                    if pattern_0_0.match(s_val):
                        zero_hits += 1

            days_count_list.append(active_days)
            zero_pattern_count_list.append(zero_hits)

        out["has_hours"] = has_hours_list
        out["hours_days_count"] = np.array(days_count_list, dtype=float)
        out["hours_0_0_count"] = np.array(zero_pattern_count_list, dtype=float)

        return out