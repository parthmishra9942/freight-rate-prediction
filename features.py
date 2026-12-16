"""Loading, cleaning and feature building shared by the experiments and the final model."""
import numpy as np
import pandas as pd

EQUIPMENT = {"Dry Van": 0, "Reefer": 1, "Flatbed": 2}
FEATURES = [
    "distance", "log_distance", "inverse_distance", "equipment_code", "weight", "weight_missing",
    "market_index", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
    "day_of_week", "day_of_month",
]


def load(path):
    return pd.read_csv(path, parse_dates=["date"])


def daily_market_index(*frames):
    """market_index is a market-wide signal, so the daily median is a good stand-in when it is missing."""
    rows = pd.concat([f[["date", "market_index"]] for f in frames])
    return rows.groupby("date")["market_index"].median()


def build(frame, market_by_day):
    out = frame.copy()
    out["weight"] = out["weight"].abs()  # negative weights are sign errors
    out["weight_missing"] = out["weight"].isna().astype(int)
    out["weight"] = out["weight"].fillna(31400)
    out["market_index"] = out["market_index"].fillna(out["date"].map(market_by_day))
    out["log_distance"] = np.log(out["distance"])
    out["inverse_distance"] = 1.0 / out["distance"]
    out["equipment_code"] = out["equipment"].map(EQUIPMENT)
    out["day_of_week"] = out["date"].dt.dayofweek
    out["day_of_month"] = out["date"].dt.day
    return out


def bad_labels(frame):
    """Rates per mile far from what is normal for that distance band and equipment."""
    rpm = frame["posted_rate"] / frame["distance"]
    band = pd.qcut(frame["distance"], 10, labels=False)
    typical = rpm.groupby([band, frame["equipment"]]).transform("median")
    ratio = rpm / typical
    return (ratio > 1.6) | (ratio < 0.6)
