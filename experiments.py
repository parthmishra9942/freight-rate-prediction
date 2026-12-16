"""Compares models on forward-in-time folds (train on the past, test on the next two months)."""
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor
from sklearn.preprocessing import StandardScaler

from features import FEATURES, bad_labels, build, daily_market_index, load

train = load("data/train_test.csv")
valid = load("data/validation.csv")
data = build(train, daily_market_index(train, valid))
data["bad"] = bad_labels(data)
data["y"] = np.log(data["posted_rate"] / data["distance"])
print("suspect labels:", int(data.bad.sum()), f"({data.bad.mean():.2%})")


def gbm(**extra):
    settings = dict(loss="absolute_error", learning_rate=0.03, max_iter=1500, max_leaf_nodes=31,
                    min_samples_leaf=60, l2_regularization=1.0, random_state=0, early_stopping=False)
    return HistGradientBoostingRegressor(**{**settings, **extra})


def linear_design(frame):
    base = frame[["log_distance", "inverse_distance", "market_index", "weight", "pickup_lat", "pickup_lon",
                  "delivery_lat", "delivery_lon", "distance"]].copy()
    base["reefer"] = (frame.equipment == "Reefer").astype(int)
    base["flatbed"] = (frame.equipment == "Flatbed").astype(int)
    base["market_sq"] = frame.market_index ** 2
    return base


def fit_predict(name, fit, test, features):
    clean = fit[~fit.bad]
    if name == "median rate per mile":
        table = clean.groupby("equipment")["y"].median()
        return test.equipment.map(table).to_numpy()
    if name in ("linear (Huber)", "linear + boosted residuals"):
        scaler = StandardScaler().fit(linear_design(clean))
        linear = HuberRegressor(max_iter=2000, alpha=1e-4).fit(scaler.transform(linear_design(clean)), clean.y)
        prediction = linear.predict(scaler.transform(linear_design(test)))
        if name == "linear (Huber)":
            return prediction
        residual = clean.y - linear.predict(scaler.transform(linear_design(clean)))
        return prediction + gbm(max_iter=600).fit(clean[features], residual).predict(test[features])
    if name == "boosted trees, all rows":
        return gbm().fit(fit[features], fit.y).predict(test[features])
    if name == "extra trees":
        model = ExtraTreesRegressor(n_estimators=200, min_samples_leaf=5, max_features=0.7, n_jobs=-1, random_state=0)
        return model.fit(clean[features], clean.y).predict(test[features])
    return gbm().fit(clean[features], clean.y).predict(test[features])


def score(test, log_rpm):
    predicted = np.exp(log_rpm) * test.distance
    error = (predicted - test.posted_rate).abs()
    keep = ~test.bad
    return {
        "MAE": error.mean(),
        "MAE clean": error[keep].mean(),
        "MAPE clean %": 100 * (error[keep] / test.posted_rate[keep]).mean(),
        "median APE %": 100 * (error / test.posted_rate).median(),
    }


FOLDS = [("2025-05-01", "2025-07-01"), ("2025-07-01", "2025-09-01"), ("2025-09-01", "2025-11-01")]
MODELS = ["median rate per mile", "linear (Huber)", "boosted trees, all rows", "boosted trees",
          "extra trees", "linear + boosted residuals"]


def evaluate(name, features=FEATURES):
    rows = []
    for start, end in FOLDS:
        fit = data[data.date < start]
        test = data[(data.date >= start) & (data.date < end)]
        rows.append(score(test, fit_predict(name, fit, test, features)))
    return pd.DataFrame(rows).mean()


def unseen_cities(name, features=FEATURES):
    """Hold out 8 cities completely, because the validation file has 8 cities never seen in training."""
    cities = np.array(sorted(set(data.pickup) | set(data.delivery)))
    held = set(np.random.default_rng(0).choice(cities, 8, replace=False))
    touches = data.pickup.isin(held) | data.delivery.isin(held)
    fit = data[~touches & (data.date < "2025-09-01")]
    test = data[touches & (data.date >= "2025-09-01")]
    return pd.Series(score(test, fit_predict(name, fit, test, features)))


if __name__ == "__main__":
    table = pd.DataFrame({name: evaluate(name) for name in MODELS}).T
    table.loc["boosted trees + quote_signal"] = evaluate("boosted trees", FEATURES + ["quote_signal"])
    table.loc["linear + residuals + quote_signal"] = evaluate("linear + boosted residuals", FEATURES + ["quote_signal"])
    print(table.round(2).to_string())
    held = pd.DataFrame({name: unseen_cities(name) for name in MODELS[1:]}).T
    print("\nunseen cities\n" + held.round(2).to_string())
    table.to_csv("model_comparison.csv")
    held.to_csv("unseen_city_check.csv")
