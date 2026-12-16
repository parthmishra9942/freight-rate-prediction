"""Trains the final model on all development data and writes the submission files."""
import numpy as np
import pandas as pd

from experiments import fit_predict
from features import FEATURES, bad_labels, build, daily_market_index, load


def predict(fit, test):
    """Average of two models: extra trees (best on unseen cities) and linear + boosted residuals."""
    parts = [fit_predict(name, fit, test, FEATURES) for name in ("extra trees", "linear + boosted residuals")]
    return np.exp(np.mean(parts, axis=0)) * test["distance"].to_numpy()


def main():
    train, valid = load("data/train_test.csv"), load("data/validation.csv")
    market = daily_market_index(train, valid)
    fit = build(train, market)
    fit["bad"] = bad_labels(fit)
    fit["y"] = np.log(fit["posted_rate"] / fit["distance"])

    final = build(valid, market)
    output = valid[["load_id"]].copy()
    output["predicted_rate"] = predict(fit, final).round(2)
    template = load_template()
    template = template[["load_id"]].merge(output, on="load_id", how="left")
    template.to_csv("validation_predictions.csv", index=False)

    december = pd.read_csv("data/december_chart_inputs.csv")
    lanes = pd.concat([train, valid])
    pickup = lanes[lanes.pickup == "Lexington"][["pickup_lat", "pickup_lon"]].iloc[0]
    delivery = lanes[lanes.delivery == "Fort Wayne"][["delivery_lat", "delivery_lon"]].iloc[0]
    rows = december.assign(date=pd.to_datetime(december["date"]), market_index=np.nan, **pickup, **delivery)
    december["predicted_rate"] = predict(fit, build(rows, market)).round(2)
    december.to_csv("data/december_chart_inputs.csv", index=False)
    print(output.predicted_rate.describe().round(2).to_string())
    print(december[["date", "predicted_rate"]].iloc[::5].to_string(index=False))


def load_template():
    return pd.read_csv("data/validation_predictions_template.csv")


if __name__ == "__main__":
    main()
