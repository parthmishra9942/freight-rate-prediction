"""Shows why quote_signal is excluded: its relationship to the rate is not stable over time."""
import numpy as np
import pandas as pd

from features import bad_labels, build, daily_market_index, load
from train import predict

train, valid = load("data/train_test.csv"), load("data/validation.csv")
market = daily_market_index(train, valid)
fit = build(train, market)
fit["bad"] = bad_labels(fit)
fit["y"] = np.log(fit.posted_rate / fit.distance)
rows = []
for frame in (fit[~fit.bad], build(valid, market)):
    rate_per_mile = predict(fit, frame) / frame.distance  # expected rate from a model that never sees the signal
    for month, group in frame.assign(expected=rate_per_mile).groupby(frame.date.dt.month):
        rows.append({"month": int(month), "correlation": np.corrcoef(group.quote_signal, group.expected)[0, 1]})
pd.DataFrame(rows).round(3).to_csv("quote_signal_by_month.csv", index=False)
print(pd.DataFrame(rows).round(3).to_string(index=False))
