# Freight Rate Prediction

    pip install -r requirements.txt
Put `train_test.csv` and `validation.csv` in `data/` (not committed), then:

    python experiments.py          # model comparison on forward-in-time folds and unseen cities
    python train.py                # writes validation_predictions.csv and the December predictions
    python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
    python quote_signal_check.py   # why quote_signal is excluded
    python make_report.py          # report.pdf

`features.py` holds cleaning and features. The findings and validation method are in `report.pdf`.
