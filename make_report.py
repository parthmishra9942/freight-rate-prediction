"""Builds report.pdf from the saved results."""
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages


def page(pdf, title, paragraphs, table=None, image=None):
    figure = plt.figure(figsize=(8.27, 11.69))
    figure.text(0.08, 0.95, title, fontsize=15, fontweight="bold")
    y = 0.91
    for paragraph in paragraphs:
        lines = textwrap.wrap(paragraph, 92)
        figure.text(0.08, y, "\n".join(lines), fontsize=10, va="top", linespacing=1.5)
        y -= 0.0195 * len(lines) + 0.014
    if table is not None:
        height = 0.026 * (len(table) + 1)
        axis = figure.add_axes([0.30, y - height, 0.62, height])
        axis.axis("off")
        drawn = axis.table(cellText=table.values, rowLabels=table.index, colLabels=table.columns,
                           bbox=[0, 0, 1, 1])
        drawn.auto_set_font_size(False)
        drawn.set_fontsize(8)
        y -= height + 0.03
    if image:
        axis = figure.add_axes([0.05, 0.05, 0.9, max(y - 0.07, 0.2)])
        axis.imshow(plt.imread(image))
        axis.axis("off")
    pdf.savefig(figure)
    plt.close(figure)


folds = pd.read_csv("model_comparison.csv", index_col=0).round(2)
cities = pd.read_csv("unseen_city_check.csv", index_col=0).round(2)
signal = pd.read_csv("quote_signal_by_month.csv")
by_month = ", ".join(f"{int(r.month)}: {r.correlation:+.2f}" for r in signal.itertuples())

with PdfPages("report.pdf") as pdf:
    page(pdf, "Freight rate prediction: data and validation", [
        "Development data: 48,000 loads from January to October 2025. To predict: 12,000 loads from November "
        "and December 2025. The target is the posted rate; the model predicts log(rate per mile) and multiplies "
        "by distance.",
        "Split: forward in time, never random. Three folds train on everything before a date and test on the next "
        "two months (May-Jun, Jul-Aug, Sep-Oct), which mirrors predicting two unseen months. A second check holds "
        "out 8 cities completely, because the validation file contains 8 cities that never appear in training.",
        "Data issues and fixes: (1) about 1.4% of rates are far from the normal rate per mile for their distance "
        "and equipment; they are dropped from fitting but kept in scoring. (2) Some weights are negative; the "
        "sign is removed. (3) Weight (300 rows) and market_index (374 rows) have gaps; weight gets a typical value "
        "plus a missing flag, market_index gets that day's median.",
        "(4) quote_signal is not stable. Its correlation with the rate expected from the other features, by month "
        f"of 2025, is {by_month}. It tracks the rate closely in some months, runs opposite in others, and carries "
        "nothing in August, November and December. It is excluded. Including it improves the historical folds "
        "but would rely on a signal that is absent in the months being predicted.",
        "Model: the average of an extra-trees regressor and a Huber linear model with gradient-boosted residuals. "
        "The linear part handles smooth distance and market effects; extra trees generalised best to new cities. "
        "Inputs are coordinates rather than city names, so new cities still work.",
    ])
    page(pdf, "Results", [
        "Average over the three time folds. MAE is in dollars; 'clean' leaves out the suspect rates; median APE "
        "uses all rows.",
    ], table=folds)
    page(pdf, "Unseen cities and December chart", [
        "Loads touching 8 held-out cities, tested on September and October. Errors are higher than for known "
        "cities, so expect the validation score to sit between this and the time folds. The blend's time folds "
        "gave a clean MAPE of about 2.8%, 2.2% and 4.5%; September to October was the hardest period.",
    ], table=cities, image="scorer_results/candidate_december.png")
print("wrote report.pdf")
