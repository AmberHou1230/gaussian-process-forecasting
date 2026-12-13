"""Train and evaluate a Gaussian process on synthetic monthly call volumes."""
import csv
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import DotProduct, ExpSineSquared, WhiteKernel
from sklearn.metrics import mean_absolute_error

OUTPUT = Path(__file__).parent / "artifacts"


def month_features(months):
    months = np.asarray(months, dtype="datetime64[M]")
    if not months.size or np.isnat(months).any():
        raise ValueError("Provide at least one valid month.")
    return ((months - np.datetime64("2014-01", "M")).astype(int) / 12).reshape(-1, 1)


def main():
    step = np.arange(132)
    months = np.datetime64("2014-01", "M") + step
    counts = 900 + 3 * step + 90 * np.sin(2 * np.pi * step / 12)
    counts = np.rint(counts + np.random.default_rng(42).normal(0, 25, step.size))
    features = month_features(months)
    holdout = 12
    kernel = DotProduct() + ExpSineSquared(periodicity=1, periodicity_bounds="fixed") + WhiteKernel()
    model = GaussianProcessRegressor(kernel=kernel, normalize_y=True, random_state=42)
    model.fit(features[:-holdout], counts[:-holdout])
    prediction, std = model.predict(features[-holdout:], return_std=True)
    actual = counts[-holdout:]
    baseline = counts[-2 * holdout:-holdout]
    print(f"Holdout MAE | Gaussian process: {mean_absolute_error(actual, prediction):.1f}")
    print(f"Holdout MAE | Same month last year: {mean_absolute_error(actual, baseline):.1f}")
    OUTPUT.mkdir(exist_ok=True)
    with (OUTPUT / "holdout.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["month", "actual", "prediction", "predictive_std", "seasonal_baseline"])
        writer.writerows(zip(months[-holdout:], actual, prediction, std, baseline))
    fig, ax = plt.subplots(figsize=(8, 3.5), layout="constrained")
    month_labels = months[-holdout:].astype(str)
    ax.plot(month_labels, actual, "o-", label="Synthetic observations")
    ax.plot(month_labels, prediction, label="Gaussian process")
    ax.fill_between(month_labels, prediction - 1.96 * std, prediction + 1.96 * std,
                    alpha=0.15, label="Approx. 95% predictive interval")
    ax.set(ylabel="Monthly calls", title="Forecast on the final 12 months")
    ax.tick_params(axis="x", labelrotation=45)
    ax.legend()
    fig.savefig(OUTPUT / "forecast.png", dpi=150)
    plt.close(fig)
    joblib.dump(model, OUTPUT / "model.joblib")


if __name__ == "__main__":
    main()
