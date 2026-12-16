"""Compare LY and LM electricity forecasts using the submitted model design."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import parallel_backend
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import StrMethodFormatter
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "outputs" / "reconstructed_data"
OUTPUT_DIR = PROJECT_DIR / "outputs" / "final_analysis"
KEYS = ["state", "period"]
TARGET = "commercial_sales_mwh"
BENCHMARK = "Naive (last-year sales)"
LOG_COLUMNS = ["LY_households", "LQ_real_gdp_million_2017usd"]
LY_NUMERIC = [
    "LY_commercial_sales_mwh", "month_cos", "month_sin", "LY_HDD", "LY_CDD",
    *LOG_COLUMNS, "LM_retail_employment", "LM_accommodation_food_employment",
    "LM_manufacturing_employment", "LM_commercial_price_cents_per_kwh", "period_id",
]
LM_REPLACEMENTS = {
    "LY_commercial_sales_mwh": "LM_commercial_sales_mwh",
    "LY_HDD": "LM_HDD",
    "LY_CDD": "LM_CDD",
}
NUMERIC_COLUMNS = {
    "LY": LY_NUMERIC,
    "LM": [LM_REPLACEMENTS.get(column, column) for column in LY_NUMERIC],
}
MODEL_NAMES = ["Elastic Net", "KNN", "Random forest"]
LAG_COLORS = {"LY": "#26678c", "LM": "#b85c2d"}
LAG_LABELS = {"LY": "Prior year (LY)", "LM": "Prior month (LM)"}


# %% 1. Load the baseline panels and reserve 2025 for testing
def load_samples(data_dir):
    raw = pd.read_csv(data_dir / "Baseline_2880.csv", parse_dates=["period"])
    filled = pd.read_csv(
        data_dir / "Baseline_2880_LY_weather_sales_ffilled.csv", parse_dates=["period"]
    )
    raw = raw.set_index(KEYS).sort_index()
    filled = filled.set_index(KEYS).sort_index()
    if not raw.index.equals(filled.index):
        raise ValueError("The two baselines must contain the same state-month observations.")

    states = raw.index.get_level_values("state").unique()
    months = pd.date_range("2021-01-01", "2025-12-01", freq="MS")
    if len(states) != 48 or not raw.index.equals(pd.MultiIndex.from_product([states, months], names=KEYS)):
        raise ValueError("Expected all 48 states in each month from January 2021 to December 2025.")

    development = filled.loc[filled["year"].between(2021, 2024)].copy()
    # Use the same filled employment history for both feature sets. Take prior-
    # month weather and sales directly from the baseline that supplies LM lags.
    lm_columns = list(LM_REPLACEMENTS.values())
    development[lm_columns] = raw.loc[development.index, lm_columns]
    development = development.reset_index().sort_values(["period", "state"], ignore_index=True)

    # The notebook's final chart reloads the unfilled 2025 inputs. Restore that
    # test sample and bring in the prior-year and calendar fields it also uses.
    holdout = raw.loc[raw["year"].eq(2025)].copy()
    added_columns = [*LM_REPLACEMENTS, "month_cos", "month_sin", "period_id"]
    holdout[added_columns] = filled.loc[holdout.index, added_columns]
    return development, holdout.reset_index()


# %% 2. Build the LY and LM predictors and time-ordered validation folds
def build_predictors(sample, numeric, states):
    """Apply the same log transforms and state effect coding in both samples."""
    predictors = sample[numeric].copy()
    if not np.isfinite(predictors.to_numpy()).all():
        raise ValueError("A required model predictor is missing or non-finite.")
    if predictors[LOG_COLUMNS].le(0).any().any():
        raise ValueError("Households and GDP must be positive for natural logs.")
    predictors[LOG_COLUMNS] = np.log(predictors[LOG_COLUMNS])

    # Wyoming is the reference: its indicators are all -1. Another state's
    # own indicator is +1 and its other indicators are 0.
    reference = sample["state"].eq(states[-1]).astype(int)
    effects = pd.DataFrame({
        f"state_{state}": sample["state"].eq(state).astype(int) - reference
        for state in states[:-1]
    })
    return pd.concat([predictors, effects], axis=1)


def expanding_folds(development):
    """Validate on one 2024 month at a time, training on all earlier months."""
    dates = development["period"]
    months = dates.loc[development["year"].eq(2024)].drop_duplicates()
    return [
        (np.flatnonzero(dates.lt(month)), np.flatnonzero(dates.eq(month)))
        for month in months
    ]


# %% 3. Tune each algorithm separately on LY and LM predictors
def model_specifications(numeric, state_columns):
    # Elastic Net uses a time trend. KNN and Random forest omit it to match
    # the specifications in the original notebook.
    without_trend = [column for column in numeric if column != "period_id"]
    elastic_scaler = ColumnTransformer([
        ("numeric", StandardScaler(), numeric),
        ("state", "passthrough", state_columns),
    ])
    knn_scaler = ColumnTransformer([
        ("numeric", StandardScaler(), without_trend),
        ("state", "passthrough", state_columns),
    ])
    return {
        "Elastic Net": (
            make_pipeline(elastic_scaler, ElasticNet(max_iter=50_000, precompute=True)),
            {"elasticnet__alpha": np.logspace(-2, 3, 11),
             "elasticnet__l1_ratio": [0.1, 0.5, 0.9, 0.99]},
            [*numeric, *state_columns],
        ),
        "KNN": (
            make_pipeline(knn_scaler, KNeighborsRegressor()),
            {"kneighborsregressor__n_neighbors": [1, 2, 3, 4, 5, 7, 10, 15, 20, 30, 50]},
            [*without_trend, *state_columns],
        ),
        "Random forest": (
            RandomForestRegressor(n_estimators=100, random_state=432, n_jobs=1),
            {"max_features": [7, 14, 21, 27], "min_samples_leaf": [1, 15, 30, 50]},
            [*without_trend, *state_columns],
        ),
    }


def tune_models(development, states, folds, jobs):
    searches = {}
    state_columns = [f"state_{state}" for state in states[:-1]]
    with threadpool_limits(limits=1, user_api="blas"), parallel_backend("threading"):
        for lag, numeric in NUMERIC_COLUMNS.items():
            predictors = build_predictors(development, numeric, states)
            for name, (estimator, grid, columns) in model_specifications(numeric, state_columns).items():
                print(f"Tuning {lag} {name} on {len(folds)} monthly folds...", flush=True)
                # Scaling is fitted inside each fold. GridSearchCV minimizes mean
                # fold MSE, then refits the winner on all 2021-2024 observations.
                search = GridSearchCV(
                    estimator, grid, cv=folds, scoring="neg_mean_squared_error",
                    refit=True, error_score="raise", n_jobs=jobs,
                )
                search.fit(predictors[columns], development[TARGET])
                searches[lag, name] = search
                print(f"  2024 CV RMSE: {np.sqrt(-search.best_score_):,.2f} MWh", flush=True)
    return searches


# %% 4. Evaluate the six winners and the seasonal naive benchmark on 2025
def evaluate_holdout(holdout, states, searches):
    test_predictors = {
        lag: build_predictors(holdout, numeric, states)
        for lag, numeric in NUMERIC_COLUMNS.items()
    }
    actual = holdout[TARGET].to_numpy()
    records = []
    # Each 2025 month uses the recorded lagged inputs available for that row.
    with threadpool_limits(limits=1, user_api="blas"):
        for (lag, name), search in searches.items():
            model = search.best_estimator_
            prediction = model.predict(test_predictors[lag][model.feature_names_in_])
            params = {key.split("__")[-1]: value for key, value in search.best_params_.items()}
            records.append({
                "lag": lag,
                "model": name,
                "best_parameters": json.dumps(params),
                # The equal-size folds make this the pooled 2024 RMSE.
                "cv_rmse_mwh": np.sqrt(-search.best_score_),
                "test_rmse_mwh": np.sqrt(np.mean((actual - prediction) ** 2)),
            })

    # The seasonal naive forecast is the same state's sales 12 months earlier.
    naive = holdout["LY_commercial_sales_mwh"].to_numpy()
    records.append({
        "lag": "LY", "model": BENCHMARK, "best_parameters": "", "cv_rmse_mwh": np.nan,
        "test_rmse_mwh": np.sqrt(np.mean((actual - naive) ** 2)),
    })
    return pd.DataFrame(records)


# %% 5. Present hyperparameter tuning and the final RMSE comparison
def plot_cv_tuning(searches, output_path):
    figure = Figure(figsize=(14, 9), layout="constrained")
    axes = figure.subplots(3, 2)
    figure.suptitle("2024 cross-validation by hyperparameter", fontsize=16, fontweight="bold")
    settings = [
        ("Elastic Net", "l1_ratio", "alpha", "L1 ratio", "Penalty strength"),
        ("KNN", None, "n_neighbors", "RMSE (thousand MWh)", "Number of neighbors"),
        ("Random forest", "max_features", "min_samples_leaf", "Features per split", "Minimum leaf size"),
    ]
    for row, (name, row_parameter, col_parameter, ylabel, xlabel) in enumerate(settings):
        candidates = {}
        for lag in NUMERIC_COLUMNS:
            results = searches[lag, name].cv_results_
            table = pd.DataFrame(results["params"]).rename(columns=lambda key: key.split("__")[-1])
            table["rmse"] = np.sqrt(-results["mean_test_score"]) / 1_000
            candidates[lag] = table
        scores = pd.concat(candidates.values())["rmse"]
        lo, hi = scores.min(), scores.max()

        for ax, (lag, table) in zip(axes[row], candidates.items()):
            best = table.loc[searches[lag, name].best_index_]
            ax.set(title=f"{name} | {LAG_LABELS[lag]}", xlabel=xlabel, ylabel=ylabel)
            if row_parameter is None:
                table = table.sort_values(col_parameter)
                x = np.arange(len(table))
                ax.plot(x, table["rmse"], marker="o", color=LAG_COLORS[lag])
                ax.set_xticks(x, table[col_parameter].astype(str))
                best_x = table.index.get_loc(best.name)
                ax.scatter(best_x, best["rmse"], s=95, facecolors="none", edgecolors="#202124", zorder=3)
                padding = max(1, 0.07 * (hi - lo))
                ax.set_ylim(lo - padding, hi + padding)
                ax.grid(axis="y", alpha=0.2)
                ax.set_axisbelow(True)
                continue

            grid = table.pivot(index=row_parameter, columns=col_parameter, values="rmse")
            image = ax.imshow(grid, cmap="Blues", vmin=lo, vmax=hi, aspect="auto")
            ax.set_xticks(range(len(grid.columns)), [f"{value:.4g}" for value in grid.columns])
            ax.set_yticks(range(len(grid.index)), [f"{value:.4g}" for value in grid.index])
            for (y, x), value in np.ndenumerate(grid.to_numpy()):
                color = "white" if value > lo + 0.55 * (hi - lo) else "#162434"
                ax.text(x, y, f"{value:.1f}", ha="center", va="center", fontsize=8, color=color)
            best_x = grid.columns.get_loc(best[col_parameter])
            best_y = grid.index.get_loc(best[row_parameter])
            ax.add_patch(Rectangle((best_x - 0.5, best_y - 0.5), 1, 1, fill=False, linewidth=2, edgecolor="#b85c2d"))

        if row_parameter is not None:
            figure.colorbar(image, ax=axes[row], label="RMSE (thousand MWh)")

    figure.savefig(output_path, dpi=180)


def plot_rmse_comparison(results, output_path):
    figure = Figure(figsize=(12, 5), layout="constrained")
    axes = figure.subplots(1, 2, sharey=True)
    models = results.loc[results["model"].ne(BENCHMARK)]
    naive = results.loc[results["model"].eq(BENCHMARK), "test_rmse_mwh"].iloc[0] / 1_000
    positions = np.arange(len(MODEL_NAMES))
    for ax, metric, title in zip(
        axes, ["cv_rmse_mwh", "test_rmse_mwh"], ["2024 cross-validation", "2025 holdout"]
    ):
        by_lag = models.pivot(index="model", columns="lag", values=metric).loc[MODEL_NAMES] / 1_000
        for lag, offset in [("LY", -0.19), ("LM", 0.19)]:
            bars = ax.bar(positions + offset, by_lag[lag], width=0.36, color=LAG_COLORS[lag], label=LAG_LABELS[lag])
            ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
        ax.set(title=title, xticks=positions, xticklabels=MODEL_NAMES)
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)

    axes[0].set_ylabel("RMSE (thousand MWh)")
    axes[0].set_ylim(0, 1.20 * max(naive, models[["cv_rmse_mwh", "test_rmse_mwh"]].max().max() / 1_000))
    axes[1].axhline(naive, color="#202124", linestyle="--", label=f"Naive benchmark ({naive:.1f})")
    axes[1].legend(loc="upper left", frameon=False, fontsize=9)
    figure.savefig(output_path, dpi=180)


def run_analysis(data_dir=DATA_DIR, output_dir=OUTPUT_DIR, jobs=1):
    development, holdout = load_samples(data_dir)
    states = sorted(development.loc[development["year"].le(2023), "state"].unique())
    folds = expanding_folds(development)
    print(f"2021-2024 development: {len(development):,} observations. 2025 holdout: {len(holdout):,} observations.")
    searches = tune_models(development, states, folds, jobs)
    results = evaluate_holdout(holdout, states, searches)

    output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_dir / "model_rmse.csv", index=False, float_format="%.6f")
    plot_cv_tuning(searches, output_dir / "cv_tuning.png")
    plot_rmse_comparison(results, output_dir / "rmse_comparison.png")
    print("\nRMSE in MWh")
    print(results.to_string(index=False, float_format=lambda value: f"{value:,.2f}", na_rep="-"))
    print(f"\nSaved results to {output_dir}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--jobs", type=int, default=1, help="Concurrent cross-validation fits")
    args = parser.parse_args()
    run_analysis(args.data_dir, args.output_dir, args.jobs)
