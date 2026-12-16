# U.S. Commercial Electricity Demand Forecasting: Data Center Analytics

Can we forecast monthly commercial electricity sales by state, and do data-center
signals improve those forecasts? A three-person machine learning project covering
48 contiguous U.S. states, 2021-2025.

**Tools:** Python (pandas, scikit-learn), R (data collection), AI-assisted analytics

## Key Results

- **Forecasting:** The best model, a prior-year Elastic Net, achieved **7.5% lower test RMSE**
  than a seasonal-naive baseline (216,687 vs. 234,301 MWh).
- **Data centers:** Adding data-center predictors reduced Elastic Net test RMSE by **8.8%** on a
  matched 28-state sample (1,023 observations, 336 in the test period). The gain was
  model-dependent: KNN got worse.
- **State profiles:** K-means grouped states into 13 smaller, colder economies and
  35 larger, warmer ones (silhouette 0.288); separation is modest.
  
## My Contributions

I led the **PCA, clustering analysis, and data-center extension**: lagged data-center features,
trajectory forecasts, and matched predictive comparisons. Teammates led supervised forecasting,
data preparation, EDA, and AI skill development (see below). The team reviewed all parts together.

## Results

![Baseline forecasting comparison](figures/baseline_forecast_comparison.png)

*Lower RMSE is better. Prior-year (LY) Elastic Net performs best. Last-month (LM) Random Forest is above the seasonal-naive test benchmark: 242,750 versus 234,301 MWh.*

![Matched data-center comparison](figures/data_center_rmse_comparison.png)

*Positive values mean lower RMSE with data-center predictors.*

| Model | 2024 validation | 2025 test |
| --- | ---: | ---: |
| Elastic Net | +0.13% | +8.82% |
| Random Forest | +1.32% | +2.60% |
| KNN | -25.01% | -3.13% |

*Random Forest results depend on library versions; the pinned environment in "How to reproduce" matches the course report's scores. The report's methods table lists 300 trees, but the code that produced its results used 100.*

![K-means cluster profiles](figures/clustering/kmeans_cluster_profiles.png)

## Data

| Source | Used for |
| --- | --- |
| EIA | Commercial electricity sales and prices |
| NOAA | Heating and cooling degree days |
| BEA | Real GDP |
| U.S. Census Bureau | Household counts |
| BLS | Sector employment |
| Epoch AI | Tracked data-center capacity and facilities |

2,880 state-month observations. Raw data is not included.

## Methodology

- **Forecasting:** Elastic Net, KNN, and Random Forest (100 trees) with lagged sales and weather
  (12-month "LY" and 1-month "LM" variants). Models are developed on 2021-2024 data with
  12 expanding monthly validation folds in 2024 and tested on a 2025 holdout. Scaling is
  fitted within folds.
- **PCA:** Eight standardized state-level features (2021-2023).
- **K-means:** Eight standardized state-level features (log GDP, log households, three employment intensities with food/lodging logged, degree days, and price); K = 2-8, 50 starts, seed 42. Run through an AI analysis skill ([skills/SKILL.md](skills/SKILL.md)), separately from the PCA scores.
- **Data-center extension:** Lagged data-center features compared against baselines on identical
  matched observations. Forecasts of data-center growth using the last observed value beat
  linear and quadratic trends.

## Limitations

- Data-center capacity is not actual electricity use, and coverage is incomplete.
- Publication delays and imputation can introduce look-ahead bias.
- The 2025 data-center results are exploratory and model-dependent.
- Cluster separation is modest and sensitive to transformations.
- Results are predictive associations, not causal effects; no cost savings are claimed.

## Repository Structure

```text
src/        Data integration, forecasting, and figure scripts
notebooks/  Data collection, EDA, PCA / data-center analysis, observed trajectories
skills/     AI skill used for the K-means analysis
figures/    Result charts
results/    Aggregate result tables (no raw data)
reports/    K-means report
```

<details>
<summary>How to reproduce</summary>

Tested on macOS ARM64 with Python 3.12.10, scikit-learn 1.6.1, NumPy 2.4.6, and pandas 2.2.3. Source data is not included; supply permitted copies in `data/source/`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-tested.txt
python src/prepare_data.py --source-dir data/source
python src/supervised_analysis.py
python src/plot_results.py
```

Expected source files in `data/source/`:

| File | Source |
| --- | --- |
| `eia_electricity_sales.csv` | EIA sales and prices |
| `noaa_degree_days.csv` | NOAA heating and cooling degree days |
| `bls_employment.csv` | BLS sector employment |
| `census_households.csv` | Census household counts |
| `bea_state_gdp.csv` | BEA real GDP |
| `epoch_data_center_timeline.csv` | Epoch AI data-center timeline |
| `state_month_panel.csv` | 48-state master panel (EDA, PCA) |
| `data_center_matched_panel.csv` | Matched 28-state data-center sample |

Figure rendering needs only the included result CSVs. The data-collection notebook needs R with
rpy2 and a local `CENSUS_API_KEY`; live downloads were not re-verified.
</details>

## Team and Acknowledgments

STAT 432, Basics of Statistical Learning, University of Illinois Urbana-Champaign, December 2026.

| Contributor | Primary responsibilities |
| --- | --- |
| Ting-Yun Chen | PCA, clustering, data-center extension |
| Shih-Peng Chuang | Supervised learning and electricity forecasting |
| Ruitong Wang | Data preparation, EDA, AI analysis skill development |

ChatGPT and Codex assisted with coding, visualization, report drafting, and skill development.
Team members reviewed all outputs and made the final decisions.