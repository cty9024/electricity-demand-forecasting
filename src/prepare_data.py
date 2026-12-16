"""Rebuild the four modeling CSVs from the six prepared source files.

Run with Python, pandas, and NumPy:
    python3 src/prepare_data.py --source-dir PATH [--output-dir PATH]
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]
SOURCE_DIR = PROJECT_DIR / "data" / "source"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "outputs" / "reconstructed_data"

# The panel covers the contiguous US. Households use state names, employment
# uses five-digit statewide FIPS codes, and the other sources use abbreviations.
STATES = {
    "AL": ("Alabama", "01000"),
    "AZ": ("Arizona", "04000"),
    "AR": ("Arkansas", "05000"),
    "CA": ("California", "06000"),
    "CO": ("Colorado", "08000"),
    "CT": ("Connecticut", "09000"),
    "DE": ("Delaware", "10000"),
    "FL": ("Florida", "12000"),
    "GA": ("Georgia", "13000"),
    "ID": ("Idaho", "16000"),
    "IL": ("Illinois", "17000"),
    "IN": ("Indiana", "18000"),
    "IA": ("Iowa", "19000"),
    "KS": ("Kansas", "20000"),
    "KY": ("Kentucky", "21000"),
    "LA": ("Louisiana", "22000"),
    "ME": ("Maine", "23000"),
    "MD": ("Maryland", "24000"),
    "MA": ("Massachusetts", "25000"),
    "MI": ("Michigan", "26000"),
    "MN": ("Minnesota", "27000"),
    "MS": ("Mississippi", "28000"),
    "MO": ("Missouri", "29000"),
    "MT": ("Montana", "30000"),
    "NE": ("Nebraska", "31000"),
    "NV": ("Nevada", "32000"),
    "NH": ("New Hampshire", "33000"),
    "NJ": ("New Jersey", "34000"),
    "NM": ("New Mexico", "35000"),
    "NY": ("New York", "36000"),
    "NC": ("North Carolina", "37000"),
    "ND": ("North Dakota", "38000"),
    "OH": ("Ohio", "39000"),
    "OK": ("Oklahoma", "40000"),
    "OR": ("Oregon", "41000"),
    "PA": ("Pennsylvania", "42000"),
    "RI": ("Rhode Island", "44000"),
    "SC": ("South Carolina", "45000"),
    "SD": ("South Dakota", "46000"),
    "TN": ("Tennessee", "47000"),
    "TX": ("Texas", "48000"),
    "UT": ("Utah", "49000"),
    "VT": ("Vermont", "50000"),
    "VA": ("Virginia", "51000"),
    "WA": ("Washington", "53000"),
    "WV": ("West Virginia", "54000"),
    "WI": ("Wisconsin", "55000"),
    "WY": ("Wyoming", "56000"),
}

KEYS = ["state", "period"]
EMPLOYMENT = [
    "retail_employment",
    "accommodation_food_employment",
    "manufacturing_employment",
]
LM_EMPLOYMENT = [f"LM_{column}" for column in EMPLOYMENT]
SALES = "commercial_sales_mwh"
PRICE = "commercial_price_cents_per_kwh"
GDP = "real_gdp_million_2017usd"
BASE_COLUMNS = [
    *KEYS, "year", "quarter", SALES, PRICE, "eia_data_status", "households",
    *EMPLOYMENT, GDP, "CDD", "HDD", f"LM_{SALES}", "LM_CDD", "LM_HDD",
    "LY_households", *LM_EMPLOYMENT, f"LQ_{GDP}", f"LM_{PRICE}", "month",
]
DC_COLUMNS = [
    "dc_tracked_facilities_lag1",
    "dc_tracked_operational_facilities_lag1",
    "dc_tracked_buildings_operational_lag1",
    "dc_tracked_power_mw_lag1",
    "dc_tracked_it_power_mw_lag1",
    "dc_latest_observation_date_lag1",
    "dc_coverage_lag1",
]
LY_COLUMNS = ["LY_CDD", "LY_HDD", f"LY_{SALES}"]


def monthly_lag(source, columns, months, prefix):
    """Shift the join keys so each observation supplies a later month's lag."""
    return (
        source[[*KEYS, *columns]]
        .assign(period=source["period"] + pd.DateOffset(months=months))
        .rename(columns={column: f"{prefix}_{column}" for column in columns})
    )


def build_baseline():
    """Join the five non-timeline inputs to the 2021–2025 state-month panel."""
    sales_names = {
        "State": "state",
        "COMMERCIAL Sales (Megawatthours)": SALES,
        "COMMERCIAL Price (Cents/kWh)": PRICE,
        "Data Status": "eia_data_status",
    }
    sales = pd.read_csv(
        SOURCE_DIR / "eia_electricity_sales.csv",
        usecols=["Year", "Month", *sales_names],
    ).rename(columns=sales_names)
    sales = sales.loc[sales["state"].isin(STATES)].copy()
    sales["period"] = pd.to_datetime(
        {"year": sales["Year"], "month": sales["Month"], "day": 1}
    )
    sales = sales[[*KEYS, SALES, PRICE, "eia_data_status"]]

    weather = pd.read_csv(SOURCE_DIR / "noaa_degree_days.csv")
    weather = weather.rename(columns={"stateid": "state"})
    weather["period"] = pd.to_datetime(weather["period"], format="%Y-%m")

    employment = pd.read_csv(
        SOURCE_DIR / "bls_employment.csv",
        dtype={"area_fips": str},
        parse_dates=["date"],
    ).rename(columns={"date": "period"})
    employment["state"] = employment["area_fips"].map(
        {fips: state for state, (_, fips) in STATES.items()}
    )
    employment = employment.loc[employment["state"].notna(), [*KEYS, *EMPLOYMENT]]

    households = pd.read_csv(SOURCE_DIR / "census_households.csv")
    households["state"] = households["state"].map(
        {name: state for state, (name, _) in STATES.items()}
    )
    households = households.loc[
        households["state"].notna(), ["state", "year", "households"]
    ]
    # The household source skips 2020. The original 2021 lag uses 2019 counts.
    households_2020 = households.loc[households["year"].eq(2020)]
    households_2019 = households.loc[households["year"].eq(2019)]
    missing_2020 = households_2019.loc[~households_2019["state"].isin(households_2020["state"])]
    household_history = pd.concat([households, missing_2020.assign(year=2020)])
    ly_households = household_history.assign(year=household_history["year"] + 1)
    ly_households = ly_households.rename(columns={"households": "LY_households"})

    gdp = pd.read_csv(SOURCE_DIR / "bea_state_gdp.csv")
    gdp = gdp.rename(columns={"stateid": "state"})
    quarters = pd.PeriodIndex(gdp["quarter"], freq="Q-DEC")
    gdp["quarter"] = quarters
    lq_gdp = gdp.assign(quarter=quarters + 1).rename(columns={GDP: f"LQ_{GDP}"})

    months = pd.date_range("2021-01-01", "2025-12-01", freq="MS")
    panel = pd.MultiIndex.from_product([sorted(STATES), months], names=KEYS).to_frame(index=False)
    panel["year"] = panel["period"].dt.year
    panel["month"] = panel["period"].dt.month
    panel["quarter"] = panel["period"].dt.to_period("Q-DEC")

    monthly_sources = [
        sales, weather, employment,
        monthly_lag(sales, [SALES, PRICE], 1, "LM"),
        monthly_lag(weather, ["CDD", "HDD"], 1, "LM"),
        monthly_lag(employment, EMPLOYMENT, 1, "LM"),
        monthly_lag(weather, ["CDD", "HDD"], 12, "LY"),
        monthly_lag(sales, [SALES], 12, "LY"),
    ]
    for source in monthly_sources:
        panel = panel.merge(source, on=KEYS, how="left", validate="1:1")
    for source in [households, ly_households]:
        panel = panel.merge(source, on=["state", "year"], how="left", validate="m:1")
    for source in [gdp, lq_gdp]:
        panel = panel.merge(source, on=["state", "quarter"], how="left", validate="m:1")
    panel["quarter"] = panel["quarter"].dt.strftime("%F-Q%q")
    return panel[[*BASE_COLUMNS, *LY_COLUMNS]]


def build_dc_snapshots(panel):
    """Use each facility's latest update strictly before the modeled month."""
    timeline = pd.read_csv(
        SOURCE_DIR / "epoch_data_center_timeline.csv",
        usecols=["State", "Data center", "Date", "Buildings operational", "Power (MW)", "IT power (MW)"],
        parse_dates=["Date"],
    ).sort_values("Date", kind="stable")
    if timeline.duplicated(["State", "Data center", "Date"]).any():
        raise ValueError("The data center timeline has multiple updates for a facility on the same date.")

    months = panel["period"].drop_duplicates()
    snapshots = []
    for state, updates in timeline.loc[timeline["State"].isin(STATES)].groupby("State"):
        for period in months.loc[months.gt(updates["Date"].min())]:
            latest = updates.loc[updates["Date"].lt(period)].drop_duplicates("Data center", keep="last")
            buildings = latest["Buildings operational"]
            snapshots.append((
                state, period, float(len(latest)), float(buildings.gt(0).sum()),
                buildings.sum(), latest["Power (MW)"].sum(), latest["IT power (MW)"].sum(),
                latest["Date"].max(), 1,
            ))
    return pd.DataFrame(snapshots, columns=[*KEYS, *DC_COLUMNS])


def add_calendar_and_fill_employment(panel):
    """Apply the seasonality and employment rules for the 2,880-row export."""
    filled = panel.copy()
    filled["period_id"] = (filled["year"] - 2021) * 12 + filled["month"]
    month_angle = 2 * np.pi * (filled["month"] - 1) / 12
    filled["month_sin"] = np.sin(month_angle)
    filled["month_cos"] = np.cos(month_angle)

    # Use the January employment value for the missing December 2020 lag.
    january_2021 = filled["period"].eq("2021-01-01")
    january = filled.loc[january_2021, LM_EMPLOYMENT + EMPLOYMENT]
    filled.loc[january_2021, LM_EMPLOYMENT] = january[LM_EMPLOYMENT].fillna(
        january[EMPLOYMENT].rename(columns=dict(zip(EMPLOYMENT, LM_EMPLOYMENT)))
    )

    # Within each state, fill 2025 gaps and zeros using earlier months.
    employment_columns = EMPLOYMENT + LM_EMPLOYMENT
    employment = filled[employment_columns]
    carried = employment.mask(employment.eq(0)).groupby(filled["state"]).ffill()
    is_2025 = filled["year"].eq(2025)
    filled.loc[is_2025, employment_columns] = carried.loc[is_2025]

    # Keep the index column carried over from the original intermediate CSV.
    filled.insert(0, "Unnamed: 0", filled.index)
    return filled[["Unnamed: 0", *BASE_COLUMNS, "period_id", "month_sin", "month_cos", *LY_COLUMNS]]


def main():
    global SOURCE_DIR
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=SOURCE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    # Configure input discovery only; transformations remain unchanged.
    SOURCE_DIR = args.source_dir
    baseline = build_baseline()
    snapshots = build_dc_snapshots(baseline)
    dc_matched = baseline.merge(snapshots, on=KEYS, how="inner", validate="1:1")
    dc_matched = dc_matched[[*BASE_COLUMNS, *DC_COLUMNS, *LY_COLUMNS]]
    # Match each reference CSV's index and line endings.
    outputs = {
        "Baseline_2880.csv": (baseline[BASE_COLUMNS], False, "\n"),
        "Baseline_2880_LY_weather_sales_ffilled.csv": (add_calendar_and_fill_employment(baseline), True, "\r\n"),
        "Baseline_1023_LY_weather_sales.csv": (dc_matched[[*BASE_COLUMNS, *LY_COLUMNS]], True, "\r\n"),
        "DC_1023_LY_weather_sales.csv": (dc_matched, True, "\r\n"),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for filename, (frame, include_index, line_ending) in outputs.items():
        path = args.output_dir / filename
        frame.to_csv(path, index=include_index, date_format="%Y-%m-%d", lineterminator=line_ending)
        print(f"Wrote {len(frame):,} rows to {path}")


if __name__ == "__main__":
    main()
