"""
01_clean_merge.py
Loads raw datasets (National Elections Database, V-Dem, DPI, World Bank CPI),
standardizes ISO3C country codes and years (1975-2023), constructs inflation
moving averages and incumbency outcomes, and exports cleaned analysis datasets.
"""

import os
import numpy as np
import pandas as pd
import countrycode
from utils import COW_TO_ISO3C, filter_year_range

"""Load raw files and standardize country_code (ISO3C) and year columns."""
def load_and_clean_sources(data_dir="data"):
    # 1. National Elections Database (Presidential)
    pres_df = pd.read_stata(os.path.join(data_dir, "presidential_elections_v2.dta"))
    pres_clean = filter_year_range(pres_df, 1975, 2023)
    pres_clean["type_election"] = "Presidential"
    pres_clean = pres_clean.dropna(subset=["country_abb"]).copy()
    pres_clean["country_code"] = pres_clean["country_abb"].map(COW_TO_ISO3C)
    pres_clean = pres_clean.dropna(subset=["country_code"])

    # 2. Varieties of Democracy (V-Dem v16)
    vdem_df = pd.read_csv(os.path.join(data_dir, "V_Dem_CY_Full_Others_v16.csv"), low_memory=False)
    vdem_clean = filter_year_range(vdem_df, 1975, 2023)
    vdem_clean = vdem_clean.rename(columns={"country_text_id": "country_code"})
    vdem_clean = vdem_clean.dropna(subset=["country_code"])

    # 3. Database of Political Institutions (DPI 2023)
    dpi_df = pd.read_csv(os.path.join(data_dir, "DPI_2023.csv"), low_memory=False)
    dpi_clean = dpi_df.copy()
    dpi_clean["year"] = pd.to_datetime(dpi_clean["year"]).dt.year
    dpi_clean = filter_year_range(dpi_clean, 1975, 2023)
    dpi_clean["country_code"] = countrycode.countrycode(
        dpi_clean["countryname"], origin="country.name", destination="iso3c"
    )
    dpi_clean = dpi_clean.dropna(subset=["country_code"])

    # 4. World Bank Consumer Price Inflation (wide -> long)
    inf_df = pd.read_csv(os.path.join(data_dir, "World_Bank_CPI.csv"))
    id_cols = ["Country Name", "Country Code", "Indicator Name", "Indicator Code"]
    year_cols = [c for c in inf_df.columns if str(c).strip().isdigit()]
    infl_clean = inf_df.melt(
        id_vars=id_cols,
        value_vars=year_cols,
        var_name="year",
        value_name="inflation",
    )
    infl_clean["year"] = pd.to_numeric(infl_clean["year"], errors="coerce")
    infl_clean = filter_year_range(infl_clean, 1975, 2023)
    infl_clean = infl_clean.rename(columns={"Country Code": "country_code"})
    infl_clean = infl_clean.dropna(subset=["country_code"])

    print(f"Cleaned row counts -> Elections: {len(pres_clean)}, Inflation: {len(infl_clean)}, "
          f"V-Dem: {len(vdem_clean)}, DPI: {len(dpi_clean)}")
    return pres_clean, infl_clean, vdem_clean, dpi_clean


def merge_datasets(pres_clean, infl_clean, vdem_clean, dpi_clean):
    """Sequentially merge cleaned datasets with diagnostic row-count checks."""
    print(f"Before Merge 1 (Elections + Inflation): pres={len(pres_clean)} rows, infl={len(infl_clean)} rows")
    merged_1 = pres_clean.merge(infl_clean, on=["country_code", "year"], how="outer")
    print(f"After Merge 1 (outer): {len(merged_1)} rows")

    print(f"Before Merge 2 (+ V-Dem): left={len(merged_1)} rows, vdem={len(vdem_clean)} rows")
    merged_2 = merged_1.merge(vdem_clean, on=["country_code", "year"], how="left")
    print(f"After Merge 2 (left): {len(merged_2)} rows")

    print(f"Before Merge 3 (+ DPI): left={len(merged_2)} rows, dpi={len(dpi_clean)} rows")
    merged_df = merged_2.merge(dpi_clean, on=["country_code", "year"], how="left")
    print(f"After Merge 3 (left): {len(merged_df)} rows")

    return merged_df


def construct_analysis_variables(merged_df):
    """Create capped 4-year inflation, incumbent win indicator, and winner vote share."""
    keep_cols = [
        "country_code", "year", "inflation", "type_election",
        "party_1", "vote_share1_1", "party_2", "vote_share2_1",
        "prtyin", "execme", "yrsoffc", "v2x_polyarchy",
    ]
    df = merged_df[keep_cols].copy()

    # Replace DPI sentinel missing codes (-999)
    df["prtyin"] = df["prtyin"].replace(-999, np.nan)
    df["yrsoffc"] = df["yrsoffc"].replace(-999, np.nan)

    # Cap annual inflation at 100% and compute 4-year country rolling average
    df["inflation_capped"] = np.where(df["inflation"] > 100, 100, df["inflation"])
    df = df.sort_values(["country_code", "year"]).copy()
    df["inflation_capped_ma4"] = (
        df.groupby("country_code")["inflation_capped"]
        .transform(lambda s: s.rolling(window=4, min_periods=1).mean())
    )

    print(f"Rows before dropping missing execme/inflation/polyarchy: {len(df)}")
    df = df.dropna(subset=["execme", "inflation_capped_ma4", "v2x_polyarchy"]).copy()
    print(f"Rows after dropping missing core fields: {len(df)}")

    # Incumbent win dummy (comparing election-year executive party to following year)
    df = df.sort_values(["country_code", "year"]).copy()
    next_party = df.groupby("country_code")["execme"].shift(-1)
    df["incumbent_win"] = np.where(df["execme"] == next_party, 1, 0)
    df["incumbent_win"] = np.where(df["type_election"] == "Presidential", df["incumbent_win"], np.nan)

    # Winner's final vote share (second round if runoff occurred, else first round)
    df["WinShare"] = np.where(df["vote_share2_1"].notna(), df["vote_share2_1"], df["vote_share1_1"])

    # Filter to electoral democracies (v2x_polyarchy >= 0.5)
    df = df[df["v2x_polyarchy"] >= 0.5].copy()
    print(f"Rows after filtering to democracies (v2x_polyarchy >= 0.5): {len(df)}")

    final_cols = [
        "country_code", "year", "type_election", "inflation_capped_ma4",
        "WinShare", "prtyin", "execme", "yrsoffc", "v2x_polyarchy", "incumbent_win",
    ]
    return df[final_cols]


def main():
    os.makedirs("data", exist_ok=True)
    pres_clean, infl_clean, vdem_clean, dpi_clean = load_and_clean_sources(data_dir="data")
    merged_df = merge_datasets(pres_clean, infl_clean, vdem_clean, dpi_clean)

    # Save latest V-Dem polyarchy snapshot across all countries for global map coverage
    vdem_latest = (
        merged_df.dropna(subset=["v2x_polyarchy"])
        .sort_values("year")
        .drop_duplicates(subset=["country_code"], keep="last")[["country_code", "v2x_polyarchy"]]
    )
    vdem_latest.to_csv("data/vdem_polyarchy_latest.csv", index=False)

    analysis_df = construct_analysis_variables(merged_df)
    analysis_df.to_csv("data/analysis_df_clean_py.csv", index=False)

    election_years = analysis_df[analysis_df["type_election"] == "Presidential"].dropna().copy()
    election_years = election_years[election_years["country_code"] != "LTU"].copy()
    election_years.to_csv("data/election_years_clean.csv", index=False)

    print(f"Saved data/analysis_df_clean_py.csv ({len(analysis_df)} rows)")
    print(f"Saved data/election_years_clean.csv ({len(election_years)} rows)")


if __name__ == "__main__":
    main()