"""
02_descriptive_figs.py
Produces summary statistics and descriptive figures:
  1. 2x2 time-trend panel (inflation, party tenure, winner vote share, incumbent tenure)
  2. Global choropleth map of presidential election counts in democracies
  3. Global choropleth map of most recent V-Dem Electoral Democracy Index
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import geopandas as gpd
from utils import plot_world_choropleth


NATURAL_EARTH_URL = "https://naciscdn.org/naturalearth/110m/cultural/ne_110m_admin_0_countries.zip"


def plot_summary_trends(analysis_df, output_path="output/summary_trends_2x2.png"):
    """Create and save a 2x2 scatter panel of key variables over time."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig, axs = plt.subplots(2, 2, figsize=(8, 5), layout="constrained")

    panels = [
        (axs[0, 0], "inflation_capped_ma4", "4-Year Avg Inflation", "Annual % Inflation", "red"),
        (axs[0, 1], "prtyin", "Party Tenure", "Years of Rule", "blue"),
        (axs[1, 0], "WinShare", "Winner's Voteshare", "Voteshare %", "red"),
        (axs[1, 1], "yrsoffc", "Incumbent Tenure", "Years of Rule", "blue"),
    ]

    for ax, col, title, ylabel, color in panels:
        ax.scatter(analysis_df["year"], analysis_df[col], color=color, s=16)
        ax.set_title(title)
        ax.set_xlabel("Year")
        ax.set_ylabel(ylabel)

    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    print(f"Saved {output_path}")


def main():
    os.makedirs("output", exist_ok=True)
    analysis_df = pd.read_csv("data/analysis_df_clean_py.csv")
    election_years = pd.read_csv("data/election_years_clean.csv")
    vdem_latest = pd.read_csv("data/vdem_polyarchy_latest.csv")

    print("=== Summary Statistics: All Democratic Election Years (N=283) ===")
    print(election_years.describe().round(3))

    incumbents = election_years[election_years["incumbent_win"] == 1]
    print("\n=== Summary Statistics: Incumbent-Won Elections (N=127) ===")
    print(incumbents.describe().round(3))

    # Figure 1: 2x2 summary trends
    plot_summary_trends(analysis_df, output_path="output/summary_trends_2x2.png")

    # Load Natural Earth world shapefile once for both choropleths
    world = gpd.read_file(NATURAL_EARTH_URL)
    world["country_code"] = world["ISO_A3_EH"].replace({"-99": None})

    # Figure 2: Election count by country
    election_counts = election_years["country_code"].value_counts().reset_index()
    election_counts.columns = ["country_code", "count"]
    plot_world_choropleth(
        world_gdf=world,
        data_df=election_counts,
        value_col="count",
        title="Number of Election Years by Country (in Democracies)",
        output_path="output/num_election_years_by_country_dem.png",
    )
    print("Saved output/num_election_years_by_country_dem.png")

    # Figure 3: Most recent V-Dem Electoral Democracy Index
    plot_world_choropleth(
        world_gdf=world,
        data_df=vdem_latest,
        value_col="v2x_polyarchy",
        title="Varieties of Democracy Index (Most Recent)",
        output_path="output/vdem_polyarchy_most_recent.png",
    )
    print("Saved output/vdem_polyarchy_most_recent.png")


if __name__ == "__main__":
    main()