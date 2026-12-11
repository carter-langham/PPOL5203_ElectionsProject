"""
Shared utility function
"""
import os
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf 
import matplotlib.pyplot as plt
import geopandas as gpd

# Manually map Correlates of War country codes to iso3c codes due to inconsistiencies from the NED dataset.
COW_TO_ISO3C = {
    "AFG": "AFG", "ALG": "DZA", "ANG": "AGO", "ARG": "ARG", "ARM": "ARM", "AUS": "AUT", "AZE": "AZE",
    "BEN": "BEN", "BFO": "BFA", "BLR": "BLR", "BNG": "BGD", "BOL": "BOL", "BRA": "BRA", "BUI": "BDI",
    "BUL": "BGR", "CAO": "CMR", "CAP": "CPV", "CDI": "CIV", "CEN": "CAF", "CHA": "TCD", "CHL": "CHL",
    "COL": "COL", "COM": "COM", "CON": "COG", "COS": "CRI", "CRO": "HRV", "CYP": "CYP", "CZR": "CZE",
    "DJI": "DJI", "DOM": "DOM", "DRC": "COD", "ECU": "ECU", "EGY": "EGY", "EQG": "GNQ", "ETM": "TLS",
    "FIN": "FIN", "FRN": "FRA", "GAB": "GAB", "GAM": "GMB", "GHA": "GHA", "GNB": "GNB", "GRG": "GEO",
    "GUA": "GTM", "GUI": "GIN", "HAI": "HTI", "HON": "HND", "ICE": "ISL", "INS": "IDN", "IRE": "IRL",
    "IRN": "IRN", "IRQ": "IRQ", "ISR": "ISR", "KEN": "KEN", "KIR": "KIR", "KYR": "KGZ", "KZK": "KAZ",
    "LBR": "LBR", "LIT": "LTU", "MAA": "MRT", "MAC": "MKD", "MAD": "MDV", "MAG": "MDG", "MAW": "MWI",
    "MEX": "MEX", "MLD": "MDA", "MLI": "MLI", "MNG": "MNE", "MON": "MNG", "MZM": "MOZ", "NAM": "NAM",
    "NIC": "NIC", "NIG": "NGA", "NIR": "NER", "PAK": "PAK", "PAL": "PLW", "PAN": "PAN", "PAR": "PRY",
    "PER": "PER", "PHI": "PHL", "POL": "POL", "POR": "PRT", "PSE": "PSE", "ROK": "KOR", "ROM": "ROU",
    "RUS": "RUS", "RWA": "RWA", "SAL": "SLV", "SCG": "SCG", "SEN": "SEN", "SEY": "SYC", "SIE": "SLE",
    "SIN": "SGP", "SLO": "SVK", "SLV": "SVN", "SML": None, "SOM": "SOM", "SRB": "SRB", "SRI": "LKA",
    "SSD": "SSD", "STP": "STP", "SUD": "SDN", "SYR": "SYR", "TAJ": "TJK", "TAW": "TWN", "TAZ": "TZA",
    "TKM": "TKM", "TOG": "TGO", "TUN": "TUN", "TUR": "TUR", "UGA": "UGA", "UKR": "UKR", "URU": "URY",
    "USA": "USA", "UZB": "UZB", "VEN": "VEN", "YAR": "YEM", "ZAM": "ZMB", "ZIM": "ZWE",
}

# Filter a DataFrame to an inclusive [start_year, end_year] window.
def filter_year_range(df, start_year=1975, end_year=2023, year_col="year"):
    return df[(df[year_col] >= start_year) & (df[year_col] <= end_year)].copy()

# Fit an OLS or Probit model with standard errors clustered by group. 
def fit_clustered_model(formula, data, cluster_col="country_code", model_type="ols"):
    if model_type == "ols":
        model = smf.ols(formula=formula, data=data)
    elif model_type == "probit":
        model = smf.probit(formula=formula, data=data)
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")

    return model.fit(cov_type="cluster", cov_kwds={"groups": data[cluster_col]})


# Estimate a clustered OLS model excluding one country for LOOCV robustness.
def fit_loocv_country(dropped_country, df, formula="WinShare ~ inflation_capped_ma4"):
    
    sub_df = df[df["country_code"] != dropped_country]
    mod = fit_clustered_model(formula=formula, data=sub_df, model_type="ols")
    return {
        "dropped_country": dropped_country,
        "beta": mod.params["inflation_capped_ma4"],
        "std_err": mod.bse["inflation_capped_ma4"],
        "p_value": mod.pvalues["inflation_capped_ma4"],
    }

# Merge country-level values onto a Natural Earth GeoDataFrame and save a choropleth map.
def plot_world_choropleth(world_gdf, data_df, value_col, title, output_path, cmap="YlOrRd"):
   
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    merged = world_gdf.merge(data_df, on="country_code", how="left")

    fig, ax = plt.subplots(figsize=(14, 7))
    merged.plot(
        column=value_col,
        ax=ax,
        cmap=cmap,
        legend=True,
        missing_kwds={"color": "lightgrey", "label": "No data"},
        edgecolor="white",
        linewidth=0.4,
    )
    ax.set_title(title, fontsize=14)
    ax.set_axis_off()
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)