# Inflation and Presidential Election Outcomes in Democracies (1975–2023)

This repository analyzes how sustained consumer price inflation (measured as a 4-year moving average, capped at 100%) affects incumbent survival and vote share in presidential elections across electoral democracies (`v2x_polyarchy >= 0.5`).

---

## Repository Structure

```text
├── README.md
├── requirements.txt
├── .gitignore
├── code/
│   ├── utils.py                    # Shared helper functions and ISO3C country mappings
│   ├── ElectionInflationProj.ipynb # Jupyter notebook with consolidated code. 
│   ├── 01_clean_merge.py           # Data ingestion, ISO3C alignment, merging, and variable construction
│   ├── 02_descriptive_figs.py      # Summary statistics, time-trend panels, and global choropleth maps
│   └── 03_modeling.py              # Clustered OLS/LPM/Probit regressions, LOOCV robustness, and GAMs
├── data/                           # Raw and cleaned datasets (raw files hosted externally via Google Drive)
└── output/                         # Generated figures (.png)
```

---

## Data Access

Due to GitHub file-size limits (specifically the full V-Dem v16 dataset), raw data files are stored in Google Drive and excluded from version control via `.gitignore`:

* **Google Drive Data Folder:** [Here](https://drive.google.com/drive/folders/1hFDFi88RbuHl6AFrE6-g3zvk94oFRDMq?usp=sharing)

To reproduce the analysis locally, download the contents of the Google Drive folder into the local `data/` directory so the following four raw files are present:
1. `data/presidential_elections_v2.dta` — National Elections Database (NED) presidential election returns
2. `data/V_Dem_CY_Full_Others_v16.csv` — Varieties of Democracy (V-Dem v16) country-year indicators
3. `data/DPI_2023.csv` — Database of Political Institutions (DPI 2023) executive party and tenure variables
4. `data/World_Bank_CPI.csv` — World Bank annual Consumer Price Index (CPI) inflation series

---

## Code Pipeline (Run Order)

All scripts should be executed from the **repository root directory** in numerical order:

### 0. [`code/utils.py`](code/utils.py)
* **Inputs:** Imported by scripts `01`–`03` (no direct file input).
* **What it does:** Defines reusable helper functions (`filter_year_range`, `fit_clustered_model`, `fit_loocv_country`, `plot_world_choropleth`) and the Correlates of War (`country_abb`) to `ISO3C` lookup dictionary (`COW_TO_ISO3C`).
* **Outputs:** None (library module).

### 1. [`code/01_clean_merge.py`](code/01_clean_merge.py)
* **Inputs:**
  * `data/presidential_elections_v2.dta`
  * `data/V_Dem_CY_Full_Others_v16.csv`
  * `data/DPI_2023.csv`
  * `data/World_Bank_CPI.csv`
* **What it does:** Filters all sources to 1975–2023, standardizes country codes to ISO3C, reshapes World Bank CPI from wide to long format, merges the four datasets with row-count diagnostics, computes the 4-year moving average of capped inflation (`inflation_capped_ma4`), constructs `incumbent_win` and `WinShare`, and filters to democracies (`v2x_polyarchy >= 0.5`).
* **Outputs:**
  * `data/analysis_df_clean_py.csv` (all democratic country-years, $N = 3,177$)
  * `data/election_years_clean.csv` (democratic presidential election-years excluding Lithuania outlier, $N = 283$)
  * `data/vdem_polyarchy_latest.csv` (most recent V-Dem score per country for global mapping)

### 2. [`code/02_descriptive_figs.py`](code/02_descriptive_figs.py)
* **Inputs:**
  * `data/analysis_df_clean_py.csv`
  * `data/election_years_clean.csv`
  * `data/vdem_polyarchy_latest.csv`
  * Natural Earth 110m Admin-0 Countries shapefile (fetched via URL in `geopandas`)
* **What it does:** Prints descriptive statistics for all democratic election-years ($N = 283$) and incumbent-won elections ($N = 127$), and generates time-series scatter panels and world maps.
* **Outputs:**
  * `output/summary_trends_2x2.png`
  * `output/num_election_years_by_country_dem.png`
  * `output/vdem_polyarchy_most_recent.png`

### 3. [`code/03_modeling.py`](code/03_modeling.py)
* **Inputs:**
  * `data/election_years_clean.csv`
* **What it does:**
  * Estimates country-clustered OLS (`WinShare ~ inflation_capped_ma4` on incumbent wins; `prtyin ~ inflation_capped_ma4` on all elections), Linear Probability Model (LPM), and Probit models (`incumbent_win ~ inflation_capped_ma4`).
  * Runs a Leave-One-Country-Out (LOOCV) sensitivity analysis across all countries in the incumbent-win sample.
  * Estimates non-linear Generalized Additive Models (`LinearGAM` and `LogisticGAM`) using Generalized Cross-Validation (`gridsearch`).
* **Outputs:**
  * `output/inflation_models_1x2.png`
  * `output/leave_one_country_out.png`
  * `output/gam_curves.png`

---

## How to Reproduce

```bash
# 1. Install required packages
pip install -r requirements.txt

# 2. Make sure data has been downloaded and put in data/ directory.

# 3. Run the pipeline in order from the repository root
python code/01_clean_merge.py
python code/02_descriptive_figs.py
python code/03_modeling.py
```
