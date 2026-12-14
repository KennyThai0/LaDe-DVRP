# LaDe-DVRP

Code for **LaDe-DVRP: a real-world benchmark for dynamic pick-up routing, with three findings on nowcasting, waiting and re-optimisation** (submitted to *Transportation Letters*).

LaDe-DVRP turns the LaDe-P pick-up records (Cainiao, five Chinese cities, May–October 2022) into 23,134 dynamic pick-up instances with time windows, one per (city, region, day), with road-network travel times and a chronological train/validation/test split. This repository holds the instance generator, the event-based simulator and routing policies, the nowcasting models, the notebooks behind every experiment and the script that builds every table of the paper.

The instances themselves are archived on Zenodo: **[TODO: Zenodo DOI]**.

## Contents

| Path | What it is |
|---|---|
| `01_EDA_LaDeP.ipynb` | Cleaning of LaDe-P, city statistics (Table 1) |
| `02_Instance_Generator.ipynb` | Builds the 23,134 instances and `outputs/instance_index.csv` (Table 2) |
| `03_Forecast_Baselines.ipynb`, `03b_Resolution_Diagnosis.ipynb` | Nowcasting baselines; skill against density (Table 4) |
| `04_STGNN_NegBin.ipynb`, `04b_Significance_Tests.ipynb` | NB-Nowcast model and first tests |
| `05_Routing_Value.ipynb`, `05b_HGS_Robustness.ipynb` | Routing simulations, offline HGS reference, pressure scenarios |
| `06_GPS_Audit.ipynb` | Timestamp audit and GPS-based speeds (Table 3) |
| `07_Forecast_Robustness.ipynb` | Rolling baselines, tuned LightGBM, TOST, 5-seed ablation (Tables 5–7) |
| `08_Waiting_Sensitivity.ipynb` | Waiting-rule grid with tuning/report split (Tables S3–S4) |
| `09_Rolling_HGS.ipynb` | RH-HGS, RH-HGS + wait-slack, GPS-calibrated runs (Tables 8–9) |
| `lade_dvrp_sim.py` | Simulator, policies (drive-first, wait-slack, wait-forecast, oracle, RH-HGS), offline solvers |
| `lade_forecast.py`, `lade_stgnn.py`, `lade_robust.py` | Forecast panels and baselines, NB-Nowcast, evaluation and tests |
| `outputs/` | Small result files written by the notebooks (about 5 MB) |
| `paper_tables/build_tables.py` | Writes every table and every number of the paper from `outputs/` |
| `scripts/hourly_share.py` | Writes `outputs/hourly_accept_share.csv` from the cleaned data |

Notebook comments are partly in Vietnamese; code and outputs are in English.

## Reproduce the tables of the paper (no raw data needed)

```bash
pip install -r requirements.txt
cd paper_tables
python build_tables.py          # reads ../outputs/, writes tab/*.tex and tab/numbers.tex
```

## Reproduce everything from the raw data

1. Download LaDe-P from Hugging Face (`Cainiao-AI/LaDe-P`) and LaDe (`Cainiao-AI/LaDe`) and place the files as follows:
   ```
   Dataset/pickup/pickup_{sh,hz,cq,yt,jl}.csv
   Dataset/road-network/roads.csv
   Dataset/data_with_trajectory_20s/{courier_detailed_trajectory_20s,pickup_five_cities,delivery_five_cities}.pkl.xz
   ```
2. Start Jupyter **in the repository root** (the notebooks use the working directory as root) and run the notebooks in order: 01, 02, 03, 03b, 04, 04b, 05, 05b, 06, 07, 08, 09.
3. Run `python scripts/hourly_share.py`, then `paper_tables/build_tables.py`.

Instead of step 2 for notebook 02, you can download the instances from Zenodo and unzip them into `outputs/instances/<City>/<split>/`.

The routing experiments use PyVRP 0.11.3 (the simulator also runs with PyVRP 0.14). Results were produced on Windows with Python 3.10.

## Instance format

Each instance is a JSON file `<City>_r<region>_<YYYY-MM-DD>.json` with `meta`, `locations`, `vehicles`, `requests`, `time_matrix_s` and `dist_matrix_m`. Times are seconds from midnight of the instance's date. The format is described in the Zenodo record.

## Licence

Code: MIT (see `LICENSE`). The instances on Zenodo are derived from LaDe, which is distributed on Hugging Face under Apache-2.0 for research use; cite LaDe (Wu et al., 2024, KDD) together with this work.

## Citation

See `CITATION.cff`. **[TODO: update after acceptance]**
