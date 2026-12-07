# QUEUE-Net

**State-aware neural queueing for probabilistic forecasting of electric vehicle (EV) charging load and transformer overload risk.**

This repository contains the code, result tables and figures for the manuscript:

> A. Sukkuea, N. K. Tharu, and P. Akkajit, "QUEUE-Net: State-Aware Neural Queueing for Probabilistic Forecasting of Electric Vehicle Charging Load and Transformer Overload Risk," submitted to *IEEE Access*, 2026.

![Study design](figures/Fig1_workflow.png)

## What QUEUE-Net does

QUEUE-Net forecasts the 15-min load of an EV charging site for the next 24 h as 11 quantiles, together with the probability that a transformer rating is exceeded. It splits the load at the forecast origin into two parts:

- **vehicles already plugged in**: their remaining charging time follows a conditional survival `C(e + h) / C(e)`, given their elapsed time `e`, measured power and the energy and parking time that drivers declared in the app;
- **future arrivals**: a doubly stochastic (Cox) process with a neural intensity and a gamma day effect, each arrival charging according to a learned charging-time kernel.

The charging kernels are monotone survival functions with session power capped at the EVSE rating, and an accelerated-failure-time (AFT) rescaling transfers them between sites. All parts are trained end-to-end through the closed-form mean and variance of the compound Cox load, and forecasts are produced by Monte Carlo simulation.

![Architecture](figures/Fig2_architecture.png)

## Main results (ACN-Data, three sites, FULL run)

24-h CRPS in kW (lower is better), mean ± s.d. over three seeds; overload AUC with respect to the rating proxy (higher is better).

| Model | CRPS L1 chronological | CRPS L2 site held out | CRPS COVID-19 shift | Overload AUC L1 | Overload AUC L2 |
|---|---|---|---|---|---|
| Seasonal naive + empirical errors | 6.634 | 6.836 | 1.934 | 0.746 | 0.726 |
| Bottom-up (static) | 4.591 | 5.361 | 2.020 | 0.867 | 0.880 |
| Quantile LightGBM | 3.585 ± 0.012 | 4.763 ± 0.020 | 1.602 ± 0.008 | 0.678 | 0.543 |
| MQ-LSTM | 3.326 ± 0.030 | 5.255 ± 0.310 | 1.727 ± 0.210 | 0.724 | 0.569 |
| **QUEUE-Net** | 3.982 ± 0.081 | 7.307 ± 0.834 | **1.395 ± 0.007** | **0.932** | 0.789 |

- At 15 min ahead (L1), the CRPS of QUEUE-Net is 1.01 kW against 2.84 kW for MQ-LSTM and 3.21 kW for quantile LightGBM.
- During the COVID-19 shift it is the most accurate model at all 96 horizons.
- Beyond about 4 h, the direct quantile models are more accurate under stable conditions.
- The chronological CRPS of every model is 27% to 44% higher than under a random-day split.

The full tables are in [`results/FULL/tables`](results/FULL/tables).

## Repository layout

```
QUEUE-Net/
├── notebooks/QUEUE-Net_ACN_experiments.ipynb  # Colab notebook: every experiment and table (MODE = "FULL")
├── src/queuenet_experiments.py                # the same code as a plain Python script
├── results/FULL/
│   ├── tables/main_results.csv                # pooled metrics per protocol, model and calibration (raw / CQR)
│   ├── tables/metrics_by_site.csv             # metrics per site, seed and protocol
│   ├── tables/crps_by_horizon.csv             # CRPS at each 15-min horizon
│   ├── tables/bootstrap.csv                   # paired day-block bootstrap, Holm-adjusted p-values
│   ├── tables/leakage_inflation.csv           # CRPS ratios between protocols
│   ├── tables/inventory.csv                   # sessions, users, EVSEs and load per site
│   ├── tables_extra/                          # per-site, selected-horizon, full CQR and ablation tables of the paper
│   ├── kernels/                               # learned charging-time survival kernels
│   └── manifest.json                          # configuration and versions of the run
├── figures/                                   # figures of the paper (700 dpi)
├── requirements.txt
└── LICENSE
```

## Data

ACN-Data (Z. J. Lee, T. Li and S. H. Low, *Proc. ACM e-Energy*, 2019, doi:10.1145/3307772.3328313) is available from the ACN-Data portal of the California Institute of Technology after free registration. The data are not redistributed here.

The notebook downloads the sessions of the Caltech, JPL and Office001 sites through the ACN-Data API. Store your personal API token in Colab *Secrets* under the name `ACN_TOKEN`, or paste it when the notebook asks. The token is never written to any output file.

Alternatively, download the session JSON files from the portal and put them in `MyDrive/EV_QUEUE/raw/`, with the site name in each file name (for example `caltech_sessions.json`).

## How to run

**Google Colab (recommended).**

1. Open `notebooks/QUEUE-Net_ACN_experiments.ipynb` in Colab.
2. Choose *Runtime → Change runtime type → T4 GPU*.
3. Select *Run all*.

The notebook mounts Google Drive and caches the downloaded sessions and every finished run there, so a disconnected session resumes where it stopped.

- `MODE = "QUICK"`: Caltech and JPL, November 2018 to December 2019, one seed.
- `MODE = "FULL"`: three sites, November 2018 to June 2020, three seeds, six ablations and the COVID-19 test, as reported in the paper. This took about 3 h on a T4 GPU.

**Locally.**

```bash
pip install -r requirements.txt
export ACN_TOKEN=<your token>          # or put the JSON files in the folder given by EVQ_RAW
export EVQ_ROOT=./EV_QUEUE
python src/queuenet_experiments.py
```

The script runs in QUICK mode; set `MODE = "FULL"` near its top for the full experiment. Outputs (tables, traces, kernels and a zip archive) are written to `$EVQ_ROOT/<MODE>_v3/`.

## Evaluation protocol

| Protocol | Training data | Test data |
|---|---|---|
| L0 random days | random 70% of days, Nov 2018 – Feb 2020 | random 10% of days (leaky reference) |
| L1 chronological | each site up to 30 Sep 2019 | each site, Dec 2019 – Feb 2020 |
| L2 site held out | two sites, L1 dates | the third site, Dec 2019 – Feb 2020 |
| COVID-19 shift | L1 models | each site, 16 Mar – 30 Jun 2020 |

Forecasts are issued every 3 h for a 24-h horizon. Every feature uses only data available at the forecast origin.

Interval calibration uses split conformalized quantile regression on a separate calibration month. Differences between models are tested with a paired bootstrap over test days, with Holm correction.

## Limitations

- The site load is reconstructed from session records with a constant power per session.
- The transformer rating is a statistical proxy: the 90th percentile of daily peaks over the previous 60 days.
- Only three sites are available.

See the Discussion section of the paper for details.

## Citation

If you use this code, please cite the paper above and the ACN-Data paper.

## License

MIT License, see [LICENSE](LICENSE).
