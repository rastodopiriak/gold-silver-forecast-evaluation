# The Accuracy Illusion: Can Machine Learning Forecast Gold and Silver Returns?

Data and code for the paper

> Bikár, M., & Dopiriak, R. *The Accuracy Illusion: Can Machine Learning Forecast Gold and Silver Returns? Leakage-Free Evidence across Horizons, 2016–2026.* Manuscript submitted for publication.

The paper compares eight forecasting methods for daily gold and silver futures returns at horizons of 1, 5 and 20 trading days under a leakage-free protocol, and measures how much each common evaluation shortcut adds to reported accuracy.

## Contents

| Path | What it is |
|---|---|
| `dataset.csv`, `dataset.xlsx` | The assembled daily dataset, 4 January 2016 to 11 November 2026 (2,731 trading days). The workbook also documents sources and checks. |
| `D.pkl` | The same dataset as a pandas object, read by the scripts. |
| `raw/` | Source files as downloaded: Yahoo Finance chart data (`y_*.json`) and FRED series (`*.csv`). |
| `build.py`, `final.py` | Build the dataset from the files in `raw/`. |
| `code/common.py` | Shared functions: predictors, targets, Diebold–Mariano and Clark–West tests. |
| `code/wf.py` | Main walk-forward evaluation (random walk, historical mean, ARIMA, ridge, random forest, XGBoost). |
| `code/nn.py` | LSTM and GRU under the same protocol. |
| `code/analyze.py` | Accuracy measures, tests, switching strategy; writes `results.pkl`. |
| `code/ladder.py` | The leakage ladder. Run directly, it produces the direction results (Tables 5 and 7 and the 21-day columns of Table 6); the regression ladder (Table 4) is run through `verify_tables.py`. |
| `code/rob_daily.py` | Daily recursive evaluation with and without purging. |
| `code/rob_sens.py` | Sensitivity to model settings and test periods. |
| `code/breaks.py` | Structural breaks (ICSS with the κ2 statistic, least-squares mean breaks) and accuracy by regime. |
| `code/verify_tables.py` | Descriptive statistics (Table 1), the sub-period tests (written to `rob_sub.pkl`) and the Holm adjustment of Section 6 (Table 11); with the argument `ladder` it also re-estimates the regression ladder (Table 4). |
| `code/figures.py` | Draws Figures 1 to 3 of the article and Figure A1 of the Supporting Information from the stored results; writes to `figures/`. |
| `code/*.pkl` | Stored forecasts and results behind the tables and figures of the paper. `code/nn_quick/` holds the network run with two initialisations and semi-annual re-estimation used in Section 6 (`nn.py` with `SEEDS=[0,1]`, `REFIT=126`). |
| `figures/` | The figures as drawn by `code/figures.py`. |

## Variables

`Gold`, `Silver` – settlement prices of the continuous front-month COMEX futures (Yahoo Finance GC=F, SI=F). `DXY` – US dollar index (DX-Y.NYB). `WTI` – crude oil futures (CL=F). `US10Y` – ten-year Treasury yield (FRED DGS10). `VIX` – CBOE volatility index (FRED VIXCLS). `EURUSD` – exchange rate (FRED DEXUSEU). `FedFunds_Effective`, `FedFunds_TargetUpper` – FRED DFF, DFEDTARU. `CPI_YoY_RefMonth` – year-on-year CPI inflation by reference month (FRED CPIAUCSL). `CPI_YoY_Available` – the same figure dated when it was known: each value is used from the first trading day of the second month after its reference month, which is later than every release in the sample. The index for October 2025 is missing in the source; in this column nothing is interpolated and the last published rate is carried forward (in `CPI_YoY_RefMonth`, which only step A of the ladder uses, the missing index is interpolated).

## Timing of the predictors

The series are not observed at the same time of day: COMEX settles silver at 13:25 and gold at 13:30 New York time, WTI an hour later, and the VIX, the dollar index and the Treasury yield are end-of-day values. A forecast formed at the metal's settlement on day t therefore uses the metal's own prices up to day t and every other market series, the other metal included, only up to day t − 1 (`base_features()` in `code/common.py`). Two series are treated separately. The effective federal funds rate of a day is published on the morning of the next bank business day, which on a few days a year is later than the next trading day, so it is taken from day t − 2. `EURUSD` is in the dataset but is not a predictor in the forecasting models: the Federal Reserve publishes the daily noon rates of a week only on the following Monday (release H.10). It is used only in steps A and B of the leakage ladder, which imitate designs without a real-time condition. The forecasting models use 22 predictors.

## Running the code

Python 3.10 or later. The stored results were produced with Python 3.13, numpy 2.5, pandas 3.0, scikit-learn 1.9, statsmodels 0.15, xgboost 3.4 and torch 2.15.

```
pip install -r requirements.txt
python build.py
python final.py
cd code
python wf.py
python nn.py
python analyze.py
python ladder.py G
python ladder.py S
python rob_daily.py G
python rob_daily.py S
python rob_sens.py
python breaks.py
python verify_tables.py ladder
python figures.py
```

`build.py` and `final.py` are run from the repository root, everything else from `code/`. The stored `.pkl` files let `analyze.py`, `breaks.py` and `verify_tables.py` run without repeating the estimation. The main walk-forward run and the networks take about half an hour on two CPU cores; the daily recursive evaluation (`rob_daily.py`) takes considerably longer. Random seeds are fixed in the scripts; with other seeds the forecasts of the tree models and the networks change slightly.

## Data sources

Market data: Yahoo Finance (https://finance.yahoo.com). Macroeconomic series: FRED, Federal Reserve Bank of St. Louis (https://fred.stlouisfed.org). The data remain subject to the terms of their providers.

## Use of artificial intelligence

The authors used Claude (Anthropic), a generative AI tool, to generate and refine the Python code in this repository and to run the computations. The authors reviewed and verified the code and its outputs and take full responsibility for them. The full statement on the use of AI is given in the article.

## Licence

Code: MIT License (see `LICENSE`).

## Contact

Miloš Bikár (ORCID 0009-0003-7211-2335), Rastislav Dopiriak (ORCID 0009-0001-1980-8881).
