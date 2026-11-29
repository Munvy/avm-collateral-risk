# Automated Valuation Model (AVM) & Mortgage Collateral Risk Stress-Testing

End-to-end credit risk & collateral valuation pipeline built in **Python** and **DuckDB (SQL)** for the Warsaw residential real estate market (`2023_08` – `2024_06`). The project bridges hedonic/ML property valuation with banking collateral risk management (**LTV**, forced-sale haircuts, IFRS 9 recovery discounting, and **secured LGD** sensitivity under housing market downturn scenarios).

## Business Context & Objectives
From a retail banking perspective (aligned with **KNF Recommendation S** and **IRB / IFRS 9** collateral frameworks), accurate property valuation is critical both at loan origination and during ongoing portfolio monitoring:
1. **Market Dynamics & Short-Term Trajectory:** Quantifying structural price drivers and isolating pure market inflation (including the *Bezpieczny Kredyt 2%* stimulus shock and subsequent cooling in H1 2024).
2. **Out-of-Time AVM Valuation:** Predicting market values without temporal data leakage, correcting log-retransformation bias via **Duan's smearing estimator**.
3. **Collateral Risk & LGD Convexity:** Translating AVM valuations into portfolio **Loan-to-Value (LTV)** distributions and stress-testing **Loss Given Default (LGD)** under `-10%` and `-20%` property price shocks.

---


## Architecture & Pipeline Structure

```text
avm-collateral-risk/
├── data/
│   ├── raw/                  # 11 monthly Kaggle snapshots (apartments_pl_2023_08..2024_06.csv)
│   └── processed/            # Clean Parquet datasets & OOT predictions
├── models/                   # Serialized XGBoost AVM + preprocessing & smearing bundle
├── reports/
│   └── figures/              # High-resolution diagnostic, SHAP & stress-test plots
├── src/
│   ├── 01_ingest.py          # DuckDB ETL, anti-leakage deduplication & train-only IQR filtering
│   ├── 02_features.py        # Haversine metro/center distances, structural & time features
│   ├── 03_train_avm.py       # Out-of-Time validation, XGBoost AVM, SHAP & hedonic forecast
│   └── 04_ltv_lgd_stress.py  # Mortgage portfolio LTV & IFRS 9 secured LGD stress-testing
├── main.py                   # Single-command pipeline orchestrator
└── requirements.txt
```

---

## Key Methodology & Empirical Results

### 1. Data Engineering & Leakage Prevention (`src/01_ingest.py`)
- **Deduplication across snapshots:** Out of `59,246` raw Warsaw listings, `31,083` (`52.5%`) were multi-month reposts. Records were partitioned by rounded GPS coordinates (`~11m` precision) and physical unit attributes, retaining strictly the **latest snapshot** (`ROW_NUMBER() OVER (... ORDER BY snapshot_month DESC)`) to prevent cross-period leakage into the Out-of-Time test set.
- **Train-Only Outlier Removal:** Tukey's IQR thresholds were fitted strictly on the training period (`2023_08 – 2024_05`, `[6,118 ; 26,726] PLN/m²`) to prevent future distribution leakage, yielding `27,382` clean market observations (`781` extreme anomalies removed).

### 2. Geospatial Feature Engineering (`src/02_features.py`)
- Computed exact **Haversine distances** in DuckDB SQL to Warsaw city center (PKiN) and all **39 active M1 & M2 metro stations**, alongside latitude-corrected polar angle coordinates (`atan2`) to capture directional district effects.
- Confirmed a pronounced **metro proximity premium**: units within `<= 500m` of a metro station command a median price of `17,580 PLN/m²` vs `14,716 PLN/m²` beyond `2.5 km`.

### 3. Out-of-Time AVM Performance & Explainability (`src/03_train_avm.py`)
- **Validation Design:** Trained on `2023_08 – 2024_05` (`N = 20,873`) and evaluated strictly **Out-of-Time** on `2024_06` (`N = 6,509`).
- **Target Transformation & Bias Correction:** Trained on `log(price_per_sqm)` to stabilize right-skewed price variance, applying **Duan's smearing factor** (`1.0036` estimated on training residuals) during exponential retransformation to eliminate high-end valuation downward bias.

| Model (OOT `2024_06`, N = 6,509) | MAE (PLN) | MAPE (%) | MdAPE (%) | $R^2$ | Hit Rate (±10%) | Hit Rate (±15%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (Hedonic Ridge) | 122,192 | 11.79% | 9.72% | 0.84 | 51.30% | 69.67% |
| **AVM Model (XGBoost)** | **87,760** | **8.12%** | **6.70%** | **0.91** | **68.41%** | **86.05%** |

- **Hedonic Market Index:** Constant-quality prices rose `+22.1%` between August 2023 and June 2024, decelerating to `+1.39% m/m` after the expiration of the *Bezpieczny Kredyt 2%* program.

![AVM Actual vs Predicted](reports/figures/01_avm_actual_vs_predicted.png)
![SHAP Feature Importance](reports/figures/02_shap_summary.png)
![Hedonic Index Forecast](reports/figures/03_hedonic_index_forecast.png)

### 4. Mortgage Portfolio LTV & IFRS 9 LGD Stress-Testing (`src/04_ltv_lgd_stress.py`)
Applied AVM valuations to a simulated Warsaw mortgage portfolio (`N = 6,509`, origination LTV capped at `90%` per **KNF Recommendation S**). Secured LGD incorporates a **20% forced-sale haircut**, **5% workout costs**, and **IFRS 9 time-to-recovery discounting** over a $T = 2\text{-year}$ foreclosure horizon at $\text{EIR} = 6.5\%$:

$$\text{LGD}_i = \min\left(1,\ \max\left(0,\ \frac{\text{EAD}_i - V_{i,\text{stress}} \cdot (1 - 0.20) \cdot (1 + 0.065)^{-2}}{\text{EAD}_i} + 0.05\right)\right)$$

| Scenario | Mean LTV | Share LTV > 80% | Underwater (LTV > 100%) | Mean LGD | EAD-Weighted LGD |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Baseline (AVM `2024_06`)** | 72.20% | 30.71% | 3.53% | **10.72%** | **13.23%** |
| **2. Mild Shock (`-10%` prices)** | 80.22% | 50.25% | 12.12% | **16.99%** | **20.01%** |
| **3. Severe Shock (`-20%` prices)** | 90.25% | 69.17% | 30.71% | **24.85%** | **28.13%** |

- **Non-linear Risk Convexity:** Once court recovery discounting and forced-sale haircuts are accounted for, even low-LTV loans (`<= 60%`) begin absorbing collateral losses under a `-20%` downturn (`0.00%` $\rightarrow$ `2.87%` LGD), while high-LTV cohorts (`> 90%`) escalate from `32.65%` to `47.12%` LGD.

![LTV Stress Distribution](reports/figures/04_ltv_stress_distribution.png)
![LGD Sensitivity by LTV Bucket](reports/figures/05_lgd_sensitivity_by_ltv.png)

---

## How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Place Kaggle CSV snapshots (apartments_pl_2023_08.csv .. apartments_pl_2024_06.csv) into data/raw/

# 3. Execute full end-to-end pipeline
python main.py
```