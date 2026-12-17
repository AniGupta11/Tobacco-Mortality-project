# 🚬 Tobacco-Related Annual Death Count Predictor (England, 2004–2014) 🏥

Predicts **annual observed deaths** and **smoking-attributable deaths** across England by ICD-10 disease category, diagnosis type, sex, and year using NHS Statistics on Smoking data, and serves interactive comparisons via **Streamlit**.

- **Live App:** `<add-your-streamlit-cloud-url>`
- **Repository:** `<add-your-github-repo-url>`

---

## 📌 Key Features
- Predict annual death counts (`Number of observed deaths` or smoking-`Attributable number`) across 27 ICD-10 categories and 3 demographic groups (`All`, `Male`, `Female`)
- Interactive **Streamlit** app ([app.py](app.py)) to filter ICD-10 diagnoses, predict annual deaths, inspect 2004–2014 historical series, and compare predictions against recorded values and prior-year baselines
- Time-ordered validation & leakage audit ([1.ipynb](1.ipynb)) comparing `ExtraTreesRegressor`, `RandomForestRegressor`, `GradientBoostingRegressor`, `Ridge`, and a **prior-year persistence baseline**

---

## 🧪 Leakage Audit & Feature Ablation
1. **Cross-source EDA vs. prediction:** All 5 NHS CSVs (`admissions.csv`, `fatalities.csv`, `metrics.csv`, `prescriptions.csv`, `smokers.csv`) are cleaned and joined on normalized 4-digit years and `Sex` (`All`/`Male`/`Female`) for exploratory analysis ([heatmap.png](heatmap.png)).
2. **Pre-prediction availability check:** Same-year economic and smoking-prevalence columns (`metrics.csv`, `smokers.csv`) are measured at year-end, so they are not known prior to year-`t` mortality.
3. **Ablation on `2013–2014` chronological holdout (`2004–2012` train, `n = 316`):**
   - `6 pre-known features (ICD-10 + Metric + Sex + Year)`: **MAE = 376.41 deaths** (`R² = 0.9996`)
   - `17 features (+ contemporaneous Econ/Smoking)`: **MAE = 474.36 deaths** (`R² = 0.9994`) — adding annual macro series worsens error by `+97.95` deaths.

---

## 🤖 Model Benchmarks (MAE in Annual Deaths)
Because death counts span `0` to `469,186` across ICD-10 categories, `R²` alone is inflated by category scale (even carrying forward the prior year achieves `R² = 0.9996`). Models are therefore judged by **MAE in deaths** against a **prior-year persistence baseline** on:
- **Chronological holdout:** Train `2004–2012`, test `2013–2014` (`n = 316`)
- **5-year expanding-window time-series CV:** Train `< t`, test `t` for `t ∈ {2010, 2011, 2012, 2013, 2014}`

| Model | Holdout MAE (deaths) | Holdout RMSE | Holdout R² | Expanding CV MAE (deaths) | Expanding CV RMSE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ExtraTrees (MAE)** | **376.41** | **980.12** | **0.9996** | **469.05** | **1,320.96** |
| Persistence Baseline (last known year) | 391.13 | 1,004.56 | 0.9996 | 476.82 | 1,334.65 |
| RandomForest (MAE) | 517.43 | 1,350.00 | 0.9993 | 569.33 | 1,523.85 |
| GradientBoosting (MAE) | 8,787.93 | 31,502.20 | 0.6359 | 9,283.19 | 35,153.15 |
| Ridge | 14,990.71 | 30,711.21 | 0.6540 | 15,040.52 | 30,354.59 |

---

## 📂 Project Structure
```text
Tobacco Mortality Prediction/
├── 1.ipynb                  # Data integration, EDA, leakage audit & expanding-window validation
├── app.py                   # Streamlit app for ICD-10 diagnosis filtering & death count prediction
├── mortality_model.pkl      # Trained 6-feature Scikit-learn Pipeline (ExtraTreesRegressor)
├── label_encoders.pkl       # Clean categorical LabelEncoders
├── heatmap.png              # Correlation heatmap across all 5 NHS datasets
├── admissions.csv           # Hospital admissions (2004/05–2014/15)
├── fatalities.csv           # Mortality counts (2004–2014)
├── metrics.csv              # Tobacco price, affordability, and expenditure indices
├── prescriptions.csv        # Smoking cessation pharmacotherapy prescriptions
├── smokers.csv              # Smoking prevalence by age group and sex
├── Project_Documentation.pdf
├── requirements.txt
└── README.md
```

---

## 🚀 Setup & Installation
```bash
pip install -r requirements.txt
streamlit run app.py
```
