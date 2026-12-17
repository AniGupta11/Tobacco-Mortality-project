import pandas as pd
import joblib
import streamlit as st

FEATURE_ORDER = [
    "ICD10 Code",
    "ICD10 Diagnosis",
    "Diagnosis Type",
    "Metric",
    "Sex",
    "Year",
]


@st.cache_resource
def load_model():
    return joblib.load("mortality_model.pkl")


@st.cache_data
def load_reference_data():
    fatalities = pd.read_csv("fatalities.csv")
    metrics = pd.read_csv("metrics.csv")
    smokers = pd.read_csv("smokers.csv")

    for frame in (fatalities, metrics, smokers):
        frame["Year"] = pd.to_numeric(
            frame["Year"].astype(str).str.extract(r"(\d{4})")[0], errors="coerce"
        ).astype("Int64")

    fatalities["Sex"] = fatalities["Sex"].fillna("All")
    fatalities["Value"] = pd.to_numeric(fatalities["Value"], errors="coerce")
    fatalities = fatalities.dropna(subset=["Value"]).copy()
    fatalities["Year"] = fatalities["Year"].astype(int)

    smokers["Sex"] = smokers["Sex"].fillna("All")
    return fatalities, metrics, smokers


st.set_page_config(page_title="Tobacco-Related Death Count Predictor", page_icon="🏥")
st.title("🚬 Tobacco-Related Annual Death Count Predictor 🏥")
st.write(
    "Predict annual observed deaths or smoking-attributable deaths in England "
    "by ICD-10 diagnosis, sex, and year, and compare predictions against historical records."
)

model = load_model()
fatalities_df, metrics_df, smokers_df = load_reference_data()

col1, col2 = st.columns(2)
with col1:
    icd10_codes = sorted(fatalities_df["ICD10 Code"].unique().tolist())
    default_code_idx = icd10_codes.index("C33-C34") if "C33-C34" in icd10_codes else 0
    icd10_code = st.selectbox("ICD-10 Code", icd10_codes, index=default_code_idx)

    code_subset = fatalities_df[fatalities_df["ICD10 Code"] == icd10_code]
    diagnoses = sorted(code_subset["ICD10 Diagnosis"].unique().tolist())
    icd10_diagnosis = st.selectbox("ICD-10 Diagnosis", diagnoses)

    diag_types = sorted(code_subset["Diagnosis Type"].unique().tolist())
    diagnosis_type = st.selectbox("Diagnosis Type", diag_types)

with col2:
    metrics_options = sorted(code_subset["Metric"].unique().tolist())
    metric = st.selectbox("Death Count Metric", metrics_options)

    sex_order = ["All", "Male", "Female"]
    valid_sexes = sorted(
        code_subset["Sex"].unique().tolist(),
        key=lambda s: sex_order.index(s) if s in sex_order else 99,
    )
    sex = st.selectbox("Sex", valid_sexes)

    year = st.number_input("Year", min_value=2004, max_value=2030, value=2014, step=1)

if year > 2014:
    st.info(
        "Note: The model was trained on 2004–2014 records; tree-based models cannot "
        "extrapolate temporal trends beyond 2014."
    )

series_df = fatalities_df[
    (fatalities_df["ICD10 Code"] == icd10_code)
    & (fatalities_df["ICD10 Diagnosis"] == icd10_diagnosis)
    & (fatalities_df["Diagnosis Type"] == diagnosis_type)
    & (fatalities_df["Metric"] == metric)
    & (fatalities_df["Sex"] == sex)
].sort_values("Year")

input_df = pd.DataFrame(
    [
        {
            "ICD10 Code": icd10_code,
            "ICD10 Diagnosis": icd10_diagnosis,
            "Diagnosis Type": diagnosis_type,
            "Metric": metric,
            "Sex": sex,
            "Year": int(year),
        }
    ],
    columns=FEATURE_ORDER,
)

if st.button("🔍 Predict Annual Death Count"):
    prediction = max(0, round(float(model.predict(input_df)[0])))
    st.success(f"📈 Predicted {metric}: {prediction:,} deaths")

    exact_match = series_df[series_df["Year"] == int(year)]
    prior_match = series_df[series_df["Year"] < int(year)]

    mcol1, mcol2 = st.columns(2)
    with mcol1:
        if not exact_match.empty:
            actual = int(round(exact_match["Value"].iloc[0]))
            st.metric(f"Recorded {int(year)} Value", f"{actual:,} deaths", delta=f"{prediction - actual:+,} vs actual")
        else:
            st.caption(f"No recorded ground-truth value for {int(year)}.")
    with mcol2:
        if not prior_match.empty:
            prior_yr = int(prior_match["Year"].iloc[-1])
            prior_val = int(round(prior_match["Value"].iloc[-1]))
            st.metric(
                f"Prior Recorded Year ({prior_yr} Baseline)",
                f"{prior_val:,} deaths",
                delta=f"{prediction - prior_val:+,} vs baseline",
            )

if not series_df.empty:
    st.subheader(f"Historical Trend ({icd10_diagnosis} — {metric}, {sex})")
    st.line_chart(series_df.set_index("Year")["Value"])

with st.expander("NHS Smoking Prevalence & Tobacco Price Context (2004–2014 EDA)"):
    st.caption(
        "Economic and smoking survey series from metrics.csv and smokers.csv are shown for "
        "epidemiological context; feature ablation showed same-year macro indicators fail "
        "pre-prediction availability and worsen out-of-time MAE (474.36 vs 376.41 deaths)."
    )
    smoke_sub = smokers_df[(smokers_df["Year"] >= 2004) & (smokers_df["Sex"] == sex)].sort_values("Year")
    if not smoke_sub.empty:
        st.line_chart(smoke_sub.set_index("Year")[["16 and Over", "35-49", "60 and Over"]])
    met_sub = metrics_df[(metrics_df["Year"] >= 2004) & (metrics_df["Year"] <= 2014)].sort_values("Year")
    if not met_sub.empty:
        st.line_chart(met_sub.set_index("Year")[["Tobacco Price\nIndex", "Affordability of Tobacco Index"]])
