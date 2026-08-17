# 🦠 PRCP-1023: Johns Hopkins COVID-19 Data Analysis & Forecasting

<div align="center">

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?style=for-the-badge&logo=jupyter)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-green?style=for-the-badge&logo=scikit-learn)
![XGBoost](https://img.shields.io/badge/XGBoost-Boosting-red?style=for-the-badge)
![Statsmodels](https://img.shields.io/badge/Statsmodels-SARIMA-purple?style=for-the-badge)
![Plotly](https://img.shields.io/badge/Plotly-Interactive-cyan?style=for-the-badge&logo=plotly)

**Project Type:** Time Series Forecasting (Regression)  
**Student:** Yuvaraj S &nbsp;|&nbsp; **Course:** AIE &nbsp;|&nbsp; **Team ID:** PTID-AIE-APR-26-11148 &nbsp;|&nbsp; **Contribution:** Individual

</div>

---

## 📋 Table of Contents

- [Project Overview](#-project-overview)
- [Problem Statement](#-problem-statement)
- [Dataset](#-dataset)
- [Project Pipeline](#-project-pipeline)
- [Exploratory Data Analysis](#-exploratory-data-analysis)
- [Feature Engineering](#-feature-engineering)
- [Models & Performance](#-models--performance)
- [Key Findings & Future Forecast](#-key-findings--future-forecast)
- [Policy Recommendations](#-policy-recommendations)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [Setup & Installation](#-setup--installation)
- [Results Summary](#-results-summary)

---

## 🌐 Project Overview

This project analyzes the **Johns Hopkins University (JHU) COVID-19 global repository** spanning from **January 22, 2020 to September 21, 2020**. A robust data pre-processing and time-series forecasting pipeline was built to model both **cumulative** and **daily confirmed cases** for India.

### Key Highlights

- 📊 **188 countries** analyzed across the global dataset
- 🔮 **6 forecasting models** evaluated on a 21-day test set (Sept 1–Sept 21, 2020)
- 📅 **14-day future forecast** generated (Sept 22 – Oct 5, 2020)
- 🛡️ Novel strategy: forecast **daily new cases recursively**, then reconstruct cumulative totals — avoiding extrapolation failure common in non-linear models (Random Forest, XGBoost)

---

## ❓ Problem Statement

The COVID-19 pandemic created an unprecedented global health crisis. Clean, reliable data analysis and accurate predictive models are crucial for governments and healthcare departments to:

- Allocate resources effectively
- Plan hospital capacities
- Draft preventive policies

### Task Breakdown

| Task | Description |
|------|-------------|
| **Task 1** | Reshape, clean, and analyze the JHU daily COVID-19 dataset. Prepare a comprehensive data analysis report with visualizations detailing global and national trends. |
| **Task 2** | Engineer lag and rolling time-series features to forecast cases for **India** using multiple models over a 21-day test period. Formulate a Model Comparison Report and choose the best model. |
| **Task 3** | Generate future **14-day predictions** and provide data-driven suggestions to the government health department. |
| **Task 4** | Document data challenges faced and technical solutions applied with proper reasoning. |

---

## 📂 Dataset

The project uses three **Johns Hopkins University COVID-19** time-series CSV files:

| File | Description | Shape |
|------|-------------|-------|
| `time_series_covid19_confirmed_global.csv` | Cumulative confirmed cases by country/date | (266, 248) |
| `time_series_covid19_deaths_global.csv` | Cumulative deaths by country/date | (266, 248) |
| `time_series_covid19_recovered_global.csv` | Cumulative recoveries by country/date | (253, 248) |

**Data path:** `data/dataset/`

### Global Stats (as of Sep 21, 2020)

| Metric | Value |
|--------|-------|
| Cumulative Confirmed | 31,245,797 |
| Cumulative Deaths | 963,693 |
| Cumulative Recovered | 21,394,593 |
| Active Cases | 8,887,511 |
| **Mortality Rate** | **3.08%** |
| **Recovery Rate** | **68.47%** |

---

## 🔄 Project Pipeline

```
Raw JHU CSV Files (Wide Format)
        │
        ▼
   Data Loading & Reshaping
   (Wide → Long Format, Melt, Merge)
        │
        ▼
   Data Cleaning
   (Aggregation, Missing Values, Daily Diffs, Clipping)
        │
        ▼
   Exploratory Data Analysis
   (Global Trends, Top Countries, Daily Fluctuations)
        │
        ▼
   India-Specific Feature Engineering
   (Lag Features, Rolling Statistics, Cyclical Date Features)
        │
        ▼
   Train / Test Split
   (Train: Jan 22 – Aug 31, 2020 | Test: Sep 1–21, 2020)
        │
        ▼
   Model Training & Hyperparameter Tuning (GridSearchCV / TimeSeriesSplit)
   Linear Regression | Ridge | Tuned Random Forest | Tuned XGBoost | SVR | SARIMA
        │
        ▼
   Recursive Multi-Step Forecasting
   (Daily → Cumulative Reconstruction)
        │
        ▼
   Model Evaluation (MAE, RMSE, MAPE, R²)
        │
        ▼
   Future 14-Day Forecast (Sep 22 – Oct 5, 2020)
        │
        ▼
   Policy Recommendations & Insights
```

---

## 📊 Exploratory Data Analysis

### Global Trends
- Visualized global cumulative and daily new confirmed cases, deaths, and recoveries over time
- Identified pandemic waves and reporting anomalies

### Top Countries Analysis
- Ranked top countries by total confirmed cases and deaths
- Country-level breakdown of case distributions

### India-Specific EDA
- Trend analysis of India's confirmed, death, and recovery curves
- Daily new case fluctuations and rolling averages
- Seasonal decomposition to identify trend vs. noise components

---

## ⚙️ Feature Engineering

The following time-series features were engineered for India's daily confirmed cases:

| Feature Type | Details |
|---|---|
| **Lag Features** | Daily_Confirmed values at lags 1, 2, 3, 5, 7, 14 days |
| **Rolling Statistics** | Rolling mean and standard deviation (7-day, 14-day windows) |
| **Cyclical Date Features** | `sin`/`cos` encoding of day-of-year to capture seasonality |
| **Trend Feature** | Numeric day index (linear time trend) |

> **Key Design Choice:** Models were trained to predict **daily new cases** instead of cumulative totals. Cumulative forecasting leads to extrapolation failure in tree-based models (Random Forest, XGBoost) since they cannot extrapolate beyond training data ranges. Predictions were then recursively accumulated to reconstruct cumulative totals.

---

## 🤖 Models & Performance

### Cumulative Confirmed Forecast Performance (21-Day Test Set)

| Model | MAE | RMSE | MAPE (%) | R² |
|-------|-----|------|----------|----|
| Linear Regression | 65,826 | 88,950 | 1.31% | 0.973 |
| Ridge Regression | 66,049 | 89,236 | 1.31% | 0.973 |
| Tuned Random Forest | 130,229 | 159,425 | 2.60% | 0.915 |
| **Tuned XGBoost** | **45,035** | **57,397** | **0.90%** | **0.989** |
| Support Vector Regressor | 743,221 | 855,187 | 15.09% | -1.46 |
| ⭐ **SARIMA** | **16,169** | **28,405** | **0.32%** | **0.997** |
| Naive Baseline | 197,236 | 232,743 | 3.98% | 0.818 |

### Daily New Confirmed Forecast Performance (21-Day Test Set)

| Model | MAE | RMSE | R² |
|-------|-----|------|----|
| Linear Regression | 12,940 | 24,226 | -0.460 |
| Ridge Regression | 12,967 | 24,248 | -0.463 |
| Tuned Random Forest | 17,312 | 22,189 | -0.225 |
| **Tuned XGBoost** | **10,058** | **20,149** | **-0.010** |
| Support Vector Regressor | 67,190 | 68,268 | -10.59 |
| **SARIMA** | **8,937** | **21,182** | -0.116 |
| Naive Baseline | 22,282 | 25,417 | -0.607 |

### 🏆 Best Models

| Task | Best Model | Reason |
|------|-----------|--------|
| **Cumulative Forecast** | **SARIMA** | Lowest MAE (16,169), RMSE (28,405), and highest R² (0.997) |
| **Daily Forecast** | **SARIMA** | Lowest MAE (8,937) among all models |
| **Best ML Model** | **Tuned XGBoost** | Best performance among ML models for both cumulative and daily forecasting |

> **Note on SVR:** The Support Vector Regressor underperformed significantly due to its sensitivity to feature scaling and the high-dimensional time-series feature space. It is not recommended for this forecasting task.

---

## 🔮 Key Findings & Future Forecast

### 14-Day Future Forecast (Sep 22 – Oct 5, 2020)

Using the best-performing models, a 14-day ahead forecast was generated for India's COVID-19 trajectory with **95% confidence intervals**.

Key observations from the forecast:
- India's daily case counts were projected to remain elevated throughout early October 2020
- The cumulative trajectory continued its upward trend beyond the 5-million mark
- Confidence intervals widened appropriately over the 14-day horizon, reflecting growing uncertainty

### Data Challenges & Solutions

| Challenge | Solution Applied |
|-----------|----------------|
| Wide-format JHU data (dates as columns) | Melted to long format using `pd.melt()` |
| Province/State level granularity | Grouped by `Country/Region` and summed |
| Negative daily cases (retrospective corrections) | Clipped daily diffs to 0 with `.clip(lower=0)` |
| Non-stationarity in cumulative series | Trained models on **daily new cases** instead |
| ML model extrapolation failure | Recursive forecasting on daily increments, then cumulative reconstruction |

---

## 📌 Policy Recommendations

Based on the 14-day forecast for India, the following data-driven recommendations were provided:

1. **Surge Capacity Planning:** Healthcare systems should prepare for sustained high daily case counts — ICU beds, ventilators, and medical staff deployment should be ramped up.

2. **Targeted Regional Lockdowns:** Focus containment measures in high-burden states rather than blanket national policies.

3. **Testing & Contact Tracing Expansion:** Increase RT-PCR and rapid antigen testing to identify and isolate cases faster.

4. **Public Health Communication:** Clear, consistent messaging around masking, social distancing, and hand hygiene is critical to reducing transmission.

5. **Supply Chain Resilience:** Ensure pharmaceutical supply chains for critical medicines (antivirals, oxygen) remain uninterrupted.

6. **Monitoring & Adaptive Response:** Continuously re-train models with new data to update forecasts weekly and adjust policy responses dynamically.

---

## 🛠️ Tech Stack

| Library | Purpose |
|---------|---------|
| `pandas` | Data loading, reshaping, and manipulation |
| `numpy` | Numerical operations |
| `matplotlib` | Static visualizations |
| `seaborn` | Statistical plots |
| `plotly` | Interactive forecast charts |
| `scikit-learn` | Linear Regression, Ridge, Random Forest, SVR, GridSearchCV, TimeSeriesSplit |
| `xgboost` | Gradient boosting regressor |
| `statsmodels` | SARIMA model, seasonal decomposition |

---

## 📁 Project Structure

```
PRCP-1023-JohnsHopkinsCovid19/
│
├── PRCP-1023-JohnsHopkinsCovid19.ipynb   # Main Jupyter Notebook
├── PRCP-1023-JohnsHopkinsCovid19.docx    # Project documentation
├── README.md                              # This file
├── covid-19.zip                           # Compressed project archive
│
├── data/
│   └── dataset/
│       ├── time_series_covid19_confirmed_global.csv
│       ├── time_series_covid19_deaths_global.csv
│       └── time_series_covid19_recovered_global.csv
│
└── outputs/
    ├── processed_covid_data.csv           # Cleaned & merged long-format dataset
    ├── global_trends.png                  # Cumulative global trends chart
    ├── global_daily_trends.png            # Daily new cases global chart
    ├── top_countries.png                  # Top countries bar chart
    ├── forecast_comparison.png            # Cumulative forecast comparison
    ├── forecast_comparison_daily.png      # Daily forecast comparison
    ├── future_forecast.png                # 14-day future cumulative forecast
    ├── future_forecast_daily.png          # 14-day future daily forecast
    ├── future_forecast.html               # Interactive future forecast
    └── validation_forecast.html           # Interactive validation forecast
```

---

## 🚀 Setup & Installation

### Prerequisites

- Python 3.8+
- Jupyter Notebook or JupyterLab

### Installation

```bash
# Clone the repository
git clone https://github.com/<your-username>/PRCP-1023-JohnsHopkinsCovid19.git
cd PRCP-1023-JohnsHopkinsCovid19

# Install dependencies
pip install numpy pandas matplotlib seaborn plotly scikit-learn xgboost statsmodels jupyter

# Launch Jupyter Notebook
jupyter notebook PRCP-1023-JohnsHopkinsCovid19.ipynb
```

### Quick Start

1. Ensure the dataset CSVs are in `data/dataset/`
2. Open and run all cells in `PRCP-1023-JohnsHopkinsCovid19.ipynb`
3. Outputs (charts and processed data) will be saved to `outputs/`

---

## 📈 Results Summary

| Metric | SARIMA (Best) | XGBoost (Best ML) |
|--------|--------------|------------------|
| **Cumulative MAE** | 16,169 | 45,035 |
| **Cumulative RMSE** | 28,405 | 57,397 |
| **Cumulative MAPE** | 0.32% | 0.90% |
| **Cumulative R²** | 0.997 | 0.989 |
| **Daily MAE** | 8,937 | 10,058 |
| **Daily RMSE** | 21,182 | 20,149 |

> **SARIMA** achieved the best overall performance for cumulative forecasting. **Tuned XGBoost** was the most competitive ML model, significantly outperforming Linear Regression, Ridge, Random Forest, and SVR.

---

<div align="center">

**Built with ❤️ by Yuvaraj S**  
*AIE Course · PTID-AIE-APR-26-11148*

</div>
