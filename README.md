# 🚦 FlowCast: AI-Powered Smart Traffic Flow Prediction Platform

An end-to-end Intelligent Transportation System (ITS) developed for **Meridian Mobility Systems (Northline Corridor)** to forecast short-horizon **Traffic Volume**, **Congestion Level**, **Travel Time**, and **Accident Risk** across 25 arterial road segments.

## 🎯 Key Engineering Highlights (PRD v1.0)
- **Deterministic Data Cleaning Pipeline:** Harmonises mixed date formats (`DD/MM/YYYY` weather vs. `YYYY-MM-DD` sensor logs), normalises categorical labels, removes sensor duplicates/outliers, and derives missing congestion classes via `V/C = volume ÷ (capacity/2)`.
- **Multi-Target Predictive Analytics:** Forecasts 30-min traffic volume, speed, travel time, and accident risk probability with quantified prediction confidence.
- **Interactive Operations Dashboard:** Built with Streamlit featuring Live Corridor Forecasts, Congestion & Weather Impact Analysis, Model Benchmarking (GRU/LSTM vs. XGBoost/Random Forest), Data-Quality Audit Logs, and Batch CSV Upload.
-
