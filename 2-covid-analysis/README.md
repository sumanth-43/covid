# 🦠 COVID-19 Epidemiological Analysis

A data-driven deep-dive into COVID-19 trends across 6 major countries. Automatically fetches the latest data from **Our World in Data (OWID)** and falls back to a realistic synthetic dataset when offline. Computes advanced epidemiological metrics and produces publication-quality visualisations.

---

## 📊 Key Metrics Computed

| Metric | Description |
|--------|-------------|
| Case Fatality Rate (CFR) | `total_deaths / total_cases × 100` |
| Deaths per Million | Population-normalised mortality |
| 7-day Rolling Average | Smoothed daily cases & deaths |
| Doubling Time | Days for cases to double (14-day window) |
| Vaccination % | Fully vaccinated share of population |

---

## 📁 Project Structure

```
2-covid-analysis/
├── covid_analysis.py              # Main analysis script
├── requirements.txt
└── README.md
```

**Generated outputs:**
```
covid_analysis_static.png         # 4-panel Matplotlib figure
covid_dashboard_interactive.html  # Plotly interactive dashboard
covid_processed.csv               # Cleaned, feature-engineered dataset
```

---

## ⚙️ Setup & Run

```bash
# Clone
git clone https://github.com/YOUR_USERNAME/data-analyst-projects.git
cd data-analyst-projects/2-covid-analysis

# Virtual environment
python -m venv venv && source venv/bin/activate

# Install
pip install -r requirements.txt

# Run
python covid_analysis.py
```

> **No internet?** The script auto-generates realistic synthetic data — no manual steps needed.

---

## 📦 Dependencies

```
pandas>=2.0
numpy>=1.24
matplotlib>=3.7
plotly>=5.15
requests>=2.28
```

---

## 🔍 Features

- ✅ **Live Data** — Fetches OWID CSV (180+ countries, updated daily)
- ✅ **Offline Fallback** — Synthetic data with realistic wave patterns
- ✅ **Feature Engineering** — CFR, doubling time, rolling averages, per-capita metrics
- ✅ **4-Panel Static Chart** — Cases, deaths, vaccination, CFR timelines
- ✅ **Interactive Dashboard** — Plotly: scatter, time series, grouped bars
- ✅ **CSV Export** — Full processed dataset for further analysis

---

## 🌍 Countries Covered

United States · India · Brazil · Germany · United Kingdom · Japan

*(Easily configurable in `FOCUS_COUNTRIES` list)*

---

## 🧠 Skills Demonstrated

`Pandas` · `NumPy` · `Epidemiology` · `Time-Series Analysis` · `Rolling Statistics` · `API/CSV Data Fetching` · `Plotly` · `Matplotlib`

---

## 📄 License

MIT License
