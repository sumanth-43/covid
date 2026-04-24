"""
COVID-19 Epidemiological Analysis
===================================
Fetches real-world COVID-19 data (or uses built-in fallback),
computes rolling averages, doubling times, fatality rates,
and builds publication-ready visualisations.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings("ignore")


# ── 1. DATA LOADING ──────────────────────────────────────────────────────────

OWID_URL = (
    "https://raw.githubusercontent.com/owid/covid-19-data/master/"
    "public/data/owid-covid-data.csv"
)

FOCUS_COUNTRIES = ["United States", "India", "Brazil", "Germany", "United Kingdom", "Japan"]

def load_data() -> pd.DataFrame:
    """Attempt to fetch OWID data; fall back to synthetic data if offline."""
    try:
        print("⏳ Fetching OWID COVID-19 dataset …")
        df = pd.read_csv(OWID_URL, parse_dates=["date"], low_memory=False)
        df = df[df["location"].isin(FOCUS_COUNTRIES)].copy()
        needed = ["date", "location", "total_cases", "new_cases",
                  "total_deaths", "new_deaths", "total_vaccinations",
                  "people_fully_vaccinated", "population"]
        df = df[needed].dropna(subset=["total_cases"])
        print(f"✅ Live data loaded: {len(df):,} rows")
        return df
    except Exception as exc:
        print(f"⚠️  Could not fetch live data ({exc}). Generating synthetic fallback …")
        return _synthetic_data()


def _synthetic_data() -> pd.DataFrame:
    """Generate plausible synthetic COVID data for 6 countries."""
    np.random.seed(0)
    dates = pd.date_range("2020-01-01", "2023-12-31", freq="D")
    pops  = {"United States": 330e6, "India": 1380e6, "Brazil": 214e6,
             "Germany": 83e6, "United Kingdom": 67e6, "Japan": 126e6}
    rows = []
    for country, pop in pops.items():
        total_cases  = 0
        total_deaths = 0
        total_vax    = 0
        base_rate    = np.random.uniform(0.0005, 0.002)
        ifr          = np.random.uniform(0.008, 0.02)
        for date in dates:
            wave_mult = 1 + 3 * np.sin(2 * np.pi * (date.dayofyear / 365))
            new_cases  = max(0, int(pop * base_rate * wave_mult * np.random.uniform(0.5, 1.5)))
            new_deaths = max(0, int(new_cases * ifr * np.random.uniform(0.8, 1.2)))
            vax_rate   = max(0, min(1, (date - pd.Timestamp("2021-01-01")).days / 600))
            new_vax    = max(0, int(pop * vax_rate * 0.002 * np.random.uniform(0.8, 1.2)))
            total_cases  += new_cases
            total_deaths += new_deaths
            total_vax    += new_vax
            rows.append({
                "date": date, "location": country,
                "total_cases": total_cases, "new_cases": new_cases,
                "total_deaths": total_deaths, "new_deaths": new_deaths,
                "total_vaccinations": min(total_vax, pop * 2),
                "people_fully_vaccinated": min(total_vax * 0.45, pop),
                "population": pop,
            })
    return pd.DataFrame(rows)


# ── 2. FEATURE ENGINEERING ───────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["location", "date"]).copy()

    df["cases_per_million"]  = df["total_cases"]  / (df["population"] / 1e6)
    df["deaths_per_million"] = df["total_deaths"] / (df["population"] / 1e6)
    df["vax_pct"]            = (df["people_fully_vaccinated"] / df["population"] * 100).clip(0, 100)
    df["cfr"]                = (df["total_deaths"] / df["total_cases"] * 100).round(4)

    # 7-day rolling averages
    df["new_cases_7d"]  = df.groupby("location")["new_cases"].transform(
        lambda x: x.rolling(7, min_periods=1).mean())
    df["new_deaths_7d"] = df.groupby("location")["new_deaths"].transform(
        lambda x: x.rolling(7, min_periods=1).mean())

    # Doubling time (cases)
    def doubling_time(series, window=14):
        result = []
        for i in range(len(series)):
            if i < window or series.iloc[i] == 0:
                result.append(np.nan)
            else:
                prev = series.iloc[i - window]
                curr = series.iloc[i]
                if prev > 0 and curr > prev:
                    dt = window * np.log(2) / np.log(curr / prev)
                    result.append(dt)
                else:
                    result.append(np.nan)
        return pd.Series(result, index=series.index)

    df["doubling_time"] = df.groupby("location")["total_cases"].transform(doubling_time)

    return df


# ── 3. KPI SUMMARY ───────────────────────────────────────────────────────────

def print_summary(df: pd.DataFrame) -> None:
    latest = df.sort_values("date").groupby("location").last().reset_index()
    print("\n" + "=" * 75)
    print(f"  {'Country':<22} {'Total Cases':>14} {'Total Deaths':>14} {'CFR':>7} {'Vax %':>8}")
    print("=" * 75)
    for _, row in latest.sort_values("total_cases", ascending=False).iterrows():
        print(f"  {row['location']:<22} {row['total_cases']:>14,.0f} "
              f"{row['total_deaths']:>14,.0f} {row['cfr']:>6.2f}% {row['vax_pct']:>7.1f}%")
    print("=" * 75 + "\n")


# ── 4. STATIC CHARTS ─────────────────────────────────────────────────────────

def plot_static(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(18, 11))
    fig.suptitle("COVID-19 Epidemiological Analysis", fontsize=18, fontweight="bold")

    palette = plt.cm.tab10.colors
    color_map = {c: palette[i] for i, c in enumerate(FOCUS_COUNTRIES)}

    # 1. Daily new cases (7d avg)
    ax = axes[0, 0]
    for country in FOCUS_COUNTRIES:
        sub = df[df["location"] == country]
        ax.plot(sub["date"], sub["new_cases_7d"], label=country, color=color_map[country], linewidth=1.8)
    ax.set_title("Daily New Cases (7-day Rolling Avg)")
    ax.set_ylabel("New Cases")
    ax.legend(fontsize=8)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=30)

    # 2. Total deaths per million
    ax = axes[0, 1]
    latest = df.sort_values("date").groupby("location").last().reset_index()
    latest_sorted = latest.sort_values("deaths_per_million", ascending=True)
    bars = ax.barh(latest_sorted["location"], latest_sorted["deaths_per_million"],
                   color=[color_map[c] for c in latest_sorted["location"]])
    ax.bar_label(bars, fmt="%.0f", padding=5)
    ax.set_title("Total Deaths per Million (Latest)")
    ax.set_xlabel("Deaths per Million")

    # 3. Vaccination progress
    ax = axes[1, 0]
    for country in FOCUS_COUNTRIES:
        sub = df[df["location"] == country].dropna(subset=["vax_pct"])
        ax.plot(sub["date"], sub["vax_pct"], label=country, color=color_map[country], linewidth=1.8)
    ax.axhline(70, color="gray", linestyle="--", linewidth=1, label="70% threshold")
    ax.set_title("Fully Vaccinated Population (%)")
    ax.set_ylabel("% Fully Vaccinated")
    ax.legend(fontsize=8)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=30)

    # 4. Case Fatality Rate over time
    ax = axes[1, 1]
    for country in FOCUS_COUNTRIES:
        sub = df[(df["location"] == country) & (df["cfr"].notna()) & (df["cfr"] < 20)]
        ax.plot(sub["date"], sub["cfr"], label=country, color=color_map[country], linewidth=1.5)
    ax.set_title("Case Fatality Rate (%) Over Time")
    ax.set_ylabel("CFR (%)")
    ax.legend(fontsize=8)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=30)

    plt.tight_layout()
    plt.savefig("covid_analysis_static.png", dpi=150, bbox_inches="tight")
    print("✅  Static chart saved → covid_analysis_static.png")
    plt.show()


# ── 5. INTERACTIVE DASHBOARD ─────────────────────────────────────────────────

def build_interactive(df: pd.DataFrame) -> None:
    latest = df.sort_values("date").groupby("location").last().reset_index()

    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=("📈 Daily New Cases (7d Avg)", "🗺️ Cases vs Deaths per Million",
                        "💉 Vaccination Progress", "📊 Country Comparison"),
        specs=[[{"type":"xy"},{"type":"xy"}],
               [{"type":"xy"},{"type":"bar"}]],
    )

    colors = px.colors.qualitative.Set2

    for i, country in enumerate(FOCUS_COUNTRIES):
        sub = df[df["location"] == country]
        fig.add_trace(go.Scatter(x=sub["date"], y=sub["new_cases_7d"],
                                 name=country, line=dict(color=colors[i], width=2),
                                 legendgroup=country, showlegend=True), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=latest["cases_per_million"], y=latest["deaths_per_million"],
        mode="markers+text",
        text=latest["location"], textposition="top center",
        marker=dict(size=latest["vax_pct"] / 3, color=colors[:len(latest)], opacity=0.8),
        showlegend=False,
    ), row=1, col=2)

    for i, country in enumerate(FOCUS_COUNTRIES):
        sub = df[df["location"] == country].dropna(subset=["vax_pct"])
        fig.add_trace(go.Scatter(x=sub["date"], y=sub["vax_pct"],
                                 name=country, line=dict(color=colors[i]),
                                 legendgroup=country, showlegend=False), row=2, col=1)

    fig.add_trace(go.Bar(
        x=latest["location"], y=latest["total_cases"] / 1e6,
        name="Cases (M)", marker_color="#3B82F6", showlegend=False,
    ), row=2, col=2)
    fig.add_trace(go.Bar(
        x=latest["location"], y=latest["total_deaths"] / 1e3,
        name="Deaths (K)", marker_color="#EF4444", showlegend=False,
    ), row=2, col=2)

    fig.update_layout(
        title="🦠 COVID-19 Interactive Epidemiological Dashboard",
        height=750, template="plotly_white",
        barmode="group",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    fig.write_html("covid_dashboard_interactive.html")
    print("✅  Interactive dashboard saved → covid_dashboard_interactive.html")
    fig.show()


# ── MAIN ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    raw = load_data()
    df  = engineer_features(raw)
    print_summary(df)
    plot_static(df)
    build_interactive(df)
    df.to_csv("covid_processed.csv", index=False)
    print("✅  Processed data saved → covid_processed.csv")
    print("\n🎉 Analysis complete!\n")
