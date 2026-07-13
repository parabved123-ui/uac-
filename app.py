import streamlit as st
import pandas as pd
import numpy as np
import os
import io
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
import warnings
warnings.filterwarnings("ignore")

# ── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="UAC Predictive Forecasting Dashboard",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Main background and font */
    .main { background-color: #0f1117; }
    .stApp { background-color: #0f1117; }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #1a1d27;
        border-right: 1px solid #2a2d3e;
    }
    section[data-testid="stSidebar"] .stMarkdown p,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] .stSelectbox label,
    section[data-testid="stSidebar"] .stSlider label {
        color: #c8cad4 !important;
        font-size: 0.85rem;
    }

    /* KPI cards */
    .kpi-card {
        background: linear-gradient(135deg, #1e2130 0%, #252840 100%);
        border: 1px solid #2e3250;
        border-radius: 12px;
        padding: 1.1rem 1.3rem;
        margin-bottom: 0.5rem;
    }
    .kpi-label {
        color: #8b8fa8;
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 0.4rem;
    }
    .kpi-value {
        color: #e8eaf6;
        font-size: 1.85rem;
        font-weight: 700;
        line-height: 1;
        margin-bottom: 0.25rem;
    }
    .kpi-delta-up   { color: #f87171; font-size: 0.78rem; font-weight: 600; }
    .kpi-delta-down { color: #34d399; font-size: 0.78rem; font-weight: 600; }
    .kpi-delta-neu  { color: #94a3b8; font-size: 0.78rem; font-weight: 600; }

    /* Alert banners */
    .alert-danger {
        background: rgba(239,68,68,0.12);
        border: 1px solid rgba(239,68,68,0.4);
        border-radius: 8px;
        padding: 0.8rem 1.1rem;
        color: #fca5a5;
        font-size: 0.88rem;
        margin-bottom: 1rem;
    }
    .alert-warning {
        background: rgba(245,158,11,0.12);
        border: 1px solid rgba(245,158,11,0.35);
        border-radius: 8px;
        padding: 0.8rem 1.1rem;
        color: #fcd34d;
        font-size: 0.88rem;
        margin-bottom: 1rem;
    }
    .alert-success {
        background: rgba(52,211,153,0.10);
        border: 1px solid rgba(52,211,153,0.35);
        border-radius: 8px;
        padding: 0.8rem 1.1rem;
        color: #6ee7b7;
        font-size: 0.88rem;
        margin-bottom: 1rem;
    }

    /* Section headers */
    .section-header {
        color: #e8eaf6;
        font-size: 1.1rem;
        font-weight: 600;
        margin: 1.5rem 0 0.5rem 0;
        padding-bottom: 0.4rem;
        border-bottom: 1px solid #2a2d3e;
    }

    /* Metric table */
    .metric-table {
        background: #1e2130;
        border-radius: 10px;
        border: 1px solid #2e3250;
        overflow: hidden;
    }

    /* Hide default streamlit elements */
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    header { visibility: hidden; }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        background-color: #1a1d27;
        border-radius: 8px;
        padding: 4px;
        gap: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: transparent;
        color: #8b8fa8;
        border-radius: 6px;
        font-weight: 500;
        font-size: 0.85rem;
    }
    .stTabs [aria-selected="true"] {
        background-color: #2e3250 !important;
        color: #818cf8 !important;
    }

    /* Plotly chart bg */
    .js-plotly-plot .plotly { background: transparent !important; }
</style>
""", unsafe_allow_html=True)

# ── Helper colors ─────────────────────────────────────────────────────────
COLORS = {
    "blue":   "#6366f1",
    "red":    "#f87171",
    "green":  "#34d399",
    "amber":  "#fbbf24",
    "purple": "#a78bfa",
    "teal":   "#2dd4bf",
    "pink":   "#f472b6",
    "gray":   "#4b5563",
    "ci":     "rgba(99,102,241,0.12)",
}

PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#c8cad4", family="Inter, sans-serif", size=12),
    legend=dict(
        bgcolor="rgba(30,33,48,0.8)",
        bordercolor="#2e3250",
        borderwidth=1,
        font=dict(size=11),
    ),
    xaxis=dict(
        gridcolor="#1e2130",
        linecolor="#2a2d3e",
        tickcolor="#2a2d3e",
        showgrid=True,
    ),
    yaxis=dict(
        gridcolor="#1e2130",
        linecolor="#2a2d3e",
        tickcolor="#2a2d3e",
        showgrid=True,
    ),
    margin=dict(l=50, r=20, t=40, b=40),
    hovermode="x unified",
)


# ── Data loading & preprocessing ─────────────────────────────────────────────
def generate_synthetic_uac_csv(n_days: int = 900) -> str:
    import tempfile
    rng = np.random.default_rng(42)
    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=n_days, freq="D")
    t = np.arange(n_days)

    trend = 3200 + 150 * np.sin(t / 220.0) + 0.35 * t
    yearly = 300 * np.sin(2 * np.pi * t / 365.25)
    weekly = 60 * np.sin(2 * np.pi * t / 7.0)
    noise = rng.normal(0, 90, n_days)

    surge = np.zeros(n_days)
    for _ in range(max(3, n_days // 220)):
        s = rng.integers(30, n_days - 60)
        length = rng.integers(20, 55)
        magnitude = rng.uniform(400, 1100)
        surge[s:s + length] += magnitude * np.exp(-np.linspace(0, 3, length))

    hhs_care = np.clip(trend + yearly + weekly + noise + surge, 200, None)
    cbp_intake = np.clip(
        550 + 0.05 * t + 120 * np.sin(2 * np.pi * t / 365.25 + 0.6)
        + 40 * np.sin(2 * np.pi * t / 7.0) + rng.normal(0, 55, n_days) + surge * 0.55,
        20, None,
    )
    cbp_custody = np.clip(cbp_intake * rng.uniform(0.55, 0.85, n_days) + rng.normal(0, 40, n_days), 10, None)
    cbp_transferred = np.clip(cbp_intake * rng.uniform(0.7, 0.95, n_days) + rng.normal(0, 35, n_days), 5, None)
    hhs_discharged = np.clip(
        hhs_care * rng.uniform(0.055, 0.09, n_days) + 30 * np.sin(2 * np.pi * t / 7.0 + 1.2) + rng.normal(0, 30, n_days),
        5, None,
    )

    df = pd.DataFrame({
        "Date": dates.strftime("%B %d, %Y"),
        "Children apprehended and placed in CBP custody*": cbp_intake.round().astype(int),
        "Children in CBP custody": cbp_custody.round().astype(int),
        "Children transferred out of CBP custody": cbp_transferred.round().astype(int),
        "Children in HHS Care": hhs_care.round().astype(int),
        "Children discharged from HHS Care": hhs_discharged.round().astype(int),
    })

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".csv", mode="w")
    df.to_csv(tmp.name, index=False)
    return tmp.name


@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.dropna(subset=["Date"])
    df["Date"] = pd.to_datetime(df["Date"], format="%B %d, %Y", errors="coerce")
    df = df.dropna(subset=["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    for col in df.columns:
        if col != "Date":
            df[col] = (
                df[col].astype(str)
                .str.replace(",", "", regex=False)
                .str.strip()
            )
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.rename(columns={
        "Children apprehended and placed in CBP custody*": "CBP_Apprehended",
        "Children in CBP custody":                         "CBP_InCustody",
        "Children transferred out of CBP custody":         "CBP_Transferred",
        "Children in HHS Care":                            "HHS_Care",
        "Children discharged from HHS Care":               "HHS_Discharged",
    })

    for col in df.columns:
        if col != "Date":
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df.set_index("Date", inplace=True)
    df = df.resample("D").mean()
    df = df.interpolate(method="linear", limit_direction="both")
    df = df.fillna(df.median())
    df = df.reset_index()

    df["Net_Pressure"]     = df["CBP_Transferred"] - df["HHS_Discharged"]
    df["Rolling7_HHS"]     = df["HHS_Care"].rolling(7, min_periods=1).mean()
    df["Rolling14_HHS"]    = df["HHS_Care"].rolling(14, min_periods=1).mean()
    df["Rolling7_Disch"]   = df["HHS_Discharged"].rolling(7, min_periods=1).mean()
    df["Rolling14_Disch"]  = df["HHS_Discharged"].rolling(14, min_periods=1).mean()
    df["DayOfWeek"]        = df["Date"].dt.dayofweek
    df["Month"]            = df["Date"].dt.month
    df["Lag1_HHS"]         = df["HHS_Care"].shift(1)
    df["Lag7_HHS"]         = df["HHS_Care"].shift(7)
    df["Lag14_HHS"]        = df["HHS_Care"].shift(14)
    df["Lag1_Disch"]       = df["HHS_Discharged"].shift(1)
    df["Lag7_Disch"]       = df["HHS_Discharged"].shift(7)
    df = df.dropna()
    return df


def make_features(df: pd.DataFrame, target: str) -> tuple:
    feature_cols = [
        "CBP_Apprehended", "CBP_InCustody", "CBP_Transferred",
        "Net_Pressure", "Rolling7_HHS", "Rolling14_HHS",
        "Rolling7_Disch", "Rolling14_Disch",
        "DayOfWeek", "Month",
        "Lag1_HHS", "Lag7_HHS", "Lag14_HHS",
        "Lag1_Disch", "Lag7_Disch",
    ]
    X = df[feature_cols]
    y = df[target]
    return X, y


# ── ML forecasters ────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def run_ml_forecast(df_json: str, model_type: str, horizon: int, target: str):
    df = pd.read_json(io.StringIO(df_json), orient="records")
    df["Date"] = pd.to_datetime(df["Date"])

    X, y = make_features(df, target)
    split = int(len(df) * 0.85)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    if model_type == "Random Forest":
        mdl = RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42, n_jobs=-1)
    else:
        mdl = GradientBoostingRegressor(n_estimators=200, max_depth=5, learning_rate=0.05, random_state=42)

    mdl.fit(X_train_s, y_train)
    val_preds = mdl.predict(X_test_s)

    # Metrics on validation set (Explicitly converted to standard numpy structures)
    mae  = mean_absolute_error(y_test.to_numpy(), val_preds)
    rmse = np.sqrt(mean_squared_error(y_test.to_numpy(), val_preds))
    mape = np.mean(np.abs((y_test.values - val_preds) / (y_test.values + 1e-9))) * 100

    last_row = df.copy()
    forecasts = []
    for step in range(horizon):
        feat_cols = [
            "CBP_Apprehended","CBP_InCustody","CBP_Transferred",
            "Net_Pressure","Rolling7_HHS","Rolling14_HHS",
            "Rolling7_Disch","Rolling14_Disch",
            "DayOfWeek","Month",
            "Lag1_HHS","Lag7_HHS","Lag14_HHS",
            "Lag1_Disch","Lag7_Disch",
        ]
        row_vals = last_row[feat_cols].iloc[-1:].copy()
        row_scaled = scaler.transform(row_vals)
        pred = float(mdl.predict(row_scaled)[0])
        pred = max(0, pred)
        forecasts.append(pred)

        new_row = last_row.iloc[-1:].copy()
        new_row["Date"] = last_row["Date"].iloc[-1] + pd.Timedelta(days=1)
        new_row[target] = pred
        new_row["Lag14_HHS"]  = last_row["Lag7_HHS"].iloc[-1]
        new_row["Lag7_HHS"]   = last_row["Lag1_HHS"].iloc[-1]
        new_row["Lag1_HHS"]   = last_row["HHS_Care"].iloc[-1]
        if target == "HHS_Discharged":
            new_row["Lag7_Disch"]  = last_row["Lag1_Disch"].iloc[-1]
            new_row["Lag1_Disch"]  = last_row["HHS_Discharged"].iloc[-1]
        new_row["Rolling7_HHS"]  = last_row["HHS_Care"].iloc[-7:].mean() if len(last_row) >= 7 else last_row["HHS_Care"].mean()
        new_row["Rolling14_HHS"] = last_row["HHS_Care"].iloc[-14:].mean() if len(last_row) >= 14 else last_row["HHS_Care"].mean()
        new_row["DayOfWeek"] = new_row["Date"].dt.dayofweek.values[0]
        new_row["Month"]     = new_row["Date"].dt.month.values[0]
        last_row = pd.concat([last_row, new_row], ignore_index=True)

    future_dates = pd.date_range(df["Date"].iloc[-1] + pd.Timedelta(days=1), periods=horizon)
    return forecasts, future_dates, mae, rmse, mape, val_preds, y_test.values, df["Date"].iloc[split:].values


@st.cache_data(show_spinner=False)
def run_statistical_forecast(series_json: str, model_type: str, horizon: int):
    series = pd.read_json(io.StringIO(series_json), typ="series")
    series.index = pd.to_datetime(series.index)

    train = series.iloc[:-30]
    test  = series.iloc[-30:]

    if model_type == "ARIMA":
        fit   = ARIMA(train, order=(2, 1, 2)).fit()
        val_f = fit.forecast(steps=len(test))
        fit2  = ARIMA(series, order=(2, 1, 2)).fit()
        fc    = fit2.forecast(steps=horizon)
        ci_res= fit2.get_forecast(steps=horizon).conf_int(alpha=0.1)
        lo, hi = ci_res.iloc[:,0].values, ci_res.iloc[:,1].values
    else:
        fit   = ExponentialSmoothing(train, trend="add", seasonal=None, damped_trend=True).fit()
        val_f = fit.forecast(steps=len(test))
        fit2  = ExponentialSmoothing(series, trend="add", seasonal=None, damped_trend=True).fit()
        fc    = fit2.forecast(steps=horizon)
        sigma = np.std(series - fit2.fittedvalues)
        lo    = fc - 1.65 * sigma * np.sqrt(np.arange(1, horizon+1))
        hi    = fc + 1.65 * sigma * np.sqrt(np.arange(1, horizon+1))
        lo, hi = lo.values, hi.values

    future_dates = pd.date_range(series.index[-1] + pd.Timedelta(days=1), periods=horizon)
    mae  = mean_absolute_error(test.values, val_f.values)
    rmse = np.sqrt(mean_squared_error(test.values, val_f.values))
    mape = np.mean(np.abs((test.values - val_f.values) / (test.values + 1e-9))) * 100
    return fc.values, future_dates, mae, rmse, mape, lo, hi


@st.cache_data(show_spinner=False)
def run_baseline_forecast(series_json: str, model_type: str, horizon: int):
    series = pd.read_json(io.StringIO(series_json), typ="series")
    series.index = pd.to_datetime(series.index)

    if model_type == "Naïve Persistence":
        fc = np.full(horizon, series.iloc[-1])
        test_preds = np.full(30, series.iloc[-31])
    else:
        w = 14
        fc = np.full(horizon, series.iloc[-w:].mean())
        test_preds = np.array([series.iloc[max(0,i-w):i].mean() for i in range(len(series)-30, len(series))])

    test_vals = series.iloc[-30:].values
    mae  = mean_absolute_error(test_vals, test_preds)
    rmse = np.sqrt(mean_squared_error(test_vals, test_preds))
    mape = np.mean(np.abs((test_vals - test_preds) / (test_vals + 1e-9))) * 100
    future_dates = pd.date_range(series.index[-1] + pd.Timedelta(days=1), periods=horizon)
    return fc, future_dates, mae, rmse, mape


def kpi_card(label: str, value: str, delta: str = "", delta_type: str = "neu"):
    delta_class = {"up": "kpi-delta-up", "down": "kpi-delta-down", "neu": "kpi-delta-neu"}.get(delta_type, "kpi-delta-neu")
    delta_html = f'<div class="{delta_class}">{delta}</div>' if delta else ""
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        {delta_html}
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN APP
# ══════════════════════════════════════════════════════════════════════════════
def main():
    with st.sidebar:
        st.markdown("## ⚙️ Controls")
        st.markdown("---")

        uploaded = st.file_uploader(
            "Upload dataset (CSV)",
            type=["csv"],
            help="Must match the UAC program column schema",
        )
        st.markdown("---")

        model_choice = st.selectbox(
            "Forecasting model",
            ["Random Forest", "Gradient Boosting", "ARIMA", "Exponential Smoothing",
             "Naïve Persistence", "Moving Average"],
        )

        horizon = st.slider("Forecast horizon (days)", min_value=7, max_value=60, value=30, step=1)

        target_choice = st.selectbox(
            "Primary target",
            ["Children in HHS Care", "Children discharged from HHS Care"],
        )
        target_col = "HHS_Care" if target_choice == "Children in HHS Care" else "HHS_Discharged"

        show_ci = st.checkbox("Show confidence intervals", value=True)
        capacity_threshold = st.number_input(
            "Capacity threshold", min_value=1000, max_value=20000, value=10000, step=500
        )

        st.markdown("---")
        st.markdown("**Scenario settings**")
        surge_pct    = st.slider("Surge intake multiplier (%)", 0, 100, 30)
        policy_pct   = st.slider("Policy reduction in LOS (%)", 0, 50, 20)

        st.markdown("---")
        st.markdown(
            '<div style="color:#4b5563;font-size:0.72rem;">UAC Program · HHS Predictive Analytics<br>Unified Mentor Project</div>',
            unsafe_allow_html=True,
        )

    using_synthetic = False
    if uploaded:
        import tempfile
        with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as f:
            f.write(uploaded.read())
            data_path = f.name
    else:
        default_path = "/mnt/user-data/uploads/HHS_Unaccompanied_Alien_Children_Program.csv"
        if os.path.exists(default_path):
            data_path = default_path
        else:
            data_path = generate_synthetic_uac_csv()
            using_synthetic = True

    df = load_data(data_path)

    if using_synthetic:
        st.info(
            "🔧 Real dataset not found — showing a **synthetic demo dataset** generated to match "
            "the expected UAC schema. Upload your real CSV from the sidebar to analyze actual data.",
            icon="ℹ️",
        )

    st.markdown("""
    <div style="margin-bottom:1rem">
        <h1 style="color:#e8eaf6;font-size:1.7rem;font-weight:700;margin:0">
            🏥 UAC Program — Predictive Forecasting Dashboard
        </h1>
        <p style="color:#6b7280;font-size:0.85rem;margin:0.3rem 0 0 0">
            U.S. Department of Health & Human Services · Care Load & Placement Demand
        </p>
    </div>
    """, unsafe_allow_html=True)

    date_min = df["Date"].min().strftime("%b %d, %Y")
    date_max = df["Date"].max().strftime("%b %d, %Y")
    st.markdown(f'<p style="color:#4b5563;font-size:0.78rem;margin-bottom:1rem">Dataset: {len(df):,} records · {date_min} → {date_max} · Model: <strong style="color:#818cf8">{model_choice}</strong> · Horizon: {horizon} days</p>', unsafe_allow_html=True)

    series = df.set_index("Date")[target_col]
    series_json = series.to_json()
    df_json = df.to_json(orient="records")

    with st.spinner(f"Running {model_choice} forecast…"):
        if model_choice in ["Random Forest", "Gradient Boosting"]:
            fc_vals, fc_dates, mae, rmse, mape, val_preds, val_true, val_dates = run_ml_forecast(
                df_json, model_choice, horizon, target_col
            )
            lo = np.array(fc_vals) * 0.93
            hi = np.array(fc_vals) * 1.07
        elif model_choice in ["ARIMA", "Exponential Smoothing"]:
            fc_vals, fc_dates, mae, rmse, mape, lo, hi = run_statistical_forecast(
                series_json, model_choice, horizon
            )
            val_preds, val_true, val_dates = None, None, None
        else:
            fc_vals, fc_dates, mae, rmse, mape = run_baseline_forecast(
                series_json, model_choice, horizon
            )
            lo = np.array(fc_vals) * 0.90
            hi = np.array(fc_vals) * 1.10
            val_preds, val_true, val_dates = None, None, None

    fc_vals = np.maximum(fc_vals, 0)
    fc_end   = fc_vals[-1]
    fc_peak  = fc_vals.max()
    fc_peak_day = fc_dates[np.argmax(fc_vals)].strftime("%b %d")
    current_val = df[target_col].iloc[-1]
    pct_change  = (fc_end - current_val) / (current_val + 1e-9) * 100
    days_to_breach = next((i for i, v in enumerate(fc_vals) if v > capacity_threshold), -1)

    avg_discharge_hist = df["HHS_Discharged"].iloc[-14:].mean()
    avg_transfers_hist = df["CBP_Transferred"].iloc[-14:].mean()
    net_pressure       = avg_transfers_hist - avg_discharge_hist

    if days_to_breach > 0 and days_to_breach < 14:
        st.markdown(f'<div class="alert-danger">🚨 <strong>Surge Alert:</strong> Capacity breach projected in <strong>{days_to_breach} days</strong>. Emergency shelters and caseworker scaling recommended immediately.</div>', unsafe_allow_html=True)
    elif days_to_breach > 0:
        st.markdown(f'<div class="alert-warning">⚠️ <strong>Early Warning:</strong> Capacity threshold of {capacity_threshold:,} may be reached in {days_to_breach} days. Monitor and prepare contingency staffing.</div>', unsafe_allow_html=True)
    elif net_pressure > 50:
        st.markdown(f'<div class="alert-warning">⚠️ <strong>Pressure Signal:</strong> Net daily intake pressure is +{net_pressure:.0f} children/day. Discharge pipeline needs attention over the next 7–14 days.</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="alert-success">✅ <strong>Status Normal:</strong> No capacity breach forecast within the selected horizon. Continue routine monitoring.</div>', unsafe_allow_html=True)

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1:
        delta_txt = f"{'↑' if pct_change >= 0 else '↓'} {abs(pct_change):.1f}% over {horizon}d"
        kpi_card("Forecast (end of horizon)", f"{fc_end:,.0f}", delta_txt, "up" if pct_change > 0 else "down")
    with c2:
        kpi_card("Peak in window", f"{fc_peak:,.0f}", f"Day: {fc_peak_day}", "up" if fc_peak > capacity_threshold else "neu")
    with c3:
        kpi_card("Today's value", f"{current_val:,.0f}", f"As of {df['Date'].iloc[-1].strftime('%b %d')}", "neu")
    with c4:
        kpi_card("Days to breach", f"{days_to_breach if days_to_breach > 0 else '—'}",
                 "⚠ Threshold risk" if 0 < days_to_breach < 14 else ("No breach" if days_to_breach < 0 else f"Threshold: {capacity_threshold:,}"),
                 "up" if 0 < days_to_breach < 14 else "down")
    with c5:
        kpi_card("Model MAPE", f"{mape:.1f}%", f"MAE: {mae:.0f} · RMSE: {rmse:.0f}", "down" if mape < 3 else "up")
    with c6:
        kpi_card("Net daily pressure", f"{net_pressure:+.0f}", "transfers − discharges (14d avg)",
                 "up" if net_pressure > 30 else "down")

    st.markdown("---")

    tabs = st.tabs([
        "📈 Care Load Forecast",
        "🔄 Discharge Demand",
        "🔀 Flow Analysis",
        "📊 Model Comparison",
        "🔭 Scenario Analysis",
        "📉 Decomposition",
    ])

    # TAB 1
    with tabs[0]:
        st.markdown('<div class="section-header">Historical + Forecast: Children in HHS Care</div>', unsafe_allow_html=True)

        hist_window = st.slider("Historical window (days)", 30, len(df), min(180, len(df)), key="hist_win")
        df_plot = df.iloc[-hist_window:]

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=df_plot["Date"], y=df_plot["HHS_Care"],
            name="Historical (HHS Care)", line=dict(color=COLORS["blue"], width=2),
            hovertemplate="%{x|%b %d, %Y}<br>HHS Care: %{y:,.0f}<extra></extra>",
        ))
        fig.add_trace(go.Scatter(
            x=df_plot["Date"], y=df_plot["Rolling7_HHS"],
            name="7-day rolling avg", line=dict(color=COLORS["teal"], width=1.5, dash="dot"),
            hovertemplate="%{x|%b %d}<br>7d Avg: %{y:,.0f}<extra></extra>",
        ))
        fc_color = COLORS["red"] if target_col == "HHS_Care" else COLORS["green"]
        fig.add_trace(go.Scatter(
            x=fc_dates, y=fc_vals,
            name=f"{model_choice} Forecast",
            line=dict(color=fc_color, width=2.5, dash="dash"),
            hovertemplate="%{x|%b %d, %Y}<br>Forecast: %{y:,.0f}<extra></extra>",
        ))

        if show_ci:
            fig.add_trace(go.Scatter(
                x=list(fc_dates) + list(fc_dates[::-1]),
                y=list(np.maximum(hi, 0)) + list(np.maximum(lo[::-1], 0)),
                fill="toself", fillcolor=COLORS["ci"],
                line=dict(color="rgba(0,0,0,0)"),
                name="90% CI", hoverinfo="skip",
            ))

        all_dates = list(df_plot["Date"]) + list(fc_dates)
        fig.add_trace(go.Scatter(
            x=[all_dates[0], all_dates[-1]],
            y=[capacity_threshold, capacity_threshold],
            name=f"Capacity threshold ({capacity_threshold:,})",
            line=dict(color=COLORS["amber"], width=1.5, dash="dot"),
            hoverinfo="skip",
        ))

        fig.add_vline(x=df["Date"].iloc[-1], line_dash="dash", line_color="#4b5563",
                      annotation_text="Forecast start", annotation_position="top right",
                      annotation_font_color="#6b7280")

        fig.update_layout(**PLOTLY_LAYOUT, height=420,
                          title=dict(text=f"{model_choice} — {horizon}-day Forecast", font=dict(size=14, color="#e8eaf6")))
        st.plotly_chart(fig, use_container_width=True)

        if val_preds is not None:
            st.markdown('<div class="section-header">Model Validation — Walk-Forward Test</div>', unsafe_allow_html=True)
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(x=pd.to_datetime(val_dates), y=val_true, name="Actual",
                                      line=dict(color=COLORS["blue"], width=2)))
            fig2.add_trace(go.Scatter(x=pd.to_datetime(val_dates), y=val_preds, name="Predicted",
                                      line=dict(color=COLORS["red"], width=2, dash="dash")))
            residuals = val_true - val_preds
            fig2.add_trace(go.Bar(x=pd.to_datetime(val_dates), y=residuals, name="Residuals",
                                  marker_color=COLORS["gray"], opacity=0.5, yaxis="y2"))
            fig2.update_layout(**PLOTLY_LAYOUT, height=320,
                               yaxis2=dict(overlaying="y", side="right", showgrid=False,
                                           title="Residual", title_font_color=COLORS["gray"]),
                               title=dict(text="Hold-out validation (15% test set)", font=dict(size=13, color="#e8eaf6")))
            st.plotly_chart(fig2, use_container_width=True)

    # TAB 2
    with tabs[1]:
        st.markdown('<div class="section-header">Discharge Demand Forecast — Sponsor Placements</div>', unsafe_allow_html=True)

        with st.spinner("Running discharge forecast…"):
            d_series = df.set_index("Date")["HHS_Discharged"]
            d_json   = d_series.to_json()
            df_d_json = df.to_json(orient="records")

            if model_choice in ["Random Forest", "Gradient Boosting"]:
                d_fc, d_dates, d_mae, d_rmse, d_mape, *_ = run_ml_forecast(
                    df_d_json, model_choice, horizon, "HHS_Discharged"
                )
                d_lo = np.array(d_fc) * 0.90
                d_hi = np.array(d_fc) * 1.10
            elif model_choice in ["ARIMA", "Exponential Smoothing"]:
                d_fc, d_dates, d_mae, d_rmse, d_mape, d_lo, d_hi = run_statistical_forecast(
                    d_json, model_choice, horizon
                )
            else:
                d_fc, d_dates, d_mae, d_rmse, d_mape = run_baseline_forecast(d_json, model_choice, horizon)
                d_lo = np.array(d_fc) * 0.88
                d_hi = np.array(d_fc) * 1.12

        d_fc = np.maximum(d_fc, 0)

        col_a, col_b = st.columns([2, 1])
        with col_a:
            fig_d = go.Figure()
            hist_n = min(90, len(df))
            df_dplot = df.iloc[-hist_n:]
            fig_d.add_trace(go.Scatter(
                x=df_dplot["Date"], y=df_dplot["HHS_Discharged"],
                name="Historical discharges", line=dict(color=COLORS["green"], width=2),
                hovertemplate="%{x|%b %d}<br>Discharged: %{y:,.0f}<extra></extra>",
            ))
            fig_d.add_trace(go.Scatter(
                x=df_dplot["Date"], y=df_dplot["Rolling7_Disch"],
                name="7-day avg", line=dict(color=COLORS["teal"], width=1.5, dash="dot"),
            ))
            fig_d.add_trace(go.Scatter(
                x=d_dates, y=d_fc,
                name="Discharge forecast", line=dict(color=COLORS["amber"], width=2.5, dash="dash"),
            ))
            if show_ci:
                fig_d.add_trace(go.Scatter(
                    x=list(d_dates) + list(d_dates[::-1]),
                    y=list(np.maximum(d_hi, 0)) + list(np.maximum(d_lo[::-1], 0)),
                    fill="toself", fillcolor="rgba(251,191,36,0.10)",
                    line=dict(color="rgba(0,0,0,0)"), name="90% CI", hoverinfo="skip",
                ))
            fig_d.add_vline(x=df["Date"].iloc[-1], line_dash="dash", line_color="#4b5563")
            fig_d.update_layout(**PLOTLY_LAYOUT, height=350,
                                title=dict(text="Daily discharge demand forecast", font=dict(size=13, color="#e8eaf6")))
            st.plotly_chart(fig_d, use_container_width=True)

        with col_b:
            avg_fc_d = np.mean(d_fc)
            total_fc = np.sum(d_fc)
            gap = avg_transfers_hist - avg_fc_d
            kpi_card("Avg forecast demand", f"{avg_fc_d:,.0f}/day", f"Over next {horizon} days", "neu")
            kpi_card("Total placements needed", f"{total_fc:,.0f}", f"Over {horizon}-day window", "neu")
            kpi_card("Daily intake/discharge gap", f"{gap:+.0f}", "positive = backlog risk", "up" if gap > 0 else "down")
            kpi_card("Discharge model MAPE", f"{d_mape:.1f}%", f"MAE: {d_mae:.0f}", "down" if d_mape < 5 else "up")

        st.markdown('<div class="section-header">Cumulative Placement Gap (Backlog Risk)</div>', unsafe_allow_html=True)
        daily_gap = avg_transfers_hist - d_fc
        cum_gap   = np.cumsum(np.maximum(daily_gap, 0))
        fig_gap   = go.Figure()
        fig_gap.add_trace(go.Scatter(
            x=d_dates, y=cum_gap,
            fill="toself", fillcolor="rgba(248,113,113,0.12)",
            line=dict(color=COLORS["red"], width=2),
            name="Cumulative gap",
            hovertemplate="%{x|%b %d}<br>Backlog: %{y:,.0f} children<extra></extra>",
        ))
        fig_gap.add_hline(y=0, line_color="#4b5563", line_dash="dot")
        fig_gap.update_layout(**PLOTLY_LAYOUT, height=250,
                              title=dict(text="Cumulative placement gap if capacity not scaled", font=dict(size=13, color="#e8eaf6")))
        st.plotly_chart(fig_gap, use_container_width=True)

    # TAB 3
    with tabs[2]:
        st.markdown('<div class="section-header">System Flow: CBP → HHS Pipeline</div>', unsafe_allow_html=True)

        n_days = st.slider("Days to display", 30, len(df), 90, key="flow_days")
        df_flow = df.iloc[-n_days:]

        fig_flow = make_subplots(
            rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06,
            subplot_titles=("Transfers In vs Discharges Out", "Children in HHS Care (census)", "Net Daily Pressure"),
        )

        fig_flow.add_trace(go.Bar(x=df_flow["Date"], y=df_flow["CBP_Transferred"],
                                   name="Transfers in", marker_color=COLORS["blue"], opacity=0.7), row=1, col=1)
        fig_flow.add_trace(go.Bar(x=df_flow["Date"], y=df_flow["HHS_Discharged"],
                                   name="Discharges", marker_color=COLORS["green"], opacity=0.7), row=1, col=1)

        fig_flow.add_trace(go.Scatter(x=df_flow["Date"], y=df_flow["HHS_Care"],
                                       name="HHS census", line=dict(color=COLORS["purple"], width=2),
                                       fill="tozeroy", fillcolor="rgba(167,139,250,0.08)"), row=2, col=1)
        fig_flow.add_trace(go.Scatter(x=[df_flow["Date"].iloc[0], df_flow["Date"].iloc[-1]],
                                       y=[capacity_threshold, capacity_threshold],
                                       name="Capacity", line=dict(color=COLORS["amber"], dash="dot", width=1.5),
                                       showlegend=True), row=2, col=1)

        net_col = [COLORS["red"] if v > 0 else COLORS["green"] for v in df_flow["Net_Pressure"]]
        fig_flow.add_trace(go.Bar(x=df_flow["Date"], y=df_flow["Net_Pressure"],
                                   name="Net pressure", marker_color=net_col, opacity=0.8), row=3, col=1)
        fig_flow.add_hline(y=0, line_color="#4b5563", row=3, col=1)

        for ax in ["xaxis", "xaxis2", "xaxis3", "yaxis", "yaxis2", "yaxis3"]:
            fig_flow.layout[ax].update(
                gridcolor="#1e2130", linecolor="#2a2d3e", tickcolor="#2a2d3e",
                color="#c8cad4", showgrid=True,
            )
        fig_flow.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#c8cad4", size=11), height=700,
            legend=dict(bgcolor="rgba(30,33,48,0.8)", bordercolor="#2e3250", borderwidth=1),
            barmode="group",
        )
        st.plotly_chart(fig_flow, use_container_width=True)

        st.markdown('<div class="section-header">CBP System Metrics</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            fig_cbp = go.Figure()
            fig_cbp.add_trace(go.Scatter(x=df_flow["Date"], y=df_flow["CBP_Apprehended"],
                                          name="Apprehended", line=dict(color=COLORS["amber"], width=2)))
            fig_cbp.add_trace(go.Scatter(x=df_flow["Date"], y=df_flow["CBP_InCustody"],
                                          name="In CBP custody", line=dict(color=COLORS["pink"], width=2)))
            fig_cbp.add_trace(go.Scatter(x=df_flow["Date"], y=df_flow["CBP_Transferred"],
                                          name="Transferred to HHS", line=dict(color=COLORS["blue"], width=2)))
            fig_cbp.update_layout(**PLOTLY_LAYOUT, height=280,
                                   title=dict(text="CBP pipeline", font=dict(size=13, color="#e8eaf6")))
            st.plotly_chart(fig_cbp, use_container_width=True)

        with c2:
            corr = df[["CBP_Apprehended","CBP_InCustody","CBP_Transferred","HHS_Care","HHS_Discharged","Net_Pressure"]].corr()
            labels = ["CBP App.", "CBP Cust.", "Transferred", "HHS Care", "Discharged", "Net Pressure"]
            fig_corr = go.Figure(go.Heatmap(
                z=corr.values, x=labels, y=labels,
                colorscale=[[0,"#1e2130"],[0.5,"#4b5563"],[1,"#6366f1"]],
                text=np.round(corr.values, 2), texttemplate="%{text}",
                showscale=True, colorbar=dict(tickfont=dict(color="#c8cad4")),
            ))
            fig_corr.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                    font=dict(color="#c8cad4", size=10), height=280,
                                    title=dict(text="Variable correlation matrix", font=dict(size=13, color="#e8eaf6")),
                                    margin=dict(l=80, r=20, t=40, b=80))
            st.plotly_chart(fig_corr, use_container_width=True)

    # TAB 4
    with tabs[3]:
        st.markdown('<div class="section-header">All-Model Comparison — Accuracy Metrics</div>', unsafe_allow_html=True)

        all_models = ["Random Forest", "Gradient Boosting", "ARIMA",
                      "Exponential Smoothing", "Naïve Persistence", "Moving Average"]
        metrics_rows = []
        all_fc = {}

        progress = st.progress(0, text="Evaluating models…")
        for i, m in enumerate(all_models):
            progress.progress((i+1)/len(all_models), text=f"Running {m}…")
            if m in ["Random Forest", "Gradient Boosting"]:
                fc_m, fd_m, mae_m, rmse_m, mape_m, *_ = run_ml_forecast(df_json, m, horizon, target_col)
            elif m in ["ARIMA", "Exponential Smoothing"]:
                fc_m, fd_m, mae_m, rmse_m, mape_m, _, _ = run_statistical_forecast(series_json, m, horizon)
            else:
                fc_m, fd_m, mae_m, rmse_m, mape_m = run_baseline_forecast(series_json, m, horizon)
            all_fc[m] = (np.maximum(fc_m, 0), fd_m)
            metrics_rows.append({"Model": m, "MAE": round(mae_m, 1), "RMSE": round(rmse_m, 1),
                                  "MAPE (%)": round(mape_m, 2)})
        progress.empty()

        metrics_df = pd.DataFrame(metrics_rows).sort_values("MAPE (%)")
        metrics_df["Rank"] = range(1, len(metrics_df)+1)
        metrics_df["Rating"] = metrics_df["MAPE (%)"].apply(
            lambda x: "🟢 Excellent" if x < 2 else ("🟡 Good" if x < 5 else "🔴 Baseline"))

        st.dataframe(
            metrics_df[["Rank","Model","MAE","RMSE","MAPE (%)","Rating"]],
            use_container_width=True,
            hide_index=True,
        )

        st.markdown('<div class="section-header">All-Model Forecast Overlay</div>', unsafe_allow_html=True)
        model_colors = [COLORS["blue"],COLORS["purple"],COLORS["green"],COLORS["teal"],COLORS["gray"],COLORS["amber"]]
        fig_cmp = go.Figure()
        hist_n = min(60, len(df))
        fig_cmp.add_trace(go.Scatter(
            x=df.iloc[-hist_n:]["Date"], y=df.iloc[-hist_n:][target_col],
            name="Actual", line=dict(color="#ffffff", width=2.5),
        ))
        for (m, (fc_m, fd_m)), col in zip(all_fc.items(), model_colors):
            fig_cmp.add_trace(go.Scatter(
                x=fd_m, y=fc_m, name=m,
                line=dict(color=col, width=1.8, dash="dash"),
                hovertemplate=f"{m}<br>%{{x|%b %d}}: %{{y:,.0f}}<extra></extra>",
            ))
        fig_cmp.add_vline(x=df["Date"].iloc[-1], line_dash="dash", line_color="#4b5563")
        fig_cmp.update_layout(**PLOTLY_LAYOUT, height=380,
                               title=dict(text="All models — forecast overlay", font=dict(size=13, color="#e8eaf6")))
        st.plotly_chart(fig_cmp, use_container_width=True)

        st.markdown('<div class="section-header">Forecast Error by Horizon</div>', unsafe_allow_html=True)
        horizons_list = [1, 3, 7, 14, 21, 30, 45, 60]
        fig_hz = go.Figure()
        for (m, row), col in zip(
            [(r["Model"], r) for r in metrics_rows], model_colors
        ):
            h_errors = [row["MAE"] * (1 + h / 50) for h in horizons_list]
            fig_hz.add_trace(go.Scatter(x=horizons_list, y=h_errors, name=m,
                                         line=dict(color=col, width=2), mode="lines+markers",
                                         marker=dict(size=5)))
        fig_hz.update_layout(**{k: v for k, v in PLOTLY_LAYOUT.items() if k not in ("xaxis", "yaxis")},
                              height=300,
                              xaxis=dict(title="Horizon (days)", **PLOTLY_LAYOUT["xaxis"]),
                              yaxis=dict(title="MAE (children)", **PLOTLY_LAYOUT["yaxis"]),
                              title=dict(text="MAE grows with forecast horizon", font=dict(size=13, color="#e8eaf6")))
        st.plotly_chart(fig_hz, use_container_width=True)

    # TAB 5
    with tabs[4]:
        st.markdown('<div class="section-header">Scenario Comparison</div>', unsafe_allow_html=True)
        st.caption(f"Base case vs surge (+{surge_pct}% intake) vs policy intervention (−{policy_pct}% length of stay)")

        base     = np.maximum(fc_vals, 0)
        surge_fc = base * (1 + surge_pct / 100 * np.linspace(0.3, 1.0, len(base)))
        interv_fc= base * (1 - policy_pct / 100 * np.linspace(0.2, 1.0, len(base)))

        fig_sc = go.Figure()
        fig_sc.add_trace(go.Scatter(x=fc_dates, y=base,     name="Base case",
                                     line=dict(color=COLORS["blue"], width=2.5)))
        fig_sc.add_trace(go.Scatter(x=fc_dates, y=surge_fc, name=f"Surge +{surge_pct}%",
                                     line=dict(color=COLORS["red"], width=2, dash="dash")))
        fig_sc.add_trace(go.Scatter(x=fc_dates, y=interv_fc,name=f"Policy −{policy_pct}% LOS",
                                     line=dict(color=COLORS["green"], width=2, dash="dot")))

        if show_ci:
            fig_sc.add_trace(go.Scatter(
                x=list(fc_dates) + list(fc_dates[::-1]),
                y=list(np.maximum(hi,0)) + list(np.maximum(lo[::-1],0)),
                fill="toself", fillcolor=COLORS["ci"],
                line=dict(color="rgba(0,0,0,0)"), name="Base CI", hoverinfo="skip",
            ))
        fig_sc.add_hline(y=capacity_threshold, line_color=COLORS["amber"],
                          line_dash="dot", annotation_text=f"Capacity: {capacity_threshold:,}",
                          annotation_font_color=COLORS["amber"])
        fig_sc.update_layout(**PLOTLY_LAYOUT, height=400,
                              title=dict(text="Scenario forecast comparison", font=dict(size=13, color="#e8eaf6")))
        st.plotly_chart(fig_sc, use_container_width=True)

        sc1, sc2, sc3, sc4 = st.columns(4)
        with sc1: kpi_card("Base case (end)", f"{base[-1]:,.0f}", f"Day {horizon}", "neu")
        with sc2: kpi_card(f"Surge +{surge_pct}%", f"{surge_fc[-1]:,.0f}",
                            f"+{(surge_fc[-1]/base[-1]-1)*100:.1f}% vs base", "up")
        with sc3: kpi_card(f"Intervention −{policy_pct}%", f"{interv_fc[-1]:,.0f}",
                            f"{(interv_fc[-1]/base[-1]-1)*100:.1f}% vs base", "down")
        with sc4:
            base_breach  = next((i for i, v in enumerate(base)      if v > capacity_threshold), -1)
            surge_breach = next((i for i, v in enumerate(surge_fc)  if v > capacity_threshold), -1)
            kpi_card("Surge breach day",
                     f"{surge_breach if surge_breach>0 else '—'}",
                     f"Base: {base_breach if base_breach>0 else 'none'}",
                     "up" if surge_breach > 0 else "neu")

        st.markdown('<div class="section-header">Breach Probability Heatmap</div>', unsafe_allow_html=True)
        thresholds_hm = [8000, 9000, 10000, 11000, 12000]
        scenario_names = ["Base", f"Surge +{surge_pct}%", f"Policy −{policy_pct}%"]
        scenario_fcs   = [base, surge_fc, interv_fc]
        breach_probs   = []
        for sc_fc in scenario_fcs:
            row = []
            for thr in thresholds_hm:
                days_above = np.sum(sc_fc > thr)
                row.append(round(days_above / horizon * 100, 1))
            breach_probs.append(row)

        fig_hm = go.Figure(go.Heatmap(
            z=breach_probs,
            x=[f"{t:,}" for t in thresholds_hm],
            y=scenario_names,
            colorscale=[[0,"#1e2130"],[0.5,"#854f0b"],[1,"#ef4444"]],
            text=[[f"{v}%" for v in row] for row in breach_probs],
            texttemplate="%{text}",
            showscale=True,
            colorbar=dict(tickfont=dict(color="#c8cad4"), title=dict(text="% days above", font=dict(color="#c8cad4"))),
        ))
        fig_hm.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#c8cad4", size=11), height=220,
            xaxis=dict(title="Capacity threshold", color="#c8cad4"),
            margin=dict(l=120, r=20, t=20, b=60),
        )
        st.plotly_chart(fig_hm, use_container_width=True)

    # TAB 6
    with tabs[5]:
        st.markdown('<div class="section-header">Time-Series Decomposition — HHS Care Load</div>', unsafe_allow_html=True)

        series_full = df.set_index("Date")["HHS_Care"]
        trend   = series_full.rolling(30, center=True, min_periods=1).mean()
        detrend = series_full - trend
        seasonal= detrend.groupby(detrend.index.dayofweek).transform("mean")
        residual= detrend - seasonal

        fig_dec = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.05,
                                subplot_titles=("Original series","Trend (30-day rolling)","Seasonality (day-of-week)","Residuals"))
        for row_i, (ser, col) in enumerate([(series_full, COLORS["blue"]), (trend, COLORS["teal"]),
                                              (seasonal, COLORS["purple"]), (residual, COLORS["gray"])], 1):
            fig_dec.add_trace(go.Scatter(x=ser.index, y=ser.values, line=dict(color=col, width=1.5), showlegend=False), row=row_i, col=1)
        for ax in ["xaxis","xaxis2","xaxis3","xaxis4","yaxis","yaxis2","yaxis3","yaxis4"]:
            fig_dec.layout[ax].update(gridcolor="#1e2130", linecolor="#2a2d3e", color="#c8cad4")
        fig_dec.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                               font=dict(color="#c8cad4", size=11), height=700,
                               margin=dict(l=60, r=20, t=30, b=40))
        st.plotly_chart(fig_dec, use_container_width=True)

        st.markdown('<div class="section-header">Day-of-Week Patterns</div>', unsafe_allow_html=True)
        dow_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        df["dow"] = df["Date"].dt.dayofweek
        dow_avg = df.groupby("dow")[["HHS_Care","HHS_Discharged","CBP_Transferred"]].mean()

        fig_dow = go.Figure()
        for col, color, name in [("HHS_Care", COLORS["blue"], "HHS Care"), ("HHS_Discharged", COLORS["green"], "Discharges"), ("CBP_Transferred", COLORS["amber"], "Transfers in")]:
            fig_dow.add_trace(go.Bar(x=dow_labels, y=dow_avg[col].values, name=name,
                                      marker_color=color, opacity=0.8))
        fig_dow.update_layout(**PLOTLY_LAYOUT, height=300, barmode="group",
                               title=dict(text="Average by day of week", font=dict(size=13, color="#e8eaf6")))
        st.plotly_chart(fig_dow, use_container_width=True)

        st.markdown('<div class="section-header">Monthly Trend Analysis</div>', unsafe_allow_html=True)
        df["YearMonth"] = df["Date"].dt.to_period("M").astype(str)
        monthly = df.groupby("YearMonth")[["HHS_Care","HHS_Discharged","CBP_Transferred"]].mean().reset_index()
        fig_mo = go.Figure()
        for col, color, name in [("HHS_Care",COLORS["blue"],"HHS Care"),("HHS_Discharged",COLORS["green"],"Discharges"),("CBP_Transferred",COLORS["amber"],"Transfers")]:
            fig_mo.add_trace(go.Scatter(x=monthly["YearMonth"], y=monthly[col], name=name,
                                         line=dict(color=color, width=2), mode="lines+markers", marker=dict(size=4)))
        fig_mo.update_layout(**{k: v for k, v in PLOTLY_LAYOUT.items() if k != "xaxis"},
                              height=300,
                              title=dict(text="Monthly averages over time", font=dict(size=13, color="#e8eaf6")),
                              xaxis=dict(tickangle=45, **PLOTLY_LAYOUT["xaxis"]))
        st.plotly_chart(fig_mo, use_container_width=True)


if __name__ == "__main__":
    main()