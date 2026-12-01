
# ============================================================
# SHOSHA ANALYTICS
# M5 RETAIL INTELLIGENCE
# COMPLETE APPLICATION — FILTER ENGINE V2
# Developer: Ibrahim Mohamed Shosha
# ============================================================

from pathlib import Path
import json
import base64

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="SHOSHA ANALYTICS | M5 Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = (
    ROOT / "data" / "processed" / "evaluation"
    / "production_forecast_v1"
)

MODEL_DIR = (
    ROOT / "data" / "processed" / "modeling"
    / "lightgbm_production_v1"
)

FORECAST_FILE = (
    DATA_DIR / "lightgbm_production_recursive_d1942_d1969.parquet"
)

METADATA_FILE = MODEL_DIR / "production_model_metadata.json"

LOGO_FILE = ROOT / "dashboard" / "assets" / "shosha_logo_mark.png"
FULL_LOGO_FILE = ROOT / "dashboard" / "assets" / "shosha_logo_full.png"


# ============================================================
# 2. GLOBAL DESIGN SYSTEM
# ============================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #061827;
    --panel: #0B2638;
    --panel2: #10354A;
    --border: #1D526B;
    --cyan: #38D5E8;
    --blue: #168AAD;
    --teal: #2A9D8F;
    --text: #EAF7FA;
    --muted: #9BBCC8;
    --accent-soft: rgba(56, 213, 232, .14);
}

html, body, [class*="css"] {
    font-family: Inter, sans-serif;
}

.stApp {
    background:
      radial-gradient(ellipse at 82% 0%, rgba(56,213,232,.13), transparent 34%),
      radial-gradient(ellipse at 8% 32%, rgba(22,138,173,.13), transparent 32%),
      radial-gradient(ellipse at 65% 90%, rgba(42,157,143,.07), transparent 34%),
      linear-gradient(135deg, #041321 0%, #072235 48%, #061827 100%);
    color: var(--text);
}

/* Sidebar and brand */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #061A2A 0%, #09283A 58%, #071D2D 100%);
    border-right: 1px solid rgba(56,213,232,.18);
}
[data-testid="stSidebar"] > div:first-child {
    background: transparent;
}
.brand-box {
    display: flex;
    align-items: center;
    justify-content: center;
    flex-direction: column;
    gap: 8px;
    padding: 15px 12px 17px;
    border: 1px solid rgba(56,213,232,.12);
    border-radius: 18px;
    background:
      radial-gradient(ellipse at 50% 8%, rgba(0,17,49,.72), transparent 68%),
      linear-gradient(180deg, #010920 0%, #000D25 54%, #000B20 100%);
    margin-bottom: 18px;
    box-shadow: 0 8px 22px rgba(0,0,0,.14);
}
.brand-box img {
    width: 82px;
    height: 82px;
    object-fit: contain;
    filter: drop-shadow(0 0 12px rgba(56,213,232,.13));
}
.brand-name {
    font-size: 15px;
    font-weight: 800;
    letter-spacing: 1.5px;
    color: #F5FCFF;
    text-align: center;
}
.brand-sub {
    color: #8FC6D2;
    font-size: 8px;
    letter-spacing: 1.05px;
    text-align: center;
    margin-top: 3px;
}

/* Page headers and logo panel */
.hero {
    padding: 27px 32px;
    border: 1px solid rgba(56,213,232,.24);
    border-radius: 22px;
    background:
      radial-gradient(circle at 88% 12%, rgba(56,213,232,.15), transparent 34%),
      linear-gradient(115deg, rgba(8,43,62,.98), rgba(13,67,83,.92), rgba(8,39,58,.98));
    margin-bottom: 23px;
    box-shadow: 0 14px 36px rgba(0,0,0,.18), inset 0 1px 0 rgba(255,255,255,.025);
}
.hero-kicker {
    color: #68E2EA;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 2.2px;
}
.hero h1 {
    font-size: 30px;
    font-weight: 800;
    color: #F4FCFF;
    margin: 10px 0 5px 0;
    line-height: 1.2;
}
.hero p {
    color: #B9D5DE;
    margin: 0;
    font-size: 13px;
    line-height: 1.55;
}
.home-brand-panel {
    /* Tuned to the deep-blue gradient embedded in shosha_logo_full.png */
    background:
      radial-gradient(ellipse at 50% 46%, rgba(0,18,51,.42), transparent 66%),
      linear-gradient(110deg, #02030C 0%, #02091F 34%, #001233 52%, #00091F 78%, #00000B 100%);
    border: 1px solid rgba(56,213,232,.10);
    border-radius: 24px;
    padding: 10px 16px 4px;
    margin: 0 0 22px;
    box-shadow: 0 10px 30px rgba(0,0,0,.16);
}
.home-brand-panel [data-testid="stImage"] img {
    border-radius: 12px;
    filter: drop-shadow(0 5px 16px rgba(0,0,0,.18));
}
.home-brand-caption {
    text-align: center;
    color: #9CC9D2;
    font-size: 10px;
    letter-spacing: 2.4px;
    font-weight: 700;
    padding: 0 0 12px;
}

/* KPI and content surfaces */
.section-head {
    color: #E5F7FA;
    font-size: 19px;
    font-weight: 750;
    margin: 20px 0 12px 0;
}
.kpi {
    background: linear-gradient(145deg, rgba(17,57,75,.96), rgba(8,35,53,.98));
    border: 1px solid rgba(63,151,172,.28);
    border-radius: 16px;
    padding: 18px;
    min-height: 118px;
    box-shadow: 0 8px 20px rgba(0,0,0,.14), inset 0 1px 0 rgba(255,255,255,.025);
}
.kpi-label {
    font-size: 11px;
    color: #A6C8D2;
    font-weight: 650;
    letter-spacing: .7px;
}
.kpi-value {
    font-size: 25px;
    font-weight: 800;
    color: #F4FCFF;
    margin-top: 10px;
}
.kpi-note {
    color: #55D6E2;
    font-size: 10px;
    margin-top: 5px;
}
.developer {
    padding: 15px;
    border: 1px solid rgba(63,151,172,.25);
    background: rgba(8,35,53,.82);
    border-radius: 14px;
    margin-top: 16px;
}
.developer small {
    color: #91B8C4;
    letter-spacing: 1px;
}
.developer strong {
    display: block;
    color: #EAF8FB;
    margin-top: 5px;
    font-size: 13px;
}
div[data-testid="stPlotlyChart"] {
    border: 1px solid rgba(63,151,172,.20);
    border-radius: 14px;
    padding: 5px;
    background: rgba(8,35,53,.30);
}
[data-testid="stMetric"] {
    background: rgba(10,47,65,.48);
    border: 1px solid rgba(63,151,172,.20);
    padding: 12px 14px;
    border-radius: 13px;
}
[data-testid="stDataFrame"] {
    border: 1px solid rgba(63,151,172,.20);
    border-radius: 12px;
    overflow: hidden;
}

/* Consistent Streamlit controls: replace default pink/red accents */
.stButton button,
.stDownloadButton button,
[data-testid="stFormSubmitButton"] button {
    border-radius: 10px;
    border: 1px solid rgba(56,213,232,.38);
    background: linear-gradient(180deg, rgba(13,53,73,.96), rgba(8,37,55,.96));
    color: #EAF7FA;
    transition: border-color .18s ease, box-shadow .18s ease, transform .18s ease;
}
.stButton button:hover,
.stDownloadButton button:hover,
[data-testid="stFormSubmitButton"] button:hover {
    border-color: #38D5E8;
    color: #FFFFFF;
    box-shadow: 0 0 0 2px rgba(56,213,232,.10);
}
.stButton button[kind="primary"],
[data-testid="stFormSubmitButton"] button[kind="primary"] {
    background: linear-gradient(90deg, #087E9B, #159EAA);
    border-color: rgba(56,213,232,.55);
    color: #FFFFFF;
}
.stButton button:focus,
.stDownloadButton button:focus,
[data-testid="stFormSubmitButton"] button:focus {
    box-shadow: 0 0 0 2px rgba(56,213,232,.25);
}

/* Inputs, dropdowns, sliders and multiselect tags */
[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input,
[data-testid="stDateInput"] input,
[data-testid="stTextArea"] textarea,
[data-testid="stSelectbox"] [data-baseweb="select"] > div,
[data-testid="stMultiSelect"] [data-baseweb="select"] > div {
    background-color: #0B2638;
    color: #EAF7FA;
    border-color: rgba(56,213,232,.30);
    border-radius: 9px;
}
[data-testid="stMultiSelect"] [data-baseweb="tag"] {
    background-color: #0C6178;
    border: 1px solid rgba(56,213,232,.32);
    color: #F3FCFF;
}
[data-testid="stMultiSelect"] [data-baseweb="tag"] svg {
    fill: #D9F8FC;
}
[data-baseweb="popover"],
[data-baseweb="menu"] {
    background-color: #0B2638;
    border: 1px solid rgba(56,213,232,.24);
}
[data-baseweb="menu"] li,
[data-baseweb="menu"] [role="option"] {
    color: #EAF7FA;
}
[data-baseweb="menu"] [aria-selected="true"] {
    background-color: rgba(56,213,232,.16);
}
[data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"] {
    background-color: #38D5E8;
    border-color: #38D5E8;
}
[data-testid="stSlider"] [data-baseweb="slider"] div[data-testid="stTickBar"] {
    background-color: rgba(56,213,232,.25);
}
.stCheckbox label,
.stRadio label,
.stSelectbox label,
.stMultiSelect label,
.stSlider label,
.stNumberInput label {
    color: #DCEFF4;
}

/* Notices and separators */
[data-testid="stAlert"] {
    border-radius: 12px;
    border: 1px solid rgba(56,213,232,.20);
}
hr {
    border-color: rgba(75,145,162,.26);
}
footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. BRAND LOGO
# ============================================================

def get_logo_uri():

    try:
        encoded = base64.b64encode(
            LOGO_FILE.read_bytes()
        ).decode()

        return f"data:image/png;base64,{encoded}"

    except Exception:
        return ""


logo_uri = get_logo_uri()


# ============================================================
# 4. LOAD FORECAST DATA
# ============================================================

@st.cache_data(show_spinner="Loading production forecast...")
def load_forecast():

    if not FORECAST_FILE.exists():
        raise FileNotFoundError(
            f"Forecast file not found: {FORECAST_FILE}"
        )

    df = pd.read_parquet(FORECAST_FILE)

    required = {
        "id",
        "day_num",
        "d",
        "forecast"
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    df["forecast"] = pd.to_numeric(
        df["forecast"],
        errors="coerce"
    )

    df["day_num"] = pd.to_numeric(
        df["day_num"],
        errors="coerce"
    )

    df = df.dropna(
        subset=["id", "day_num", "d", "forecast"]
    ).copy()

    # M5 ID format:
    # CATEGORY_DEPARTMENT_ITEM_STORE_STATE_evaluation

    base = df["id"].astype(str).str.replace(
        r"_evaluation$",
        "",
        regex=True
    )

    parts = base.str.split("_", expand=True)

    if parts.shape[1] != 5:
        raise ValueError(
            "Unexpected M5 ID format."
        )

    df["item_id"] = (
        parts[0] + "_" + parts[1] + "_" + parts[2]
    )

    df["dept_id"] = (
        parts[0] + "_" + parts[1]
    )

    df["cat_id"] = parts[0]

    df["store_id"] = (
        parts[3] + "_" + parts[4]
    )

    df["state_id"] = parts[3]

    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    df = df.dropna(
        subset=[
            "forecast",
            "item_id",
            "dept_id",
            "cat_id",
            "store_id",
            "state_id"
        ]
    )

    return df


@st.cache_data(show_spinner=False)
def load_metadata():

    if not METADATA_FILE.exists():
        return {}

    with open(
        METADATA_FILE,
        "r",
        encoding="utf-8"
    ) as f:

        return json.load(f)


try:

    forecast = load_forecast()
    metadata = load_metadata()

except Exception as exc:

    st.error(f"Data loading error: {exc}")
    st.stop()


# ============================================================
# 5. FILTER ENGINE V2
# ============================================================

FILTER_OPTIONS = {

    "states": sorted(
        forecast["state_id"].unique().tolist()
    ),

    "stores": sorted(
        forecast["store_id"].unique().tolist()
    ),

    "categories": sorted(
        forecast["cat_id"].unique().tolist()
    ),

    "departments": sorted(
        forecast["dept_id"].unique().tolist()
    )
}

FILTER_KEYS = [
    "states",
    "stores",
    "categories",
    "departments"
]

WIDGET_KEYS = {
    "states": "draft_states",
    "stores": "draft_stores",
    "categories": "draft_categories",
    "departments": "draft_departments"
}

APPLIED_KEY = "shosha_applied_filters"


def default_filters():

    return {
        key: list(FILTER_OPTIONS[key])
        for key in FILTER_KEYS
    }


def initialize_filter_state():

    if APPLIED_KEY not in st.session_state:

        st.session_state[APPLIED_KEY] = default_filters()

    applied = st.session_state[APPLIED_KEY]

    for key in FILTER_KEYS:

        widget_key = WIDGET_KEYS[key]

        if widget_key not in st.session_state:

            st.session_state[widget_key] = list(
                applied.get(key, FILTER_OPTIONS[key])
            )


def reset_filter_state():

    st.session_state[APPLIED_KEY] = default_filters()

    for key in FILTER_KEYS:

        st.session_state[WIDGET_KEYS[key]] = list(
            FILTER_OPTIONS[key]
        )


initialize_filter_state()


# ============================================================
# 6. SIDEBAR BRAND
# ============================================================

st.sidebar.markdown(
    f"""
    <div class="brand-box">
      <img src="{logo_uri}">
      <div>
        <div class="brand-name">SHOSHA ANALYTICS</div>
        <div class="brand-sub">
          DATA SCIENCE · AI · BUSINESS INTELLIGENCE
        </div>
      </div>
    </div>
    """,
    unsafe_allow_html=True
)

st.sidebar.caption("M5 RETAIL INTELLIGENCE")

st.sidebar.markdown("### PLATFORM NAVIGATION")

page = st.sidebar.radio(
    "Navigate",
    [
        "Executive Command Center",
        "Forecast Studio",
        "Category Intelligence",
        "Store & State Intelligence",
        "Product Intelligence",
        "Product Deep Dive",
        "Demand Anomaly Detection",
        "Smart Inventory Intelligence",
        "AI Business Insights",
        "Model & Methodology"
    ],
    label_visibility="collapsed"
)


# ============================================================
# 7. FILTER CONTROL PANEL
# ============================================================

st.sidebar.divider()

st.sidebar.markdown("### FILTER CONTROL")

st.sidebar.caption(
    "Choose your analysis scope. "
    "Leave a filter empty to include all values."
)

# Reset is outside the form.
if st.sidebar.button(
    "↺ RESET ALL FILTERS",
    use_container_width=True,
    key="reset_filters_button"
):

    reset_filter_state()
    st.rerun()


# All filters are independent.
# No cascading options and no automatic filtering.

with st.sidebar.form(
    "shosha_filter_form",
    border=True
):

    st.markdown("#### 01 · Geographic Scope")

    st.multiselect(
        "State",
        options=FILTER_OPTIONS["states"],
        key=WIDGET_KEYS["states"],
        help="Select one or more states. Empty means all states."
    )

    st.multiselect(
        "Store",
        options=FILTER_OPTIONS["stores"],
        key=WIDGET_KEYS["stores"],
        help="Select one or more stores independently."
    )

    st.markdown("#### 02 · Product Scope")

    st.multiselect(
        "Category",
        options=FILTER_OPTIONS["categories"],
        key=WIDGET_KEYS["categories"],
        help="Select one or more categories."
    )

    st.multiselect(
        "Department",
        options=FILTER_OPTIONS["departments"],
        key=WIDGET_KEYS["departments"],
        help="Select one or more departments."
    )

    apply_filters = st.form_submit_button(
        "✓ APPLY FILTERS",
        type="primary",
        use_container_width=True
    )

    if apply_filters:

        new_filters = {}

        for key in FILTER_KEYS:

            selected = st.session_state[
                WIDGET_KEYS[key]
            ]

            # Empty means ALL.
            new_filters[key] = (
                list(selected)
                if selected
                else list(FILTER_OPTIONS[key])
            )

        st.session_state[APPLIED_KEY] = new_filters


# ============================================================
# 8. APPLY FILTERS TO DATA
# ============================================================

applied = st.session_state[APPLIED_KEY]

filtered = forecast.loc[

    forecast["state_id"].isin(applied["states"])

    & forecast["store_id"].isin(applied["stores"])

    & forecast["cat_id"].isin(applied["categories"])

    & forecast["dept_id"].isin(applied["departments"])

].copy()


# ============================================================
# 9. FILTER SUMMARY
# ============================================================

st.sidebar.divider()

st.sidebar.markdown("#### ACTIVE FILTER SUMMARY")

filter_labels = {
    "states": "States",
    "stores": "Stores",
    "categories": "Categories",
    "departments": "Departments"
}

for key in FILTER_KEYS:

    selected_count = len(applied[key])
    total_count = len(FILTER_OPTIONS[key])

    st.sidebar.caption(
        f"{filter_labels[key]}: "
        f"{selected_count} / {total_count}"
    )


if not filtered.empty:

    st.sidebar.markdown(
        f"""
        <div style="
            background:#17263C;
            border:1px solid #31516C;
            border-radius:12px;
            padding:12px;
            margin-top:10px;
        ">
          <div style="
            font-size:10px;
            color:#91A4BA;
          ">
            FILTERED OBSERVATIONS
          </div>

          <div style="
            font-size:23px;
            font-weight:800;
            color:#38BDF8;
            margin-top:5px;
          ">
            {len(filtered):,}
          </div>

          <div style="
            font-size:10px;
            color:#91A4BA;
          ">
            {filtered['id'].nunique():,} item-store series
          </div>
        </div>
        """,
        unsafe_allow_html=True
    )


st.sidebar.caption("Forecast Origin: d_1941")
st.sidebar.caption("Forecast Horizon: 28 Days")

st.sidebar.markdown(
    """
    <div class="developer">
      <small>DEVELOPED BY</small>
      <strong>IBRAHIM MOHAMED SHOSHA</strong>
      <small>Data Analyst · AI & Machine Learning</small>
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 10. EMPTY FILTER PROTECTION
# ============================================================

if filtered.empty:

    st.error(
        "No records match the selected combination."
    )

    st.info(
        "Try selecting different values or press "
        "RESET ALL FILTERS."
    )

    st.stop()


# ============================================================
# 11. COMMON BUSINESS CALCULATIONS
# ============================================================

total = filtered["forecast"].sum()

series_count = filtered["id"].nunique()

day_count = filtered["d"].nunique()

average_daily = (
    total / day_count
    if day_count > 0
    else 0
)

daily = (
    filtered.groupby(
        ["day_num", "d"],
        as_index=False
    )["forecast"]
    .sum()
    .sort_values("day_num")
)

category = (
    filtered.groupby(
        "cat_id",
        as_index=False
    )["forecast"]
    .sum()
    .sort_values(
        "forecast",
        ascending=False
    )
)

store = (
    filtered.groupby(
        "store_id",
        as_index=False
    )["forecast"]
    .sum()
    .sort_values(
        "forecast",
        ascending=False
    )
)

state = (
    filtered.groupby(
        "state_id",
        as_index=False
    )["forecast"]
    .sum()
    .sort_values(
        "forecast",
        ascending=False
    )
)

department = (
    filtered.groupby(
        "dept_id",
        as_index=False
    )["forecast"]
    .sum()
    .sort_values(
        "forecast",
        ascending=False
    )
)

products = (
    filtered.groupby(
        ["item_id", "dept_id", "cat_id"],
        as_index=False
    )["forecast"]
    .sum()
    .sort_values(
        "forecast",
        ascending=False
    )
)


# ============================================================
# 12. REUSABLE COMPONENTS
# ============================================================

def header(title, subtitle):

    st.markdown(
        f"""
        <div class="hero">

          <div class="hero-kicker">
            SHOSHA ANALYTICS / M5 PLATFORM
          </div>

          <h1>{title}</h1>

          <p>{subtitle}</p>

        </div>
        """,
        unsafe_allow_html=True
    )


def metric_card(label, value):

    st.markdown(
        f"""
        <div class="kpi">

          <div class="kpi-label">
            {label}
          </div>

          <div class="kpi-value">
            {value}
          </div>

          <div class="kpi-note">
            LIVE FILTERED VIEW
          </div>

        </div>
        """,
        unsafe_allow_html=True
    )


def show_kpis():

    columns = st.columns(4)

    values = [
        ("FORECAST UNITS", f"{total:,.0f}"),
        ("AVERAGE / DAY", f"{average_daily:,.0f}"),
        ("ITEM-STORE SERIES", f"{series_count:,}"),
        ("FORECAST DAYS", str(day_count))
    ]

    for col, (label, value) in zip(columns, values):

        with col:
            metric_card(label, value)


def style_chart(fig, height=420):

    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="Inter",
            color="#DCE8F5"
        ),
        margin=dict(
            l=20,
            r=20,
            t=60,
            b=25
        )
    )

    return fig


# ============================================================
# 13. EXECUTIVE COMMAND CENTER
# ============================================================

if page == "Executive Command Center":

    st.markdown('<div class="home-brand-panel">', unsafe_allow_html=True)
    if FULL_LOGO_FILE.exists():
        logo_col_left, logo_col_center, logo_col_right = st.columns([1, 2.2, 1])
        with logo_col_center:
            st.image(str(FULL_LOGO_FILE), use_container_width=True)
    else:
        st.markdown(
            "<div style='text-align:center;padding:30px 10px;color:#EAF7FA;'>"
            "<div style='font-size:34px;font-weight:800;letter-spacing:5px;'>SHOSHA ANALYTICS</div>"
            "<div style='color:#55D6E2;letter-spacing:2px;'>SMARTER INSIGHTS. STRONGER DECISIONS.</div></div>",
            unsafe_allow_html=True
        )
    st.markdown('<div class="home-brand-caption">M5 RETAIL INTELLIGENCE PLATFORM</div></div>', unsafe_allow_html=True)

    header(
        "Retail Intelligence Command Center",
        "A unified view of demand forecasts, retail performance "
        "and product intelligence."
    )

    show_kpis()

    st.markdown(
        '<div class="section-head">Demand Forecast Trajectory</div>',
        unsafe_allow_html=True
    )

    fig = px.area(
        daily,
        x="d",
        y="forecast",
        markers=True,
        title="28-Day Forecast Outlook"
    )

    fig.update_traces(
        line_color="#38BDF8",
        fillcolor="rgba(56,189,248,0.17)"
    )

    style_chart(fig, 420)

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    left, right = st.columns(2)

    with left:

        fig = px.pie(
            category,
            names="cat_id",
            values="forecast",
            hole=.66,
            title="Forecast Contribution by Category",
            color_discrete_sequence=[
                "#38BDF8",
                "#8B5CF6",
                "#F59E0B"
            ]
        )

        style_chart(fig, 390)

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with right:

        fig = px.bar(
            store.sort_values("forecast"),
            x="forecast",
            y="store_id",
            orientation="h",
            text_auto=",.3s",
            title="Store Performance Ranking",
            color="forecast",
            color_continuous_scale=[
                "#263B55",
                "#38BDF8"
            ]
        )

        style_chart(fig, 390)

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.markdown("#### Top Departments")

    fig = px.bar(
        department.sort_values("forecast"),
        x="forecast",
        y="dept_id",
        orientation="h",
        text_auto=",.3s",
        color="forecast",
        color_continuous_scale=[
            "#263B55",
            "#8B5CF6"
        ]
    )

    style_chart(fig, 400)

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# ============================================================
# 14. FORECAST STUDIO
# ============================================================

elif page == "Forecast Studio":

    header(
        "Forecast Studio",
        "Explore the 28-day demand forecast through interactive animation."
    )

    show_kpis()

    daily_category = (
        filtered.groupby(
            ["day_num", "d", "cat_id"],
            as_index=False
        )["forecast"]
        .sum()
        .sort_values("day_num")
    )

    max_value = daily_category["forecast"].max()

    fig = px.bar(
        daily_category,
        x="cat_id",
        y="forecast",
        color="cat_id",
        animation_frame="d",
        animation_group="cat_id",
        range_y=[
            0,
            max_value * 1.2
        ],
        text_auto=",.3s",
        title="Daily Demand Animation",
        color_discrete_sequence=[
            "#38BDF8",
            "#8B5CF6",
            "#F59E0B"
        ]
    )

    fig.update_layout(
        xaxis_title="Category",
        yaxis_title="Forecast Units",
        showlegend=False,
        sliders=[{
            "currentvalue": {
                "prefix": "Forecast Day: "
            }
        }]
    )

    style_chart(fig, 570)

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.markdown("#### Category Trends")

    line = px.line(
        daily_category,
        x="day_num",
        y="forecast",
        color="cat_id",
        markers=True,
        hover_data=["d"],
        color_discrete_sequence=[
            "#38BDF8",
            "#8B5CF6",
            "#F59E0B"
        ]
    )

    style_chart(line, 420)

    st.plotly_chart(
        line,
        use_container_width=True
    )

    st.markdown("#### Forecast Day Explorer")

    days = sorted(
        filtered["day_num"].unique().tolist()
    )

    selected_day = st.slider(
        "Select Forecast Day",
        min_value=int(min(days)),
        max_value=int(max(days)),
        value=int(min(days))
    )

    selected_day_data = filtered[
        filtered["day_num"] == selected_day
    ]

    st.metric(
        f"Forecast for d_{selected_day}",
        f"{selected_day_data['forecast'].sum():,.2f}"
    )

    day_category = (
        selected_day_data.groupby(
            "cat_id",
            as_index=False
        )["forecast"]
        .sum()
    )

    st.dataframe(
        day_category,
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# 15. CATEGORY INTELLIGENCE
# ============================================================

elif page == "Category Intelligence":

    header(
        "Category Intelligence",
        "Understand demand concentration and department contribution."
    )

    show_kpis()

    fig = px.bar(
        category,
        x="cat_id",
        y="forecast",
        text_auto=",.0f",
        color="cat_id",
        title="Forecast by Category",
        color_discrete_sequence=[
            "#38BDF8",
            "#8B5CF6",
            "#F59E0B"
        ]
    )

    style_chart(fig, 430)

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    fig = px.bar(
        department.sort_values("forecast"),
        x="forecast",
        y="dept_id",
        orientation="h",
        text_auto=",.0f",
        title="Department Contribution",
        color="forecast",
        color_continuous_scale=[
            "#263B55",
            "#38BDF8"
        ]
    )

    style_chart(fig, 480)

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    table = category.copy()

    table["Share (%)"] = (
        table["forecast"] / total * 100
    ).round(2)

    st.dataframe(
        table.rename(
            columns={
                "cat_id": "Category",
                "forecast": "Forecast Units"
            }
        ),
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# 16. STORE & STATE INTELLIGENCE
# ============================================================

elif page == "Store & State Intelligence":

    header(
        "Store & State Intelligence",
        "Compare forecast demand across the retail network."
    )

    show_kpis()

    left, right = st.columns(2)

    with left:

        fig = px.bar(
            state,
            x="state_id",
            y="forecast",
            text_auto=",.0f",
            color="state_id",
            title="Forecast by State"
        )

        style_chart(fig, 420)

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with right:

        fig = px.bar(
            store.sort_values("forecast"),
            x="forecast",
            y="store_id",
            orientation="h",
            text_auto=",.0f",
            title="Forecast by Store",
            color="forecast",
            color_continuous_scale=[
                "#263B55",
                "#38BDF8"
            ]
        )

        style_chart(fig, 420)

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    store_table = store.copy()

    store_table["Share (%)"] = (
        store_table["forecast"] / total * 100
    ).round(2)

    st.dataframe(
        store_table.rename(
            columns={
                "store_id": "Store",
                "forecast": "Forecast Units"
            }
        ),
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# 17. PRODUCT INTELLIGENCE
# ============================================================

elif page == "Product Intelligence":

    header(
        "Product Intelligence",
        "Identify high-demand products and understand forecast contribution."
    )

    show_kpis()

    top_n = st.slider(
        "Products to display",
        min_value=5,
        max_value=30,
        value=15
    )

    top_products = (
        products.head(top_n)
        .sort_values("forecast")
    )

    fig = px.bar(
        top_products,
        x="forecast",
        y="item_id",
        orientation="h",
        color="cat_id",
        text_auto=",.0f",
        title=f"Top {top_n} Products"
    )

    style_chart(
        fig,
        max(470, top_n * 30)
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    table = products.copy()

    table["Share (%)"] = (
        table["forecast"] / total * 100
    ).round(3)

    st.dataframe(
        table.head(100).rename(
            columns={
                "item_id": "Product",
                "dept_id": "Department",
                "cat_id": "Category",
                "forecast": "Forecast Units"
            }
        ),
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "⬇ Download Filtered Product Data",
        data=table.to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name="shosha_analytics_product_forecast.csv",
        mime="text/csv"
    )


# ============================================================
# 18. MODEL & METHODOLOGY
# ============================================================


# ============================================================
# SMART INVENTORY INTELLIGENCE
# Forecast-based planning scenario — not actual stock data.
# ============================================================


# ============================================================
# PRODUCT DEEP DIVE INTELLIGENCE
# Product-level analysis using the existing production forecast.
# No model inference, retraining, or forecast modification.
# ============================================================

elif page == "Product Deep Dive":

    header(
        "Product Deep Dive Intelligence",
        "Explore product-level demand, store distribution and category contribution "
        "using the existing 28-day production forecast."
    )

    show_kpis()

    st.markdown(
        '<div class="section-head">Product Selection</div>',
        unsafe_allow_html=True
    )

    product_ids = sorted(filtered["item_id"].dropna().astype(str).unique().tolist())

    search_col, select_col = st.columns([1, 2])

    with search_col:
        product_search = st.text_input(
            "Search Product ID",
            placeholder="e.g. FOODS_1_001",
            key="deep_dive_product_search"
        )

    matching_products = [
        product_id for product_id in product_ids
        if product_search.strip().lower() in product_id.lower()
    ] if product_search.strip() else product_ids

    if not matching_products:
        st.warning(
            "No products match this search within the currently applied filters. "
            "Clear the search or adjust the global filters."
        )
    else:
        with select_col:
            selected_product = st.selectbox(
                "Select Product",
                options=matching_products,
                key="deep_dive_selected_product"
            )

        product_detail = filtered.loc[
            filtered["item_id"].astype(str) == selected_product
        ].copy()

        product_daily = (
            product_detail.groupby(
                ["day_num", "d"],
                as_index=False
            )["forecast"]
            .sum()
            .sort_values("day_num")
        )

        product_stores = (
            product_detail.groupby(
                "store_id",
                as_index=False
            )["forecast"]
            .sum()
            .sort_values("forecast", ascending=False)
        )

        product_total = float(product_detail["forecast"].sum())
        product_store_count = int(product_detail["store_id"].nunique())
        product_category = str(product_detail["cat_id"].iloc[0])
        product_department = str(product_detail["dept_id"].iloc[0])

        category_total = float(
            filtered.loc[
                filtered["cat_id"].astype(str) == product_category,
                "forecast"
            ].sum()
        )
        category_share = (
            product_total / category_total * 100
            if category_total > 0 else 0.0
        )

        ranked_products = products.reset_index(drop=True)
        product_rank_rows = ranked_products.index[
            ranked_products["item_id"].astype(str) == selected_product
        ].tolist()
        product_rank = product_rank_rows[0] + 1 if product_rank_rows else None

        st.markdown(
            '<div class="section-head">Product Performance Overview</div>',
            unsafe_allow_html=True
        )

        info_col1, info_col2, info_col3 = st.columns(3)
        with info_col1:
            st.markdown(
                f'<div class="kpi"><div class="kpi-label">CATEGORY</div>'
                f'<div class="kpi-value" style="font-size:21px">{product_category}</div>'
                f'<div class="kpi-note">PRODUCT CLASSIFICATION</div></div>',
                unsafe_allow_html=True
            )
        with info_col2:
            st.markdown(
                f'<div class="kpi"><div class="kpi-label">DEPARTMENT</div>'
                f'<div class="kpi-value" style="font-size:21px">{product_department}</div>'
                f'<div class="kpi-note">PRODUCT CLASSIFICATION</div></div>',
                unsafe_allow_html=True
            )
        with info_col3:
            rank_label = f"#{product_rank:,}" if product_rank is not None else "N/A"
            st.markdown(
                f'<div class="kpi"><div class="kpi-label">FORECAST RANK</div>'
                f'<div class="kpi-value">{rank_label}</div>'
                f'<div class="kpi-note">WITHIN CURRENT FILTER SCOPE</div></div>',
                unsafe_allow_html=True
            )

        kpi_cols = st.columns(4)
        kpi_values = [
            ("28-DAY PRODUCT FORECAST", f"{product_total:,.1f}"),
            ("ACTIVE STORES", f"{product_store_count:,}"),
            ("CATEGORY CONTRIBUTION", f"{category_share:.2f}%"),
            ("AVERAGE DAILY FORECAST", f"{product_daily['forecast'].mean():,.2f}")
        ]
        for col, (label, value) in zip(kpi_cols, kpi_values):
            with col:
                metric_card(label, value)

        st.markdown(
            '<div class="section-head">Daily Product Demand</div>',
            unsafe_allow_html=True
        )

        daily_fig = px.line(
            product_daily,
            x="d",
            y="forecast",
            markers=True,
            title=f"{selected_product} — Daily Forecast",
            labels={
                "d": "Forecast Day",
                "forecast": "Forecast Units"
            }
        )
        daily_fig.update_traces(
            line_color="#38D5E8",
            marker_color="#8B5CF6",
            line_width=3
        )
        daily_fig.update_xaxes(
            tickangle=-35,
            nticks=10,
            automargin=True
        )
        style_chart(daily_fig, 420)
        st.plotly_chart(daily_fig, use_container_width=True)

        left, right = st.columns([1.15, 1])

        with left:
            st.markdown("#### Store Demand Distribution")
            top_store_data = product_stores.head(10).sort_values("forecast")
            store_fig = px.bar(
                top_store_data,
                x="forecast",
                y="store_id",
                orientation="h",
                text_auto=",.1f",
                title="Top 10 Stores by Product Forecast",
                labels={
                    "store_id": "Store",
                    "forecast": "Forecast Units"
                },
                color="forecast",
                color_continuous_scale=["#263B55", "#38D5E8"]
            )
            style_chart(store_fig, 430)
            st.plotly_chart(store_fig, use_container_width=True)

        with right:
            st.markdown("#### Product Contribution")
            contribution_fig = go.Figure(
                data=[go.Pie(
                    labels=["Selected product", "Other products in category"],
                    values=[
                        product_total,
                        max(category_total - product_total, 0)
                    ],
                    hole=0.68,
                    marker=dict(
                        colors=["#38D5E8", "#263B55"],
                        line=dict(color="#061827", width=2)
                    ),
                    textinfo="percent",
                    hovertemplate="%{label}<br>%{value:,.1f} units<extra></extra>"
                )]
            )
            contribution_fig.update_layout(
                title=f"Share of {product_category}",
                showlegend=True
            )
            style_chart(contribution_fig, 430)
            st.plotly_chart(contribution_fig, use_container_width=True)

        st.markdown(
            '<div class="section-head">Store-Level Product Breakdown</div>',
            unsafe_allow_html=True
        )

        store_table = product_stores.copy()
        store_table["Share of Product (%)"] = (
            store_table["forecast"] / product_total * 100
            if product_total > 0 else 0
        )
        store_table["Share of Product (%)"] = store_table[
            "Share of Product (%)"
        ].round(2)

        st.dataframe(
            store_table.rename(
                columns={
                    "store_id": "Store",
                    "forecast": "28-Day Forecast Units"
                }
            ),
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "⬇ Download Product Deep Dive Data",
            data=product_detail[
                ["id", "item_id", "dept_id", "cat_id", "store_id",
                 "state_id", "day_num", "d", "forecast"]
            ].sort_values(["store_id", "day_num"]).to_csv(
                index=False
            ).encode("utf-8-sig"),
            file_name=f"shosha_product_deep_dive_{selected_product}.csv",
            mime="text/csv",
            key="download_product_deep_dive"
        )

        st.caption(
            "Interpretation boundary: all metrics and charts are derived from the "
            "existing 28-day production forecast and the currently applied filters. "
            "They represent forecast demand, not actual sales, revenue, profit or inventory."
        )




# ============================================================
# DEMAND ANOMALY DETECTION
# Transparent IQR-based screening of the existing forecast.
# This is descriptive anomaly screening, not a new ML model.
# ============================================================

elif page == "Demand Anomaly Detection":

    header(
        "Demand Anomaly Detection",
        "Identify unusually high or low daily forecasts across product-store "
        "series using a transparent statistical screening rule."
    )

    show_kpis()

    st.info(
        "This page screens the existing 28-day production forecast for unusual "
        "daily values. It does not retrain the model, change forecasts, or prove "
        "that an anomaly will occur in actual sales."
    )

    st.markdown(
        '<div class="section-head">Detection Settings</div>',
        unsafe_allow_html=True
    )

    setting_col1, setting_col2, setting_col3 = st.columns(3)

    with setting_col1:
        sensitivity = st.selectbox(
            "Detection Sensitivity",
            options=[1.5, 2.0, 3.0],
            index=0,
            format_func=lambda value: {
                1.5: "Standard (1.5 × IQR)",
                2.0: "Moderate (2.0 × IQR)",
                3.0: "Strict (3.0 × IQR)"
            }[value],
            key="anomaly_sensitivity"
        )

    with setting_col2:
        anomaly_direction = st.selectbox(
            "Anomaly Direction",
            options=["Both", "High Demand", "Low Demand"],
            key="anomaly_direction"
        )

    with setting_col3:
        anomaly_top_n = st.selectbox(
            "Rows to Display",
            options=[10, 20, 50, 100],
            index=1,
            key="anomaly_top_n"
        )

    # Calculate product-store-specific quartiles from the existing
    # 28-day forecast. No values are generated or overwritten.
    bounds = (
        filtered.groupby("id")["forecast"]
        .quantile([0.25, 0.75])
        .unstack()
        .rename(columns={0.25: "q1", 0.75: "q3"})
    )
    bounds["iqr"] = bounds["q3"] - bounds["q1"]

    anomaly_data = filtered.merge(
        bounds,
        left_on="id",
        right_index=True,
        how="left",
        validate="many_to_one"
    )

    # A small adaptive floor allows isolated spikes to be identified
    # even when the middle 50% of a series has IQR == 0.
    anomaly_data["threshold_epsilon"] = (
        anomaly_data["q3"].abs() * 0.05
    ).clip(lower=1e-9)

    anomaly_data["lower_fence"] = (
        anomaly_data["q1"] - sensitivity * anomaly_data["iqr"]
    ).clip(lower=0)

    anomaly_data["upper_fence"] = (
        anomaly_data["q3"]
        + sensitivity * anomaly_data["iqr"]
        + anomaly_data["threshold_epsilon"]
    )

    anomaly_data["anomaly_type"] = np.select(
        [
            anomaly_data["forecast"] > anomaly_data["upper_fence"],
            (
                (anomaly_data["forecast"] < anomaly_data["lower_fence"])
                & (anomaly_data["q1"] > 0)
            )
        ],
        ["High Demand", "Low Demand"],
        default="Normal"
    )

    anomalies = anomaly_data.loc[
        anomaly_data["anomaly_type"] != "Normal"
    ].copy()

    if anomaly_direction != "Both":
        anomalies = anomalies.loc[
            anomalies["anomaly_type"] == anomaly_direction
        ].copy()

    high_count = int((anomalies["anomaly_type"] == "High Demand").sum())
    low_count = int((anomalies["anomaly_type"] == "Low Demand").sum())
    affected_series = int(anomalies["id"].nunique())
    anomaly_rate = (
        len(anomalies) / len(anomaly_data) * 100
        if len(anomaly_data) else 0.0
    )

    st.markdown(
        '<div class="section-head">Detection Summary</div>',
        unsafe_allow_html=True
    )

    anomaly_kpis = st.columns(4)
    anomaly_kpi_values = [
        ("FLAGGED FORECAST DAYS", f"{len(anomalies):,}"),
        ("AFFECTED PRODUCT-STORE SERIES", f"{affected_series:,}"),
        ("HIGH-DEMAND FLAGS", f"{high_count:,}"),
        ("LOW-DEMAND FLAGS", f"{low_count:,}")
    ]
    for col, (label, value) in zip(anomaly_kpis, anomaly_kpi_values):
        with col:
            metric_card(label, value)

    st.caption(
        f"Flagged share of the filtered forecast: {anomaly_rate:.2f}% "
        f"({len(anomalies):,} of {len(anomaly_data):,} series-day observations)."
    )

    if anomalies.empty:
        st.success(
            "No observations were flagged with the current filters and "
            "detection settings. Try a less strict sensitivity or review "
            "another product, store, category or state."
        )
    else:
        # Rank observations by distance beyond the relevant statistical fence.
        anomalies["deviation_from_fence"] = np.where(
            anomalies["anomaly_type"] == "High Demand",
            anomalies["forecast"] - anomalies["upper_fence"],
            anomalies["lower_fence"] - anomalies["forecast"]
        )

        anomalies = anomalies.sort_values(
            "deviation_from_fence",
            ascending=False
        )

        st.markdown(
            '<div class="section-head">Flagged Forecast Observations</div>',
            unsafe_allow_html=True
        )

        display_cols = [
            "item_id", "store_id", "state_id", "cat_id",
            "d", "forecast", "anomaly_type", "lower_fence",
            "upper_fence", "deviation_from_fence"
        ]

        display_table = anomalies[display_cols].head(anomaly_top_n).rename(
            columns={
                "item_id": "Product",
                "store_id": "Store",
                "state_id": "State",
                "cat_id": "Category",
                "d": "Forecast Day",
                "forecast": "Forecast Units",
                "anomaly_type": "Flag",
                "lower_fence": "Lower Fence",
                "upper_fence": "Upper Fence",
                "deviation_from_fence": "Deviation"
            }
        )

        st.dataframe(
            display_table,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "⬇ Download Anomaly Detection Results",
            data=anomalies[display_cols].to_csv(
                index=False
            ).encode("utf-8-sig"),
            file_name="shosha_demand_anomaly_detection.csv",
            mime="text/csv",
            key="download_demand_anomalies"
        )

        st.markdown(
            '<div class="section-head">Inspect an Affected Product-Store Series</div>',
            unsafe_allow_html=True
        )

        affected_options = (
            anomalies[["id", "item_id", "store_id"]]
            .drop_duplicates()
            .sort_values(["item_id", "store_id"])
        )
        affected_options["display"] = (
            affected_options["item_id"].astype(str)
            + "  |  "
            + affected_options["store_id"].astype(str)
        )

        selected_anomaly_series = st.selectbox(
            "Select affected product and store",
            options=affected_options["display"].tolist(),
            key="selected_anomaly_series"
        )

        selected_anomaly_id = affected_options.loc[
            affected_options["display"] == selected_anomaly_series,
            "id"
        ].iloc[0]

        series_view = anomaly_data.loc[
            anomaly_data["id"] == selected_anomaly_id
        ].sort_values("day_num").copy()

        series_flags = series_view.loc[
            series_view["anomaly_type"] != "Normal"
        ]

        series_fig = go.Figure()

        series_fig.add_trace(
            go.Scatter(
                x=series_view["d"],
                y=series_view["forecast"],
                mode="lines+markers",
                name="Daily forecast",
                line=dict(color="#38D5E8", width=2.5),
                marker=dict(size=6)
            )
        )

        series_fig.add_trace(
            go.Scatter(
                x=series_view["d"],
                y=series_view["upper_fence"],
                mode="lines",
                name="Upper fence",
                line=dict(color="#F59E0B", width=1.5, dash="dash")
            )
        )

        series_fig.add_trace(
            go.Scatter(
                x=series_view["d"],
                y=series_view["lower_fence"],
                mode="lines",
                name="Lower fence",
                line=dict(color="#8B5CF6", width=1.5, dash="dash")
            )
        )

        if not series_flags.empty:
            series_fig.add_trace(
                go.Scatter(
                    x=series_flags["d"],
                    y=series_flags["forecast"],
                    mode="markers",
                    name="Flagged observations",
                    marker=dict(
                        color="#F87171",
                        size=12,
                        symbol="diamond",
                        line=dict(color="#FFFFFF", width=1)
                    )
                )
            )

        series_fig.update_layout(
            title=f"Forecast and IQR Fences — {selected_anomaly_series}",
            xaxis_title="Forecast Day",
            yaxis_title="Forecast Units",
            legend_title="Series"
        )
        series_fig.update_xaxes(tickangle=-35, nticks=10, automargin=True)
        style_chart(series_fig, 440)
        st.plotly_chart(series_fig, use_container_width=True)

    st.caption(
        "Methodology: per product-store series, the interquartile range (IQR) "
        "is calculated across the selected forecast horizon. Values outside "
        "the configurable IQR fences are flagged for review. These are statistical "
        "screening signals, not confirmed business events or actual-sales anomalies."
    )



elif page == "Smart Inventory Intelligence":

    header(
        "Smart Inventory Intelligence",
        "Translate demand forecasts into practical inventory planning scenarios."
    )

    show_kpis()

    st.markdown(
        '<div class="section-head">Inventory Planning Scenario</div>',
        unsafe_allow_html=True
    )

    st.info(
        "This module uses forecast demand only. "
        "Current stock and supplier lead time are user-entered assumptions. "
        "It does not represent actual inventory records or a validated "
        "statistical safety-stock model."
    )

    # --------------------------------------------------------
    # PRODUCT-STORE SERIES SELECTION
    # --------------------------------------------------------

    series_lookup = (
        filtered[["id", "item_id", "store_id", "cat_id", "dept_id"]]
        .drop_duplicates()
        .sort_values(["item_id", "store_id"])
        .copy()
    )

    series_lookup["display"] = (
        series_lookup["item_id"].astype(str)
        + "  |  "
        + series_lookup["store_id"].astype(str)
    )

    series_options = series_lookup["display"].tolist()

    selected_series_display = st.selectbox(
        "Select Product and Store",
        options=series_options,
        key="inventory_selected_series"
    )

    selected_series_id = series_lookup.loc[
        series_lookup["display"] == selected_series_display,
        "id"
    ].iloc[0]

    series_data = (
        filtered[filtered["id"] == selected_series_id]
        .sort_values("day_num")
        .copy()
    )

    # --------------------------------------------------------
    # USER-ENTERED PLANNING ASSUMPTIONS
    # --------------------------------------------------------

    st.markdown("#### Planning Assumptions")

    input_col1, input_col2, input_col3 = st.columns(3)

    with input_col1:
        on_hand = st.number_input(
            "Current Stock on Hand (units)",
            min_value=0.0,
            value=0.0,
            step=1.0,
            key="inventory_on_hand"
        )

    with input_col2:
        lead_time = st.slider(
            "Supplier Lead Time (days)",
            min_value=1,
            max_value=28,
            value=7,
            key="inventory_lead_time"
        )

    with input_col3:
        buffer_days = st.slider(
            "Planning Buffer (days)",
            min_value=0,
            max_value=14,
            value=3,
            key="inventory_buffer_days"
        )

    # --------------------------------------------------------
    # FORECAST-BASED CALCULATIONS
    # --------------------------------------------------------

    series_data = series_data.reset_index(drop=True)

    available_days = len(series_data)
    planning_days = min(lead_time, available_days)

    lead_demand = float(
        series_data.head(planning_days)["forecast"].sum()
    )

    average_daily_demand = float(
        series_data["forecast"].mean()
    )

    buffer_demand = (
        average_daily_demand * buffer_days
    )

    planning_threshold = (
        lead_demand + buffer_demand
    )

    suggested_replenishment = max(
        0.0,
        planning_threshold - float(on_hand)
    )

    if average_daily_demand > 0:
        estimated_coverage = (
            float(on_hand) / average_daily_demand
        )
    else:
        estimated_coverage = float("inf")

    # --------------------------------------------------------
    # INVENTORY STATUS
    # --------------------------------------------------------

    if on_hand <= lead_demand:
        inventory_status = "HIGH RISK"
        status_color = "#F87171"
        status_message = (
            "Current stock does not cover the forecast demand "
            "during the assumed supplier lead time."
        )

    elif on_hand < planning_threshold:
        inventory_status = "BUFFER ALERT"
        status_color = "#FBBF24"
        status_message = (
            "Stock covers lead-time demand but is below "
            "the selected planning threshold."
        )

    else:
        inventory_status = "COVERED"
        status_color = "#34D399"
        status_message = (
            "Current stock covers the selected lead-time "
            "and planning-buffer scenario."
        )

    # --------------------------------------------------------
    # KPI CARDS
    # --------------------------------------------------------

    st.markdown("#### Inventory Decision Overview")

    k1, k2, k3, k4 = st.columns(4)

    with k1:
        metric_card(
            "LEAD-TIME DEMAND",
            f"{lead_demand:,.1f}"
        )

    with k2:
        metric_card(
            "PLANNING BUFFER",
            f"{buffer_demand:,.1f}"
        )

    with k3:
        metric_card(
            "PLANNING THRESHOLD",
            f"{planning_threshold:,.1f}"
        )

    with k4:
        metric_card(
            "SUGGESTED REPLENISHMENT",
            f"{suggested_replenishment:,.1f}"
        )

    st.markdown(
        f"""
        <div style="
            padding:16px;
            border-radius:14px;
            border:1px solid {status_color};
            background:rgba(23,38,60,.85);
            margin:16px 0;
        ">
          <div style="
              color:{status_color};
              font-size:17px;
              font-weight:800;
          ">
            {inventory_status}
          </div>
          <div style="
              color:#DCE8F5;
              font-size:13px;
              margin-top:6px;
          ">
            {status_message}
          </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # --------------------------------------------------------
    # COVERAGE AND DEMAND PROFILE
    # --------------------------------------------------------

    left, right = st.columns(2)

    with left:

        st.markdown("#### Stock Coverage")

        if np.isfinite(estimated_coverage):

            st.metric(
                "Estimated Coverage",
                f"{estimated_coverage:.1f} days",
                help=(
                    "Calculated as user-entered stock divided by "
                    "the average daily forecast over the 28-day horizon."
                )
            )

        else:

            st.metric(
                "Estimated Coverage",
                "Not available"
            )

        st.caption(
            "Coverage is an estimate based on average forecast demand, "
            "not a guarantee of future availability."
        )

    with right:

        st.markdown("#### Scenario Summary")

        scenario = pd.DataFrame({
            "Planning Component": [
                "Lead-time demand",
                "Planning buffer",
                "Planning threshold",
                "Current stock",
                "Suggested replenishment"
            ],
            "Units": [
                lead_demand,
                buffer_demand,
                planning_threshold,
                float(on_hand),
                suggested_replenishment
            ]
        })

        st.dataframe(
            scenario,
            use_container_width=True,
            hide_index=True
        )

    # --------------------------------------------------------
    # DAILY PRODUCT FORECAST
    # --------------------------------------------------------

    st.markdown("#### Daily Demand Forecast")

    series_data["Planning Segment"] = np.where(
        np.arange(len(series_data)) < planning_days,
        "Lead-time window",
        "Remaining horizon"
    )

    fig = px.bar(
        series_data,
        x="d",
        y="forecast",
        color="Planning Segment",
        color_discrete_map={
            "Lead-time window": "#38BDF8",
            "Remaining horizon": "#8B5CF6"
        },
        title="Selected Product — 28-Day Demand Forecast",
        hover_data=["item_id", "store_id"]
    )

    fig.update_layout(
        xaxis_title="Forecast Day",
        yaxis_title="Forecast Units",
        barmode="stack"
    )

    style_chart(fig, 430)

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # --------------------------------------------------------
    # EXPORT SCENARIO
    # --------------------------------------------------------

    st.markdown("#### Export Planning Scenario")

    export_data = scenario.copy()

    export_data["Product"] = series_data["item_id"].iloc[0]
    export_data["Store"] = series_data["store_id"].iloc[0]
    export_data["Lead_Time_Days"] = lead_time
    export_data["Buffer_Days"] = buffer_days
    export_data["Current_Stock_Input"] = on_hand
    export_data["Status"] = inventory_status

    st.download_button(
        "⬇ Download Inventory Planning Scenario",
        data=export_data.to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name="shosha_inventory_planning_scenario.csv",
        mime="text/csv"
    )

    st.caption(
        "Planning scenario only. Replenishment quantities should be "
        "reviewed against actual stock, open purchase orders, "
        "supplier constraints, minimum order quantities and "
        "business-approved service levels."
    )



# ============================================================
# AI BUSINESS INSIGHTS
# Automated, forecast-driven business intelligence.
# This is transparent rule-based analytics, not an external LLM.
# ============================================================

elif page == "AI Business Insights":

    header(
        "AI Business Insights",
        "Automated business signals and practical recommendations "
        "derived from the selected 28-day demand forecast."
    )

    show_kpis()

    st.info(
        "Insights on this page are generated from the production forecast "
        "using transparent analytical rules. They are not based on actual "
        "future sales, live inventory, or an external generative-AI model."
    )

    # --------------------------------------------------------
    # CORE INSIGHT METRICS
    # --------------------------------------------------------

    insight_daily = (
        filtered.groupby(["day_num", "d"], as_index=False)["forecast"]
        .sum()
        .sort_values("day_num")
    )

    series_totals = (
        filtered.groupby(["id", "item_id", "store_id", "cat_id"], as_index=False)
        ["forecast"].sum()
        .sort_values("forecast", ascending=False)
    )

    zero_share = float((filtered["forecast"] <= 0).mean() * 100)
    positive_series_count = int((series_totals["forecast"] > 0).sum())
    top10_total = float(series_totals.head(10)["forecast"].sum())
    top10_share = (top10_total / total * 100) if total > 0 else 0.0

    top_category = category.iloc[0] if not category.empty else None
    top_store = store.iloc[0] if not store.empty else None
    top_department = department.iloc[0] if not department.empty else None
    top_product = products.iloc[0] if not products.empty else None

    midpoint = max(1, len(insight_daily) // 2)
    first_half_total = float(insight_daily.head(midpoint)["forecast"].sum())
    second_half_total = float(insight_daily.tail(len(insight_daily) - midpoint)["forecast"].sum()) if len(insight_daily) > midpoint else 0.0

    if first_half_total > 0:
        horizon_change = (second_half_total / first_half_total - 1) * 100
    else:
        horizon_change = 0.0

    daily_mean = float(insight_daily["forecast"].mean()) if not insight_daily.empty else 0.0
    daily_std = float(insight_daily["forecast"].std(ddof=0)) if len(insight_daily) > 1 else 0.0
    daily_cv = (daily_std / daily_mean * 100) if daily_mean > 0 else 0.0

    # --------------------------------------------------------
    # EXECUTIVE SIGNALS
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-head">Executive Intelligence Signals</div>',
        unsafe_allow_html=True
    )

    signal_cols = st.columns(4)
    signal_values = [
        ("ZERO-FORECAST OBSERVATIONS", f"{zero_share:.1f}%", "Share of selected series-day rows with zero forecast"),
        ("ACTIVE FORECAST SERIES", f"{positive_series_count:,}", "Product-store series with positive 28-day forecast"),
        ("TOP 10 PRODUCT SHARE", f"{top10_share:.1f}%", "Share of forecast volume from the ten largest product-store series"),
        ("DAILY DEMAND CV", f"{daily_cv:.1f}%", "Daily forecast standard deviation divided by mean")
    ]

    for col, (label, value, note) in zip(signal_cols, signal_values):
        with col:
            metric_card(label, value)
            st.caption(note)

    # --------------------------------------------------------
    # AUTOMATED FINDINGS
    # --------------------------------------------------------

    findings = []

    if top_category is not None:
        category_share = float(top_category["forecast"] / total * 100) if total > 0 else 0
        findings.append(
            ("Category concentration",
             f"{top_category['cat_id']} is the largest category, contributing "
             f"{category_share:.1f}% of the selected forecast volume.",
             "Review replenishment capacity and availability for this category.")
        )

    if top_store is not None:
        store_share = float(top_store["forecast"] / total * 100) if total > 0 else 0
        findings.append(
            ("Leading store",
             f"{top_store['store_id']} has the highest forecast demand, "
             f"representing {store_share:.1f}% of the selected volume.",
             "Prioritize store-level demand review and verify local stock coverage.")
        )

    if top_department is not None:
        findings.append(
            ("Department demand leader",
             f"{top_department['dept_id']} has the largest department forecast "
             f"at {top_department['forecast']:,.1f} units.",
             "Use department-level demand when reviewing labor, shelf capacity, and replenishment plans.")
        )

    if top_product is not None:
        findings.append(
            ("Highest-demand product",
             f"{top_product['item_id']} leads the selected product list with "
             f"{top_product['forecast']:,.1f} forecast units.",
             "Review this product's store distribution and inventory assumptions.")
        )

    if horizon_change > 5:
        findings.append(
            ("Demand outlook",
             f"The second half of the forecast horizon is {horizon_change:.1f}% "
             "higher than the first half.",
             "Consider whether replenishment and operational capacity can support the higher forecast period.")
        )
    elif horizon_change < -5:
        findings.append(
            ("Demand outlook",
             f"The second half of the forecast horizon is {abs(horizon_change):.1f}% "
             "lower than the first half.",
             "Review ordering cadence to avoid relying on a constant-demand assumption.")
        )
    else:
        findings.append(
            ("Demand outlook",
             f"Total forecast demand in the two halves of the horizon is relatively stable "
             f"({horizon_change:+.1f}% change).",
             "A steady planning approach may be suitable, subject to actual stock and supplier constraints.")
        )

    if daily_cv >= 25:
        findings.append(
            ("Daily variability",
             f"Daily forecast variability is relatively high (CV {daily_cv:.1f}%).",
             "Review daily peaks rather than relying only on the 28-day average.")
        )
    else:
        findings.append(
            ("Daily variability",
             f"Daily forecast variability is moderate (CV {daily_cv:.1f}%).",
             "The daily profile appears comparatively stable within this selected scope.")
        )

    if zero_share >= 50:
        findings.append(
            ("Zero-demand signal",
             f"{zero_share:.1f}% of selected series-day rows have a zero forecast.",
             "Do not interpret every zero as product discontinuation; inspect individual product histories and business context.")
        )

    st.markdown(
        '<div class="section-head">Automated Findings & Recommended Actions</div>',
        unsafe_allow_html=True
    )

    for idx, (finding_title, finding_text, action_text) in enumerate(findings, start=1):
        with st.container(border=True):
            st.markdown(f"**{idx:02d} · {finding_title}**")
            st.write(finding_text)
            st.caption(f"Recommended review: {action_text}")

    # --------------------------------------------------------
    # BUSINESS PRIORITY VISUALS
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-head">Business Priority Analysis</div>',
        unsafe_allow_html=True
    )

    left, right = st.columns(2)

    with left:
        if not category.empty:
            fig = px.pie(
                category,
                names="cat_id",
                values="forecast",
                hole=0.62,
                title="Forecast Mix by Category",
                color_discrete_sequence=["#38BDF8", "#8B5CF6", "#F59E0B"]
            )
            style_chart(fig, 390)
            st.plotly_chart(fig, use_container_width=True)

    with right:
        top_store_view = store.head(10).sort_values("forecast")
        if not top_store_view.empty:
            fig = px.bar(
                top_store_view,
                x="forecast",
                y="store_id",
                orientation="h",
                text_auto=",.0f",
                title="Highest-Forecast Stores",
                color="forecast",
                color_continuous_scale=["#263B55", "#38BDF8"]
            )
            style_chart(fig, 390)
            st.plotly_chart(fig, use_container_width=True)

    trend_fig = px.line(
        insight_daily,
        x="d",
        y="forecast",
        markers=True,
        title="Daily Forecast Signal"
    )
    trend_fig.update_traces(line_color="#38BDF8")
    style_chart(trend_fig, 390)
    st.plotly_chart(trend_fig, use_container_width=True)

    # --------------------------------------------------------
    # PRIORITY PRODUCT LIST
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-head">Products for Business Review</div>',
        unsafe_allow_html=True
    )

    priority_count = st.slider(
        "Number of products to include",
        min_value=5,
        max_value=50,
        value=15,
        key="ai_insights_priority_count"
    )

    priority_products = series_totals.head(priority_count).copy()
    if total > 0:
        priority_products["Forecast Share (%)"] = (
            priority_products["forecast"] / total * 100
        ).round(3)

    priority_products = priority_products.rename(
        columns={
            "item_id": "Product",
            "store_id": "Store",
            "cat_id": "Category",
            "forecast": "28-Day Forecast Units"
        }
    )

    st.dataframe(
        priority_products[
            ["Product", "Store", "Category", "28-Day Forecast Units", "Forecast Share (%)"]
        ],
        use_container_width=True,
        hide_index=True
    )

    # --------------------------------------------------------
    # DOWNLOADABLE INSIGHT REPORT
    # --------------------------------------------------------

    report_rows = [
        {"Insight": title, "Finding": detail, "Recommended Action": action}
        for title, detail, action in findings
    ]
    report_df = pd.DataFrame(report_rows)

    st.download_button(
        "⬇ Download AI Business Insights Report",
        data=report_df.to_csv(index=False).encode("utf-8-sig"),
        file_name="shosha_analytics_ai_business_insights.csv",
        mime="text/csv",
        key="download_ai_business_insights"
    )

    st.caption(
        "Interpretation boundary: all findings are descriptive signals from "
        "the selected 28-day model forecast. They do not establish actual sales, "
        "profitability, stockouts, causal drivers, or forecast accuracy."
    )



elif page == "Model & Methodology":

    header(
        "Model & Methodology",
        "Production model configuration, training information and forecast boundaries."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Training Rows",
        f"{metadata.get('training_rows', 0):,}"
    )

    c2.metric(
        "Features",
        metadata.get("feature_count", "N/A")
    )

    c3.metric(
        "Iterations",
        metadata.get("iterations", "N/A")
    )

    c4.metric(
        "Forecast Horizon",
        f"{metadata.get('forecast_horizon', 28)} Days"
    )

    st.markdown("#### Production Model")

    model_info = {
        "Model": metadata.get("model_name"),
        "Training Start": metadata.get("training_start_day"),
        "Training End": metadata.get("training_end_day"),
        "Forecast Origin": metadata.get("forecast_origin"),
        "Training Series": metadata.get("training_series"),
        "Training Days": metadata.get("training_days"),
        "Training Time": metadata.get("training_seconds"),
        "SHA256": metadata.get("sha256")
    }

    st.json(model_info)

    features = metadata.get("features", [])
    categorical = metadata.get("categorical_features", [])

    feature_table = pd.DataFrame({
        "Feature": features,
        "Feature Type": [
            "Categorical"
            if feature in categorical
            else "Numerical"
            for feature in features
        ]
    })

    st.markdown("#### Model Feature Inventory")

    st.dataframe(
        feature_table,
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "The production forecast covers d_1942–d_1969. "
        "Actual sales for this horizon are unavailable "
        "in the current evaluation dataset. "
        "Future accuracy is therefore not claimed."
    )


# ============================================================
# 19. FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    <div style="
        text-align:center;
        padding:14px;
        color:#8297AE;
    ">

      <b style="
        color:#DCEBFA;
        letter-spacing:1.4px;
      ">
        SHOSHA ANALYTICS
      </b>

      <br>

      M5 RETAIL INTELLIGENCE

      <br><br>

      Developed by

      <b style="color:#38BDF8;">
        Ibrahim Mohamed Shosha
      </b>

      <br>

      <span style="font-size:11px;">
        Data Science · AI · Business Intelligence
      </span>

    </div>
    """,
    unsafe_allow_html=True
)

# ============================================================
# END OF APPLICATION
# ============================================================
