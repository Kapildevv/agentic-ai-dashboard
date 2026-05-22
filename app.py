import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
import os
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Amazon E-Commerce Performance Dashboard",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────────────────────────────────────
# DESIGN SYSTEM
# ─────────────────────────────────────────────────────────────────────────────
COLORS = {
    "bg_primary":   "#0a0d1a",
    "bg_card":      "#111827",
    "bg_hover":     "#1a2035",
    "border":       "#1e2d40",
    "orange":       "#ff9900",
    "orange_dark":  "#cc7a00",
    "cyan":         "#00d4ff",
    "green":        "#00e5a0",
    "red":          "#ff4b6e",
    "gold":         "#ffd700",
    "purple":       "#8b5cf6",
    "text":         "#e8eaf6",
    "muted":        "#6b7ba4",
}

PLOTLY_TEMPLATE = "plotly_dark"
CHART_BG = "rgba(0,0,0,0)"
PAPER_BG = "rgba(0,0,0,0)"

CAT_COLORS = [
    "#ff9900","#00d4ff","#00e5a0","#ffd700","#ff4b6e",
    "#8b5cf6","#f97316","#06b6d4","#10b981","#f59e0b"
]

def plotly_base_layout():
    return dict(
        plot_bgcolor=CHART_BG,
        paper_bgcolor=PAPER_BG,
        font=dict(family="Inter, sans-serif", color=COLORS["text"], size=12),
        margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(
            bgcolor="rgba(17,24,39,0.8)",
            bordercolor=COLORS["border"],
            borderwidth=1,
        ),
        xaxis=dict(gridcolor="rgba(255,255,255,0.05)", zerolinecolor="rgba(255,255,255,0.1)"),
        yaxis=dict(gridcolor="rgba(255,255,255,0.05)", zerolinecolor="rgba(255,255,255,0.1)"),
    )

# ─────────────────────────────────────────────────────────────────────────────
# PREMIUM CSS
# ─────────────────────────────────────────────────────────────────────────────
def apply_css():
    st.markdown(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=Space+Grotesk:wght@400;500;600;700&display=swap');

    /* ── Root ───────────────────────────────────── */
    :root {{
        --bg-primary:   {COLORS["bg_primary"]};
        --bg-card:      {COLORS["bg_card"]};
        --border:       {COLORS["border"]};
        --orange:       {COLORS["orange"]};
        --cyan:         {COLORS["cyan"]};
        --green:        {COLORS["green"]};
        --red:          {COLORS["red"]};
        --text:         {COLORS["text"]};
        --muted:        {COLORS["muted"]};
    }}

    html, body, .stApp {{
        background: var(--bg-primary) !important;
        font-family: 'Inter', sans-serif;
        color: var(--text);
    }}

    /* ── Sidebar ─────────────────────────────────── */
    [data-testid="stSidebar"] {{
        background: linear-gradient(180deg, #0d1117 0%, #111827 100%) !important;
        border-right: 1px solid var(--border);
    }}
    [data-testid="stSidebar"] * {{
        font-family: 'Inter', sans-serif !important;
    }}
    .sidebar-brand {{
        text-align: center;
        padding: 16px 0 8px 0;
        border-bottom: 1px solid var(--border);
        margin-bottom: 16px;
    }}
    .sidebar-brand h1 {{
        font-family: 'Space Grotesk', sans-serif;
        font-size: 20px;
        font-weight: 700;
        color: var(--orange);
        margin: 0;
        letter-spacing: -0.5px;
    }}
    .sidebar-brand p {{
        font-size: 11px;
        color: var(--muted);
        margin: 4px 0 0 0;
    }}

    /* ── Page header ─────────────────────────────── */
    .page-header {{
        background: linear-gradient(135deg, rgba(255,153,0,0.08) 0%, rgba(0,212,255,0.05) 100%);
        border: 1px solid rgba(255,153,0,0.15);
        border-radius: 12px;
        padding: 24px 28px;
        margin-bottom: 24px;
    }}
    .page-header h1 {{
        font-family: 'Space Grotesk', sans-serif;
        font-size: 26px;
        font-weight: 700;
        color: #fff;
        margin: 0 0 6px 0;
        letter-spacing: -0.5px;
    }}
    .page-header p {{
        font-size: 13px;
        color: var(--muted);
        margin: 0;
    }}

    /* ── KPI Cards ───────────────────────────────── */
    .kpi-grid {{
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
        gap: 16px;
        margin-bottom: 24px;
    }}
    .kpi-card {{
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 20px;
        position: relative;
        overflow: hidden;
        transition: transform 0.2s, border-color 0.2s;
    }}
    .kpi-card:hover {{
        transform: translateY(-2px);
        border-color: var(--orange);
    }}
    .kpi-card::before {{
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 3px;
        background: var(--accent, var(--orange));
        border-radius: 12px 12px 0 0;
    }}
    .kpi-icon {{
        font-size: 22px;
        margin-bottom: 8px;
    }}
    .kpi-label {{
        font-size: 11px;
        font-weight: 600;
        color: var(--muted);
        text-transform: uppercase;
        letter-spacing: 1.2px;
        margin-bottom: 6px;
    }}
    .kpi-value {{
        font-family: 'Space Grotesk', sans-serif;
        font-size: 26px;
        font-weight: 700;
        color: #fff;
        line-height: 1;
        margin-bottom: 8px;
    }}
    .kpi-delta {{
        font-size: 12px;
        font-weight: 500;
        display: flex;
        align-items: center;
        gap: 4px;
    }}
    .kpi-delta.positive {{ color: var(--green); }}
    .kpi-delta.negative {{ color: var(--red); }}
    .kpi-delta.neutral  {{ color: var(--muted); }}

    /* ── Section label ───────────────────────────── */
    .section-label {{
        font-size: 11px;
        font-weight: 700;
        color: var(--orange);
        text-transform: uppercase;
        letter-spacing: 2px;
        margin: 24px 0 12px 0;
    }}
    .section-title {{
        font-family: 'Space Grotesk', sans-serif;
        font-size: 18px;
        font-weight: 600;
        color: #fff;
        margin: 0 0 16px 0;
    }}

    /* ── Chart cards ─────────────────────────────── */
    .chart-card {{
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 16px;
    }}
    .chart-title {{
        font-size: 14px;
        font-weight: 600;
        color: #fff;
        margin-bottom: 4px;
    }}
    .chart-subtitle {{
        font-size: 12px;
        color: var(--muted);
        margin-bottom: 16px;
    }}

    /* ── Insight boxes ────────────────────────────── */
    .insight-grid {{
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
        gap: 12px;
        margin-bottom: 24px;
    }}
    .insight-card {{
        background: linear-gradient(135deg, rgba(17,24,39,1) 0%, rgba(26,32,53,1) 100%);
        border: 1px solid var(--border);
        border-left: 3px solid var(--accent, var(--cyan));
        border-radius: 10px;
        padding: 16px;
    }}
    .insight-card .ic-label {{
        font-size: 10px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        color: var(--accent, var(--cyan));
        margin-bottom: 6px;
    }}
    .insight-card .ic-text {{
        font-size: 13px;
        color: var(--text);
        line-height: 1.5;
    }}
    .insight-card .ic-value {{
        font-family: 'Space Grotesk', sans-serif;
        font-size: 20px;
        font-weight: 700;
        color: #fff;
        margin-top: 6px;
    }}

    /* ── Segment badges ──────────────────────────── */
    .badge {{
        display: inline-block;
        padding: 3px 10px;
        border-radius: 20px;
        font-size: 11px;
        font-weight: 600;
    }}
    .badge-orange {{ background: rgba(255,153,0,0.15); color: var(--orange); border: 1px solid rgba(255,153,0,0.3); }}
    .badge-cyan   {{ background: rgba(0,212,255,0.12); color: var(--cyan);   border: 1px solid rgba(0,212,255,0.3); }}
    .badge-green  {{ background: rgba(0,229,160,0.12); color: var(--green);  border: 1px solid rgba(0,229,160,0.3); }}
    .badge-red    {{ background: rgba(255,75,110,0.12); color: var(--red);   border: 1px solid rgba(255,75,110,0.3); }}

    /* ── Tables ──────────────────────────────────── */
    .stDataFrame {{ border-radius: 10px; overflow: hidden; }}
    .stDataFrame th {{
        background: #1a2035 !important;
        color: var(--muted) !important;
        font-size: 11px !important;
        text-transform: uppercase;
        letter-spacing: 1px;
    }}

    /* ── Streamlit overrides ──────────────────────── */
    .stSelectbox > div > div,
    .stMultiSelect > div > div {{
        background: var(--bg-card) !important;
        border-color: var(--border) !important;
        color: var(--text) !important;
        border-radius: 8px !important;
    }}
    .stSlider > div > div {{ color: var(--orange) !important; }}
    div[data-baseweb="slider"] div[role="slider"] {{
        background-color: var(--orange) !important;
    }}
    .stButton > button {{
        background: linear-gradient(135deg, var(--orange), var(--orange-dark));
        color: #000;
        font-weight: 700;
        border: none;
        border-radius: 8px;
        padding: 8px 20px;
        transition: all 0.2s;
    }}
    .stButton > button:hover {{
        transform: translateY(-1px);
        box-shadow: 0 4px 16px rgba(255,153,0,0.3);
    }}
    .stTabs [data-baseweb="tab-list"] {{
        background: var(--bg-card);
        border-radius: 10px;
        border: 1px solid var(--border);
        padding: 4px;
    }}
    .stTabs [data-baseweb="tab"] {{
        background: transparent;
        color: var(--muted);
        border-radius: 8px;
        font-size: 13px;
        font-weight: 500;
        border: none;
        padding: 8px 16px;
    }}
    .stTabs [aria-selected="true"] {{
        background: rgba(255,153,0,0.15) !important;
        color: var(--orange) !important;
    }}
    [data-testid="stMetricValue"] {{
        font-family: 'Space Grotesk', sans-serif;
        color: #fff;
    }}
    div.block-container {{ padding-top: 1rem; padding-bottom: 2rem; }}
    hr {{ border-color: var(--border) !important; }}
    </style>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_data():
    data = {}
    files = {
        'orders':       'data/orders.csv',
        'products':     'data/products.csv',
        'customers':    'data/customers.csv',
        'returns':      'data/returns.csv',
        'ad_campaigns': 'data/ad_campaigns.csv',
        'targets':      'data/monthly_targets.csv',
    }
    for key, path in files.items():
        if os.path.exists(path):
            data[key] = pd.read_csv(path)
        else:
            data[key] = pd.DataFrame()

    # ── Orders preprocessing ──────────────────────
    o = data['orders']
    if not o.empty:
        o['Order Date']  = pd.to_datetime(o['Order Date'],  errors='coerce')
        o['Month']       = pd.to_datetime(o['Month'],        errors='coerce')
        o['Year']        = o['Order Date'].dt.year
        o['MonthNum']    = o['Order Date'].dt.month
        o['YearMonth']   = o['Order Date'].dt.to_period('M').astype(str)
        o['DayOfWeek']   = o['Order Date'].dt.day_name()
        o['WeekOfYear']  = o['Order Date'].dt.isocalendar().week.astype(int)
        o['Margin%']     = np.where(o['Net Sales'] > 0, o['Profit'] / o['Net Sales'] * 100, 0)
        o['Discount%']   = o['Discount %'] * 100
        data['orders']   = o

    # ── Returns preprocessing ─────────────────────
    r = data['returns']
    if not r.empty:
        r['Order Date']  = pd.to_datetime(r['Order Date'],  errors='coerce')
        r['Return Date'] = pd.to_datetime(r['Return Date'], errors='coerce')
        r['YearMonth']   = r['Return Date'].dt.to_period('M').astype(str)
        data['returns']  = r

    # ── Ads preprocessing ─────────────────────────
    a = data['ad_campaigns']
    if not a.empty:
        a['Month'] = pd.to_datetime(a['Month'], errors='coerce')
        a['YearMonth'] = a['Month'].dt.to_period('M').astype(str)
        data['ad_campaigns'] = a

    # ── Targets preprocessing ─────────────────────
    t = data['targets']
    if not t.empty:
        t['Month'] = pd.to_datetime(t['Month'], errors='coerce')
        t['YearMonth'] = t['Month'].dt.to_period('M').astype(str)
        data['targets'] = t

    return data

# ─────────────────────────────────────────────────────────────────────────────
# HELPER COMPONENTS
# ─────────────────────────────────────────────────────────────────────────────
def page_header(title, subtitle):
    st.markdown(f"""
    <div class="page-header">
        <h1>{title}</h1>
        <p>{subtitle}</p>
    </div>
    """, unsafe_allow_html=True)

def kpi_card(label, value, icon="", delta=None, positive=True, accent=None):
    accent_color = accent or COLORS["orange"]
    if delta:
        direction = "▲" if positive else "▼"
        cls = "positive" if positive else "negative"
        delta_html = f'<div class="kpi-delta {cls}">{direction} {delta}</div>'
    else:
        delta_html = ""
    return f"""
    <div class="kpi-card" style="--accent:{accent_color}">
        <div class="kpi-icon">{icon}</div>
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        {delta_html}
    </div>
    """

def render_kpis(cards_html):
    """
    Render each KPI card in its own st.markdown() inside a column.
    A single large HTML block causes Streamlit to escape subsequent cards as raw text.
    """
    cards = [c for c in cards_html if c and c.strip()]
    if not cards:
        return
    cols = st.columns(len(cards))
    for col, card_html in zip(cols, cards):
        with col:
            st.markdown(card_html, unsafe_allow_html=True)

def insight_card(label, text, value="", accent=None):
    color = accent or COLORS["cyan"]
    val_html = f'<div class="ic-value">{value}</div>' if value else ""
    return f"""
    <div class="insight-card" style="--accent:{color}">
        <div class="ic-label">{label}</div>
        <div class="ic-text">{text}</div>
        {val_html}
    </div>
    """

def render_insights(cards_html):
    """
    Render each insight card in its own st.markdown() inside a column.
    """
    cards = [c for c in cards_html if c and c.strip()]
    if not cards:
        return
    cols = st.columns(len(cards))
    for col, card_html in zip(cols, cards):
        with col:
            st.markdown(card_html, unsafe_allow_html=True)

def section(label, title=""):
    st.markdown(f'<div class="section-label">{label}</div>', unsafe_allow_html=True)
    if title:
        st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)

def fmt_inr(v):
    """Format as Indian currency shorthand."""
    if v >= 1e7:  return f"₹{v/1e7:.2f}Cr"
    if v >= 1e5:  return f"₹{v/1e5:.2f}L"
    if v >= 1e3:  return f"₹{v/1e3:.1f}K"
    return f"₹{v:,.0f}"

def fmt_num(v):
    if v >= 1e6:  return f"{v/1e6:.2f}M"
    if v >= 1e3:  return f"{v/1e3:.1f}K"
    return f"{v:,.0f}"

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 1 — EXECUTIVE OVERVIEW
# ─────────────────────────────────────────────────────────────────────────────
def page_executive_overview(data):
    o = data['orders']
    r = data['returns']
    a = data['ad_campaigns']
    t = data['targets']

    page_header(
        "📊 Executive Overview",
        "Top-level business performance at a glance — Revenue, Profitability, Orders, and Growth."
    )

    if o.empty:
        st.warning("No orders data found."); return

    # ── Core KPIs ──────────────────────────────────
    total_rev    = o['Net Sales'].sum()
    total_orders = o['Order ID'].nunique()
    aov          = total_rev / total_orders if total_orders else 0
    gross_profit = o['Profit'].sum()
    profit_margin= gross_profit / total_rev * 100 if total_rev else 0
    total_units  = o['Units'].sum()
    total_cust   = o['Customer ID'].nunique()
    cancelled    = (o['Order Status'] == 'Cancelled').sum()
    cancel_rate  = cancelled / total_orders * 100 if total_orders else 0
    total_returns= r['Return ID'].nunique() if not r.empty else 0
    return_rate  = total_returns / total_orders * 100 if total_orders else 0
    avg_discount = o['Discount%'].mean() if 'Discount%' in o.columns else 0
    avg_rating   = o['Customer Rating'].mean() if 'Customer Rating' in o.columns else 0

    render_kpis([
        kpi_card("Total Revenue",     fmt_inr(total_rev),    "💰", accent=COLORS["orange"]),
        kpi_card("Total Orders",      f"{total_orders:,}",   "📦", accent=COLORS["cyan"]),
        kpi_card("Avg Order Value",   fmt_inr(aov),          "🛒", accent=COLORS["gold"]),
        kpi_card("Gross Profit",      fmt_inr(gross_profit), "📈", accent=COLORS["green"]),
        kpi_card("Profit Margin",     f"{profit_margin:.1f}%","🎯", accent=COLORS["green"]),
        kpi_card("Total Customers",   f"{total_cust:,}",     "👥", accent=COLORS["purple"]),
        kpi_card("Return Rate",       f"{return_rate:.1f}%", "↩️", positive=False, accent=COLORS["red"]),
        kpi_card("Avg Rating",        f"{avg_rating:.2f} ⭐", "⭐", accent=COLORS["gold"]),
    ])

    # ── Storytelling Insights ──────────────────────
    section("KEY INSIGHTS", "Automated Business Signals")
    top_cat   = o.groupby('Category')['Net Sales'].sum().idxmax()
    top_region= o.groupby('Region')['Net Sales'].sum().idxmax()
    low_margin= o.groupby('Category')['Profit'].sum().idxmin()
    best_month= o.groupby('YearMonth')['Net Sales'].sum().idxmax()
    top_pay   = o.groupby('Payment Method')['Order ID'].count().idxmax()

    render_insights([
        insight_card("🏆 Top Revenue Driver", f"<b>{top_cat}</b> leads all categories in revenue. Maintain stock and ad investment here.", accent=COLORS["orange"]),
        insight_card("🌏 Best Region",         f"<b>{top_region}</b> region contributes the most to total sales.", accent=COLORS["cyan"]),
        insight_card("⚠️ Low Profit Alert",   f"<b>{low_margin}</b> has the lowest profit contribution — review pricing or costs.", accent=COLORS["red"]),
        insight_card("📅 Peak Revenue Month",  f"Highest sales recorded in <b>{best_month}</b>. Analyze what drove the spike.", accent=COLORS["green"]),
        insight_card("💳 Top Payment Method",  f"<b>{top_pay}</b> is the most popular payment mode among customers.", accent=COLORS["purple"]),
    ])

    # ── Revenue Trend + Orders Trend ──────────────
    section("TRENDS", "Monthly Performance")
    monthly = o.groupby('YearMonth').agg(
        Revenue=('Net Sales','sum'),
        Orders=('Order ID','nunique'),
        Profit=('Profit','sum')
    ).reset_index().sort_values('YearMonth')

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(
        x=monthly['YearMonth'], y=monthly['Revenue'],
        name="Revenue", mode='lines+markers',
        line=dict(color=COLORS["orange"], width=3),
        marker=dict(size=6, color=COLORS["orange"]),
        fill='tozeroy', fillcolor='rgba(255,153,0,0.08)'
    ), secondary_y=False)
    fig.add_trace(go.Bar(
        x=monthly['YearMonth'], y=monthly['Orders'],
        name="Orders", marker_color='rgba(0,212,255,0.3)',
        marker_line_color=COLORS["cyan"], marker_line_width=1
    ), secondary_y=True)
    fig.update_layout(
        title="Revenue vs Order Volume — Monthly Trend",
        **plotly_base_layout(),
        height=360
    )
    fig.update_yaxes(title_text="Revenue (₹)", secondary_y=False, gridcolor="rgba(255,255,255,0.05)")
    fig.update_yaxes(title_text="Order Count",  secondary_y=True,  gridcolor="rgba(255,255,255,0.05)")
    st.plotly_chart(fig, use_container_width=True)

    # ── Category Donut + Region Bar ────────────────
    col1, col2 = st.columns(2)
    with col1:
        cat_rev = o.groupby('Category')['Net Sales'].sum().reset_index()
        fig2 = px.pie(cat_rev, values='Net Sales', names='Category',
                      hole=0.55, title="Revenue by Category",
                      color_discrete_sequence=CAT_COLORS)
        fig2.update_traces(textposition='outside', textinfo='label+percent')
        fig2.update_layout(**plotly_base_layout(), height=360)
        fig2.add_annotation(text="Revenue<br>Mix", x=0.5, y=0.5, showarrow=False,
                            font=dict(size=13, color=COLORS["muted"]))
        st.plotly_chart(fig2, use_container_width=True)

    with col2:
        region_rev = o.groupby('Region')[['Net Sales','Profit']].sum().reset_index()
        fig3 = go.Figure()
        fig3.add_trace(go.Bar(name="Revenue", x=region_rev['Region'], y=region_rev['Net Sales'],
                              marker_color=COLORS["orange"], marker_opacity=0.85))
        fig3.add_trace(go.Bar(name="Profit",  x=region_rev['Region'], y=region_rev['Profit'],
                              marker_color=COLORS["green"]))
        fig3.update_layout(barmode='group', title="Region: Revenue vs Profit",
                           **plotly_base_layout(), height=360)
        st.plotly_chart(fig3, use_container_width=True)

    # ── Revenue vs Target ──────────────────────────
    if not t.empty:
        section("TARGET TRACKING", "Revenue vs Monthly Sales Target")
        tgt_monthly = t.groupby('YearMonth')['Sales Target'].sum().reset_index()
        act_monthly = monthly[['YearMonth','Revenue']]
        merged = tgt_monthly.merge(act_monthly, on='YearMonth', how='inner')
        if not merged.empty:
            merged['Achievement%'] = merged['Revenue'] / merged['Sales Target'] * 100
            merged['Gap'] = merged['Revenue'] - merged['Sales Target']
            fig_t = go.Figure()
            fig_t.add_trace(go.Bar(x=merged['YearMonth'], y=merged['Sales Target'],
                                   name='Target', marker_color='rgba(107,123,164,0.4)',
                                   marker_line_color=COLORS["muted"], marker_line_width=1))
            fig_t.add_trace(go.Scatter(x=merged['YearMonth'], y=merged['Revenue'],
                                       name='Actual', mode='lines+markers',
                                       line=dict(color=COLORS["orange"], width=3),
                                       marker=dict(size=7)))
            fig_t.update_layout(title="Actual Revenue vs Sales Target", height=320,
                                 **plotly_base_layout())
            st.plotly_chart(fig_t, use_container_width=True)

    # ── Payment & Device Split ─────────────────────
    col1, col2, col3 = st.columns(3)
    with col1:
        pay_rev = o.groupby('Payment Method')['Net Sales'].sum().reset_index()
        fig_p = px.bar(pay_rev.sort_values('Net Sales'), x='Net Sales', y='Payment Method',
                       orientation='h', title="Revenue by Payment Method",
                       color='Net Sales', color_continuous_scale='Oranges')
        fig_p.update_layout(**plotly_base_layout(), height=300, showlegend=False)
        st.plotly_chart(fig_p, use_container_width=True)

    with col2:
        dev_cnt = o.groupby('Device')['Order ID'].count().reset_index()
        dev_cnt.columns = ['Device','Orders']
        fig_d = px.pie(dev_cnt, values='Orders', names='Device', title="Orders by Device",
                       hole=0.5, color_discrete_sequence=[COLORS["cyan"], COLORS["orange"], COLORS["purple"]])
        fig_d.update_layout(**plotly_base_layout(), height=300)
        st.plotly_chart(fig_d, use_container_width=True)

    with col3:
        ful_cnt = o.groupby('Fulfillment Type')['Net Sales'].sum().reset_index()
        fig_f = px.pie(ful_cnt, values='Net Sales', names='Fulfillment Type',
                       title="FBA vs Merchant Revenue",
                       hole=0.5, color_discrete_sequence=[COLORS["green"], COLORS["gold"]])
        fig_f.update_layout(**plotly_base_layout(), height=300)
        st.plotly_chart(fig_f, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 2 — SALES PERFORMANCE
# ─────────────────────────────────────────────────────────────────────────────
def page_sales_performance(data, filters):
    o = data['orders']
    page_header("📈 Sales Performance", "Granular revenue breakdown by category, region, channel, and time.")
    if o.empty: st.warning("No data."); return

    f = apply_order_filters(o, filters)

    # KPIs
    kpi_list = [
        kpi_card("Filtered Revenue",  fmt_inr(f['Net Sales'].sum()),   "💰"),
        kpi_card("Filtered Orders",   f"{f['Order ID'].nunique():,}",  "📦", accent=COLORS["cyan"]),
        kpi_card("Avg Order Value",   fmt_inr(f['Net Sales'].sum()/max(f['Order ID'].nunique(),1)), "🛒", accent=COLORS["gold"]),
        kpi_card("Profit",            fmt_inr(f['Profit'].sum()),      "📈", accent=COLORS["green"]),
        kpi_card("Avg Discount",      f"{f['Discount%'].mean():.1f}%", "🏷️", accent=COLORS["purple"]),
    ]
    if 'Customer Rating' in f.columns:
        kpi_list.append(kpi_card("Avg Rating", f"{f['Customer Rating'].mean():.2f} ⭐", "⭐", accent=COLORS["gold"]))
    render_kpis(kpi_list)

    tabs = st.tabs(["📅 Time Trends", "🗂️ Category Deep-Dive", "🗺️ Regional Analysis", "💳 Channel & Device", "📋 Data Table"])

    with tabs[0]:
        monthly = f.groupby('YearMonth').agg(Revenue=('Net Sales','sum'), Orders=('Order ID','nunique'), Profit=('Profit','sum')).reset_index().sort_values('YearMonth')
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=monthly['YearMonth'], y=monthly['Revenue'], name='Revenue', line=dict(color=COLORS["orange"],width=3), fill='tozeroy', fillcolor='rgba(255,153,0,0.07)', mode='lines+markers'))
        fig.add_trace(go.Scatter(x=monthly['YearMonth'], y=monthly['Profit'],  name='Profit',  line=dict(color=COLORS["green"], width=2, dash='dot'), mode='lines+markers'))
        fig.update_layout(title="Monthly Revenue & Profit Trend", height=360, **plotly_base_layout())
        st.plotly_chart(fig, use_container_width=True)

        # Heatmap: Day of week × month
        if 'DayOfWeek' in f.columns and 'MonthNum' in f.columns:
            dow_order = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
            hmap = f.groupby(['DayOfWeek','MonthNum'])['Net Sales'].sum().reset_index()
            hmap['DayOfWeek'] = pd.Categorical(hmap['DayOfWeek'], categories=dow_order, ordered=True)
            hmap = hmap.sort_values('DayOfWeek')
            pivot = hmap.pivot(index='DayOfWeek', columns='MonthNum', values='Net Sales').fillna(0)
            fig_h = px.imshow(pivot, title="Sales Heatmap: Day-of-Week × Month",
                              color_continuous_scale='Oranges', aspect='auto')
            fig_h.update_layout(**plotly_base_layout(), height=300)
            st.plotly_chart(fig_h, use_container_width=True)

    with tabs[1]:
        col1, col2 = st.columns(2)
        with col1:
            cat_agg = f.groupby('Category').agg(Revenue=('Net Sales','sum'), Orders=('Order ID','nunique'), Profit=('Profit','sum')).reset_index()
            cat_agg['Margin%'] = cat_agg['Profit']/cat_agg['Revenue']*100
            fig_c = px.bar(cat_agg.sort_values('Revenue',ascending=True), x='Revenue', y='Category', orientation='h',
                           title="Revenue by Category", color='Margin%', color_continuous_scale='RdYlGn',
                           hover_data=['Orders','Margin%'])
            fig_c.update_layout(**plotly_base_layout(), height=380)
            st.plotly_chart(fig_c, use_container_width=True)
        with col2:
            subcat = f.groupby(['Category','Subcategory'])['Net Sales'].sum().reset_index()
            fig_s = px.sunburst(subcat, path=['Category','Subcategory'], values='Net Sales',
                                title="Category → Subcategory Revenue Breakdown",
                                color_discrete_sequence=CAT_COLORS)
            fig_s.update_layout(**plotly_base_layout(), height=380)
            st.plotly_chart(fig_s, use_container_width=True)

        # Category trend over time
        cat_time = f.groupby(['YearMonth','Category'])['Net Sales'].sum().reset_index()
        fig_ct = px.line(cat_time, x='YearMonth', y='Net Sales', color='Category',
                         title="Category Revenue Trend Over Time", color_discrete_sequence=CAT_COLORS)
        fig_ct.update_layout(**plotly_base_layout(), height=360)
        st.plotly_chart(fig_ct, use_container_width=True)

    with tabs[2]:
        col1, col2 = st.columns(2)
        with col1:
            st_rev = f.groupby('State')['Net Sales'].sum().reset_index().sort_values('Net Sales',ascending=False).head(15)
            fig_st = px.bar(st_rev, x='State', y='Net Sales', title="Top 15 States by Revenue",
                            color='Net Sales', color_continuous_scale='Oranges')
            fig_st.update_layout(**plotly_base_layout(), height=360)
            st.plotly_chart(fig_st, use_container_width=True)
        with col2:
            city_rev = f.groupby('City')['Net Sales'].sum().reset_index().sort_values('Net Sales',ascending=False).head(12)
            fig_city = px.bar(city_rev.sort_values('Net Sales'), x='Net Sales', y='City', orientation='h',
                              title="Top Cities by Revenue", color='Net Sales', color_continuous_scale='Blues')
            fig_city.update_layout(**plotly_base_layout(), height=360)
            st.plotly_chart(fig_city, use_container_width=True)

    with tabs[3]:
        col1, col2 = st.columns(2)
        with col1:
            ch_rev = f.groupby('Sales Channel')['Net Sales'].sum().reset_index()
            fig_ch = px.pie(ch_rev, values='Net Sales', names='Sales Channel', hole=0.5,
                            title="Revenue by Sales Channel", color_discrete_sequence=CAT_COLORS)
            fig_ch.update_layout(**plotly_base_layout(), height=320)
            st.plotly_chart(fig_ch, use_container_width=True)
        with col2:
            # Discount impact scatter
            disc_agg = f.groupby('Discount%').agg(Revenue=('Net Sales','sum'), Orders=('Order ID','count')).reset_index()
            fig_di = px.scatter(disc_agg, x='Discount%', y='Revenue', size='Orders',
                                title="Discount % vs Revenue", color='Orders',
                                color_continuous_scale='Oranges')
            fig_di.update_layout(**plotly_base_layout(), height=320)
            st.plotly_chart(fig_di, use_container_width=True)

    with tabs[4]:
        display_cols = ['Order ID','Order Date','Customer ID','Category','Subcategory','Product Name','Region','State','Net Sales','Profit','Discount%','Order Status']
        available = [c for c in display_cols if c in f.columns]
        st.dataframe(f[available].reset_index(drop=True), use_container_width=True, height=500)
        csv = f[available].to_csv(index=False).encode('utf-8')
        st.download_button("⬇️ Download Filtered Data", data=csv, file_name="filtered_sales.csv", mime="text/csv")

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 3 — PRODUCT ANALYTICS
# ─────────────────────────────────────────────────────────────────────────────
def page_product_analytics(data):
    o = data['orders']
    page_header("🏷️ Product Analytics", "Product performance, profitability matrix, return rates, and AI segmentation.")
    if o.empty: st.warning("No data."); return

    prod = o.groupby(['Product ID','Product Name','Category']).agg(
        Revenue=('Net Sales','sum'),
        Profit=('Profit','sum'),
        Units=('Units','sum'),
        Orders=('Order ID','nunique'),
        AvgRating=('Customer Rating','mean'),
        AvgDiscount=('Discount%','mean'),
    ).reset_index()
    prod['Margin%'] = np.where(prod['Revenue']>0, prod['Profit']/prod['Revenue']*100, 0)
    prod['AOV']     = prod['Revenue'] / prod['Orders']

    # Hero KPIs
    best_rev  = prod.loc[prod['Revenue'].idxmax(), 'Product Name']
    best_marg = prod.loc[prod['Margin%'].idxmax(), 'Product Name']
    low_marg  = prod.loc[prod['Margin%'].idxmin(), 'Product Name']
    best_units= prod.loc[prod['Units'].idxmax(),   'Product Name']

    render_kpis([
        kpi_card("Best Revenue Product",   best_rev[:25]+"…",  "🏆", accent=COLORS["orange"]),
        kpi_card("Highest Margin Product", best_marg[:25]+"…", "💎", accent=COLORS["green"]),
        kpi_card("Lowest Margin Product",  low_marg[:25]+"…",  "⚠️", positive=False, accent=COLORS["red"]),
        kpi_card("Top Units Sold",         best_units[:25]+"…","📦", accent=COLORS["cyan"]),
        kpi_card("Total SKUs",             f"{prod['Product ID'].nunique():,}", "🗂️", accent=COLORS["purple"]),
        kpi_card("Avg Product Margin",     f"{prod['Margin%'].mean():.1f}%", "📊", accent=COLORS["gold"]),
    ])

    tabs = st.tabs(["📊 Revenue & Units", "💰 Profitability", "🤖 AI Clustering", "📋 Product Table"])

    with tabs[0]:
        col1, col2 = st.columns(2)
        with col1:
            top10_rev = prod.sort_values('Revenue',ascending=True).tail(10)
            fig = px.bar(top10_rev, x='Revenue', y='Product Name', orientation='h',
                         title="Top 10 Products by Revenue", color='Revenue', color_continuous_scale='Oranges')
            fig.update_layout(**plotly_base_layout(), height=400)
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            top10_u = prod.sort_values('Units',ascending=True).tail(10)
            fig2 = px.bar(top10_u, x='Units', y='Product Name', orientation='h',
                          title="Top 10 Products by Units Sold", color='Units', color_continuous_scale='Blues')
            fig2.update_layout(**plotly_base_layout(), height=400)
            st.plotly_chart(fig2, use_container_width=True)

        # Category AOV
        cat_aov = o.groupby('Category').agg(AOV=('Net Sales','mean'), Revenue=('Net Sales','sum')).reset_index()
        fig3 = px.bar(cat_aov.sort_values('AOV',ascending=False), x='Category', y='AOV',
                      title="Average Order Value by Category", color='AOV', color_continuous_scale='Viridis')
        fig3.update_layout(**plotly_base_layout(), height=300)
        st.plotly_chart(fig3, use_container_width=True)

    with tabs[1]:
        fig_m = px.scatter(prod, x='Revenue', y='Margin%', size='Units', color='Category',
                           hover_name='Product Name', title="Product Performance Matrix: Revenue vs Margin",
                           color_discrete_sequence=CAT_COLORS, size_max=40)
        fig_m.add_hline(y=prod['Margin%'].mean(), line_dash='dot', line_color=COLORS["muted"],
                        annotation_text="Avg Margin", annotation_position="right")
        fig_m.add_vline(x=prod['Revenue'].median(), line_dash='dot', line_color=COLORS["muted"],
                        annotation_text="Median Revenue")
        fig_m.update_layout(**plotly_base_layout(), height=500)
        st.plotly_chart(fig_m, use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            cat_margin = prod.groupby('Category')['Margin%'].mean().reset_index().sort_values('Margin%',ascending=True)
            fig_cm = px.bar(cat_margin, x='Margin%', y='Category', orientation='h',
                            title="Average Margin % by Category", color='Margin%', color_continuous_scale='RdYlGn')
            fig_cm.update_layout(**plotly_base_layout(), height=350)
            st.plotly_chart(fig_cm, use_container_width=True)
        with col2:
            # Discount vs Margin scatter by category
            fig_dm = px.scatter(prod, x='AvgDiscount', y='Margin%', color='Category',
                                hover_name='Product Name', title="Avg Discount % vs Margin% per Product",
                                color_discrete_sequence=CAT_COLORS)
            fig_dm.update_layout(**plotly_base_layout(), height=350)
            st.plotly_chart(fig_dm, use_container_width=True)

    with tabs[2]:
        st.markdown("##### 🤖 KMeans Product Segmentation")
        st.caption("Products are automatically clustered into 4 strategic segments based on Revenue, Margin, and Units Sold.")
        if len(prod) > 5:
            feats = prod[['Revenue','Margin%','Units']].fillna(0)
            scaler = StandardScaler()
            X = scaler.fit_transform(feats)
            km = KMeans(n_clusters=4, random_state=42, n_init=10)
            prod['Cluster'] = km.fit_predict(X)
            # Auto-label: rank clusters by mean Revenue
            means = prod.groupby('Cluster')['Revenue'].mean().sort_values(ascending=False)
            lbl_map = {means.index[0]:'⭐ Star Products', means.index[1]:'💰 Cash Cows',
                       means.index[2]:'🌱 Growth Products', means.index[3]:'⚠️ Low Performers'}
            prod['Segment'] = prod['Cluster'].map(lbl_map)

            col1, col2 = st.columns([2,1])
            with col1:
                fig_cl = px.scatter(prod, x='Revenue', y='Margin%', size='Units', color='Segment',
                                    hover_name='Product Name', title="AI Product Segments",
                                    color_discrete_sequence=[COLORS["orange"],COLORS["cyan"],COLORS["green"],COLORS["red"]],
                                    size_max=35)
                fig_cl.update_layout(**plotly_base_layout(), height=450)
                st.plotly_chart(fig_cl, use_container_width=True)
            with col2:
                seg_counts = prod['Segment'].value_counts().reset_index()
                seg_counts.columns = ['Segment','Count']
                fig_sc = px.pie(seg_counts, values='Count', names='Segment', hole=0.5,
                                color_discrete_sequence=[COLORS["orange"],COLORS["cyan"],COLORS["green"],COLORS["red"]])
                fig_sc.update_layout(**plotly_base_layout(), height=450)
                st.plotly_chart(fig_sc, use_container_width=True)

    with tabs[3]:
        cols = ['Product Name','Category','Revenue','Profit','Margin%','Units','Orders','AOV','AvgRating']
        available = [c for c in cols if c in prod.columns]
        st.dataframe(prod[available].sort_values('Revenue',ascending=False).reset_index(drop=True), use_container_width=True, height=500)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 4 — CUSTOMER ANALYTICS
# ─────────────────────────────────────────────────────────────────────────────
def page_customer_analytics(data):
    o = data['orders']
    c = data['customers']
    page_header("👥 Customer Analytics", "Segmentation, lifetime value, behavior patterns, and regional concentration.")
    if o.empty: st.warning("No data."); return

    cust_ord = o.groupby('Customer ID').agg(
        Total_Spend=('Net Sales','sum'),
        Orders=('Order ID','nunique'),
        Profit=('Profit','sum'),
        Units=('Units','sum'),
        LastOrder=('Order Date','max'),
        FirstOrder=('Order Date','min'),
    ).reset_index()
    cust_ord['AOV']       = cust_ord['Total_Spend'] / cust_ord['Orders']
    cust_ord['Recency']   = (pd.Timestamp.now() - cust_ord['LastOrder']).dt.days
    cust_ord['Tenure']    = (cust_ord['LastOrder'] - cust_ord['FirstOrder']).dt.days
    cust_ord['Repeat']    = cust_ord['Orders'] > 1
    total_cust = cust_ord['Customer ID'].nunique()
    repeat_cust= cust_ord['Repeat'].sum()

    render_kpis([
        kpi_card("Total Customers",       f"{total_cust:,}",              "👥"),
        kpi_card("Repeat Customers",      f"{repeat_cust:,}",             "🔁", accent=COLORS["green"]),
        kpi_card("Repeat Rate",           f"{repeat_cust/total_cust*100:.1f}%","♻️", accent=COLORS["cyan"]),
        kpi_card("Avg Revenue / Customer",fmt_inr(cust_ord['Total_Spend'].mean()), "💰", accent=COLORS["gold"]),
        kpi_card("Avg Orders / Customer", f"{cust_ord['Orders'].mean():.1f}", "📦", accent=COLORS["purple"]),
        kpi_card("Avg Recency (days)",    f"{cust_ord['Recency'].mean():.0f} d","📅", accent=COLORS["muted"]),
    ])

    tabs = st.tabs(["🤖 Segmentation", "🏆 Top Customers", "📊 Behavior", "🗺️ Regional"])

    with tabs[0]:
        st.markdown("##### 🤖 KMeans Customer Segmentation")
        st.caption("Customers are segmented by Spend, Order Count, AOV, and Recency into 5 strategic groups.")
        feats = cust_ord[['Total_Spend','Orders','AOV','Recency']].fillna(0)
        scaler = StandardScaler()
        X = scaler.fit_transform(feats)
        km = KMeans(n_clusters=5, random_state=42, n_init=10)
        cust_ord['Cluster'] = km.fit_predict(X)
        means = cust_ord.groupby('Cluster')['Total_Spend'].mean().sort_values(ascending=False)
        recency_means = cust_ord.groupby('Cluster')['Recency'].mean()
        seg_labels = {
            means.index[0]: '💎 Premium Customers',
            means.index[1]: '🔁 Frequent Buyers',
            means.index[2]: '🏷️ Discount Buyers',
            means.index[3]: '⚠️ At-Risk Customers',
            means.index[4]: '💤 Low Engagement',
        }
        cust_ord['Segment'] = cust_ord['Cluster'].map(seg_labels)

        col1, col2 = st.columns([3,2])
        with col1:
            fig_cs = px.scatter(cust_ord, x='Orders', y='Total_Spend', color='Segment',
                                hover_name='Customer ID', size='AOV',
                                title="Customer Segmentation: Orders vs Total Spend",
                                color_discrete_sequence=[COLORS["gold"],COLORS["orange"],COLORS["cyan"],COLORS["red"],COLORS["muted"]],
                                size_max=20, opacity=0.75)
            fig_cs.update_layout(**plotly_base_layout(), height=450)
            st.plotly_chart(fig_cs, use_container_width=True)
        with col2:
            seg_rev = cust_ord.groupby('Segment')['Total_Spend'].sum().reset_index()
            fig_sr = px.pie(seg_rev, values='Total_Spend', names='Segment', hole=0.5,
                            title="Revenue Share by Segment",
                            color_discrete_sequence=[COLORS["gold"],COLORS["orange"],COLORS["cyan"],COLORS["red"],COLORS["muted"]])
            fig_sr.update_layout(**plotly_base_layout(), height=450)
            st.plotly_chart(fig_sr, use_container_width=True)

        # Segment summary table
        seg_summary = cust_ord.groupby('Segment').agg(
            Customers=('Customer ID','count'),
            Avg_Spend=('Total_Spend','mean'),
            Avg_Orders=('Orders','mean'),
            Avg_Recency=('Recency','mean'),
        ).reset_index().sort_values('Avg_Spend', ascending=False)
        seg_summary['Avg_Spend'] = seg_summary['Avg_Spend'].apply(lambda x: fmt_inr(x))
        seg_summary['Avg_Orders'] = seg_summary['Avg_Orders'].round(1)
        seg_summary['Avg_Recency'] = seg_summary['Avg_Recency'].round(0).astype(int).astype(str) + " d"
        st.dataframe(seg_summary.reset_index(drop=True), use_container_width=True)

    with tabs[1]:
        top20 = cust_ord.sort_values('Total_Spend',ascending=False).head(20)
        fig_tc = px.bar(top20, x='Customer ID', y='Total_Spend', color='Orders',
                        title="Top 20 Customers by Revenue", color_continuous_scale='Oranges')
        fig_tc.update_layout(**plotly_base_layout(), height=380)
        st.plotly_chart(fig_tc, use_container_width=True)

    with tabs[2]:
        col1, col2 = st.columns(2)
        with col1:
            freq_dist = cust_ord['Orders'].value_counts().reset_index()
            freq_dist.columns = ['Order Count','Customers']
            freq_dist = freq_dist.sort_values('Order Count').head(20)
            fig_f = px.bar(freq_dist, x='Order Count', y='Customers',
                           title="Purchase Frequency Distribution", color='Customers', color_continuous_scale='Blues')
            fig_f.update_layout(**plotly_base_layout(), height=350)
            st.plotly_chart(fig_f, use_container_width=True)
        with col2:
            # Recency histogram
            fig_r = px.histogram(cust_ord, x='Recency', nbins=30,
                                 title="Customer Recency Distribution (days since last order)",
                                 color_discrete_sequence=[COLORS["cyan"]])
            fig_r.update_layout(**plotly_base_layout(), height=350)
            st.plotly_chart(fig_r, use_container_width=True)

    with tabs[3]:
        if not c.empty and 'State' in c.columns:
            cust_state = c.merge(cust_ord, on='Customer ID', how='left')
            state_cnt = cust_state.groupby('State')['Customer ID'].count().reset_index().sort_values('Customer ID',ascending=False).head(15)
            fig_cs2 = px.bar(state_cnt, x='State', y='Customer ID',
                             title="Customer Count by State", color='Customer ID', color_continuous_scale='Purples')
            fig_cs2.update_layout(**plotly_base_layout(), height=380)
            st.plotly_chart(fig_cs2, use_container_width=True)

            # Prime vs Non-Prime
            if 'Prime Member' in c.columns:
                prime = c['Prime Member'].value_counts().reset_index()
                prime.columns = ['Prime Member','Count']
                fig_pm = px.pie(prime, values='Count', names='Prime Member', hole=0.5,
                                title="Prime vs Non-Prime Customers",
                                color_discrete_sequence=[COLORS["orange"],COLORS["muted"]])
                fig_pm.update_layout(**plotly_base_layout(), height=320)
                st.plotly_chart(fig_pm, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 5 — RETURNS & REFUNDS
# ─────────────────────────────────────────────────────────────────────────────
def page_returns(data):
    o = data['orders']
    r = data['returns']
    page_header("↩️ Returns & Refunds", "Return rates, reasons, financial impact, and operational risk indicators.")
    if r.empty: st.warning("Returns data not available."); return

    total_orders  = o['Order ID'].nunique() if not o.empty else 1
    total_returns = r['Return ID'].nunique()
    total_refund  = r['Refund Amount'].sum()
    avg_refund    = r['Refund Amount'].mean()
    return_rate   = total_returns / total_orders * 100 if total_orders else 0
    most_returned = r['Category'].value_counts().idxmax() if 'Category' in r.columns else "N/A"

    render_kpis([
        kpi_card("Total Returns",     f"{total_returns:,}",    "↩️", positive=False, accent=COLORS["red"]),
        kpi_card("Return Rate",       f"{return_rate:.2f}%",   "📉", positive=False, accent=COLORS["red"]),
        kpi_card("Total Refunds",     fmt_inr(total_refund),   "💸", positive=False, accent=COLORS["orange"]),
        kpi_card("Avg Refund Value",  fmt_inr(avg_refund),     "🧾", accent=COLORS["gold"]),
        kpi_card("Most Returned Cat", most_returned,           "📦", positive=False, accent=COLORS["red"]),
        kpi_card("Refunded Count",    f"{(r['Return Status']=='Refunded').sum():,}", "✅", accent=COLORS["green"]),
    ])

    # Storytelling insight
    high_risk_cat = r.groupby('Category')['Refund Amount'].sum().idxmax()
    top_reason    = r['Return Reason'].value_counts().idxmax() if 'Return Reason' in r.columns else "N/A"
    render_insights([
        insight_card("🚨 Operational Risk", f"<b>{high_risk_cat}</b> generates the highest total refund value. Investigate quality and description accuracy.", accent=COLORS["red"]),
        insight_card("📋 Top Return Reason", f"<b>{top_reason}</b> is the leading return driver — address this to reduce return volume.", accent=COLORS["orange"]),
        insight_card("💡 Reduction Opportunity", f"Improving quality in <b>{most_returned}</b> could reclaim {fmt_inr(r[r['Category']==most_returned]['Refund Amount'].sum())} in refunds.", accent=COLORS["cyan"]),
    ])

    tabs = st.tabs(["📊 By Category", "📋 By Reason", "📅 Trends", "🔍 Detail"])

    with tabs[0]:
        col1, col2 = st.columns(2)
        with col1:
            cat_r = r.groupby('Category').agg(Returns=('Return ID','count'), Refund=('Refund Amount','sum')).reset_index()
            fig_cr = px.bar(cat_r.sort_values('Returns',ascending=True), x='Returns', y='Category',
                            orientation='h', title="Return Count by Category",
                            color='Refund', color_continuous_scale='Reds')
            fig_cr.update_layout(**plotly_base_layout(), height=380)
            st.plotly_chart(fig_cr, use_container_width=True)
        with col2:
            fig_rf = px.pie(cat_r, values='Refund', names='Category', hole=0.5,
                            title="Refund Amount Share by Category",
                            color_discrete_sequence=CAT_COLORS)
            fig_rf.update_layout(**plotly_base_layout(), height=380)
            st.plotly_chart(fig_rf, use_container_width=True)

    with tabs[1]:
        reason = r['Return Reason'].value_counts().reset_index()
        reason.columns = ['Reason','Count']
        fig_reas = px.bar(reason.sort_values('Count',ascending=True), x='Count', y='Reason',
                          orientation='h', title="Return Reasons Breakdown",
                          color='Count', color_continuous_scale='Oranges')
        fig_reas.update_layout(**plotly_base_layout(), height=400)
        st.plotly_chart(fig_reas, use_container_width=True)

        # Refund Mode
        if 'Refund Mode' in r.columns:
            refund_mode = r['Refund Mode'].value_counts().reset_index()
            refund_mode.columns = ['Mode','Count']
            fig_rm = px.pie(refund_mode, values='Count', names='Mode', hole=0.5,
                            title="Refund Mode Distribution",
                            color_discrete_sequence=[COLORS["cyan"],COLORS["orange"],COLORS["green"],COLORS["purple"]])
            fig_rm.update_layout(**plotly_base_layout(), height=300)
            st.plotly_chart(fig_rm, use_container_width=True)

    with tabs[2]:
        if 'YearMonth' in r.columns:
            ret_trend = r.groupby('YearMonth').agg(Returns=('Return ID','count'), Refund=('Refund Amount','sum')).reset_index().sort_values('YearMonth')
            fig_rt = go.Figure()
            fig_rt.add_trace(go.Bar(x=ret_trend['YearMonth'], y=ret_trend['Returns'], name='Return Count',
                                    marker_color='rgba(255,75,110,0.6)'))
            fig_rt.add_trace(go.Scatter(x=ret_trend['YearMonth'], y=ret_trend['Refund'], name='Refund Amount',
                                        line=dict(color=COLORS["orange"],width=2), yaxis='y2', mode='lines+markers'))
            fig_rt.update_layout(
                title="Returns & Refunds Trend Over Time",
                yaxis=dict(title="Returns"),
                yaxis2=dict(title="Refund Amount (₹)", overlaying='y', side='right'),
                **plotly_base_layout(), height=380
            )
            st.plotly_chart(fig_rt, use_container_width=True)

    with tabs[3]:
        st.dataframe(r.reset_index(drop=True), use_container_width=True, height=500)
        csv = r.to_csv(index=False).encode('utf-8')
        st.download_button("⬇️ Download Returns Data", data=csv, file_name="returns.csv", mime="text/csv")

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 6 — MARKETING / AD CAMPAIGNS
# ─────────────────────────────────────────────────────────────────────────────
def page_marketing(data):
    a = data['ad_campaigns']
    page_header("📣 Marketing & Ad Campaigns", "Ad spend efficiency, ROAS, ACOS, and campaign performance ranking.")
    if a.empty: st.warning("Ad campaign data not available."); return

    total_spend = a['Ad Spend'].sum()
    total_sales = a['Sales Attributed'].sum()
    total_clicks= a['Clicks'].sum()
    total_impr  = a['Impressions'].sum()
    avg_roas    = a['ROAS'].mean()
    avg_acos    = a['ACOS'].mean()
    avg_ctr     = a['CTR'].mean()
    avg_cpc     = a['CPC'].mean()

    render_kpis([
        kpi_card("Total Ad Spend",    fmt_inr(total_spend),           "💸", accent=COLORS["red"]),
        kpi_card("Attributed Sales",  fmt_inr(total_sales),           "💰", accent=COLORS["green"]),
        kpi_card("Overall ROAS",      f"{avg_roas:.2f}x",             "📈", accent=COLORS["orange"]),
        kpi_card("Avg ACOS",          f"{avg_acos*100:.1f}%",         "🎯", accent=COLORS["gold"]),
        kpi_card("Total Clicks",      fmt_num(total_clicks),          "🖱️", accent=COLORS["cyan"]),
        kpi_card("Avg CTR",           f"{avg_ctr*100:.2f}%",          "📊", accent=COLORS["purple"]),
        kpi_card("Avg CPC",           f"₹{avg_cpc:.2f}",             "💳", accent=COLORS["muted"]),
        kpi_card("Total Impressions", fmt_num(total_impr),            "👁️", accent=COLORS["cyan"]),
    ])

    # Insights
    best_roas = a.loc[a['ROAS'].idxmax(), 'Campaign Name']
    worst_acos= a.loc[a['ACOS'].idxmax(), 'Campaign Name']
    best_ctr  = a.loc[a['CTR'].idxmax(),  'Campaign Name']
    render_insights([
        insight_card("🏆 Best ROAS Campaign",    f"<b>{best_roas}</b> delivers the highest return on ad spend.", accent=COLORS["green"]),
        insight_card("⚠️ Needs Optimization",    f"<b>{worst_acos}</b> has the highest ACOS — consider pausing or restructuring.", positive=False, accent=COLORS["red"]),
        insight_card("🖱️ Best CTR Campaign",    f"<b>{best_ctr}</b> drives the most click-throughs from impressions.", accent=COLORS["cyan"]),
    ])

    tabs = st.tabs(["📊 ROAS & ACOS", "💰 Spend vs Revenue", "📅 Monthly Efficiency", "🏅 Campaign Ranking"])

    with tabs[0]:
        col1, col2 = st.columns(2)
        with col1:
            top_roas = a.sort_values('ROAS',ascending=True).tail(12)
            fig_r = px.bar(top_roas, x='ROAS', y='Campaign Name', orientation='h',
                           title="Top Campaigns by ROAS", color='ROAS', color_continuous_scale='Greens')
            fig_r.update_layout(**plotly_base_layout(), height=420)
            st.plotly_chart(fig_r, use_container_width=True)
        with col2:
            worst_acos_df = a.sort_values('ACOS',ascending=False).head(12)
            fig_a = px.bar(worst_acos_df, x='ACOS', y='Campaign Name', orientation='h',
                           title="Campaigns by ACOS (Higher = Less Efficient)",
                           color='ACOS', color_continuous_scale='Reds')
            fig_a.update_layout(**plotly_base_layout(), height=420)
            st.plotly_chart(fig_a, use_container_width=True)

    with tabs[1]:
        fig_ss = px.scatter(a, x='Ad Spend', y='Sales Attributed', size='ROAS', color='Category',
                            hover_name='Campaign Name', title="Ad Spend vs Attributed Sales (size = ROAS)",
                            color_discrete_sequence=CAT_COLORS, size_max=35)
        fig_ss.add_shape(type='line', x0=0, y0=0, x1=a['Ad Spend'].max(), y1=a['Ad Spend'].max(),
                         line=dict(dash='dot', color=COLORS["muted"]))
        fig_ss.add_annotation(text="Break-even line", x=a['Ad Spend'].max()*0.7, y=a['Ad Spend'].max()*0.6,
                              showarrow=False, font=dict(color=COLORS["muted"], size=11))
        fig_ss.update_layout(**plotly_base_layout(), height=480)
        st.plotly_chart(fig_ss, use_container_width=True)

    with tabs[2]:
        if 'YearMonth' in a.columns:
            monthly_ad = a.groupby('YearMonth').agg(Spend=('Ad Spend','sum'), Sales=('Sales Attributed','sum'), ROAS=('ROAS','mean')).reset_index().sort_values('YearMonth')
            fig_ma = make_subplots(specs=[[{"secondary_y": True}]])
            fig_ma.add_trace(go.Bar(x=monthly_ad['YearMonth'], y=monthly_ad['Spend'], name='Ad Spend', marker_color=COLORS["red"], opacity=0.7), secondary_y=False)
            fig_ma.add_trace(go.Bar(x=monthly_ad['YearMonth'], y=monthly_ad['Sales'], name='Sales', marker_color=COLORS["green"], opacity=0.7), secondary_y=False)
            fig_ma.add_trace(go.Scatter(x=monthly_ad['YearMonth'], y=monthly_ad['ROAS'], name='ROAS', line=dict(color=COLORS["orange"],width=3), mode='lines+markers'), secondary_y=True)
            fig_ma.update_layout(title="Monthly Ad Spend vs Sales vs ROAS", barmode='group', **plotly_base_layout(), height=400)
            st.plotly_chart(fig_ma, use_container_width=True)

    with tabs[3]:
        a_rank = a[['Campaign Name','Category','Ad Spend','Sales Attributed','ROAS','ACOS','CTR','CPC','Clicks','Impressions']].copy()
        a_rank['ROAS Rank'] = a_rank['ROAS'].rank(ascending=False).astype(int)
        a_rank = a_rank.sort_values('ROAS',ascending=False).reset_index(drop=True)
        st.dataframe(a_rank, use_container_width=True, height=500)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 7 — FORECASTING & ADVANCED ANALYTICS
# ─────────────────────────────────────────────────────────────────────────────
def page_forecasting(data):
    o = data['orders']
    page_header("🔮 Forecasting & Advanced Analytics", "Revenue forecasting, anomaly detection, and growth opportunity identification.")
    if o.empty or 'Order Date' not in o.columns: st.warning("Insufficient data."); return

    tabs = st.tabs(["📈 Revenue Forecast", "🚨 Anomaly Detection", "🌱 Growth Opportunities"])

    with tabs[0]:
        st.markdown("##### 📈 90-Day Revenue Forecast (Linear Regression)")
        st.caption("Historical daily revenue is fitted with a linear trend to project the next 90 days.")

        daily = o.groupby(o['Order Date'].dt.date)['Net Sales'].sum().reset_index()
        daily.columns = ['Date','Revenue']
        daily['Date'] = pd.to_datetime(daily['Date'])
        daily['Day_Num'] = (daily['Date'] - daily['Date'].min()).dt.days

        if len(daily) > 14:
            X = daily[['Day_Num']].values
            y = daily['Revenue'].values
            model = LinearRegression().fit(X, y)
            daily['Fitted'] = model.predict(X)

            last_day = daily['Day_Num'].max()
            last_date= daily['Date'].max()
            future_days = np.arange(last_day+1, last_day+91).reshape(-1,1)
            future_dates= pd.date_range(start=last_date + pd.Timedelta(days=1), periods=90)
            forecast_vals = model.predict(future_days)
            residuals = y - daily['Fitted'].values
            std_err   = residuals.std()

            fore_df = pd.DataFrame({'Date': future_dates, 'Forecast': forecast_vals,
                                    'Upper': forecast_vals + 1.96*std_err,
                                    'Lower': np.maximum(0, forecast_vals - 1.96*std_err)})

            fig = go.Figure()
            fig.add_trace(go.Scatter(x=daily['Date'], y=daily['Revenue'], name='Historical',
                                     line=dict(color=COLORS["orange"],width=2), mode='lines'))
            fig.add_trace(go.Scatter(x=daily['Date'], y=daily['Fitted'],  name='Trend Line',
                                     line=dict(color=COLORS["gold"],width=1.5,dash='dot')))
            fig.add_trace(go.Scatter(x=fore_df['Date'], y=fore_df['Forecast'], name='Forecast',
                                     line=dict(color=COLORS["cyan"],width=3), mode='lines'))
            fig.add_trace(go.Scatter(
                x=pd.concat([fore_df['Date'], fore_df['Date'][::-1]]),
                y=pd.concat([fore_df['Upper'], fore_df['Lower'][::-1]]),
                fill='toself', fillcolor='rgba(0,212,255,0.08)',
                line=dict(color='rgba(0,0,0,0)'), name='95% Confidence Band'
            ))
            fig.update_layout(title="Revenue Forecast — Next 90 Days", **plotly_base_layout(), height=500)
            st.plotly_chart(fig, use_container_width=True)

            # Forecast metrics
            avg_forecast = forecast_vals.mean()
            avg_historical = daily['Revenue'].mean()
            growth_pct = (avg_forecast - avg_historical) / avg_historical * 100
            render_kpis([
                kpi_card("Avg Forecasted Daily Rev", fmt_inr(avg_forecast),    "🔮", accent=COLORS["cyan"]),
                kpi_card("Avg Historical Daily Rev", fmt_inr(avg_historical),  "📊", accent=COLORS["orange"]),
                kpi_card("Forecasted Growth",         f"{growth_pct:+.1f}%",  "📈", positive=(growth_pct>0), accent=COLORS["green"]),
                kpi_card("90-Day Total Forecast",     fmt_inr(forecast_vals.sum()), "💰", accent=COLORS["gold"]),
            ])

    with tabs[1]:
        st.markdown("##### 🚨 Anomaly Detection (Isolation Forest)")
        st.caption("Unusual revenue months are automatically flagged using the Isolation Forest algorithm.")

        monthly = o.groupby('YearMonth')['Net Sales'].sum().reset_index().sort_values('YearMonth')
        if len(monthly) > 5:
            X = monthly[['Net Sales']].values
            iso = IsolationForest(contamination=0.1, random_state=42)
            monthly['Anomaly'] = iso.fit_predict(X)
            monthly['Anomaly_Label'] = monthly['Anomaly'].map({1:'Normal',-1:'Anomaly'})
            monthly['Color'] = monthly['Anomaly'].map({1:COLORS["orange"],-1:COLORS["red"]})

            fig_an = go.Figure()
            normal   = monthly[monthly['Anomaly']==1]
            anomalies= monthly[monthly['Anomaly']==-1]
            fig_an.add_trace(go.Scatter(x=normal['YearMonth'],    y=normal['Net Sales'],
                                        name='Normal', mode='lines+markers',
                                        line=dict(color=COLORS["orange"],width=2),
                                        marker=dict(size=7,color=COLORS["orange"])))
            fig_an.add_trace(go.Scatter(x=anomalies['YearMonth'], y=anomalies['Net Sales'],
                                        name='Anomaly', mode='markers',
                                        marker=dict(size=15,color=COLORS["red"],symbol='x',
                                                    line=dict(color=COLORS["red"],width=2))))
            fig_an.update_layout(title="Monthly Revenue Anomalies", **plotly_base_layout(), height=450)
            st.plotly_chart(fig_an, use_container_width=True)

            if len(anomalies):
                st.markdown("**🚨 Flagged Anomaly Months:**")
                st.dataframe(anomalies[['YearMonth','Net Sales']].rename(columns={'YearMonth':'Month','Net Sales':'Revenue (₹)'}), use_container_width=True)

    with tabs[2]:
        st.markdown("##### 🌱 Category Growth Opportunities")
        cat_trend = o.groupby(['YearMonth','Category'])['Net Sales'].sum().reset_index()
        if not cat_trend.empty:
            cat_list = cat_trend['Category'].unique()
            growth_rows = []
            for cat in cat_list:
                sub = cat_trend[cat_trend['Category']==cat].sort_values('YearMonth')
                if len(sub) >= 3:
                    X = np.arange(len(sub)).reshape(-1,1)
                    y = sub['Net Sales'].values
                    lr = LinearRegression().fit(X, y)
                    slope = lr.coef_[0]
                    growth_rows.append({'Category':cat,'Monthly Growth Slope':slope,'Avg Revenue':y.mean(),'Last Revenue':y[-1]})
            if growth_rows:
                growth_df = pd.DataFrame(growth_rows).sort_values('Monthly Growth Slope',ascending=False)
                fig_g = px.bar(growth_df, x='Category', y='Monthly Growth Slope',
                               title="Category Monthly Revenue Growth Slope (positive = growing)",
                               color='Monthly Growth Slope', color_continuous_scale='RdYlGn')
                fig_g.add_hline(y=0, line_dash='solid', line_color=COLORS["muted"])
                fig_g.update_layout(**plotly_base_layout(), height=380)
                st.plotly_chart(fig_g, use_container_width=True)
                st.dataframe(growth_df.round(2).reset_index(drop=True), use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 8 — DATA EXPLORER
# ─────────────────────────────────────────────────────────────────────────────
def page_data_explorer(data):
    page_header("🔍 Data Explorer", "Browse, filter, search, and download any dataset.")

    dataset_name = st.selectbox("Select Dataset", list(data.keys()))
    df = data.get(dataset_name, pd.DataFrame()).copy()

    if df.empty:
        st.warning("Selected dataset is empty."); return

    col1, col2 = st.columns([3,1])
    with col2:
        st.metric("Rows", f"{len(df):,}")
        st.metric("Columns", len(df.columns))

    st.dataframe(df, use_container_width=True, height=500)

    csv = df.to_csv(index=False).encode('utf-8')
    st.download_button(f"⬇️ Download {dataset_name}.csv", data=csv,
                       file_name=f"{dataset_name}.csv", mime="text/csv")

# ─────────────────────────────────────────────────────────────────────────────
# SHARED FILTER SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
def build_sidebar_filters(o):
    st.sidebar.markdown("""
    <div class="sidebar-brand">
        <h1>📦 Amazon BI</h1>
        <p>E-Commerce Analytics Dashboard</p>
    </div>
    """, unsafe_allow_html=True)

    pages = {
        "📊 Executive Overview":       page_executive_overview,
        "📈 Sales Performance":        page_sales_performance,
        "🏷️ Product Analytics":       page_product_analytics,
        "👥 Customer Analytics":       page_customer_analytics,
        "↩️ Returns & Refunds":        page_returns,
        "📣 Marketing Analytics":      page_marketing,
        "🔮 Forecasting":              page_forecasting,
        "🔍 Data Explorer":            page_data_explorer,
    }
    selection = st.sidebar.radio("Navigation", list(pages.keys()), label_visibility="collapsed")
    st.sidebar.markdown("---")

    filters = {}
    if not o.empty:
        st.sidebar.markdown("**🎛️ Global Filters**")
        # Date range
        min_date = o['Order Date'].min().date()
        max_date = o['Order Date'].max().date()
        date_range = st.sidebar.date_input("Date Range", [min_date, max_date], min_value=min_date, max_value=max_date)
        if len(date_range) == 2:
            filters['date_start'] = date_range[0]
            filters['date_end']   = date_range[1]

        cats = sorted(o['Category'].dropna().unique().tolist())
        selected_cats = st.sidebar.multiselect("Categories", cats, default=cats)
        filters['categories'] = selected_cats

        regions = sorted(o['Region'].dropna().unique().tolist())
        selected_regions = st.sidebar.multiselect("Regions", regions, default=regions)
        filters['regions'] = selected_regions

        channels = sorted(o['Sales Channel'].dropna().unique().tolist()) if 'Sales Channel' in o.columns else []
        selected_channels = st.sidebar.multiselect("Sales Channels", channels, default=channels)
        filters['channels'] = selected_channels

        st.sidebar.markdown("---")
        # Quick summary in sidebar
        filtered = apply_order_filters(o, filters)
        st.sidebar.metric("Filtered Revenue", fmt_inr(filtered['Net Sales'].sum()))
        st.sidebar.metric("Filtered Orders",  f"{filtered['Order ID'].nunique():,}")

    return pages, selection, filters

def apply_order_filters(o, filters):
    f = o.copy()
    if 'date_start' in filters and 'date_end' in filters:
        f = f[(f['Order Date'].dt.date >= filters['date_start']) & (f['Order Date'].dt.date <= filters['date_end'])]
    if filters.get('categories'):
        f = f[f['Category'].isin(filters['categories'])]
    if filters.get('regions'):
        f = f[f['Region'].isin(filters['regions'])]
    if filters.get('channels') and 'Sales Channel' in f.columns:
        f = f[f['Sales Channel'].isin(filters['channels'])]
    return f

# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    apply_css()
    with st.spinner("Loading dashboard data…"):
        data = load_data()

    o = data.get('orders', pd.DataFrame())
    pages, selection, filters = build_sidebar_filters(o)

    # Route to the selected page
    fn = pages[selection]
    if selection == "📈 Sales Performance":
        fn(data, filters)
    else:
        fn(data)

if __name__ == "__main__":
    main()
