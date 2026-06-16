import math
import io
import base64

import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

import dash
from dash import dcc, html, dash_table, Input, Output, State
import dash_bootstrap_components as dbc
from dash_svg import Svg, Path, Circle, Line, Text

# ─── WARNA TEMA ───────────────────────────────────────────────────────────────
GREEN   = "#00E5A8"
CYAN    = "#00B8D9"
TEAL    = "#14B8A6"
RED     = "#ef4444"
AMBER   = "#f59e0b"
PURPLE  = "#a855f7"

DARK_BG      = "#0F172A"
DARK_CARD    = "rgba(30,41,59,0.8)"
DARK_BORDER  = "#334155"
DARK_TEXT    = "#F1F5F9"
DARK_SUB     = "#475569"
DARK_MUTED   = "#94a3b8"

LIGHT_BG     = "#F8FAFC"
LIGHT_CARD   = "#FFFFFF"
LIGHT_BORDER = "#e2e8f0"
LIGHT_TEXT   = "#0F172A"
LIGHT_SUB    = "#94a3b8"

# ─── DATA ─────────────────────────────────────────────────────────────────────
ev_growth = [
    {"year": 2019, "ev": 8650,   "charging": 142,  "growth": None},
    {"year": 2020, "ev": 14200,  "charging": 281,  "growth": 64.2},
    {"year": 2021, "ev": 28900,  "charging": 540,  "growth": 103.5},
    {"year": 2022, "ev": 62400,  "charging": 1230, "growth": 115.9},
    {"year": 2023, "ev": 133000, "charging": 2870, "growth": 113.1},
    {"year": 2024, "ev": 224000, "charging": 5640, "growth": 68.4},
    {"year": 2025, "ev": 342118, "charging": 9820, "growth": 52.7},
]
df_growth = pd.DataFrame(ev_growth)

projection = [
    {"year": 2025, "actual": 342118, "projected": None, "low": None, "high": None},
    {"year": 2026, "actual": None, "projected": 498000,  "low": 440000,  "high": 556000},
    {"year": 2027, "actual": None, "projected": 710000,  "low": 620000,  "high": 800000},
    {"year": 2028, "actual": None, "projected": 1020000, "low": 880000,  "high": 1160000},
    {"year": 2029, "actual": None, "projected": 1450000, "low": 1240000, "high": 1660000},
    {"year": 2030, "actual": None, "projected": 2100000, "low": 1780000, "high": 2420000},
]
df_proj = pd.DataFrame(projection)

challenges = [
    {"name": "Harga Kendaraan",       "impact": 89, "category": "Ekonomi"},
    {"name": "Infrastruktur Charging","impact": 83, "category": "Infrastruktur"},
    {"name": "Jarak Tempuh",          "impact": 76, "category": "Teknis"},
    {"name": "Harga Baterai",         "impact": 71, "category": "Ekonomi"},
    {"name": "Waktu Pengisian",       "impact": 65, "category": "Teknis"},
    {"name": "Kurangnya Edukasi",     "impact": 54, "category": "Sosial"},
    {"name": "Biaya Perawatan",       "impact": 48, "category": "Ekonomi"},
]
df_challenges = pd.DataFrame(challenges)

timeline_data = [
    {"year": 2019, "event": "Perpres No. 55/2019 tentang Percepatan Kendaraan Listrik", "type": "policy",  "icon": "🏛️"},
    {"year": 2020, "event": "PLN mulai membangun SPKLU pertama di Indonesia",            "type": "infra",   "icon": "⚡"},
    {"year": 2021, "event": "Hyundai Ioniq 5 resmi masuk pasar Indonesia",               "type": "product", "icon": "🚗"},
    {"year": 2022, "event": "BYD masuk pasar Indonesia; insentif PPnBM 0%",              "type": "policy",  "icon": "🏛️"},
    {"year": 2023, "event": "VinFast investasi $1.2 miliar; pabrik baterai lokal mulai", "type": "invest",  "icon": "🏭"},
    {"year": 2024, "event": "Target 2 juta SPKLU 2030 diumumkan Kementerian ESDM",      "type": "policy",  "icon": "🏛️"},
    {"year": 2025, "event": "342K unit EV terdaftar; ekosistem EV semakin matang",       "type": "mile",    "icon": "🏆"},
]

TYPE_LABELS = {
    "policy": ("Kebijakan", "#3b82f6"),
    "infra":  ("Infrastruktur", "#f59e0b"),
    "invest": ("Investasi", "#a855f7"),
    "product":("Produk", "#22c55e"),
    "mile":   ("Milestone", GREEN),
}

# ─── HELPERS ──────────────────────────────────────────────────────────────────
def fmt_num(n):
    if n is None: return "—"
    n = float(n)
    if n >= 1_000_000: return f"{n/1_000_000:.2f}M"
    if n >= 1_000:     return f"{n/1_000:.1f}K"
    return str(int(n))

def linear_regression(pts):
    """pts: list of (x, y)"""
    n = len(pts)
    sx  = sum(x for x,_ in pts)
    sy  = sum(y for _,y in pts)
    sxy = sum(x*y for x,y in pts)
    sx2 = sum(x*x for x,_ in pts)
    denom = n*sx2 - sx*sx
    m = (n*sxy - sx*sy) / denom
    b = (sy - m*sx) / n
    mean_y = sy / n
    ss_tot = sum((y - mean_y)**2 for _,y in pts)
    ss_res = sum((y - (m*x+b))**2 for x,y in pts)
    r2 = 1 - ss_res/ss_tot
    return m, b, round(math.sqrt(r2), 2)

scatter_pts = [(d["charging"], d["ev"]) for d in ev_growth]
reg_m, reg_b, reg_r = linear_regression(scatter_pts)

# ─── GAUGE SVG ────────────────────────────────────────────────────────────────
def make_gauge_svg(value, dark):
    def polar_to_xy(deg, r):
        rad = math.radians(deg - 90)
        return 120 + r*math.cos(rad), 120 + r*math.sin(rad)

    def arc_path(start_deg, end_deg, r, col):
        sx, sy = polar_to_xy(start_deg, r)
        ex, ey = polar_to_xy(end_deg, r)
        large = 1 if (end_deg - start_deg) > 180 else 0
        # Ganti html.Path menjadi Path saja
        return Path(d=f"M {sx:.1f} {sy:.1f} A {r} {r} 0 {large} 1 {ex:.1f} {ey:.1f}",
                    stroke=col, strokeWidth="16", fill="none", strokeLinecap="round")

    angle  = -135 + (value / 100) * 270
    color  = RED if value < 40 else AMBER if value < 60 else CYAN if value < 80 else GREEN
    label  = "Poor" if value < 40 else "Fair" if value < 60 else "Good" if value < 80 else "Excellent"
    nx, ny = polar_to_xy(angle, 72)
    cx_bg  = DARK_BG if dark else LIGHT_BG

    # Ganti html.Svg, html.Circle, html.Line, dan html.Text
    return Svg(
        viewBox="0 0 240 180", width="240", height="180",
        children=[
            arc_path(-135, -45, 88, RED),
            arc_path(-45,  0,   88, AMBER),
            arc_path(0,    45,  88, CYAN),
            arc_path(45,   135, 88, GREEN),
            Circle(cx="120", cy="120", r="8", fill=cx_bg, stroke=color, strokeWidth="3"),
            Line(x1="120", y1="120", x2=str(nx), y2=str(ny),
                 stroke=color, strokeWidth="3", strokeLinecap="round"),
            Text(str(value), x="120", y="155", textAnchor="middle",
                 fontSize="22", fontWeight="bold", fill=color),
            Text(label, x="120", y="172", textAnchor="middle",
                 fontSize="11", fill=DARK_MUTED if dark else LIGHT_SUB),
            Text("Poor",      x="30",  y="148", fontSize="9", fill=RED),
            Text("Fair",      x="72",  y="122", fontSize="9", fill=AMBER),
            Text("Good",      x="148", y="122", fontSize="9", fill=CYAN),
            Text("Excellent", x="186", y="148", fontSize="9", fill=GREEN),
        ]
    )

# ─── PLOTLY CHART BUILDERS ────────────────────────────────────────────────────
def chart_paper_bg(dark): return "rgba(0,0,0,0)" 
def chart_bg(dark): return "rgba(0,0,0,0)"
def grid_color(dark): return "rgba(148,163,184,0.08)" if dark else "rgba(0,0,0,0.06)"
def axis_color(dark): return DARK_SUB if dark else LIGHT_SUB

def base_layout(dark, height=300, margins=None):
    m = margins or dict(t=10, r=20, l=50, b=40)
    return dict(
        height=height,
        paper_bgcolor=chart_paper_bg(dark),
        plot_bgcolor=chart_bg(dark),
        font=dict(color=axis_color(dark), size=11, family="Inter, system-ui, sans-serif"),
        margin=m,
        legend=dict(font=dict(size=11, color=axis_color(dark)), bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(gridcolor=grid_color(dark), linecolor=grid_color(dark), zerolinecolor=grid_color(dark)),
        yaxis=dict(gridcolor=grid_color(dark), linecolor=grid_color(dark), zerolinecolor=grid_color(dark)),
    )

def build_growth_chart(dark, year_range):
    filtered = df_growth[(df_growth["year"] >= year_range[0]) & (df_growth["year"] <= year_range[1])]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=filtered["year"], y=filtered["ev"],
        name="Total EV",
        mode="lines+markers",
        line=dict(color=GREEN, width=3),
        marker=dict(color=GREEN, size=7),
        hovertemplate="<b>%{x}</b><br>Total EV: %{y:,.0f}<extra></extra>",
    ))
    layout = base_layout(dark, 280)
    layout["yaxis"]["tickformat"] = ","
    fig.update_layout(**layout)
    return fig

def build_infra_chart(dark):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df_growth["year"], y=df_growth["charging"],
        name="Charging Points",
        mode="lines", fill="tozeroy",
        line=dict(color=CYAN, width=2),
        fillcolor="rgba(0,184,217,0.18)",
        yaxis="y2",
        hovertemplate="<b>%{x}</b><br>Charging: %{y:,.0f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=df_growth["year"], y=df_growth["ev"],
        name="Total EV",
        mode="lines", fill="tozeroy",
        line=dict(color=GREEN, width=2),
        fillcolor="rgba(0,229,168,0.12)",
        hovertemplate="<b>%{x}</b><br>Total EV: %{y:,.0f}<extra></extra>",
    ))
    layout = base_layout(dark, 300)
    layout["yaxis2"] = dict(
        overlaying="y", side="right",
        gridcolor=grid_color(dark), showgrid=False,
        tickfont=dict(color=axis_color(dark), size=11),
    )
    fig.update_layout(**layout)
    return fig

def build_scatter_chart(dark):
    reg_xs = [142, 9820]
    reg_ys = [reg_m*x + reg_b for x in reg_xs]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=[d["charging"] for d in ev_growth],
        y=[d["ev"]       for d in ev_growth],
        mode="markers",
        name="Data",
        marker=dict(color=GREEN, size=10, opacity=0.9),
        customdata=[[d["year"]] for d in ev_growth],
        hovertemplate="<b>%{customdata[0]}</b><br>Charging: %{x:,}<br>Total EV: %{y:,}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=reg_xs, y=reg_ys,
        mode="lines", name="Regresi",
        line=dict(color=CYAN, width=2, dash="dot"),
    ))
    layout = base_layout(dark, 220, dict(t=5, r=20, l=50, b=45))
    layout["xaxis"]["title"] = dict(text="Charging Points", font=dict(size=10, color=axis_color(dark)))
    fig.update_layout(**layout)
    return fig

def build_challenges_chart(dark, sort_by):
    dfc = df_challenges.copy()
    if sort_by == "impact":
        dfc = dfc.sort_values("impact")
    else:
        dfc = dfc.sort_values("name")
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=dfc["impact"], y=dfc["name"],
        orientation="h",
        name="Tingkat Pengaruh (%)",
        marker=dict(
            color=dfc["impact"],
            colorscale=[[0, GREEN], [1, CYAN]],
            line=dict(width=0),
        ),
        text=dfc["impact"].astype(str) + "%",
        textposition="outside",
        hovertemplate="<b>%{y}</b><br>Pengaruh: %{x}%<extra></extra>",
    ))
    layout = base_layout(dark, 300, dict(t=5, r=60, l=160, b=40))
    layout["xaxis"]["range"] = [0, 110]
    layout["xaxis"]["ticksuffix"] = "%"
    layout["bargap"] = 0.3
    fig.update_layout(**layout)
    return fig

def build_projection_chart(dark):
    # Actual data (2019-2025)
    df_actual = df_growth[["year", "ev"]].rename(columns={"ev": "actual"})
    df_p = df_proj.copy()
    merged = pd.merge(df_actual, df_p[["year","projected","low","high"]], on="year", how="outer").sort_values("year")

    fig = go.Figure()
    # Confidence band
    fig.add_trace(go.Scatter(
        x=list(df_p["year"]) + list(df_p["year"])[::-1],
        y=list(df_p["high"]) + list(df_p["low"])[::-1],
        fill="toself",
        fillcolor="rgba(0,184,217,0.08)",
        line=dict(color="rgba(0,0,0,0)"),
        name="Interval Kepercayaan",
        hoverinfo="skip",
    ))
    # Actual
    fig.add_trace(go.Scatter(
        x=merged["year"], y=merged["actual"],
        name="Data Aktual", mode="lines+markers",
        line=dict(color=GREEN, width=2.5),
        marker=dict(color=GREEN, size=6),
        hovertemplate="<b>%{x}</b><br>Aktual: %{y:,.0f}<extra></extra>",
        connectgaps=False,
    ))
    # Projected
    fig.add_trace(go.Scatter(
        x=merged["year"], y=merged["projected"],
        name="Proyeksi 2026+", mode="lines+markers",
        line=dict(color=CYAN, width=2, dash="dash"),
        marker=dict(color=CYAN, size=6),
        hovertemplate="<b>%{x}</b><br>Proyeksi: %{y:,.0f}<extra></extra>",
        connectgaps=False,
    ))
    # Reference line at 2025
    layout = base_layout(dark, 300)
    layout["shapes"] = [dict(
        type="line", x0=2025, x1=2025, y0=0, y1=1,
        xref="x", yref="paper",
        line=dict(color=GREEN, dash="dot", width=1.5),
    )]
    layout["annotations"] = [dict(
        x=2025, y=0.97, xref="x", yref="paper",
        text="Aktual →", showarrow=False,
        font=dict(size=10, color=GREEN),
        xanchor="left",
    )]
    layout["yaxis"]["tickformat"] = ","
    fig.update_layout(**layout)
    return fig

# ─── CARD / UI HELPERS ────────────────────────────────────────────────────────
def kpi_card(icon_char, label, value, sub, dark):
    card_bg     = "rgba(30,41,59,0.6)" if dark else "#FFFFFF"
    border_col  = DARK_BORDER if dark else LIGHT_BORDER
    text_col    = DARK_TEXT   if dark else LIGHT_TEXT
    muted_col   = DARK_MUTED  if dark else LIGHT_SUB
    return html.Div([
        html.Div([
            html.Div(icon_char, style={
                "background": "rgba(0,229,168,0.12)", "borderRadius": "12px",
                "padding": "8px 10px", "fontSize": "18px",
            }),
            html.Span("2025", style={
                "fontSize": "11px", "padding": "3px 8px", "borderRadius": "999px",
                "background": "rgba(148,163,184,0.15)", "color": muted_col,
            }),
        ], style={"display": "flex", "justifyContent": "space-between", "marginBottom": "12px"}),
        html.P(value, style={"fontSize": "26px", "fontWeight": "800", "color": GREEN, "margin": "0"}),
        html.P(label, style={"fontSize": "13px", "fontWeight": "600", "color": text_col, "margin": "2px 0 0"}),
        html.P(sub,   style={"fontSize": "11px", "color": muted_col, "margin": "3px 0 0"}) if sub else None,
    ], style={
        "background": card_bg, "border": f"1px solid {border_col}",
        "borderRadius": "16px", "padding": "20px",
        "transition": "all 0.2s",
    })

def section_card(title, subtitle, icon_char, children, dark, id_=""):
    text_col  = DARK_TEXT   if dark else LIGHT_TEXT
    card_bg   = "rgba(30,41,59,0.5)" if dark else "#FFFFFF"
    border    = DARK_BORDER if dark else LIGHT_BORDER
    muted     = DARK_MUTED  if dark else LIGHT_SUB
    return html.Section([
        html.Div([
            html.Div(icon_char, style={
                "background": "rgba(0,229,168,0.12)", "borderRadius": "12px",
                "padding": "8px 10px", "fontSize": "16px",
            }),
            html.H2(title, style={"fontSize": "17px", "fontWeight": "700",
                                   "color": text_col, "margin": "0"}),
        ], style={"display": "flex", "alignItems": "center", "gap": "12px", "marginBottom": "6px"}),
        html.P(subtitle, style={"fontSize": "13px", "color": muted, "marginBottom": "20px", "marginLeft": "4px"}),
        html.Div(children, style={
            "background": card_bg, "border": f"1px solid {border}",
            "borderRadius": "16px", "padding": "20px",
        }),
    ], id=id_, style={"marginBottom": "56px"})

def insight_box(text, dark):
    bg = "rgba(0,229,168,0.05)" if dark else "rgba(0,229,168,0.06)"
    fg = "#cbd5e1" if dark else "#475569"
    return html.Div([
        html.Div([
            html.Span("⚡", style={"fontSize": "12px"}),
            html.Span("AI Insight", style={"fontSize": "11px", "fontWeight": "600", "color": GREEN}),
        ], style={"display": "flex", "alignItems": "center", "gap": "6px", "marginBottom": "4px"}),
        html.P(text, style={"fontSize": "11px", "lineHeight": "1.6", "color": fg, "margin": "0"}),
    ], style={
        "marginTop": "16px", "borderRadius": "12px", "padding": "14px",
        "borderLeft": f"4px solid {GREEN}", "background": bg,
    })

def tag_button(label, active, dark, id_):
    if active:
        style = {"border": f"1px solid {GREEN}", "color": GREEN,
                 "background": "rgba(0,229,168,0.10)", "borderRadius": "8px",
                 "padding": "3px 10px", "fontSize": "11px", "cursor": "pointer",
                 "fontWeight": "600"}
    else:
        bc = DARK_BORDER if dark else LIGHT_BORDER
        tc = DARK_MUTED  if dark else LIGHT_SUB
        style = {"border": f"1px solid {bc}", "color": tc,
                 "background": "transparent", "borderRadius": "8px",
                 "padding": "3px 10px", "fontSize": "11px", "cursor": "pointer"}
    return html.Button(label, id=id_, n_clicks=0, style=style)

def timeline_item(item, active, dark):
    tl, tc = TYPE_LABELS.get(item["type"], ("Lainnya", DARK_MUTED))
    card_bg = (f"rgba(0,229,168,0.05)" if dark else "rgba(0,229,168,0.04)") if active else \
              ("rgba(30,41,59,0.5)" if dark else "#FFFFFF")
    border  = f"1px solid rgba(0,229,168,0.4)" if active else \
              (f"1px solid {DARK_BORDER}" if dark else f"1px solid {LIGHT_BORDER}")
    text_c  = "#e2e8f0" if dark else "#334155"
    return html.Div([
        html.Div(item["icon"], style={
            "width": "40px", "height": "40px", "borderRadius": "12px",
            "display": "flex", "alignItems": "center", "justifyContent": "center",
            "fontSize": "18px", "flexShrink": "0", "zIndex": "10",
            "background": "rgba(30,41,59,0.8)" if dark else "#f1f5f9",
            "border": f"1px solid {DARK_BORDER if dark else LIGHT_BORDER}",
            "boxShadow": "0 0 16px rgba(0,229,168,0.35)" if active else "none",
        }),
        html.Div([
            html.Div([
                html.Span(str(item["year"]), style={"fontSize": "11px", "fontWeight": "700", "color": GREEN}),
                html.Span(tl, style={
                    "fontSize": "10px", "padding": "2px 8px", "borderRadius": "999px",
                    "background": f"{tc}18", "color": tc, "marginLeft": "6px",
                }),
            ], style={"display": "flex", "alignItems": "center", "marginBottom": "4px"}),
            html.P(item["event"], style={"fontSize": "13px", "color": text_c, "margin": "0", "lineHeight": "1.5"}),
        ], style={
            "flex": "1", "padding": "12px 14px", "borderRadius": "12px",
            "background": card_bg, "border": border,
            "cursor": "pointer", "transition": "all 0.2s",
        }),
    ], style={"display": "flex", "gap": "14px", "alignItems": "flex-start"})

def bento_insight(icon_char, color, title, value, desc, dark):
    card_bg = "rgba(30,41,59,0.4)" if dark else "#f8fafc"
    border  = DARK_BORDER if dark else LIGHT_BORDER
    muted   = DARK_MUTED  if dark else LIGHT_SUB
    return html.Div([
        html.Div([
            html.Div(icon_char, style={
                "background": f"{color}18", "borderRadius": "8px",
                "padding": "5px 7px", "fontSize": "13px",
            }),
            html.Span(title, style={"fontSize": "11px", "color": muted}),
        ], style={"display": "flex", "alignItems": "center", "gap": "8px", "marginBottom": "10px"}),
        html.P(value, style={"fontSize": "17px", "fontWeight": "700", "color": color, "margin": "0 0 4px"}),
        html.P(desc,  style={"fontSize": "11px", "lineHeight": "1.5", "color": muted, "margin": "0"}),
    ], style={
        "background": card_bg, "border": f"1px solid {border}",
        "borderRadius": "12px", "padding": "14px",
    })

# ─── TABLE HELPERS ────────────────────────────────────────────────────────────
def build_table_data():
    rows = []
    for d in ev_growth:
        rows.append({
            "Tahun":         d["year"],
            "Total EV":      f"{d['ev']:,}",
            "Charging Points": f"{d['charging']:,}",
            "Growth YoY":    f"{d['growth']:.1f}%" if d["growth"] else "—",
            "EV/Charging":   str(round(d["ev"] / d["charging"])),
        })
    return rows

TABLE_DATA = build_table_data()

def generate_csv():
    df = pd.DataFrame(TABLE_DATA)
    return df.to_csv(index=False)

# ─── APP ──────────────────────────────────────────────────────────────────────
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP],
                suppress_callback_exceptions=True)
server = app.server
app.title = "EV Indonesia Dashboard"

# Global font injection
app.index_string = '''
<!DOCTYPE html>
<html>
  <head>
    {%metas%}
    <title>{%title%}</title>
    {%favicon%}
    {%css%}
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet">
    <style>
      * { box-sizing: border-box; }
      body { margin: 0; font-family: 'Inter', system-ui, sans-serif; }
      ::-webkit-scrollbar { width: 6px; height: 6px; }
      ::-webkit-scrollbar-track { background: transparent; }
      ::-webkit-scrollbar-thumb { background: #334155; border-radius: 3px; }
      button:hover { opacity: 0.85; }
    </style>
  </head>
  <body>
    {%app_entry%}
    <footer>
      {%config%}
      {%scripts%}
      {%renderer%}
    </footer>
  </body>
</html>
'''

# ─── LAYOUT ───────────────────────────────────────────────────────────────────
app.layout = html.Div(id="root-div", children=[
    # Hidden stores
    dcc.Store(id="dark-store",       data=True),
    dcc.Store(id="year-range-store", data=[2019, 2025]),
    dcc.Store(id="sort-store",       data="impact"),
    dcc.Store(id="timeline-store",   data=None),
    dcc.Store(id="table-page-store", data=0),

    # ── HEADER ──────────────────────────────────────────────────────────────
    html.Header(id="header", children=[
        html.Div([
            html.Div([
                html.Span("⚡", style={"fontSize": "20px"}),
                html.Div([
                    html.Span("EV Indonesia", style={"fontWeight": "700", "fontSize": "14px"}),
                    html.Span("Dashboard Analitik 2019–2025",
                              style={"fontSize": "11px", "marginLeft": "8px", "opacity": "0.6"}),
                ]),
            ], style={"display": "flex", "alignItems": "center", "gap": "10px"}),
            html.Div([
                html.Span("Kelompok · Gabisa mikirin nama sekarang",
                          style={"fontSize": "11px", "opacity": "0.5",
                                 "display": "none" if False else "inline"}),
                html.Button("☀️", id="theme-btn", n_clicks=0, style={
                    "background": "transparent", "border": f"1px solid {DARK_BORDER}",
                    "borderRadius": "10px", "padding": "6px 10px", "fontSize": "14px",
                    "cursor": "pointer", "color": "#facc15",
                }),
            ], style={"display": "flex", "alignItems": "center", "gap": "12px"}),
        ], style={"maxWidth": "1152px", "margin": "0 auto", "padding": "0 16px",
                  "display": "flex", "justifyContent": "space-between", "alignItems": "center",
                  "height": "56px"}),
    ]),

    # ── MAIN ────────────────────────────────────────────────────────────────
    html.Main(id="main-content", children=[], style={
        "maxWidth": "1152px", "margin": "0 auto",
        "padding": "32px 16px",
    }),
], style={"minHeight": "100vh", "fontFamily": "'Inter', system-ui, sans-serif"})

# ─── CALLBACKS ────────────────────────────────────────────────────────────────

# 1. Toggle dark mode
@app.callback(
    Output("dark-store", "data"),
    Input("theme-btn", "n_clicks"),
    State("dark-store", "data"),
    prevent_initial_call=True,
)
def toggle_dark(n, dark):
    return not dark

# 2. Build/rebuild entire page when dark changes or initial load
@app.callback(
    Output("root-div",      "style"),
    Output("header",        "style"),
    Output("main-content",  "children"),
    Output("theme-btn",     "children"),
    Output("theme-btn",     "style"),
    Input("dark-store",     "data"),
    Input("year-range-store","data"),
    Input("sort-store",     "data"),
    Input("timeline-store", "data"),
    Input("table-page-store","data"),
    State("dark-store",     "data"),
)
def build_page(dark, year_range, sort_by, active_tl, table_page, dark_state):
    dark = dark_state  # use state to stay consistent
    bg      = DARK_BG    if dark else LIGHT_BG
    text_c  = DARK_TEXT  if dark else LIGHT_TEXT
    border  = DARK_BORDER if dark else LIGHT_BORDER
    muted   = DARK_MUTED  if dark else LIGHT_SUB
    card_bg = "rgba(30,41,59,0.5)" if dark else "#FFFFFF"

    root_style = {"background": bg, "color": text_c, "minHeight": "100vh",
                  "fontFamily": "'Inter', system-ui, sans-serif"}

    header_style = {
        "position": "sticky", "top": "0", "zIndex": "50",
        "borderBottom": f"1px solid {border}",
        "background": "rgba(15,23,42,0.85)" if dark else "rgba(248,250,252,0.85)",
        "backdropFilter": "blur(12px)",
    }

    btn_style = {
        "background": "rgba(30,41,59,0.8)" if dark else "#f1f5f9",
        "border": f"1px solid {border}", "borderRadius": "10px",
        "padding": "6px 10px", "fontSize": "14px", "cursor": "pointer",
        "color": "#facc15" if dark else "#64748b",
    }
    btn_label = "☀️" if dark else "🌙"

    # ── 1. HERO ──
    hero = html.Section([
        html.Div([
            html.Div([
                html.Span("●", style={"fontSize": "10px"}),
                html.Span(" Data Science Portfolio · 2025"),
            ], style={
                "display": "inline-flex", "alignItems": "center", "gap": "6px",
                "padding": "5px 12px", "borderRadius": "999px", "fontSize": "11px",
                "fontWeight": "500", "marginBottom": "16px",
                "border": "1px solid rgba(0,229,168,0.3)",
                "color": GREEN, "background": "rgba(0,229,168,0.06)",
            }),
            html.H1([
                "Ekosistem Kendaraan Listrik", html.Br(),
                html.Span("Indonesia", style={"color": GREEN}),
            ], style={"fontSize": "clamp(26px, 5vw, 38px)", "fontWeight": "800",
                      "letterSpacing": "-0.5px", "marginBottom": "12px",
                      "color": DARK_TEXT if dark else LIGHT_TEXT}),
            html.P("Menjelajahi pertumbuhan kendaraan listrik, infrastruktur charging station, "
                   "dan tantangan adopsi EV di Indonesia.",
                   style={"fontSize": "13px", "maxWidth": "520px", "margin": "0 auto",
                          "lineHeight": "1.7", "color": muted}),
        ], style={"textAlign": "center", "marginBottom": "12px"}),

        # KPI cards
        html.Div([
            kpi_card("🚗", "Total EV 2025",      "342K",  "unit terdaftar",        dark),
            kpi_card("📍", "Charging Points",     "9.820", "titik pengisian aktif", dark),
            kpi_card("📈", "Growth Rate YoY",     "52.7%", "kenaikan dari 2024",    dark),
            kpi_card("🔋", "Rasio EV / Charging", "34.8",  "EV per charging point", dark),
        ], style={"display": "grid", "gridTemplateColumns": "repeat(auto-fit, minmax(200px, 1fr))",
                  "gap": "12px", "marginTop": "32px"}),
    ], style={"marginBottom": "56px"})

    # ── 2. EV GROWTH ──
    year_buttons = html.Div([
        html.Span("Filter Tahun:", style={"fontSize": "11px", "color": muted, "alignSelf": "center"}),
        *[html.Button(str(y), id={"type": "year-btn", "index": y}, n_clicks=0,
            style={
                "border": f"1px solid {GREEN if year_range[0]==y else border}",
                "color": GREEN if year_range[0]==y else muted,
                "background": "rgba(0,229,168,0.10)" if year_range[0]==y else "transparent",
                "borderRadius": "8px", "padding": "3px 10px", "fontSize": "11px", "cursor": "pointer",
            }) for y in [2019, 2020, 2021, 2022, 2023, 2024, 2025]],
        html.Button("Reset", id="year-reset-btn", n_clicks=0, style={
            "border": f"1px solid {border}", "color": muted,
            "background": "transparent", "borderRadius": "8px",
            "padding": "3px 10px", "fontSize": "11px", "cursor": "pointer", "marginLeft": "auto",
        }),
    ], style={"display": "flex", "flexWrap": "wrap", "gap": "8px",
              "marginBottom": "20px", "alignItems": "center"})

    growth_section = section_card(
        "Tren Pertumbuhan EV (2019–2025)",
        "Total kendaraan listrik yang terdaftar setiap tahun",
        "📈", [
            year_buttons,
            dcc.Graph(figure=build_growth_chart(dark, year_range),
                      config={"displayModeBar": False}, style={"marginBottom": "0"}),
            insight_box(
                "Pertumbuhan tertinggi terjadi pada tahun 2021–2022 dengan lonjakan lebih dari 115%, "
                "didorong oleh kebijakan PPnBM 0% dan masuknya merek EV internasional seperti Hyundai "
                "dan Wuling ke pasar Indonesia. Momentum ini berlanjut hingga 2023 sebelum mulai "
                "melambat ke 52.7% di 2025 seiring pasar yang semakin matang.", dark),
        ], dark, id_="growth"
    )

    # ── 3. INFRA ──
    infra_section = section_card(
        "Infrastruktur Charging vs Pertumbuhan EV",
        "Perbandingan dual-axis pertumbuhan charging station dan kendaraan listrik",
        "📍", [
            dcc.Graph(figure=build_infra_chart(dark), config={"displayModeBar": False}),
            insight_box(
                "Meski jumlah charging point tumbuh pesat dari 142 menjadi 9.820 titik, rasio EV "
                "per charging point justru meningkat dari 61 menjadi 34.8 — menandakan infrastruktur "
                "belum sepenuhnya mengejar laju adopsi kendaraan listrik yang agresif.", dark),
        ], dark, id_="infra"
    )

    # ── 4. HEALTH INDEX + SCATTER ──
    health_value = 78
    health_section = html.Div([
        # Gauge
        html.Div([
            html.Div([
                html.Div("⚡", style={"background": "rgba(0,229,168,0.12)", "borderRadius": "12px",
                                       "padding": "8px 10px", "fontSize": "16px"}),
                html.H2("EV Health Index", style={"fontSize": "17px", "fontWeight": "700",
                                                   "color": DARK_TEXT if dark else LIGHT_TEXT, "margin": "0"}),
            ], style={"display": "flex", "alignItems": "center", "gap": "12px", "marginBottom": "6px"}),
            html.P("Indeks komposit ekosistem EV Indonesia",
                   style={"fontSize": "13px", "color": muted, "marginBottom": "16px", "marginLeft": "4px"}),
            html.Div([
                html.Div([
                    make_gauge_svg(health_value, dark),
                    html.P("Indeks Kesehatan Ekosistem EV Indonesia",
                           style={"fontSize": "11px", "textAlign": "center", "color": muted}),
                    html.Div([
                        *[html.Div([
                            html.P(v, style={"fontSize": "13px", "fontWeight": "700", "color": c, "margin": "0"}),
                            html.P(l, style={"fontSize": "11px", "color": muted, "margin": "0"}),
                        ], style={"textAlign": "center", "padding": "8px",
                                  "background": "rgba(30,41,59,0.5)" if dark else "#f8fafc",
                                  "borderRadius": "10px"})
                          for l, v, c in [("EV Growth", "+52.7%", GREEN), ("Charging", "+74.1%", CYAN), ("Coverage", "34.8x", TEAL)]]
                    ], style={"display": "grid", "gridTemplateColumns": "1fr 1fr 1fr",
                              "gap": "8px", "marginTop": "16px"}),
                ], style={"display": "flex", "flexDirection": "column", "alignItems": "center"}),
            ], style={
                "background": card_bg, "border": f"1px solid {border}",
                "borderRadius": "16px", "padding": "20px",
            }),
        ]),

        # Scatter
        html.Div([
            html.Div([
                html.Div("📊", style={"background": "rgba(0,229,168,0.12)", "borderRadius": "12px",
                                       "padding": "8px 10px", "fontSize": "16px"}),
                html.H2("Analisis Korelasi", style={"fontSize": "17px", "fontWeight": "700",
                                                     "color": DARK_TEXT if dark else LIGHT_TEXT, "margin": "0"}),
            ], style={"display": "flex", "alignItems": "center", "gap": "12px", "marginBottom": "6px"}),
            html.P("Charging Points vs Total EV",
                   style={"fontSize": "13px", "color": muted, "marginBottom": "16px", "marginLeft": "4px"}),
            html.Div([
                html.Div([
                    html.Span(f"Korelasi positif kuat (r = {reg_r})", style={
                        "fontSize": "11px", "padding": "5px 10px", "borderRadius": "8px",
                        "fontWeight": "600", "background": "rgba(0,229,168,0.10)", "color": GREEN,
                    }),
                ], style={"marginBottom": "12px"}),
                dcc.Graph(figure=build_scatter_chart(dark),
                          config={"displayModeBar": False}, style={"height": "220px"}),
            ], style={
                "background": card_bg, "border": f"1px solid {border}",
                "borderRadius": "16px", "padding": "20px",
            }),
        ]),
    ], style={"display": "grid", "gridTemplateColumns": "repeat(auto-fit, minmax(320px, 1fr))",
              "gap": "24px", "marginBottom": "56px"})

    # ── 5. CHALLENGES ──
    sort_buttons = html.Div([
        html.Span("🔽", style={"fontSize": "12px", "color": GREEN}),
        html.Span("Urutkan:", style={"fontSize": "11px", "color": muted}),
        *[html.Button(lbl, id={"type": "sort-btn", "index": s}, n_clicks=0, style={
            "border": f"1px solid {GREEN if sort_by == s else border}",
            "color": GREEN if sort_by == s else muted,
            "background": "rgba(0,229,168,0.10)" if sort_by == s else "transparent",
            "borderRadius": "8px", "padding": "3px 10px", "fontSize": "11px", "cursor": "pointer",
        }) for s, lbl in [("impact", "Tingkat Pengaruh"), ("name", "Nama (A–Z)")]],
    ], style={"display": "flex", "alignItems": "center", "gap": "8px", "marginBottom": "20px"})

    challenges_section = section_card(
        "Tantangan Adopsi EV",
        "Faktor-faktor penghambat berdasarkan tingkat pengaruh (survei nasional)",
        "⚠️", [
            sort_buttons,
            dcc.Graph(figure=build_challenges_chart(dark, sort_by),
                      config={"displayModeBar": False}),
            insight_box(
                "Harga kendaraan (89%) dan keterbatasan infrastruktur charging (83%) menjadi dua "
                "hambatan utama adopsi EV di Indonesia. Keduanya bersifat struktural dan memerlukan "
                "intervensi kebijakan jangka panjang, berbeda dengan hambatan teknis seperti waktu "
                "pengisian (65%) yang dapat diatasi lebih cepat dengan kemajuan teknologi baterai.", dark),
        ], dark, id_="challenges"
    )

    # ── 6. TIMELINE ──
    tl_items = html.Div([
        html.Div([
            html.Div(style={
                "position": "absolute", "left": "20px", "top": "0", "bottom": "0", "width": "2px",
                "background": f"linear-gradient(to bottom, {GREEN}, {CYAN})",
            }),
            html.Div([
                timeline_item(item, active_tl == i, dark)
                for i, item in enumerate(timeline_data)
            ], id="timeline-list",
               style={"display": "flex", "flexDirection": "column", "gap": "16px"}),
        ], style={"position": "relative"}),
    ])
    timeline_section = section_card(
        "Linimasa Ekosistem EV Indonesia",
        "Momen-momen kunci yang membentuk industri kendaraan listrik nasional",
        "📅", [tl_items], dark, id_="timeline"
    )

    # ── 7. AI INSIGHTS BENTO ──
    bento = section_card(
        "Smart AI Insights",
        "Ringkasan cerdas berdasarkan analisis data historis",
        "⚡", [
            html.Div([
                bento_insight("🏆", GREEN, "Tahun Terbaik Adopsi", "2021–2022",
                    "Pertumbuhan 115.9% YoY didorong Perpres EV, masuknya Hyundai Ioniq 5, dan insentif PPnBM 0%.", dark),
                bento_insight("⚠️", AMBER, "Hambatan Utama", "Harga & Infrastruktur",
                    "89% responden menilai harga kendaraan sebagai hambatan terbesar, diikuti keterbatasan charging (83%).", dark),
                bento_insight("🎯", CYAN, "Proyeksi 2026", "~498.000 Unit",
                    "Dengan tren CAGR ~45%, Indonesia diproyeksikan melewati 500K EV pada akhir 2026, mendekati target ESDM.", dark),
            ], style={"display": "grid", "gridTemplateColumns": "repeat(auto-fit, minmax(240px, 1fr))", "gap": "14px"}),
        ], dark, id_="insights"
    )

    # ── 8. PROJECTION ──
    projection_section = section_card(
        "Proyeksi EV 2026–2030",
        "Actual data (garis penuh) vs proyeksi model regresi (garis putus-putus) dengan interval kepercayaan",
        "🌐", [
            dcc.Graph(figure=build_projection_chart(dark), config={"displayModeBar": False}),
            insight_box(
                "Model proyeksi menggunakan exponential smoothing dengan faktor pertumbuhan CAGR 45% "
                "yang dimodifikasi oleh faktor saturasi pasar. Interval kepercayaan 90% menunjukkan "
                "Indonesia berpotensi mencapai 1.45–2.1 juta unit EV pada 2030, bergantung pada "
                "konsistensi kebijakan insentif pemerintah dan percepatan infrastruktur charging.", dark),
        ], dark, id_="projection"
    )

    # ── 9. DATA EXPLORER ──
    # Filter
    filtered = [r for r in TABLE_DATA
                if any(str(v).lower().count(("" or "").lower()) for v in r.values())]
    page_size = 4
    page_count = max(1, math.ceil(len(TABLE_DATA) / page_size))
    table_slice = TABLE_DATA[table_page * page_size: (table_page + 1) * page_size]

    tbl_header_style = {
        "backgroundColor": "rgba(30,41,59,0.5)" if dark else "#f8fafc",
        "color": muted, "fontWeight": "600", "fontSize": "11px",
        "padding": "10px 14px", "textAlign": "left",
        "borderBottom": f"1px solid {border}",
    }
    tbl_cell_style = {
        "backgroundColor": card_bg,
        "color": DARK_TEXT if dark else LIGHT_TEXT,
        "fontSize": "11px", "fontFamily": "monospace",
        "padding": "10px 14px",
        "borderBottom": f"1px solid {'rgba(51,65,85,0.4)' if dark else '#f1f5f9'}",
    }

    data_table = html.Div([
        html.Div([
            html.Div([
                html.Span("🔍", style={"fontSize": "12px"}),
                dcc.Input(id="search-input", type="text", placeholder="Cari data...",
                          debounce=True, value="",
                          style={"background": "transparent", "border": "none",
                                 "outline": "none", "fontSize": "13px",
                                 "color": DARK_TEXT if dark else LIGHT_TEXT,
                                 "width": "100%"}),
            ], style={
                "display": "flex", "alignItems": "center", "gap": "8px",
                "padding": "8px 12px", "borderRadius": "12px",
                "border": f"1px solid {border}",
                "background": "rgba(30,41,59,0.4)" if dark else "#f8fafc",
                "flex": "1", "minWidth": "180px",
            }),
            html.A(
                html.Button("⬇ Export CSV", style={
                    "background": "rgba(0,229,168,0.12)", "color": GREEN,
                    "border": "1px solid rgba(0,229,168,0.25)", "borderRadius": "12px",
                    "padding": "8px 14px", "fontSize": "13px", "cursor": "pointer",
                    "fontWeight": "500",
                }),
                id="csv-download-link",
                href="data:text/csv;charset=utf-8," + generate_csv().replace("\n", "%0A"),
                download="ev_indonesia_data.csv",
            ),
        ], style={"display": "flex", "gap": "8px", "marginBottom": "16px",
                  "alignItems": "center", "flexWrap": "wrap"}),

        # Table
        html.Div([
            html.Table([
                html.Thead(html.Tr([
                    html.Th(col, style=tbl_header_style)
                    for col in ["Tahun", "Total EV", "Charging Points", "Growth YoY", "EV/Charging"]
                ])),
                html.Tbody([
                    html.Tr([
                        html.Td(
                            row[col],
                            style={**tbl_cell_style,
                                   "color": GREEN if col == "Tahun" else tbl_cell_style["color"],
                                   "fontWeight": "700" if col == "Tahun" else "400"},
                        )
                        for col in ["Tahun", "Total EV", "Charging Points", "Growth YoY", "EV/Charging"]
                    ])
                    for row in table_slice
                ]),
            ], style={"width": "100%", "borderCollapse": "collapse"}),
        ], style={"overflowX": "auto", "borderRadius": "12px"}),

        # Pagination
        html.Div([
            html.Span(f"{len(TABLE_DATA)} baris data", style={"fontSize": "11px", "color": muted}),
            html.Div([
                html.Button("‹", id="page-prev-btn", n_clicks=0, disabled=(table_page == 0),
                    style={"padding": "4px 10px", "borderRadius": "8px", "fontSize": "14px",
                           "border": f"1px solid {border}", "background": "transparent",
                           "color": muted, "cursor": "pointer" if table_page > 0 else "not-allowed",
                           "opacity": "0.3" if table_page == 0 else "1"}),
                html.Span(f"Hal {table_page + 1} / {page_count}",
                          style={"fontSize": "11px", "color": muted}),
                html.Button("›", id="page-next-btn", n_clicks=0,
                    disabled=(table_page >= page_count - 1),
                    style={"padding": "4px 10px", "borderRadius": "8px", "fontSize": "14px",
                           "border": f"1px solid {border}", "background": "transparent",
                           "color": muted, "cursor": "pointer" if table_page < page_count - 1 else "not-allowed",
                           "opacity": "0.3" if table_page >= page_count - 1 else "1"}),
            ], style={"display": "flex", "gap": "8px", "alignItems": "center"}),
        ], style={"display": "flex", "justifyContent": "space-between",
                  "alignItems": "center", "marginTop": "12px"}),
    ])

    data_section = section_card(
        "Data Explorer",
        "Eksplorasi data mentah dengan fitur pencarian, sortir, dan ekspor",
        "📊", [data_table], dark, id_="data"
    )

    # ── FOOTER ──
    footer = html.Footer([
        html.Div([
            html.Div([
                html.Span("⚡", style={"fontSize": "14px", "color": GREEN}),
                html.Span("Ekosistem Kendaraan Listrik Indonesia",
                          style={"fontSize": "13px", "fontWeight": "600",
                                 "color": DARK_TEXT if dark else LIGHT_TEXT}),
            ], style={"display": "flex", "alignItems": "center", "gap": "8px"}),
            html.Div([
                html.P([
                    "Kelompok · ",
                    html.Span("Gabisa mikirin nama sekarang", style={"color": GREEN}),
                ], style={"fontSize": "11px", "color": muted, "margin": "0 0 8px", "fontWeight": "500"}),
                html.Div([
                    html.Span("Muhammad Dimas Arteta' Dirurasto ·"),
                    html.Span(" 103052400052", style={"opacity": "0.5"}),
                    html.Span("   Annisa Nasywa Nugroho ·"),
                    html.Span(" 103052400044", style={"opacity": "0.5"}),
                    html.Span("   Almira Khayla Farzana ·"),
                    html.Span(" 103052400031", style={"opacity": "0.5"}),
                ], style={"fontSize": "11px", "color": muted, "lineHeight": "1.8"}),
            ], style={
                "background": card_bg, "border": f"1px solid {border}",
                "borderRadius": "12px", "padding": "16px 24px", "textAlign": "center",
            }),
            html.P("Data Science Portfolio · Analisis 2019–2025 · Sumber: ESDM, BPS, AISI",
                   style={"fontSize": "11px", "color": DARK_BORDER if dark else LIGHT_SUB}),
        ], style={"display": "flex", "flexDirection": "column", "alignItems": "center", "gap": "16px"}),
    ], style={
        "borderTop": f"1px solid {border}",
        "paddingTop": "32px", "paddingBottom": "24px", "textAlign": "center",
    })

    children = [hero, growth_section, infra_section, health_section,
                challenges_section, timeline_section, bento,
                projection_section, data_section, footer]

    return root_style, header_style, children, btn_label, btn_style

# 3. Year range buttons
@app.callback(
    Output("year-range-store", "data"),
    Input({"type": "year-btn", "index": dash.ALL}, "n_clicks"),
    Input("year-reset-btn", "n_clicks"),
    State("year-range-store", "data"),
    prevent_initial_call=True,
)
def update_year(year_clicks, reset, current):
    ctx = dash.callback_context
    if not ctx.triggered: return current
    tid = ctx.triggered[0]["prop_id"]
    if "year-reset-btn" in tid:
        return [2019, 2025]
    import json
    idx = json.loads(tid.split(".")[0])["index"]
    if idx < current[1]:
        return [idx, current[1]]
    return current

# 4. Sort challenges
@app.callback(
    Output("sort-store", "data"),
    Input({"type": "sort-btn", "index": dash.ALL}, "n_clicks"),
    prevent_initial_call=True,
)
def update_sort(clicks):
    ctx = dash.callback_context
    if not ctx.triggered: return "impact"
    import json
    tid = ctx.triggered[0]["prop_id"]
    return json.loads(tid.split(".")[0])["index"]

# 5. Table pagination
@app.callback(
    Output("table-page-store", "data"),
    Input("page-prev-btn", "n_clicks"),
    Input("page-next-btn", "n_clicks"),
    State("table-page-store", "data"),
    prevent_initial_call=True,
)
def paginate(prev_clicks, next_clicks, page):
    ctx = dash.callback_context
    if not ctx.triggered: return page
    tid = ctx.triggered[0]["prop_id"]
    page_count = math.ceil(len(TABLE_DATA) / 4)
    if "prev" in tid:   return max(0, page - 1)
    if "next" in tid:   return min(page_count - 1, page + 1)
    return page

# ─── RUN ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "="*55)
    print("  EV Indonesia Dashboard")
    print("  Buka browser → http://127.0.0.1:8050")
    print("="*55 + "\n")
    app.run(debug=False, port=8050)
