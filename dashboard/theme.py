import streamlit as st
import plotly.io as pio
import plotly.graph_objects as go

SPACE = {"xs": 4, "sm": 8, "md": 16, "lg": 24, "xl": 32, "xxl": 48}

COLORS = {
    "bg": "#0B0D11",
    "surface": "#14171C",
    "surface_alt": "#1A1E24",
    "border": "#262B33",
    "text": "#E6E8EB",
    "text_muted": "#8A909B",
    "accent": "#6366F1",
    "accent_soft": "rgba(99,102,241,0.15)",
    "warn": "#F59E0B",
    "positive": "#10B981",
    "negative": "#EF4444",
}

FONT_STACK = "'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"


def inject_theme():
    st.markdown(
        f"""
        <style>
        html, body, [class*="css"] {{ font-family: {FONT_STACK}; }}

        .block-container {{
            padding-top: {SPACE['lg']}px;
            padding-bottom: {SPACE['xxl']}px;
            max-width: 1200px;
        }}

        h1 {{
            font-weight: 600 !important;
            letter-spacing: -0.01em;
            margin-bottom: {SPACE['xs']}px !important;
        }}
        .rp-subtitle {{
            color: {COLORS['text_muted']};
            font-size: 0.95rem;
            margin-bottom: {SPACE['lg']}px;
        }}
        .rp-section-label {{
            color: {COLORS['text_muted']};
            font-size: 0.75rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            margin: {SPACE['lg']}px 0 {SPACE['sm']}px 0;
        }}

        div[data-testid="stMetric"] {{
            background: {COLORS['surface']};
            border: 1px solid {COLORS['border']};
            border-radius: 10px;
            padding: {SPACE['md']}px {SPACE['md']}px;
        }}
        div[data-testid="stMetricLabel"] {{
            color: {COLORS['text_muted']} !important;
            font-size: 0.8rem !important;
        }}

        div[data-testid="stVerticalBlockBorderWrapper"] {{
            border-radius: 10px !important;
            border-color: {COLORS['border']} !important;
        }}

        button[data-baseweb="tab"] {{
            font-size: 0.9rem;
            gap: {SPACE['xs']}px;
        }}

        .rp-badge {{
            display: inline-flex; align-items: center; gap: 6px;
            padding: 2px 10px; border-radius: 999px;
            font-size: 0.78rem; font-weight: 600;
        }}
        .rp-badge-high {{ background: rgba(239,68,68,0.15); color: {COLORS['negative']}; }}
        .rp-badge-medium {{ background: rgba(245,158,11,0.15); color: {COLORS['warn']}; }}
        .rp-badge-low {{ background: rgba(16,185,129,0.15); color: {COLORS['positive']}; }}

        [data-testid="stSidebar"] {{ border-right: 1px solid {COLORS['border']}; }}

        /* Sidebar nav buttons */
        div[data-testid="stSidebar"] div[data-testid="stVerticalBlock"] > div:has(> div > div > button[kind]) {{
            padding: 0;
        }}
        div[data-testid="stSidebar"] button[kind] {{
            background: transparent !important;
            border: none !important;
            border-radius: 8px !important;
            color: {COLORS['text_muted']} !important;
            font-size: 0.9rem !important;
            font-weight: 400 !important;
            justify-content: flex-start !important;
            padding: 6px 12px !important;
            text-align: left !important;
            transition: background 0.15s, color 0.15s !important;
        }}
        div[data-testid="stSidebar"] button[kind]:hover {{
            background: {COLORS['surface_alt']} !important;
            color: {COLORS['text']} !important;
        }}
        div[data-testid="stSidebar"] button[kind="primary"] {{
            background: {COLORS['accent_soft']} !important;
            color: {COLORS['accent']} !important;
            font-weight: 500 !important;
        }}
        div[data-testid="stSidebar"] button[kind="primary"]:hover {{
            background: rgba(99,102,241,0.25) !important;
        }}
        /* Remove extra spacing between nav row columns */
        div[data-testid="stSidebar"] div[data-testid="column"] {{
            padding: 0 !important;
        }}
        div[data-testid="stSidebar"] div.row-widget.stHorizontal {{
            gap: 0 !important;
            padding: 2px 0 !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def register_plotly_theme():
    tpl = go.layout.Template()
    tpl.layout.colorway = [
        COLORS["accent"],
        "#A5B4FC",
        COLORS["text_muted"],
        COLORS["warn"],
        COLORS["positive"],
        COLORS["negative"],
    ]
    tpl.layout.font = dict(family=FONT_STACK, size=13, color=COLORS["text"])
    tpl.layout.title = dict(
        font=dict(size=15, color=COLORS["text"]), x=0, xanchor="left"
    )
    tpl.layout.paper_bgcolor = "rgba(0,0,0,0)"
    tpl.layout.plot_bgcolor = "rgba(0,0,0,0)"
    tpl.layout.margin = dict(l=48, r=24, t=48, b=40)
    tpl.layout.legend = dict(bgcolor="rgba(0,0,0,0)", orientation="h", y=-0.2)
    tpl.layout.xaxis = dict(gridcolor=COLORS["border"], zeroline=False)
    tpl.layout.yaxis = dict(gridcolor=COLORS["border"], zeroline=False)
    pio.templates["retailpulse"] = tpl
    pio.templates.default = "retailpulse"


_LUCIDE_PATHS = {
    "overview": '<rect x="3" y="3" width="7" height="9" rx="1"/><rect x="14" y="3" width="7" height="5" rx="1"/><rect x="14" y="12" width="7" height="9" rx="1"/><rect x="3" y="16" width="7" height="5" rx="1"/>',
    "forecast": '<path d="M3 3v18h18"/><path d="m19 9-5 5-4-4-3 3"/>',
    "segments": '<circle cx="9" cy="7" r="4"/><path d="M2 21v-2a4 4 0 0 1 4-4h6a4 4 0 0 1 4 4v2"/><circle cx="17" cy="7" r="3" opacity="0.5"/>',
    "churn": '<path d="M10.29 3.86 1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0Z"/><path d="M12 9v4"/><path d="M12 17h.01"/>',
    "inventory": '<path d="M21 8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16Z"/><path d="M3.3 7 12 12l8.7-5"/><path d="M12 22V12"/>',
    "whatif": '<path d="M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.77-3.77a6 6 0 0 1-7.94 7.94l-6.91 6.91a2.12 2.12 0 0 1-3-3l6.91-6.91a6 6 0 0 1 7.94-7.94Z"/>',
    "revenue": '<line x1="12" y1="2" x2="12" y2="22"/><path d="M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6"/>',
    "users": '<path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/>',
    "alert": '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/><path d="M12 9v4"/><path d="M12 17h.01"/>',
    "check": '<path d="M21.801 10A10 10 0 1 1 17 3.335"/><path d="m9 11 3 3L22 4"/>',
    "download": '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/>',
}


def icon_svg(
    name: str, size: int = 18, color: str = "currentColor", stroke_width: float = 1.75
) -> str:
    path = _LUCIDE_PATHS.get(name, "")
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
        f'stroke="{color}" stroke-width="{stroke_width}" stroke-linecap="round" '
        f'stroke-linejoin="round" style="vertical-align:-3px;margin-right:6px">{path}</svg>'
    )


def page_header(title: str, subtitle: str, icon: str = "overview"):
    st.markdown(
        f'<h1>{icon_svg(icon, size=26, color=COLORS["accent"])}{title}</h1>'
        f'<div class="rp-subtitle">{subtitle}</div>',
        unsafe_allow_html=True,
    )


def section_label(text: str):
    st.markdown(f'<div class="rp-section-label">{text}</div>', unsafe_allow_html=True)


def risk_badge(tier: str) -> str:
    cls = {
        "High": "rp-badge-high",
        "Medium": "rp-badge-medium",
        "Low": "rp-badge-low",
    }.get(tier, "rp-badge-low")
    return f'<span class="rp-badge {cls}">{tier}</span>'
