"""
app.py
-------
Streamlit dashboard for the Sales Coaching Behavioral Analysis project,
styled as a dark-mode sales dashboard (colored KPI cards, sidebar nav,
clean charts, top-performers table).

Run with: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from analysis import (
    load_data,
    add_features,
    rep_performance_summary,
    behavior_segment_summary,
    key_correlations,
)

st.set_page_config(page_title="Sales Coaching Dashboard", layout="wide")

# ---------------------------------------------------------------
# Palette
# ---------------------------------------------------------------
APP_BG = "#0B0B12"          # near-black app background
CARD_BG = "#1A1A26"         # dark card panels
CARD_BORDER = "#2A2A3A"
TEXT_MAIN = "#F2F2F7"       # light text on dark background
TEXT_MUTED = "#B8B8C6"
GRID_COLOR = "#33333F"

# KPI chips and the rep win-rate badge keep their original pastel
# backgrounds, so their text stays dark for contrast against those chips
# (not the same as the app's light-on-dark text).
CHIP_TEXT = "#1F1F33"

# ---------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------
st.markdown(f"""
<style>
    .stApp {{ background-color: {APP_BG}; }}

    /* Light text everywhere by default, since the app background is dark. */
    .stApp, .stApp p, .stApp span, .stApp label,
    .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6,
    .stMarkdown, .stCaption {{
        color: {TEXT_MAIN} !important;
    }}

    section[data-testid="stSidebar"] {{
        background-color: {CARD_BG};
        border-right: 1px solid {CARD_BORDER};
    }}
    section[data-testid="stSidebar"] * {{
        color: {TEXT_MAIN} !important;
    }}

    .kpi-card {{
        border-radius: 18px;
        padding: 22px 20px;
        color: {CHIP_TEXT};
        height: 130px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }}
    .kpi-value {{ font-size: 28px; font-weight: 700; color: {CHIP_TEXT}; }}
    .kpi-label {{ font-size: 14px; opacity: 0.75; color: {CHIP_TEXT}; }}
    .kpi-icon {{
        font-size: 20px;
        width: 38px; height: 38px;
        border-radius: 50%;
        display: flex; align-items: center; justify-content: center;
        background: rgba(255,255,255,0.55);
    }}

    /* st.container(border=True, key="card_...") wrapper, restyled as a
       dark card panel that sits on the black app background. */
    div[class*="st-key-card_"] {{
        background: {CARD_BG} !important;
        border-radius: 18px !important;
        border: 1px solid {CARD_BORDER} !important;
        box-shadow: 0 2px 14px rgba(0,0,0,0.35);
        padding: 6px 8px;
    }}

    .rep-row {{
        display: flex; align-items: center; justify-content: space-between;
        padding: 8px 0; border-bottom: 1px solid {CARD_BORDER};
        font-size: 14px;
        color: {TEXT_MAIN};
    }}
    .rep-row * {{
        color: {TEXT_MAIN};
    }}
    .badge {{
        border-radius: 8px; padding: 2px 10px; font-size: 12px; font-weight: 600;
        color: {CHIP_TEXT};
    }}

    /* Streamlit's dataframe widget also needs a dark background override */
    div[data-testid="stDataFrame"] {{
        background-color: {CARD_BG};
    }}
</style>
""", unsafe_allow_html=True)

# Shared Plotly styling for a dark card background with light, readable text.
PLOTLY_FONT = dict(color=TEXT_MAIN, size=13)
PLOTLY_AXIS = dict(
    tickfont=dict(color=TEXT_MUTED),
    title_font=dict(color=TEXT_MAIN),
    gridcolor=GRID_COLOR,
    zerolinecolor=GRID_COLOR,
)

def style_fig(fig):
    """Apply consistent dark-theme styling to a Plotly figure."""
    fig.update_layout(
        plot_bgcolor=CARD_BG,
        paper_bgcolor=CARD_BG,
        font=PLOTLY_FONT,
        legend=dict(font=dict(color=TEXT_MAIN)),
        xaxis=PLOTLY_AXIS,
        yaxis=PLOTLY_AXIS,
    )
    return fig

# ---------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------
with st.sidebar:
    st.markdown("### 📊 Sales Coaching")
    st.write("")
    page = st.radio(
        "Navigate",
        ["Overview", "Rep Performance", "Behavior Analysis"],
        label_visibility="collapsed",
    )
    st.write("")
    st.markdown("---")
    df_all = add_features(load_data())
    rep_options = ["All Reps"] + sorted(df_all["rep_name"].unique().tolist())
    selected_rep = st.selectbox("Filter by Rep", rep_options)

# ---------------------------------------------------------------
# Filter data
# ---------------------------------------------------------------
df = df_all if selected_rep == "All Reps" else df_all[df_all["rep_name"] == selected_rep]

st.markdown("## Sales Coaching Dashboard")
st.caption("Behavioral analysis of what drives faster, more successful deal closures.")

# ---------------------------------------------------------------
# KPI cards row
# ---------------------------------------------------------------
kpi_colors = ["#FFE1E6", "#FFEFD6", "#DDF6E8", "#EAE3FB"]
kpi_icons = ["📁", "🏆", "⏱️", "📈"]
kpi_labels = ["Total Deals", "Win Rate", "Avg Response Time", "Avg Time to Close"]
kpi_values = [
    f"{len(df)}",
    f"{round(df['won_flag'].mean() * 100, 1)}%",
    f"{round(df['first_response_time_hours'].mean(), 1)} hrs",
    f"{round(df['time_to_close_days'].mean(), 1)} days",
]

cols = st.columns(4)
for col, color, icon, label, value in zip(cols, kpi_colors, kpi_icons, kpi_labels, kpi_values):
    with col:
        st.markdown(f"""
        <div class="kpi-card" style="background-color:{color};">
            <div class="kpi-icon">{icon}</div>
            <div>
                <div class="kpi-value">{value}</div>
                <div class="kpi-label">{label}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

st.write("")

# ---------------------------------------------------------------
# OVERVIEW PAGE
# ---------------------------------------------------------------
if page == "Overview":
    c1, c2 = st.columns([1.3, 1])

    with c1:
        with st.container(border=True, key="card_deals_won_lost"):
            st.markdown("**Deals Won vs Lost — by Response Speed**")
            speed_summary_raw = df.groupby(["response_speed_category", "deal_outcome"]).size().unstack(fill_value=0)
            speed_summary_raw = speed_summary_raw.reindex(["Fast (<=6h)", "Medium (6-24h)", "Slow (>24h)"])

            fig = go.Figure()
            fig.add_bar(name="Won", x=speed_summary_raw.index, y=speed_summary_raw.get("Won", 0),
                        marker_color="#5B8DEF")
            fig.add_bar(name="Lost", x=speed_summary_raw.index, y=speed_summary_raw.get("Lost", 0),
                        marker_color="#7FE3B4")
            fig.update_layout(barmode="group", height=320, margin=dict(l=10, r=10, t=10, b=10),
                               legend=dict(orientation="h", y=1.15))
            style_fig(fig)
            st.plotly_chart(fig, use_container_width=True)

    with c2:
        with st.container(border=True, key="card_win_rate_followup"):
            st.markdown("**Win Rate by Follow-up Volume**")
            followup_summary = behavior_segment_summary(df, "followup_category")
            followup_summary = followup_summary.set_index("followup_category").reindex(
                ["Low (0-1)", "Medium (2-3)", "High (4+)"]
            ).reset_index()

            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(
                x=followup_summary["followup_category"], y=followup_summary["win_rate_pct"],
                mode="lines+markers", line=dict(color="#5B8DEF", width=3),
                fill="tozeroy", fillcolor="rgba(91,141,239,0.25)"
            ))
            fig2.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10),
                                yaxis_title="Win Rate (%)")
            style_fig(fig2)
            st.plotly_chart(fig2, use_container_width=True)

    st.write("")

    c3, c4 = st.columns([1, 1])

    with c3:
        with st.container(border=True, key="card_rep_win_rate_target"):
            st.markdown("**Rep Win Rate vs Team Target (70%)**")
            rep_perf = rep_performance_summary(df_all if selected_rep == "All Reps" else df)
            target = 70
            fig3 = go.Figure()
            fig3.add_bar(name="Actual Win Rate", x=rep_perf["rep_name"], y=rep_perf["win_rate_pct"],
                         marker_color="#F5B942")
            fig3.add_trace(go.Scatter(x=rep_perf["rep_name"], y=[target] * len(rep_perf),
                                       mode="lines", name="Target", line=dict(color="#3CB878", dash="dash")))
            fig3.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10),
                                legend=dict(orientation="h", y=1.15))
            style_fig(fig3)
            st.plotly_chart(fig3, use_container_width=True)

    with c4:
        with st.container(border=True, key="card_top_reps"):
            st.markdown("**Top Performing Reps**")
            rep_perf_sorted = rep_perf.sort_values("win_rate_pct", ascending=False).head(6)
            max_rate = rep_perf_sorted["win_rate_pct"].max()

            for _, row in rep_perf_sorted.iterrows():
                pct = row["win_rate_pct"]
                bar_width = int((pct / max_rate) * 100) if max_rate else 0
                badge_color = "#DDF6E8" if pct >= 70 else "#FFEFD6" if pct >= 50 else "#FFE1E6"
                st.markdown(f"""
                <div class="rep-row">
                    <div style="flex:1;">
                        <div>{row['rep_name']}</div>
                        <div style="background:#2A2A3A; border-radius:6px; height:6px; margin-top:6px;">
                            <div style="background:#5B8DEF; width:{bar_width}%; height:6px; border-radius:6px;"></div>
                        </div>
                    </div>
                    <div class="badge" style="background:{badge_color}; margin-left:12px; color:{CHIP_TEXT};">{pct}%</div>
                </div>
                """, unsafe_allow_html=True)

# ---------------------------------------------------------------
# REP PERFORMANCE PAGE
# ---------------------------------------------------------------
elif page == "Rep Performance":
    with st.container(border=True, key="card_rep_perf_table"):
        st.markdown("**Full Rep Performance Table**")
        st.dataframe(rep_performance_summary(df_all), use_container_width=True)

# ---------------------------------------------------------------
# BEHAVIOR ANALYSIS PAGE
# ---------------------------------------------------------------
elif page == "Behavior Analysis":
    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True, key="card_response_speed_table"):
            st.markdown("**Response Speed vs Outcome**")
            st.dataframe(behavior_segment_summary(df, "response_speed_category"), use_container_width=True)
    with c2:
        with st.container(border=True, key="card_followup_table"):
            st.markdown("**Follow-up Volume vs Outcome**")
            st.dataframe(behavior_segment_summary(df, "followup_category"), use_container_width=True)

    st.write("")
    with st.container(border=True, key="card_key_correlations"):
        st.markdown("**Key Correlations**")
        corrs = key_correlations(df)
        c3, c4, c5 = st.columns(3)
        c3.metric("Response Time ↔ Time to Close", corrs["response_time_vs_time_to_close"])
        c4.metric("Response Time ↔ Win", corrs["response_time_vs_win"])
        c5.metric("Follow-ups ↔ Win", corrs["followups_vs_win"])

st.caption("Note: dataset is simulated — no real CRM data was provided for this assignment.")