"""Middlesex Hospital weekly digital twin. Historical HHS data through 2024-04-21."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import ui_theme

import config
import data_loader
import dss_interface
import forecasting

st.set_page_config(
    page_title="Middlesex Hospital twin",
    page_icon=":material/local_hospital:",
    layout="wide",
    initial_sidebar_state="expanded",
)
ui_theme.inject()


@st.cache_data(show_spinner=False)
def load_frame() -> pd.DataFrame:
    return data_loader.load_modeling_frame()


@st.cache_data(show_spinner=False)
def load_study(frame: pd.DataFrame) -> dict:
    return forecasting.run_forecast_study(frame)


def beds(value) -> str:
    if value is None or pd.isna(value):
        return "Not reported"
    return f"{float(value):.1f}"


def percent(value) -> str:
    if value is None or pd.isna(value):
        return "Not reported"
    return f"{float(value):.1f}%"


def show(fig, alt: str, height: int = 420) -> None:
    ui_theme.style_plotly(fig, height=height, time_axis=True)
    try:
        st.plotly_chart(fig, alt=alt, width="stretch", theme=None)
    except TypeError:
        st.plotly_chart(fig, width="stretch", theme=None)


def show_table(frame: pd.DataFrame) -> None:
    try:
        st.dataframe(frame, width="stretch", hide_index=True)
    except TypeError:
        st.dataframe(frame, use_container_width=True, hide_index=True)


frame = load_frame()
summary = data_loader.audit_summary(frame)
weeks = len(frame)
if "hc_replay_index" not in st.session_state:
    st.session_state.hc_replay_index = 0
if "hc_replay_playing" not in st.session_state:
    st.session_state.hc_replay_playing = True
cursor_index = int(st.session_state.hc_replay_index) % weeks
cursor = frame.iloc[cursor_index]

st.title("Middlesex Hospital")
st.caption(
    "Weekly HHS hospital report for Middlesex Hospital, Middletown, Connecticut. "
    f"Collection weeks {summary['start']} through {summary['end']}. "
    "The charts below replay those weeks in order. This is not a live hospital connection."
)

play_col, restart_col = st.columns(2)
if play_col.button("Pause replay" if st.session_state.hc_replay_playing else "Play replay"):
    st.session_state.hc_replay_playing = not st.session_state.hc_replay_playing
if restart_col.button("Restart replay"):
    st.session_state.hc_replay_index = 0
    st.session_state.hc_replay_playing = True
    cursor_index = 0
    cursor = frame.iloc[0]

with st.container(border=True):
    st.markdown(
        f"**{config.HOSPITAL_NAME}** · {config.CITY}, {config.STATE} · "
        f"CCN {cursor['ccn']} · one row per Sunday · {summary['rows']} weeks · "
        f"{summary['corrected_weeks']} weeks flagged `is_corrected` and retained."
    )
    st.caption(
        "Primary state is reported staffed inpatient beds and staffed beds occupied. "
        "Adult inpatient beds are a secondary check. Occupancy percentages on this page are derived."
    )

left, right = st.columns(2)
def week_value(row: pd.Series, column: str):
    value = row[column]
    if pd.isna(value):
        return None
    return float(value)


with left:
    st.subheader("Replay week")
    st.caption(
        f"{cursor['collection_week'].date()} · week {cursor_index + 1} of {weeks}. "
        "A missing field stays Not reported. Earlier weeks are not copied forward."
    )
    c1, c2 = st.columns(2)
    c1.metric("Staffed beds occupied", beds(week_value(cursor, config.TARGET)))
    c2.metric("Reported staffed capacity", beds(week_value(cursor, config.CAPACITY)))
    c3, c4 = st.columns(2)
    c3.metric("Derived occupancy", percent(week_value(cursor, config.PRIMARY_OCCUPANCY)))
    c4.metric(
        "ICU beds used / capacity",
        f"{beds(week_value(cursor, config.ICU_USED))} / {beds(week_value(cursor, config.ICU_CAPACITY))}",
    )
with right:
    st.subheader("How to read the numbers")
    st.markdown(
        """
- **Observed:** reported 7-day averages from the HHS extract.
- **Derived:** occupied beds divided by reported capacity, only when both exist and capacity is above zero.
- **Predicted:** one-week-ahead model output. The held-out points did not use that week's outcome.
- **Replay:** the same historical weeks, played in order. The cursor is not a new measurement.
- **Simulation:** the replay week's occupied beds divided by a capacity you type in. It is not a recommendation.
        """
    )

st.subheader("Reported beds")
window_start = max(0, cursor_index - 51)
shown = frame.iloc[window_start: cursor_index + 1]
history = go.Figure()
history.add_trace(go.Scatter(
    x=shown["collection_week"], y=shown[config.TARGET], name="Staffed beds occupied",
    mode="lines", line=dict(color=ui_theme.NAVY),
))
history.add_trace(go.Scatter(
    x=shown["collection_week"], y=shown[config.CAPACITY], name="Reported staffed capacity",
    mode="lines", line=dict(color=ui_theme.ACCENT),
))
history.add_trace(go.Scatter(
    x=[cursor["collection_week"]], y=[week_value(cursor, config.TARGET)],
    name="Replay cursor", mode="markers",
    marker=dict(color=ui_theme.BAD, size=11, symbol="circle"),
))
if pd.Timestamp(config.TRANSITION_WEEK) <= cursor["collection_week"]:
    history.add_vline(x=pd.Timestamp(config.TRANSITION_WEEK), line_dash="dash", line_color=ui_theme.WARN)
    history.add_annotation(
        x=pd.Timestamp(config.TRANSITION_WEEK), y=1, yref="paper",
        text="Reported capacity step. Cause not established by this file.",
        showarrow=False, yanchor="bottom", font=dict(size=11, color=ui_theme.WARN),
    )
history.update_yaxes(title_text="Beds")
show(history, "Staffed beds occupied and reported staffed capacity through the replay week")
st.caption(
    "Gaps are unreported weeks. They are not carried forward. "
    f"On {summary['occupied_overlap_weeks']} overlapping weeks the adult occupied-bed series differs from "
    f"this one by at most {summary['occupied_max_abs_diff']:.1f} beds."
)

with st.expander("Adult inpatient series (secondary)"):
    st.caption("Same hospital and weeks. These fields are missing for 17 weeks, including April to early July 2020.")
    adult = go.Figure()
    adult.add_trace(go.Scatter(
        x=shown["collection_week"], y=shown[config.ADULT_TARGET], name="Adult beds occupied",
        mode="lines", line=dict(color=ui_theme.NAVY),
    ))
    adult.add_trace(go.Scatter(
        x=shown["collection_week"], y=shown[config.ADULT_CAPACITY], name="Adult inpatient capacity",
        mode="lines", line=dict(color=ui_theme.ACCENT),
    ))
    adult.update_yaxes(title_text="Beds")
    show(adult, "Adult inpatient beds occupied and adult inpatient capacity by week", height=360)

st.subheader("One-week forecast")
st.caption("Held-out one-week predictions for staffed beds occupied. The band was fixed on earlier weeks, before this test window.")
with st.spinner("Fitting the one-week forecast on chronological folds."):
    study = load_study(frame)

holdout = study["holdout_predictions"]
forecast = go.Figure()
if len(holdout):
    forecast.add_trace(go.Scatter(
        x=holdout["target_date"], y=holdout["y"], name="Observed",
        mode="lines+markers", line=dict(color=ui_theme.INK),
    ))
    forecast.add_trace(go.Scatter(
        x=holdout["target_date"], y=holdout["upper"], name="Residual band",
        mode="lines", line=dict(width=0), showlegend=False,
    ))
    forecast.add_trace(go.Scatter(
        x=holdout["target_date"], y=holdout["lower"], name="Selection residual band",
        mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(47,93,140,0.18)",
    ))
    forecast.add_trace(go.Scatter(
        x=holdout["target_date"], y=holdout["predicted"], name="Full model",
        mode="lines+markers", line=dict(color=ui_theme.NAVY),
    ))
forward = study["forward"]
forecast.add_trace(go.Scatter(
    x=[forward["target_date"]], y=[forward["predicted"]], name="Beyond the extract",
    mode="markers", marker=dict(color=ui_theme.BAD, size=10, symbol="diamond"),
))
forecast.update_yaxes(title_text="Staffed beds occupied")
show(forecast, "Observed and predicted staffed beds occupied on the post-transition test")
metrics = study["metrics"]
full = metrics[(metrics["variant"] == "A5") & (metrics["scenario"] == "post_test")]
baseline = metrics[(metrics["variant"] == "A0") & (metrics["scenario"] == "post_test")]
if len(full):
    row = full.iloc[0]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Fitted model", study["chosen_model"].replace("_", " "))
    m2.metric("Full-model test MAE", f"{row['forecast_mae']:.2f} beds")
    if len(baseline):
        m3.metric("Persistence test MAE", f"{baseline.iloc[0]['forecast_mae']:.2f} beds")
    m4.metric("Test weeks", f"{int(row['n_test'])}")
comparison = "Persistence and the full model are both scored on the locked test from 2023-10-08 onward."
if len(full) and len(baseline):
    if float(baseline.iloc[0]["forecast_mae"]) <= float(full.iloc[0]["forecast_mae"]):
        comparison = "On that locked test, persistence has a lower MAE than the full model."
    else:
        comparison = "On that locked test, the full model has a lower MAE than persistence."
st.caption(
    "Horizon is one week. The fitted family was chosen on target weeks before 2023-01-01. "
    f"{comparison} The line is that full model. A lower error is not a causal effect of the extra features. "
    "The band is the 10th to 90th percentile of earlier residuals, not a confidence interval from the test. "
    f"The diamond is the week of {pd.Timestamp(forward['target_date']).date()}, which is outside the extract "
    "and was fit on all observed weeks. R² on a short test is unstable and is in the table below."
)

st.subheader("Hypothetical capacity")
st.caption("Simulation only. The slider replaces the denominator. It does not change the occupied-bed forecast and it does not recommend a bed count.")
default_capacity = data_loader.latest_reported(frame, config.CAPACITY) or 220
assumed = st.slider(
    "Hypothetical reported capacity (beds)",
    min_value=120,
    max_value=280,
    value=int(round(default_capacity)),
    help="Used only as the denominator of a simulated occupancy percentage.",
)
observed_occupied = week_value(cursor, config.TARGET)
s1, s2 = st.columns(2)
if observed_occupied is None:
    s1.metric("Latest week under this capacity", "Not reported")
else:
    s1.metric(
        "Replay week under this capacity",
        f"{observed_occupied / assumed * 100:.1f}%",
    )
s2.metric(
    "Beyond-extract forecast under this capacity",
    f"{forward['predicted'] / assumed * 100:.1f}%",
)
scenario = go.Figure()
usable = shown[shown[config.TARGET].notna()]
scenario.add_trace(go.Scatter(
    x=usable["collection_week"],
    y=usable[config.TARGET] / assumed * 100.0,
    name="Simulation from observed occupied beds",
    mode="lines",
    line=dict(color=ui_theme.ACCENT),
))
if len(holdout):
    scenario.add_trace(go.Scatter(
        x=holdout["target_date"],
        y=holdout["predicted"] / assumed * 100.0,
        name="Simulation from predicted occupied beds",
        mode="lines",
        line=dict(color=ui_theme.NAVY, dash="dash"),
    ))
scenario.update_yaxes(title_text="Simulated occupancy %")
show(scenario, "Simulated occupancy using the selected hypothetical capacity", height=360)

st.subheader("Ablation on the locked test")
st.caption(
    "Same target, horizon, model family, and post-transition weeks. "
    "A lower MAE than A1 is predictive contribution under this protocol, not a causal effect. "
    "A4 and A5 use the same features."
)
view = study["metrics"][study["metrics"]["scenario"].isin(["post_test", "late_pre", "adult_comparison"])].copy()
view["forecast_mae"] = view["forecast_mae"].round(2)
view["forecast_rmse"] = view["forecast_rmse"].round(2)
view["forecast_r2"] = view["forecast_r2"].round(3)
view = view.rename(columns={
    "forecast_mae": "MAE",
    "forecast_rmse": "RMSE",
    "forecast_r2": "R2",
    "n_test": "Weeks",
    "horizon_weeks": "Horizon (weeks)",
    "variant": "Variant",
    "scenario": "Window",
})
show_table(view[["Variant", "Window", "MAE", "RMSE", "R2", "Weeks", "Horizon (weeks)"]])

st.subheader("Data quality")
quality = data_loader.quality_table(frame)
show_table(quality)
st.caption(
    "Blank means the source cell was empty. Suppressed means the source cell was the HHS sentinel for a small count. "
    "Suppressed COVID admissions are not plotted or modelled as zero. "
    f"Staffed occupancy is defined on {summary['staffed_occupancy_weeks']} weeks. "
    f"Adult occupancy is defined on {summary['adult_occupancy_weeks']} weeks."
)

evidence = dss_interface.build_evidence(frame, study)
st.download_button(
    "Download DSS evidence",
    data=json.dumps(evidence, indent=2, default=str),
    file_name="middlesex_dss_evidence.json",
    mime="application/json",
)

if st.session_state.hc_replay_playing:
    time.sleep(0.7)
    st.session_state.hc_replay_index = (cursor_index + 1) % weeks
    st.rerun()
