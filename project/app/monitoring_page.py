"""Model Health: is the churn model still right, and is it time to retrain?"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.pages_analytics import _missing, _show
from app.pages_extra import ACCENT
from src.monitoring import read_report

_SECOND = "#EF6C00"
_STATUS = {"ok": "✅ Fine", "watch": "👀 Watch", "act": "🚨 Act"}


def _two_lines(checks: pd.DataFrame, lines: dict[str, str], title: str, tick: str) -> go.Figure:
    fig = go.Figure()
    for (column, name), colour, dash in zip(lines.items(), (ACCENT, _SECOND), ("solid", "dot")):
        fig.add_scatter(x=checks["date"], y=checks[column], name=name, mode="lines+markers",
                        line={"color": colour, "width": 2, "dash": dash}, marker={"size": 8})
    fig.update_layout(hovermode="x unified", height=320, yaxis={"title": title, "tickformat": tick},
                      legend={"orientation": "h", "y": 1.12, "x": 0})
    return fig


def monitoring_page(store_path: Path) -> None:
    """The replayed checks: accuracy, then size of the error, then drift."""
    st.title("Model Health")
    try:
        report = read_report(store_path)
    except FileNotFoundError as exc:
        _missing(exc)
        return
    checks = pd.DataFrame(report["checks"])
    checks["date"] = pd.to_datetime(checks["date"])
    known = checks.dropna(subset=["auc"])
    latest, newest = known.iloc[-1], checks.iloc[-1]
    st.caption(
        f"A replay of past data. The churn model is trained on "
        f"{pd.Timestamp(report['deployed']):%d %B %Y}, then left "
        f"alone and checked every 30 days. Outcomes are known {report['horizon_days']} days later."
    )

    cards = st.columns(4)
    cards[0].metric("Ranking skill (AUC)", f"{latest['auc']:.3f}",
                    help="Chance that a customer who left was ranked above one who stayed.")
    cards[1].metric("If retrained", f"{latest['auc_if_retrained']:.3f}",
                    delta=f"{latest['auc_if_retrained'] - latest['auc']:+.3f}", delta_color="off")
    cards[2].metric("Predicted / actual churn", f"{latest['predicted_over_actual']:.0%}",
                    help="100% means as many customers left as predicted.")
    cards[3].metric("Checks needing action", f"{(checks['status'] == 'act').sum()} of {len(checks)}")

    st.subheader("Does it still rank customers well?")
    _show(_two_lines(known, {"auc": "Never retrained", "auc_if_retrained": "Retrained each time"},
                     "AUC", ".2f"))
    gain = (known["auc_if_retrained"] - known["auc"]).max()
    st.caption(f"The most that retraining would have added at any check is {gain:.3f}.")

    st.subheader("Does it expect the right number of leavers?")
    _show(_two_lines(known, {"predicted_churn": "Predicted", "actual_churn": "Actual"},
                     "Customers who leave", ".0%"))
    worst = known.loc[(known["predicted_over_actual"] - 1).abs().idxmax()]
    st.caption(
        f"The largest miss was on {worst['date']:%d %B %Y}: predicted leavers were "
        f"{worst['predicted_over_actual']:.0%} of the actual number, or "
        f"{worst['predicted_over_actual_if_retrained']:.0%} with a retrained model."
    )

    st.subheader("Have the customers changed?")
    drift = pd.Series(newest["feature_drift"]).nlargest(8).rename_axis("Feature").reset_index(
        name="Drift")
    act = report["thresholds"]["drift"][1]
    fig = px.bar(drift, x="Drift", y="Feature", orientation="h", color_discrete_sequence=[ACCENT],
                 labels={"Drift": "Population stability index", "Feature": ""})
    fig.update_yaxes(categoryorder="total ascending")
    fig.add_vline(x=act, line_dash="dash", line_color="gray",
                  annotation_text=f"large change ({act})", annotation_position="top")
    fig.update_layout(height=340)
    _show(fig)
    st.caption(
        f"Model inputs on {newest['date']:%d %B %Y} compared with training. Drift is a warning, "
        "not proof of a problem: compare it with the accuracy above. Tenure always grows, because "
        "the data starts on a fixed date."
    )

    with st.expander("Every check"):
        table = checks[["date", "status", "score_drift", "auc", "auc_if_retrained",
                        "predicted_over_actual"]].assign(status=checks["status"].map(_STATUS))
        st.dataframe(table, hide_index=True, use_container_width=True, column_config={
            "date": st.column_config.DateColumn("Date"), "status": "Status",
            "score_drift": st.column_config.NumberColumn("Score drift", format="%.3f"),
            "auc": st.column_config.NumberColumn("AUC", format="%.3f"),
            "auc_if_retrained": st.column_config.NumberColumn("AUC if retrained", format="%.3f"),
            "predicted_over_actual": st.column_config.NumberColumn(
                "Predicted / actual", format="percent")})
