"""Ask Your Data: type a question, get an approved figure and where it came from."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from app.pages_extra import ACCENT
from src.assistant import EXAMPLES, Answer, Assistant

_HISTORY = "assistant_history"
_SHARES = {"Return rate", "Ordered again", "Churn risk"}
_MONEY = {"Revenue", "Returned", "Sold", "Predicted spend", "Past spend", "Average order"}


def _chart(answer: Answer, key: str) -> None:
    name, value = answer.chart
    over_time = name in ("Month", "Months since joining")
    if over_time:
        fig = px.line(answer.table, x=name, y=value, markers=True,
                      color_discrete_sequence=[ACCENT])
        fig.update_yaxes(rangemode="tozero")
    else:
        fig = px.bar(answer.table, x=value, y=name, orientation="h",
                     color_discrete_sequence=[ACCENT], labels={name: ""})
        fig.update_yaxes(categoryorder="array", categoryarray=answer.table[name].tolist()[::-1])
    axis = fig.update_yaxes if over_time else fig.update_xaxes
    if value in _SHARES:
        axis(tickformat=".0%")
    elif value in _MONEY:
        axis(tickprefix="£", tickformat=",")
    fig.update_layout(margin=dict(t=16, b=8, l=8, r=8), height=340)
    st.plotly_chart(fig, use_container_width=True, key=key)


def _table(table: pd.DataFrame) -> None:
    styles = {column: "{:.1%}" for column in table if column in _SHARES}
    styles |= {column: "£{:,.2f}" for column in table if column in _MONEY}
    if "Month" in table and pd.api.types.is_datetime64_any_dtype(table["Month"]):
        styles["Month"] = "{:%b %Y}"
    st.dataframe(table.style.format(styles), use_container_width=True, hide_index=True)


def _show(answer: Answer, key: str) -> None:
    if not answer.answered:
        st.warning(answer.text)
        st.caption("Try one of the example questions above, or ask about one figure at a time.")
        return
    st.markdown(answer.text)
    for note in answer.notes:
        st.caption(note)
    if answer.chart and len(answer.table) > 1:
        _chart(answer, key)
    with st.expander("Where this comes from"):
        st.markdown(f"**Read as:** {answer.understood}")
        st.markdown(f"**Meaning:** {answer.definition}")
        st.markdown(f"**Table:** `{answer.source}`")
        if answer.table is not None:
            _table(answer.table)


def assistant_page(aggregates: Any, predictions: pd.DataFrame) -> None:
    """Chat over the approved metrics, keeping this visit's questions on screen."""
    st.title("Ask Your Data")
    st.caption(
        "Ask about revenue, orders, products, countries, customers, segments, returns, "
        "retention, churn risk, predicted spend or recommended actions."
    )
    history = st.session_state.setdefault(_HISTORY, [])
    asked = None
    columns = st.columns(2)
    for number, example in enumerate(EXAMPLES):
        if columns[number % 2].button(example, key=f"example_{number}", use_container_width=True):
            asked = example
    asked = st.chat_input("Ask a question") or asked

    if asked:
        try:
            history.append((asked, Assistant(aggregates, predictions).ask(asked)))
        except FileNotFoundError as exc:
            st.error(f"{exc}")
            return
    for number, (question, answer) in enumerate(history):
        with st.chat_message("user"):
            st.text(question)
        with st.chat_message("assistant"):
            _show(answer, key=f"answer_{number}")
