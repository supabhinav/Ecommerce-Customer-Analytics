"""SQL Reports: business questions, their answers, and the SQL behind them."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from app.pages_analytics import _missing, _show
from app.pages_extra import ACCENT
from src.warehouse import load_reports, read_reports

_PERCENT = ("share", "retention", "growth", "rate")
_MONEY = ("revenue", "average_order", "last_year", "this_year", "sold", "returned",
          "three_month_average")


def _is_percent(column: str) -> bool:
    return any(word in column for word in _PERCENT)


def _label(column: str) -> str:
    return column.replace("_", " ").capitalize()


def _formats(table: pd.DataFrame) -> dict:
    """Column headings and units, worked out from the column names."""
    formats: dict = {}
    for column in table:
        if _is_percent(column):
            formats[column] = st.column_config.NumberColumn(_label(column), format="percent")
        elif column.startswith(_MONEY):
            formats[column] = st.column_config.NumberColumn(_label(column), format="£%,.0f")
        elif pd.api.types.is_float_dtype(table[column]):
            formats[column] = st.column_config.NumberColumn(_label(column), format="%.1f")
        else:
            formats[column] = _label(column)
    return formats


def sql_reports_page(store_path: Path) -> None:
    """Choose a question; see the answer as a chart and table, then the query."""
    st.title("SQL Reports")
    st.caption("Each answer comes from one SQL query on a star schema of the cleaned orders.")
    try:
        answers = read_reports(store_path)
    except FileNotFoundError as exc:
        _missing(exc)
        return
    report = st.selectbox(
        "Question", load_reports(), format_func=lambda item: item.question, key="sql_question")
    table = answers[report.name]
    st.subheader(report.title)
    if table.empty:
        st.info("There is not enough data to answer this.")
        return

    if report.chart:
        label, value = report.chart
        money = value.startswith(_MONEY)
        axes = {label: _label(label), value: _label(value) + (" (£)" if money else "")}
        if label == "month":
            fig = px.line(table, x=label, y=value, labels=axes,
                          color_discrete_sequence=[ACCENT], markers=True)
            fig.update_yaxes(rangemode="tozero")
        else:
            fig = px.bar(table, x=value, y=label, orientation="h", labels=axes,
                         color_discrete_sequence=[ACCENT])
            fig.update_yaxes(type="category", categoryorder="array", title="",
                             categoryarray=table[label].astype(str)[::-1])
            fig.update_layout(height=max(260, 32 * len(table) + 90))
        if _is_percent(value):
            fig.update_layout(**{"yaxis" if label == "month" else "xaxis": {"tickformat": ".0%"}})
        _show(fig)
    st.dataframe(table, column_config=_formats(table), use_container_width=True, hide_index=True)
    with st.expander("See the SQL"):
        st.code(report.sql, language="sql")
