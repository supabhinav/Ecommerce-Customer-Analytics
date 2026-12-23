"""Answer plain-English questions from a fixed list of approved metrics.

Each question is read into one metric plus optional filters, grouping and
ranking, then answered from the tables the dashboard already uses. There is no
language model and no free-form query, so an answer is always a real figure.

Every word must be understood. "Revenue in France" and "profit in France" differ
by one word, and quietly ignoring it would give a confident wrong answer, so
anything unfamiliar is refused by name instead.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from typing import Any, Callable

import pandas as pd

from src.customer_analytics import retention_curve
from src.feature_engineering import SEGMENTS
from src.recommendation_engine import HIGH_CHURN_RISK

EXAMPLES = [
    "What was our revenue in 2011?",
    "Which country has the most customers?",
    "Top 5 products",
    "How many customers are likely to leave?",
    "Which products are returned the most?",
    "How many new customers come back after 3 months?",
    "What should we do for customer 12347?",
]

DEFINITIONS = {
    "revenue": "Money from orders, after taking off cancelled items.",
    "orders": "Orders with at least one item that was not cancelled.",
    "order value": "Revenue divided by the number of orders.",
    "customers": "Customers with at least one order that was not cancelled.",
    "returns": "Items cancelled more than a day after the order, at the price paid. "
               "The rate divides that by everything sold in the period.",
    "retention": "Of customers who first ordered in a given month, the share who ordered "
                 "again that many months later. The first month of data is left out, because "
                 "its customers were not all new.",
    "churn": "The model's estimate of the chance that a customer places no order in the "
             f"next 90 days. High risk means above {HIGH_CHURN_RISK:.0%}.",
    "forecast": "The model's estimate of spend over the next 90 days, allowing for "
                "customers who leave.",
    "actions": "The one action the recommendation rules pick for each customer.",
    "profile": "A customer's spending so far, with the models' scores for them.",
}

_MEASURES = [  # Longer phrases first: "return rate" must win over "return".
    ("order value", r"average order values?|average orders?|average basket|order values?|"
                    r"revenue per order|spend per order"),
    ("retention", r"retention(?: rate)?|come back|coming back|came back|buy again|order again|"
                  r"return to buy|retained"),
    ("returns", r"returned|returning|returns?|refunds?|refunded|sent back|send back"),
    ("churn", r"churn(?: risk|ing)?|(?:likely|about|going) to (?:leave|churn)|(?:at )?high risk|"
              r"at risk of leaving|leaving|risk of leaving"),
    ("forecast", r"(?:clv|lifetime value|forecast|(?:predicted|expected) (?:clv|spend|revenue)|"
                 r"will (?:\w+ )?spend|expected to spend)"
                 r"(?: (?:in|over|for) (?:the )?next 90 days?)?"),
    ("actions", r"recommended actions?|recommendations?|recommended|recommend|actions?|"
                r"should we do|next steps?"),
    ("revenue", r"revenue|sales|turnover|spend(?:s|ing)?|spent|sell(?:s|ing)?|sold|earn(?:ed)?"),
    ("orders", r"orders|invoices|order"),
]
_GROUPS = {
    "country": r"countr(?:y|ies)",
    "month": r"months?|monthly|when",
    "product": r"products?|items?",
    "segment": r"segments?|groups?",
}
_SEGMENT_WORDS = {
    "Champions": r"champions?(?: customers?)?",
    "Loyal Customers": r"loyal(?: customers?)?",
    "New Customers": r"new customers?",
    "At Risk": r"at risk(?: customers?)?",
    "Lost Customers": r"lost customers?",
}
_COUNTRY_ALIASES = {
    "uk": "United Kingdom", "britain": "United Kingdom", "ireland": "EIRE",
    "united states": "USA", "america": "USA", "uae": "United Arab Emirates",
    "south africa": "RSA",
}
_MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
_HIGH = r"top|most|highest|best(?: selling)?|biggest|largest|main|popular"
_LOW = r"lowest|least|fewest|smallest|bottom"
_NUMBERS = {word: n for n, word in enumerate(
    "one two three four five six seven eight nine ten eleven twelve".split(), start=1)}
_PEOPLE = r"customers?|buyers?|people|champions"
# Words that carry no meaning of their own. Anything that changes the question
# ("not", "and", "last", "to", "within", "will") must stay out of this list.
_FILLER = set(
    "a an the is are was were be do does did we our i me my you your of in for from at on "
    "with have has had get got give show tell list find what whats which who how much please "
    "can could there it its that total overall by per each value amount rate number "
    "buy buys bought purchase purchased purchases place placed make makes made about "
    "need needs come comes belong many".split()
)
_BAD_WHEN_HIGH = {"churn", "returns"}


class CannotAnswer(ValueError):
    """The question is outside the approved metrics. The message says why."""


@dataclass(frozen=True)
class Question:
    """What the assistant understood."""

    metric: str
    group: str | None = None
    country: str | None = None
    segment: str | None = None
    customer: int | None = None
    period: tuple[int, int | None] | None = None
    months_later: int | None = None
    ranking: str | None = None
    limit: int = 10
    by_rate: bool = False

    def filters(self) -> set[str]:
        names = ("group", "country", "segment", "customer", "period")
        return {name for name in names if getattr(self, name) is not None}

    def describe(self) -> str:
        parts = [self.metric.capitalize()]
        if self.group:
            parts.append(f"by {self.group}")
        if self.ranking:
            parts.append(f"{'highest' if self.ranking == 'high' else 'lowest'} first")
        parts += [str(value) for value in (self.segment, self.country) if value]
        if self.customer is not None:
            parts.append(f"customer {self.customer}")
        if self.period:
            parts.append(_period_name(self.period))
        if self.months_later:
            parts.append(f"after {_months(self.months_later)}")
        return " · ".join(parts)


@dataclass(frozen=True)
class Answer:
    """A reply, the rows behind it, and where they came from."""

    text: str
    answered: bool = True
    understood: str = ""
    definition: str = ""
    source: str = ""
    notes: list[str] = field(default_factory=list)
    table: pd.DataFrame | None = None
    chart: tuple[str, str] | None = None


# --------------------------------------------------------- Reading the question

class _Reader:
    """Crosses off each phrase as it is understood, leaving what was not."""

    def __init__(self, text: str) -> None:
        text = text.lower().replace("’", "'")
        text = re.sub(r"'s\b", "", text)
        self.text = " " + re.sub(r"[^\w]+", " ", text).strip() + " "

    def take(self, pattern: str, every: bool = False) -> re.Match | None:
        regex = re.compile(rf"\b(?:{pattern})\b")
        match = regex.search(self.text)
        if match:
            # The marker stops words on either side from joining into a new phrase.
            self.text = regex.sub(" | ", self.text, count=0 if every else 1)
        return match

    def leftovers(self) -> list[str]:
        return [word for word in self.text.replace("|", " ").split() if word not in _FILLER]


def _read_period(reader: _Reader) -> tuple[int, int | None] | None:
    names = "|".join(f"{name}[a-z]*" for name in _MONTHS)
    match = reader.take(rf"({names}) (20\d\d)")
    if match:
        return int(match[2]), _MONTHS.index(match[1][:3]) + 1
    match = reader.take(r"20\d\d")
    return (int(match[0]), None) if match else None


def _read_months_later(reader: _Reader) -> int | None:
    number = r"\d+|a|" + "|".join(_NUMBERS)
    match = reader.take(rf"(?:after )?({number}) (months?|years?)(?: later)?")
    if match is None:
        match = reader.take(r"month (\d+)")
        return int(match[1]) if match else None
    count = 1 if match[1] == "a" else _NUMBERS.get(match[1]) or int(match[1])
    return count * (12 if match[2].startswith("year") else 1)


def _read_ranking(reader: _Reader) -> tuple[str | None, int | None]:
    limit = None
    numbered = reader.take(rf"(?:({_HIGH})|({_LOW})) (\d+)") or \
        reader.take(rf"(\d+) (?:({_HIGH})|({_LOW}))")
    if numbered:
        limit = int(next(part for part in numbered.groups() if part and part.isdigit()))
        words = [part for part in numbered.groups() if part and not part.isdigit()]
        ranking = "high" if re.fullmatch(_HIGH, words[0]) else "low"
        best = words[0] == "best"
    else:
        match = reader.take(_HIGH)
        ranking, best = ("high", match[0] == "best") if match else (None, False)
        if match is None and reader.take(_LOW):
            ranking = "low"
    if ranking is None and reader.take("worst"):
        ranking = "worst"
    return ("best" if best else ranking), limit


def read_question(text: str, countries: list[str]) -> Question:
    """Turn a question into a metric and filters, or say what was not understood."""
    reader = _Reader(text)
    if not reader.text.strip():
        raise CannotAnswer("Type a question first.")

    counted = re.search(
        rf"\b(?:how many|number of) (?:\w+ ){{0,2}}?({_PEOPLE}|orders|invoices|products?|"
        r"items|countries|segments|months|returns)\b", reader.text)
    counting_people = bool(counted and re.fullmatch(_PEOPLE, counted[1]))

    customer = reader.take(r"customer (?:id |number )?(\d+)")
    # These contain "at risk", which on its own is the name of a segment.
    leaving = reader.take(r"at (?:high )?risk of (?:leaving|churn(?:ing)?)|at high risk")
    segment = next(
        (name for name in SEGMENTS if reader.take(_SEGMENT_WORDS[name])), None)

    names = {name.lower(): name for name in countries if name != "Unspecified"}
    names.update({k: v for k, v in _COUNTRY_ALIASES.items() if v in countries})
    match = reader.take("|".join(re.escape(n) for n in sorted(names, key=len, reverse=True)))
    country = names[match[0]] if match else None

    by_rate = bool(re.search(r"\brates?\b", reader.text))
    metrics = ["churn"] if leaving else []
    for metric, pattern in _MEASURES:
        if reader.take(pattern, every=True) and metric not in metrics:
            metrics.append(metric)
    if len(metrics) > 1:
        raise CannotAnswer(
            f"That asks about {' and '.join(metrics)} together. I can answer one at a time.")
    metric = metrics[0] if metrics else None

    months_later = _read_months_later(reader) if metric == "retention" else None
    period = _read_period(reader)
    ranking, limit = _read_ranking(reader)

    by_customer = reader.take(r"by customers?")
    if re.search(r"\bper customers?\b", reader.text):
        raise CannotAnswer("I don't have averages per customer.")
    groups = [name for name, pattern in _GROUPS.items() if reader.take(pattern)]
    asks_who = re.search(r"\bwho\b|\bwhich (?:customers|buyers|people)\b", reader.text)
    people = reader.take(_PEOPLE, every=True)

    leftovers = reader.leftovers()
    if leftovers:
        words = ", ".join(f'"{word}"' for word in dict.fromkeys(leftovers))
        raise CannotAnswer(f"I don't understand {words} here, so I won't guess.")
    if counted and not counting_people and metric != "orders":
        raise CannotAnswer(f"I can count customers and orders, but not {counted[1]}.")
    if counting_people and metric not in (None, "churn", "retention", "actions"):
        raise CannotAnswer(f"I can't count customers by their {metric}.")

    if by_customer:
        groups.append("customer")
    elif (people or asks_who) and not groups and not counting_people and customer is None:
        if asks_who or ranking:
            groups.append("customer")
    if len(groups) > 1:
        raise CannotAnswer(f"I can't split by {' and '.join(groups)} at the same time.")
    group = groups[0] if groups else None

    if customer is not None:
        if metric in ("returns", "retention", "orders", "order value"):
            raise CannotAnswer(f"I don't have {metric} for single customers here.")
        metric = "profile"
    elif metric is None:
        if group == "segment" and ranking == "best":
            metric = "revenue"
        elif counting_people or (people and group != "customer") or segment or group == "segment":
            metric = "customers"
        elif group:
            metric = "revenue"
        else:
            raise CannotAnswer("I couldn't tell which figure you want.")
    if metric == "retention" and segment == "New Customers":
        segment = None  # "New customers" here means people who just joined.

    if ranking in ("best", "worst"):
        good_is_high = metric not in _BAD_WHEN_HIGH
        ranking = "high" if (ranking == "best") == good_is_high else "low"
    if limit is not None and not 1 <= limit <= 50:
        raise CannotAnswer("I can list between 1 and 50 at a time.")
    return Question(
        metric=metric, group=group, country=country, segment=segment,
        customer=int(customer[1]) if customer else None, period=period,
        months_later=months_later, ranking=ranking, limit=limit or 10, by_rate=by_rate,
    )


# ------------------------------------------------------------------- Answering

def _money(value: float) -> str:
    return f"£{value:,.0f}"


def _months(count: int) -> str:
    return f"{count} month{'' if count == 1 else 's'}"


def _period_name(period: tuple[int, int | None]) -> str:
    year, month = period
    return str(year) if month is None else f"{pd.Timestamp(year, month, 1):%B %Y}"


def _allow(question: Question, *allowed: set[str]) -> None:
    """Refuse a combination of filters rather than drop one of them."""
    if question.filters() not in allowed:
        extra = " and ".join(sorted(question.filters())) or "no filter"
        raise CannotAnswer(f"I don't have {question.metric} for that combination ({extra}).")


class Assistant:
    """Answers questions from the dashboard's tables and saved predictions."""

    def __init__(self, aggregates: Any, predictions: pd.DataFrame) -> None:
        self._tables = aggregates
        self._customers = predictions
        self._handlers: dict[str, Callable[[Question], Answer]] = {
            "revenue": self._trade, "orders": self._trade, "order value": self._trade,
            "customers": self._count_customers, "returns": self._returns,
            "retention": self._retention, "churn": self._scores, "forecast": self._scores,
            "actions": self._actions, "profile": self._profile,
        }

    def ask(self, text: str) -> Answer:
        """Answer a question. Anything out of scope comes back with answered=False."""
        try:
            question = read_question(text, self._tables.country_revenue()["Country"].tolist())
            answer = self._handlers[question.metric](question)
        except CannotAnswer as exc:
            return Answer(text=str(exc), answered=False)
        return replace(
            answer, understood=question.describe(), definition=DEFINITIONS[question.metric])

    # Shared pieces

    def _scored(self) -> pd.DataFrame:
        if self._customers.empty:
            raise CannotAnswer("Customer predictions are missing. Train the models first.")
        return self._customers

    def _data_ends(self) -> pd.Timestamp:
        return pd.Timestamp(self._tables.kpis()["date_max"])

    def _months_in(self, frame: pd.DataFrame, question: Question) -> pd.DataFrame:
        """Rows of a monthly table inside the period asked about."""
        if question.period is None:
            return frame
        year, month = question.period
        dates = frame["InvoiceMonth"].dt
        rows = frame[(dates.year == year) & ((dates.month == month) | (month is None))]
        if rows.empty:
            first, last = frame["InvoiceMonth"].min(), frame["InvoiceMonth"].max()
            raise CannotAnswer(
                f"The data runs from {first:%B %Y} to {last:%B %Y}, "
                f"so it has nothing for {_period_name(question.period)}.")
        return rows

    def _coverage(self, rows: pd.DataFrame, question: Question) -> list[str]:
        """Say when a figure covers only part of the period in the question."""
        notes = []
        end = self._data_ends()
        if rows["InvoiceMonth"].max() == end.to_period("M").to_timestamp() \
                and not end.is_month_end:
            notes.append(f"The data stops on {end.day} {end:%B %Y}, so that month is incomplete.")
        if question.period and question.period[1] is None and rows["InvoiceMonth"].min().month > 1:
            first = rows["InvoiceMonth"].min()
            notes.append(f"The data starts in {first:%B %Y}.")
        return notes

    def _ranked(
        self, table: pd.DataFrame, name: str, value: str, question: Question,
        show: Callable[[float], str], subject: str, source: str, notes: list[str] | None = None,
    ) -> Answer:
        low = question.ranking == "low"
        table = table.sort_values(value, ascending=low, kind="stable").head(question.limit)
        table = table.reset_index(drop=True)
        first = table.iloc[0]
        text = (f"**{first[name]}** has the {'lowest' if low else 'highest'} {subject}: "
                f"**{show(first[value])}**.")
        if len(table) > 1:
            rest = [f"{row[name]} ({show(row[value])})" for _, row in table.iloc[1:3].iterrows()]
            text += f" Next: {' and '.join(rest)}."
        return Answer(text, table=table, chart=(name, value), source=source, notes=notes or [])

    def _by_month(
        self, rows: pd.DataFrame, value: str, question: Question,
        show: Callable[[float], str], subject: str, source: str,
    ) -> Answer:
        notes = self._coverage(rows, question)
        if question.ranking is None:
            table = rows[["InvoiceMonth", value]].rename(columns={"InvoiceMonth": "Month"})
            text = (f"{subject.capitalize()} by month, from "
                    f"{table['Month'].iloc[0]:%B %Y} to {table['Month'].iloc[-1]:%B %Y}.")
            return Answer(text, table=table.reset_index(drop=True), chart=("Month", value),
                          source=source, notes=notes)
        end = self._data_ends()
        if question.ranking == "low" and not end.is_month_end and len(rows) > 1:
            # Nine days of trading would always win "lowest month".
            rows = rows[rows["InvoiceMonth"] < end.to_period("M").to_timestamp()]
            notes = [f"{end:%B %Y} is left out because the data stops on day {end.day}."]
        table = rows.assign(Month=rows["InvoiceMonth"].dt.strftime("%B %Y"))
        return self._ranked(table[["Month", value]], "Month", value, question, show, subject,
                            source, notes)

    # Metrics

    def _trade(self, question: Question) -> Answer:
        _allow(question, set(), {"period"}, {"country"}, {"group"}, {"group", "period"})
        column, show = {
            "revenue": ("Revenue", _money),
            "orders": ("Orders", lambda v: f"{v:,.0f}"),
            "order value": ("Average order", lambda v: f"£{v:,.2f}"),
        }[question.metric]
        subject = "average order value" if question.metric == "order value" else question.metric
        add_average = lambda f: f.assign(**{"Average order": f["Revenue"] / f["Orders"]})  # noqa: E731

        if question.group and question.group not in ("month", "country") and question.period:
            raise CannotAnswer(f"I don't have {question.metric} by {question.group} for a period.")
        if question.group == "country":
            if question.period:
                raise CannotAnswer(f"I don't have {question.metric} by country for a period.")
            table = add_average(self._tables.country_revenue())
            table = table[table["Country"] != "Unspecified"]
            return self._ranked(table[["Country", column]], "Country", column, question, show,
                                subject, "country_revenue")
        if question.group == "product":
            if question.metric != "revenue":
                raise CannotAnswer(f"I don't have {question.metric} by product.")
            if question.ranking == "low":
                raise CannotAnswer("I only keep the 200 best-selling products, not the lowest.")
            table = self._tables.top_products()[["Description", "Revenue", "Units"]]
            return self._ranked(table.rename(columns={"Description": "Product"}), "Product",
                                "Revenue", question, show, subject, "top_products")
        if question.group in ("customer", "segment"):
            people = self._scored().rename(columns={"Monetary": "Revenue", "Frequency": "Orders"})
            if question.group == "segment":
                table = people.groupby("ClusterLabel", as_index=False)[["Revenue", "Orders"]].sum()
                table = table.rename(columns={"ClusterLabel": "Segment"})
            else:
                table = people.assign(Customer="Customer " + people["CustomerID"].astype(str))
            name = question.group.capitalize()
            return self._ranked(add_average(table)[[name, column]], name, column, question, show,
                                subject, "customer_predictions")
        if question.country:
            row = self._tables.country_revenue().set_index("Country").loc[question.country]
            value = row["Revenue"] / row["Orders"] if column == "Average order" else row[column]
            return Answer(f"{subject.capitalize()} in {question.country}: **{show(value)}**.",
                          source="country_revenue")

        rows = add_average(self._months_in(self._tables.monthly_revenue(), question))
        if question.group == "month":
            return self._by_month(rows, column, question, show, subject, "monthly_revenue")
        value = rows["Revenue"].sum() / rows["Orders"].sum() if column == "Average order" \
            else rows[column].sum()
        when = f" in {_period_name(question.period)}" if question.period else " over all the data"
        return Answer(f"{subject.capitalize()}{when}: **{show(value)}**.",
                      source="monthly_revenue", notes=self._coverage(rows, question))

    def _count_customers(self, question: Question) -> Answer:
        _allow(question, set(), {"country"}, {"segment"}, {"period"}, {"group"},
               {"group", "period"})
        show = lambda v: f"{v:,.0f}"  # noqa: E731
        if question.segment or question.group == "segment":
            people = self._scored()
            if question.period:
                raise CannotAnswer("Segments describe customers today, not in a past period.")
            counts = people["ClusterLabel"].value_counts()
            if question.segment:
                count = int(counts.get(question.segment, 0))
                return Answer(f"**{count:,}** customers are in the {question.segment} segment, "
                              f"{count / len(people):.0%} of all customers.",
                              source="customer_predictions")
            table = counts.rename_axis("Segment").reset_index(name="Customers")
            return self._ranked(table, "Segment", "Customers", question, show,
                                "number of customers", "customer_predictions")
        if question.country:
            row = self._tables.country_revenue().set_index("Country").loc[question.country]
            return Answer(f"**{row['Customers']:,.0f}** customers are in {question.country}.",
                          source="country_revenue")
        if question.group == "country" and not question.period:
            table = self._tables.country_revenue()[["Country", "Customers"]]
            return self._ranked(table[table["Country"] != "Unspecified"], "Country", "Customers",
                                question, show, "number of customers", "country_revenue")
        if question.group and question.group != "month":
            raise CannotAnswer(f"I don't have customers by {question.group} for that.")
        if question.group == "month" or (question.period and question.period[1]):
            rows = self._months_in(self._tables.monthly_revenue(), question)
            if question.group:
                return self._by_month(rows, "Customers", question, show, "number of customers",
                                      "monthly_revenue")
            return Answer(f"**{rows['Customers'].iloc[0]:,.0f}** customers ordered in "
                          f"{_period_name(question.period)}.", source="monthly_revenue",
                          notes=self._coverage(rows, question))
        if question.period:
            raise CannotAnswer(
                "I can count customers for one month or for all the data, but not for a year: "
                "adding up months would count the same people twice.")
        return Answer(f"We have **{self._tables.kpis()['unique_customers']:,}** customers.",
                      source="kpis")

    def _returns(self, question: Question) -> Answer:
        _allow(question, set(), {"period"}, {"group"}, {"group", "period"})
        percent = lambda v: f"{v:.1%}"  # noqa: E731
        if question.group in ("product", "customer"):
            if question.period:
                raise CannotAnswer(f"I don't have returns by {question.group} for a period.")
            if question.ranking == "low":
                raise CannotAnswer("Most products and customers have no returns, so a lowest-first "
                                   "list would not tell you anything.")
            by_product = question.group == "product"
            table = self._tables.returns_products() if by_product \
                else self._tables.returns_customers()
            name = "Product" if by_product else "Customer"
            table = table.assign(**{name: table["Description"] if by_product
                                    else "Customer " + table["CustomerID"].astype(str)})
            table = table.rename(columns={"ReturnRate": "Return rate"})
            notes = []
            if question.by_rate:
                table = table[table["Sold"] >= 1000]
                notes = ["Only counts those with at least £1,000 sold, so a single "
                         "returned item cannot top the list."]
            column, show, subject = ("Return rate", percent, "return rate") if question.by_rate \
                else ("Returned", _money, "value of returns")
            return self._ranked(table[[name, "Returned", "Sold", "Return rate"]], name, column,
                                question, show, subject, f"returns_{question.group}s", notes)
        if question.group not in (None, "month"):
            raise CannotAnswer(f"I don't have returns by {question.group}.")
        rows = self._months_in(self._tables.returns_monthly(), question)
        if question.group:
            rows = rows.rename(columns={"ReturnRate": "Return rate"})
            if question.by_rate:
                return self._by_month(rows, "Return rate", question, percent, "return rate",
                                      "returns_monthly")
            return self._by_month(rows, "Returned", question, _money, "value of returns",
                                  "returns_monthly")
        returned, sold = rows["Returned"].sum(), rows["Sold"].sum()
        when = f"in {_period_name(question.period)}" if question.period else "in total"
        return Answer(f"Customers returned **{_money(returned)}** of goods bought {when}, "
                      f"a return rate of **{returned / sold:.1%}**.",
                      source="returns_monthly", notes=self._coverage(rows, question))

    def _retention(self, question: Question) -> Answer:
        _allow(question, set(), {"group"})
        if question.group not in (None, "month") or question.ranking:
            raise CannotAnswer("I can only show retention by months since the first order.")
        curve = retention_curve(self._tables.cohorts()).set_index("MonthsSince")["Retention"]
        curve = curve[curve.index >= 1]
        if curve.empty:
            raise CannotAnswer("There is not enough history to measure retention yet.")
        if question.months_later is not None:
            if question.months_later not in curve.index:
                raise CannotAnswer(f"I have retention for 1 to {curve.index.max()} months.")
            share = curve.loc[question.months_later]
            return Answer(f"**{share:.1%}** of new customers order again "
                          f"{_months(question.months_later)} after joining.", source="cohorts")
        table = curve.rename("Ordered again").rename_axis("Months since joining").reset_index()
        return Answer(f"**{curve.iloc[0]:.1%}** of new customers order again the month after "
                      f"joining. After {_months(int(curve.index.max()))} it is "
                      f"{curve.iloc[-1]:.1%}.", source="cohorts", table=table,
                      chart=("Months since joining", "Ordered again"))

    def _scores(self, question: Question) -> Answer:
        """Churn risk and predicted spend, both saved per customer."""
        _allow(question, set(), {"segment"}, {"group"}, {"group", "segment"})
        churn = question.metric == "churn"
        people = self._scored()
        if question.segment:
            people = people[people["ClusterLabel"] == question.segment]
            if people.empty:
                raise CannotAnswer(f"No customers are in the {question.segment} segment.")
        column = "Churn risk" if churn else "Predicted spend"
        show = (lambda v: f"{v:.0%}") if churn else _money
        subject = "churn risk" if churn else "predicted spend"
        people = people.rename(columns={
            "ChurnProbability": "Churn risk", "PredictedCLV": "Predicted spend",
            "ClusterLabel": "Segment"})
        source = "customer_predictions"

        if question.group == "customer":
            table = people.assign(Customer="Customer " + people["CustomerID"].astype(str))
            return self._ranked(table[["Customer", column, "Monetary", "Segment"]].rename(
                columns={"Monetary": "Past spend"}), "Customer", column, question, show, subject,
                source)
        if question.group == "segment" and not question.segment:
            table = people.groupby("Segment", as_index=False)[column].agg(
                "mean" if churn else "sum")
            return self._ranked(table, "Segment", column, question, show,
                                f"average {subject}" if churn else f"total {subject}", source)
        if question.group:
            raise CannotAnswer(f"I don't have {subject} by {question.group}.")
        who = f"{question.segment} customers" if question.segment else "customers"
        if churn:
            high = int((people[column] > HIGH_CHURN_RISK).sum())
            return Answer(f"**{high:,}** of {len(people):,} {who} are at high "
                          f"risk of leaving. The average risk is {people[column].mean():.0%}.",
                          source=source)
        return Answer(f"All {len(people):,} {who} together are predicted to spend **{_money(people[column].sum())}** "
                      f"over the next 90 days, about {_money(people[column].mean())} each.",
                      source=source,
                      notes=["This is an estimate. In past tests, totals were too high in some "
                             "periods and too low in others."])

    def _actions(self, question: Question) -> Answer:
        _allow(question, set(), {"segment"})
        people = self._scored()
        if question.segment:
            people = people[people["ClusterLabel"] == question.segment]
            if people.empty:
                raise CannotAnswer(f"No customers are in the {question.segment} segment.")
        table = people["RecommendedActions"].value_counts().rename_axis("Action").reset_index(
            name="Customers")
        who = f"{question.segment} customers" if question.segment else "customers"
        return Answer(f"The most common action for {who} is **{table['Action'].iloc[0]}**, "
                      f"for {table['Customers'].iloc[0]:,} of {len(people):,}.",
                      table=table, chart=("Action", "Customers"), source="customer_predictions")

    def _profile(self, question: Question) -> Answer:
        _allow(question, {"customer"})
        people = self._scored()
        match = people[people["CustomerID"] == question.customer]
        if match.empty:
            raise CannotAnswer(f"There is no customer {question.customer} in the data.")
        row = match.iloc[0]
        orders = int(row["Frequency"])
        return Answer(
            f"**Customer {question.customer}** is in the {row['ClusterLabel']} segment. They "
            f"have spent {_money(row['Monetary'])} over {orders:,} order"
            f"{'' if orders == 1 else 's'}, have a {row['ChurnProbability']:.0%} risk of leaving, "
            f"and are predicted to spend {_money(row['PredictedCLV'])} in the next 90 days. "
            f"Suggested action: **{row['RecommendedActions']}**.",
            source="customer_predictions")
