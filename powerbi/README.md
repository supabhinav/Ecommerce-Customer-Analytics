# Power BI dashboard

![Power BI page showing revenue down 2.3% in a year and what caused it](dashboard.jpg)

One page on what changed in a year, for a sales or marketing manager:

- Sales this year (December 2010 to November 2011) against the year before
- Where the change came from: new customers, those who left, and those who stayed but spent more or less
- Which customer segments bring in the money
- Customers likely to leave, with the most valuable first

Country and Segment filters apply to the whole page.

## Open it

1. Install Power BI Desktop. It is free and runs on Windows.
2. Open `powerbi/CustomerAnalytics.pbip`.
3. Click **Refresh**. If asked how to sign in to GitHub, choose **Anonymous**.

The data loads from this repository. To use your own copy, open **Transform data > Edit parameters**
and set `DataFolder` to the full path of `powerbi/data`.

## How it is built

`Sales` holds one row per customer per month. It joins to `Customers` and `Months`, so filters flow one
way. Every number on the page is a named DAX measure in
`CustomerAnalytics.SemanticModel/definition/tables/Sales.tmdl`.

The report is saved as text files, so changes can be reviewed on GitHub like code.

After retraining, run `python scripts/export_powerbi.py`. A test fails if the dashboard's data no
longer matches the app's.

## Read with care

- December 2011 is left out because the data stops on the 9th.
- "Likely to leave" means a modelled chance above 70% of buying nothing for 90 days.
- Country and Segment describe the customer now, not at the time of each sale.
