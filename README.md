# Re-identifying Drivers in De-identified Trip Data: A Unity Catalog Release Workflow

Companion demo for a Data + AI Summit 2027 breakout.

**[View the notebook with results](https://deterministic-systems-lab.github.io/dais-2027-privacy-demo/)**

A synthetic pooled fleet is published under Chicago's taxi de-identification recipe: 15-minute times, census tracts (as H3 cells) instead of coordinates, and low-count suppression. A driver-matching attack then picks the right driver among 400 from three known days 64% of the time, against 0.25% by chance. The notebook closes with a Unity Catalog release workflow: column masks, row filters, a shared view and small-cell aggregates.

## Run it

1. Import `dais2027_privacy_demo.py` into a Databricks workspace (DBR 17+ or serverless; Free Edition works).
2. In the parameters cell, set `CATALOG` to a catalog you can create a schema in (`workspace` on Free Edition, often `main` elsewhere).
3. Run all. Sections 1 to 3 create a schema and one table. Section 4 adds functions, column masks, a row filter and a view. After 4a, the row filter hides every row unless you belong to a `depot_N` or `privacy_privileged` account group.

## Ground rules

- All data is synthetic. Do not point this at a real driver dataset.
- Chicago's recipe is used as a published standard, and the city deserves credit for publishing its method. Its real data is not touched.
- Attaching a real identity is cited from published work (NYC taxi data, Tockar 2014), never performed.
- This demonstrates re-identification risk. It is not legal advice.

The numbers are closed-world (the attacker chooses among 400 known drivers) on synthetic territories. Read them as a demonstration that the pattern survives the recipe, not as a rate for Chicago's data.
