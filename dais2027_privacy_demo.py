# Databricks notebook source
# MAGIC %md
# MAGIC # Re-identifying Drivers in De-identified Trip Data: A Unity Catalog Release Workflow
# MAGIC
# MAGIC Companion demo for the Data + AI Summit 2027 breakout.
# MAGIC
# MAGIC **What this does**
# MAGIC 1. Generates a synthetic pooled vehicle fleet (drivers rotate through shared vehicles).
# MAGIC 2. Applies Chicago's published taxi de-identification recipe (15-min rounding, H3 tract/community-area locations, low-count suppression).
# MAGIC 3. Runs a driver-matching attack: the attacker knows a few days of each of 400 drivers and must name the driver behind every other vehicle-day, whatever vehicle they drove.
# MAGIC 4. Shows the Unity Catalog release workflow that governs the data instead of shipping a de-identified extract.
# MAGIC
# MAGIC **Safety / ethics (read before editing)**
# MAGIC - All data here is **synthetic**. Do not point this at a real driver dataset.
# MAGIC - The naming step (attaching a real identity) is **cited from published work (NYC, Tockar 2014), never performed**. This notebook stops at matching, on fabricated drivers.
# MAGIC - Chicago's recipe is used only as a published standard, and the city deserves credit for publishing its method. Its stated goal was protecting passengers and companies; drivers in a pooled fleet are a different case. Chicago's real data is not touched.
# MAGIC
# MAGIC **Prereqs**
# MAGIC - DBR 17.0+ (H3 SQL functions on all compute types).
# MAGIC - For the defense section: an existing Unity Catalog catalog where you can create a schema, tables and functions, plus (optionally) privileges for ABAC policies / shares.
# MAGIC - Optional: `tmlt.analytics` to turn the differential-privacy sketch in 4e into a real release.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 0. Parameters

# COMMAND ----------

CATALOG = "workspace"         # an existing catalog you can create a schema in ("workspace" on Free Edition, often "main" elsewhere)
SCHEMA  = "telemetry_privacy_demo"

N_DRIVERS   = 400            # closed-world size the attacker chooses among (chance = 1/400 = 0.25%)
DEPOTS      = 8
DAYS        = 20
RES_TRACT   = 8               # H3 res 8 ~ 0.74 km^2, close to a Chicago census tract (~0.76 km^2 avg)
RES_CA      = 7               # H3 res 7 ~ community area (coarser fallback)
SUPPRESS_K  = 3               # Chicago: tract shown only if its (tract,15-min) bucket has >= 3 trips
BG_SCALE    = 10              # modeled other-city traffic; 10 -> ~17% suppressed, 5 -> ~34% (see note)
KNOWN_DAYS  = 3               # how many days of the target the attacker already knows
W_PLACES    = 2               # place-sieve weight vs speed/start; chosen on seed 0, reported on seeds 1-2
SEED        = 1               # 0 was used to choose W_PLACES; 1 and 2 are the held-out runs

import math
LAT0, LON0 = 41.88, -87.63    # a city origin for projecting synthetic metres -> lat/lng
KY = 111320.0
KX = KY * math.cos(math.radians(LAT0))

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")
spark.sql(f"USE CATALOG {CATALOG}")      # SQL cells below use unqualified names
spark.sql(f"USE SCHEMA {SCHEMA}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Synthetic pooled fleet
# MAGIC Each driver has a home depot, eight regular stops near it, a typical shift start and a typical speed. Vehicles are
# MAGIC reshuffled within each depot's pool every day, so a vehicle id identifies a vehicle, never a person. We generate
# MAGIC the fleet on the Spark driver node with numpy, then hand it to Spark — in production this stage is your telemetry pipeline.

# COMMAND ----------

import numpy as np, pandas as pd

def generate_fleet(seed=SEED, n=N_DRIVERS, depots=DEPOTS, days=DAYS, W=40000):
    r = np.random.default_rng(seed)
    cust = r.uniform(0, W, (3000, 2))
    dep  = r.uniform(0, W, (depots, 2))
    dd   = r.integers(depots, size=n)
    start= r.normal(450, 60, n)          # shift start, minutes past midnight
    spd  = r.uniform(8, 14, n)           # m/s-ish territory speed
    near = [np.argsort(np.linalg.norm(cust - dep[dd[i]], axis=1))[:400] for i in range(n)]
    reg  = [r.choice(near[i], 8, replace=False) for i in range(n)]
    rows = []
    for day in range(days):
        veh = np.empty(n, int)
        for g in range(depots):          # rotate vehicles within each depot pool
            m = np.where(dd == g)[0]; veh[m] = r.permutation(m)
        for i in range(n):
            base = dep[dd[i]]; t = day*1440 + r.normal(start[i], 15); pos = base
            k = r.integers(4, 9)                         # stops before returning to the depot
            for j in range(k + 1):
                dest = base if j == k else (             # last leg returns to the depot
                    cust[reg[i][r.integers(8)]] if r.random() < 0.5 else cust[r.choice(near[i])])
                L = np.abs(dest - pos).sum()
                if L < 800: continue
                dur = L / (spd[i] * r.uniform(.85, 1.15) * 60)
                rows.append((i, int(veh[i]), int(dd[i]), day, float(pos[0]), float(pos[1]),
                             float(dest[0]), float(dest[1]), float(t), float(dur*60), float(L/1609.34)))
                pos = dest; t += dur + r.lognormal(3.3, .6)
    return pd.DataFrame(rows, columns=["driver","vehicle","depot","day","sx","sy","ex","ey","t0","secs","miles"])

pdf = generate_fleet()
raw = spark.createDataFrame(pdf)
print(f"{raw.count():,} synthetic trips, {pdf.driver.nunique()} drivers")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. H3 indexing in Spark (the scalable, Databricks-native step)
# MAGIC Project the synthetic metres back to lat/lng, then index each endpoint to an H3 cell with the built-in
# MAGIC `h3_longlatash3`. Res 8 stands in for a census tract; `h3_toparent` to res 7 is the community-area fallback.

# COMMAND ----------

from pyspark.sql import functions as F

indexed = (raw
    .withColumn("plat", F.lit(LAT0) + F.col("sy")/F.lit(KY))
    .withColumn("plng", F.lit(LON0) + F.col("sx")/F.lit(KX))
    .withColumn("dlat", F.lit(LAT0) + F.col("ey")/F.lit(KY))
    .withColumn("dlng", F.lit(LON0) + F.col("ex")/F.lit(KX))
    .withColumn("pickup_tract",  F.expr(f"h3_longlatash3(plng, plat, {RES_TRACT})"))
    .withColumn("dropoff_tract", F.expr(f"h3_longlatash3(dlng, dlat, {RES_TRACT})"))
    .withColumn("pickup_ca",     F.expr(f"h3_toparent(pickup_tract, {RES_CA})"))
    .withColumn("dropoff_ca",    F.expr(f"h3_toparent(dropoff_tract, {RES_CA})"))
    .withColumn("start_15", (F.floor(F.col("t0")/15)*15).cast("long"))
    .withColumn("end_15",   (F.floor((F.col("t0")+F.col("secs")/60)/15)*15).cast("long")))

# The governed table holds what the fleet actually records. `driver` is the answer key (real telemetry doesn't have
# it), and the projected coordinates are only needed to index; if you keep raw lat/lng, mask them in 4a as well.
# Dropped first so a re-run starts without 4a's mask and row filter.
spark.sql(f"DROP TABLE IF EXISTS {CATALOG}.{SCHEMA}.trips_raw")
(indexed.select("vehicle","depot","day","pickup_tract","dropoff_tract","pickup_ca","dropoff_ca",
                "start_15","end_15","secs","miles")
    .write.saveAsTable(f"{CATALOG}.{SCHEMA}.trips_raw"))
display(indexed.select("driver","vehicle","day","pickup_tract","dropoff_tract","start_15").limit(5))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Chicago's recipe + the attack (demo scale, in pandas)
# MAGIC The published recipe suppresses a tract when its (tract, 15-min) bucket holds fewer than three trips. Real
# MAGIC suppression depends on **all** city traffic, not just this fleet, so we model other traffic as a per-cell
# MAGIC Poisson rate with a midday peak; `BG_SCALE` sets the volume. 10 -> about 17% of fleet trips suppressed, 5 -> about 34%,
# MAGIC bracketing Chicago's published range of roughly 20% to a third. At demo scale we collect to the driver node; at
# MAGIC production scale the same logic is a Spark window count plus the modeled background.

# COMMAND ----------

def apply_recipe(df, bg_scale=BG_SCALE, k=SUPPRESS_K, seed=SEED):
    r = np.random.default_rng(1000+seed); d = df.copy()
    allc = pd.unique(np.r_[d.pickup_tract.values, d.dropoff_tract.values])
    lam  = dict(zip(allc, bg_scale * r.lognormal(0, 1.3, len(allc))))
    tod  = lambda t: 0.4 + np.exp(-(((t % 1440) - 780)/300)**2)   # busier midday
    def kept(cells, times):
        g = pd.DataFrame({"c": cells, "t": times})
        fleet_n = g.groupby(["c","t"])["c"].transform("size")
        u  = g.drop_duplicates()
        bg = pd.Series(r.poisson([lam[c]*tod(t) for c, t in zip(u.c, u.t)]),
                       index=pd.MultiIndex.from_frame(u))
        total = fleet_n.values + bg.reindex(pd.MultiIndex.from_frame(g)).values
        return total >= k
    keep = kept(d.pickup_tract, d.start_15) & kept(d.dropoff_tract, d.end_15)
    d["suppressed"] = ~keep
    d["loc"] = np.where(keep, d.pickup_tract, d.pickup_ca)        # what the attacker sees for the pickup
    d["spd"] = d.miles / (d.secs/3600)
    return d

def driver_match_attack(d, known_days=KNOWN_DAYS, seed=SEED, w_places=W_PLACES):
    r = np.random.default_rng(seed)
    vd = d.groupby(["vehicle","day"]); key = vd.driver.first()
    lab = key.values; ids = np.unique(lab); days = int(d.day.max())+1
    ref = np.zeros((lab.max()+1, days), bool)
    for i in ids: ref[i, r.choice(days, min(known_days, days), replace=False)] = True
    isref = ref[lab, key.index.get_level_values(1)]
    vocab = {v:i for i,v in enumerate(pd.unique(d["loc"]))}
    X = np.zeros((len(key), len(vocab))); pos = {k:i for i,k in enumerate(key.index)}
    for (v,dy), g in vd:
        for l in g["loc"]: X[pos[(v,dy)], vocab[l]] += 1
    sp = vd.spd.median().values; st = (vd.start_15.min() % 1440).values
    idf = np.log(len(X)/(1+(X>0).sum(0))); Xw = X*idf
    Xw /= np.linalg.norm(Xw, axis=1, keepdims=True) + 1e-9
    P = np.zeros((ids.max()+1, len(vocab)))
    for i in ids:
        m = isref & (lab==i)
        if m.any(): P[i] = Xw[m].mean(0)
    P /= np.linalg.norm(P, axis=1, keepdims=True) + 1e-9
    ps  = np.array([np.median(sp[isref&(lab==i)]) if (isref&(lab==i)).any() else 0 for i in range(ids.max()+1)])
    pst = np.array([np.mean(st[isref&(lab==i)])  if (isref&(lab==i)).any() else 0 for i in range(ids.max()+1)])
    T = ~isref
    score = (Xw[T] @ P.T) * w_places \
          - ((sp[T][:,None]-ps)/max(np.std(sp),.3))**2/2 \
          - ((st[T][:,None]-pst)/max(np.std(st),5))**2/2
    top1 = (score.argmax(1) == lab[T]).mean()
    return top1, d["suppressed"].mean(), len(ids)

trips = indexed.toPandas()    # not trips_raw: that has no answer key, and 4a masks it
pub   = apply_recipe(trips)
top1, supp, n = driver_match_attack(pub)
print(f"{n} drivers | {supp:.0%} of trips had their tract suppressed | "
      f"right driver among {n} from {KNOWN_DAYS} known days: {top1:.0%}  (chance {1/n:.2%})")

# COMMAND ----------

# MAGIC %md
# MAGIC At these defaults the demo lands near 64% at 3 known days and about 80% at 10, against a 0.25% chance baseline.
# MAGIC `W_PLACES` was chosen on seed 0; seed 2 lands within a point. `BG_SCALE = 5` (about 34% suppressed) costs about six
# MAGIC points at 3 days. Raising `N_DRIVERS` lowers the rate (a harder closed world) but it stays orders above chance.
# MAGIC
# MAGIC **Takeaway so far.** Every rule in the recipe was applied, yet a handful of ordinary sightings of one driver
# MAGIC pick them out of the crowd. The vehicle id never mattered; the *pattern* of where and when they work is the
# MAGIC identifier. Attaching a real name is a further, documented step (NYC 2013 taxi data, Tockar 2014) that this
# MAGIC notebook does not perform.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. What holds: a Unity Catalog release workflow
# MAGIC Instead of shipping a de-identified extract, keep the raw trips governed in Unity Catalog and let the governance
# MAGIC layer decide what each consumer sees. The cells below target a UC-enabled workspace.

# COMMAND ----------

# MAGIC %md
# MAGIC ### 4a. Classify, then mask and filter at the table (GA)
# MAGIC Table-level column masks and row filters are enforced by UC on every read. Here: coarsen both H3 tract columns to
# MAGIC their community area for non-privileged readers, and filter rows to the depots a reader is entitled to.

# COMMAND ----------

# MAGIC %sql
# MAGIC -- Column mask: privileged readers see the tract; everyone else sees its res-7 parent (RES_CA), the community area.
# MAGIC -- One argument, so the same function works on any location column and as an ABAC policy (4b).
# MAGIC CREATE OR REPLACE FUNCTION mask_tract(tract BIGINT)
# MAGIC   RETURN CASE WHEN is_account_group_member('privacy_privileged') THEN tract ELSE h3_toparent(tract, 7) END;
# MAGIC
# MAGIC -- Row filter: a reader sees only depots whose account group (depot_0 ... depot_7) they belong to.
# MAGIC CREATE OR REPLACE FUNCTION depot_filter(depot BIGINT)
# MAGIC   RETURN is_account_group_member('privacy_privileged')
# MAGIC       OR is_account_group_member(concat('depot_', CAST(depot AS STRING)));
# MAGIC
# MAGIC ALTER TABLE trips_raw ALTER COLUMN pickup_tract  SET MASK mask_tract;
# MAGIC ALTER TABLE trips_raw ALTER COLUMN dropoff_tract SET MASK mask_tract;
# MAGIC ALTER TABLE trips_raw SET ROW FILTER depot_filter ON (depot);

# COMMAND ----------

# MAGIC %md
# MAGIC ### 4b. Scale with ABAC + governed tags (verify syntax against current docs)
# MAGIC The per-table filters above do not scale to thousands of tables. ABAC policies attach the same logic to a
# MAGIC **governed tag** (e.g. `location`), set once at the catalog level and inherited by every current and future
# MAGIC table. Data Classification can apply those tags automatically. ABAC moved GA in 2026 but the DDL is still
# MAGIC settling, so treat the snippet below as a sketch and confirm against the docs for your workspace before relying on it.
# MAGIC ```
# MAGIC -- illustrative only -- see docs: /data-governance/unity-catalog/abac
# MAGIC -- 1. classify columns -> governed tag 'location' on pickup_tract/dropoff_tract
# MAGIC -- 2. CREATE POLICY mask_location ON CATALOG main
# MAGIC --      COMMENT 'coarsen tagged location columns for non-privileged readers'
# MAGIC --      COLUMN MASK main.telemetry_privacy_demo.mask_tract
# MAGIC --      TO `account users` EXCEPT `privacy_privileged`
# MAGIC --      FOR TABLES
# MAGIC --      MATCH COLUMNS hasTag('location') AS loc
# MAGIC --      ON COLUMN loc;
# MAGIC ```

# COMMAND ----------

# MAGIC %md
# MAGIC ### 4c. Partner compute without releasing rows — packaged clean room
# MAGIC When an outside partner needs an answer but must not receive rows, a **packaged clean room** (GA July 2026)
# MAGIC runs their approved notebook against the governed trips and returns only the output. The join-to-auxiliary-data
# MAGIC attack has nothing to join against because no row ever leaves. Clean rooms are provisioned per-collaborator via
# MAGIC the UI / API rather than a single SQL statement; see docs: `/clean-rooms/packaged-clean-rooms`.

# COMMAND ----------

# MAGIC %md
# MAGIC ### 4d. Cross-org sharing where the mask travels — Open Sharing + ABAC
# MAGIC As of October 2026, ABAC row filters and column masks apply to **views, materialized views and streaming tables
# MAGIC shared through Open Sharing**, so the provider's masking travels with the share instead of stopping at the
# MAGIC provider boundary. Share the *masked view*, not the raw table. A mask controls what leaves; it does not make
# MAGIC what leaves anonymous, so the next cell attacks what this view still reveals.

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE VIEW trips_shared AS
# MAGIC   SELECT day, start_15, pickup_ca, dropoff_ca, secs, miles
# MAGIC   FROM trips_raw;   -- community-area only; no tract, no vehicle id
# MAGIC -- Then: CREATE SHARE ...; ALTER SHARE ... ADD VIEW trips_shared;
# MAGIC -- The Oct 2026 change covers ABAC policies (4b). trips_raw carries table-level masks/filters (4a), which may
# MAGIC -- block sharing a view over it -- verify on your workspace, or move 4a's logic into ABAC policies.

# COMMAND ----------

# The view keeps community areas, start times, seconds and miles. If a recipient can chain its trips back into
# vehicle-days (the view drops the vehicle id; chaining is not tested here), this is what the attack still gets:
top1_ca, _, _ = driver_match_attack(pub.assign(loc=pub.pickup_ca))
print(f"community areas only, trips grouped by vehicle-day: {top1_ca:.0%} right driver (chance {1/n:.2%})")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 4e. Public counts with a formal bound — differential privacy
# MAGIC A public release like Chicago's should be **aggregates**, with the **driver** as the unit of privacy (not the
# MAGIC trip, or one person's many trips leak). Cell suppression (below) is the floor; a formal bound needs a DP library
# MAGIC on Spark such as Tumult Analytics. Databricks has no first-party DP engine.

# COMMAND ----------

# runnable floor: demand by community area and hour, with Chicago-style small-cell suppression
pub_sdf = spark.createDataFrame(pub[["pickup_ca","start_15","driver"]])
agg = (pub_sdf
    .withColumn("hour", (F.floor(F.col("start_15")%1440/60)).cast("int"))
    .groupBy("pickup_ca","hour")
    .agg(F.countDistinct("driver").alias("drivers"), F.count("*").alias("trips"))
    .filter("drivers >= 11"))   # CMS-style: no cell describes fewer than 11 people (drivers, not trips)
display(agg.orderBy(F.desc("trips")).limit(20))

# COMMAND ----------

# MAGIC %md
# MAGIC ```
# MAGIC # illustrative DP upgrade (requires: %pip install tmlt.analytics) -- verify API against tmlt docs
# MAGIC # from tmlt.analytics import Session, QueryBuilder, PureDPBudget, KeySet, AddRowsWithID, MaxRowsPerID ...
# MAGIC # Build the session with protected_change=AddRowsWithID("driver") (unit of privacy = driver, not AddOneRow's
# MAGIC # single trip), cap each driver's contribution with .enforce(MaxRowsPerID(...)), then release
# MAGIC # per (community_area, hour) counts under a fixed epsilon budget spent across the whole release.
# MAGIC # Check that tmlt.analytics supports this DBR's Spark and Python versions before installing.
# MAGIC ```

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. The decision rule
# MAGIC The further data travels from Unity Catalog governance, the stronger the guarantee it must carry:
# MAGIC - **Rows, trusted internal analyst** — keep in UC; ABAC mask + row filter; audit via `system.query.history`.
# MAGIC - **Partner compute, no rows** — packaged clean room.
# MAGIC - **Cross-org share** — Open Sharing of a masked view; ABAC travels with it.
# MAGIC - **Public counts** — differentially private aggregates, driver as the unit of privacy.
# MAGIC
# MAGIC Rerun the attack against whatever each option releases: 4d's view is measured above; the clean room and the
# MAGIC DP aggregates release no vehicle-days for it to match.
