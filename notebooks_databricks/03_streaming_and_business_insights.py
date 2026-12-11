# Databricks notebook source
# MAGIC %md
# MAGIC # 03 · Data streams and business insights
# MAGIC
# MAGIC **Course modules:** Mining Data Streams (CLO 3), integrated with all earlier modules
# MAGIC
# MAGIC | Part | Content | Main outputs |
# MAGIC |---|---|---|
# MAGIC | A | Structured Streaming with early-warning alerts, and classic stream algorithms written from scratch | `stream_product_week`, `stream_alerts` |
# MAGIC | B | Integration: product watchlist, retention targets, value scenario and `all_results.json` | `product_watchlist`, `retention_targets` |

# COMMAND ----------

# MAGIC %md
# MAGIC ## Shared setup
# MAGIC
# MAGIC This section is **identical in all three notebooks**, so each notebook is self-contained: it defines the run
# MAGIC parameters (widgets), storage paths, helper functions and plotting style used by every part.
# MAGIC
# MAGIC | Parameter (widget) | Default | Meaning |
# MAGIC |---|---|---|
# MAGIC | `catalog` | `workspace` | Unity Catalog catalog (the default catalog in Databricks Free Edition) |
# MAGIC | `schema` | `damo630_ecom` | Schema that holds every table and the project volume |
# MAGIC | `category` | `Video_Games` | Amazon Reviews 2023 category to analyse |
# MAGIC | `sample_fraction` | `1.0` | Fraction of *customers* to keep (use `0.1` for a fast dry run) |
# MAGIC
# MAGIC The code is written against the **Spark Connect** API surface (DataFrames only, no RDDs, no `sparkContext`)
# MAGIC because that is what Databricks serverless compute exposes. The same notebooks also run on a laptop
# MAGIC Spark session, which is how they were unit-tested before the cloud run.

# COMMAND ----------

import datetime as dt
import hashlib
import json
import math
import os
import time
from contextlib import contextmanager

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql import types as T

# --- Where are we running? ---------------------------------------------------
try:
    dbutils  # noqa: F821  (injected by Databricks)
    ON_DATABRICKS = True
except NameError:
    ON_DATABRICKS = False
    spark = SparkSession.builder.getOrCreate()
    spark.conf.set("spark.sql.shuffle.partitions", "8")  # small local test machine


def _param(name: str, default: str) -> str:
    """Read a run parameter from a Databricks widget (cloud) or an env variable (local test)."""
    if ON_DATABRICKS:
        dbutils.widgets.text(name, default)  # noqa: F821
        return dbutils.widgets.get(name)  # noqa: F821
    return os.environ.get(f"ECOM_{name.upper()}", default)


# One session time zone everywhere, so that dates and weekly windows are identical on any machine.
spark.conf.set("spark.sql.session.timeZone", "UTC")

CATALOG = _param("catalog", "workspace")
SCHEMA = _param("schema", "damo630_ecom")
CATEGORY = _param("category", "Video_Games")
SAMPLE_FRACTION = float(_param("sample_fraction", "1.0"))
SEED = 630  # single seed used everywhere for reproducibility

# COMMAND ----------

# MAGIC %md
# MAGIC ### Storage layout (medallion architecture)
# MAGIC
# MAGIC * **Volume** `project_files/` - raw landing files, streaming landing zone, checkpoints, figures, result JSON.
# MAGIC * **Bronze** tables - raw data as ingested, plus ingestion metadata.
# MAGIC * **Silver** tables - cleaned, de-duplicated, pseudonymised, typed.
# MAGIC * **Gold** tables - business-level aggregates and model outputs.

# COMMAND ----------

if ON_DATABRICKS:
    NS = f"{CATALOG}.{SCHEMA}"
    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {NS}")
    spark.sql(f"CREATE VOLUME IF NOT EXISTS {NS}.project_files")
    VOLUME_ROOT = f"/Volumes/{CATALOG}/{SCHEMA}/project_files"
else:
    NS = SCHEMA
    VOLUME_ROOT = os.environ.get("ECOM_LOCAL_ROOT", os.path.abspath("./_local_lakehouse"))

RAW_DIR = f"{VOLUME_ROOT}/raw"                 # raw .jsonl.gz files land here
TABLE_DIR = f"{VOLUME_ROOT}/tables"            # only used by the local (non-Databricks) fallback
STREAM_DIR = f"{VOLUME_ROOT}/stream"           # streaming landing zone + sink
CHECKPOINT_DIR = f"{VOLUME_ROOT}/checkpoints"  # Structured Streaming checkpoints
FIG_DIR = f"{VOLUME_ROOT}/figures"             # PNG figures used in the report and slides
RESULTS_DIR = f"{VOLUME_ROOT}/results"         # one JSON file of key numbers per notebook
for _d in (RAW_DIR, TABLE_DIR, STREAM_DIR, CHECKPOINT_DIR, FIG_DIR, RESULTS_DIR):
    os.makedirs(_d, exist_ok=True)

REVIEWS_FILE = f"{RAW_DIR}/{CATEGORY}.jsonl.gz"
META_FILE = f"{RAW_DIR}/meta_{CATEGORY}.jsonl.gz"
SOURCE_BASE_URL = "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw"

# --- Analysis constants shared by several notebooks --------------------------------------------
NEGATIVE_MAX_RATING = 2      # 1-2 stars  -> negative
POSITIVE_MIN_RATING = 4      # 4-5 stars  -> positive (3 stars = neutral)
CHURN_GAP_DAYS = 365         # a customer is "churned" after 365 days without activity
PSEUDONYM_SALT = "damo630-2026"  # salt for one-way hashing of customer identifiers

# Compact English stop-word list (kept in code so that no JVM-side resource lookup is needed on serverless).
STOPWORDS = sorted(set("""a about above after again against all am an and any are aren't as at be because been before
being below between both but by can can't cannot could couldn't did didn't do does doesn't doing don't down during
each few for from further had hadn't has hasn't have haven't having he he'd he'll he's her here here's hers herself
him himself his how how's i i'd i'll i'm i've if in into is isn't it it's its itself let's me more most mustn't my
myself no nor not of off on once only or other ought our ours ourselves out over own same shan't she she'd she'll
she's should shouldn't so some such than that that's the their theirs them themselves then there there's these they
they'd they'll they're they've this those through to too under until up very was wasn't we we'd we'll we're we've
were weren't what what's when when's where where's which while who who's whom why why's with won't would wouldn't
you you'd you'll you're you've your yours yourself yourselves just also get got one will can't im ive dont
""".split()) - {"no", "not", "nor", "don't", "doesn't", "didn't", "won't", "can't", "cannot", "wasn't", "isn't",
                 "couldn't", "wouldn't", "dont"})  # negations are kept: they carry sentiment

# COMMAND ----------

# MAGIC %md
# MAGIC ### Helper functions

# COMMAND ----------

def save_table(df: DataFrame, name: str, comment: str = None) -> DataFrame:
    """Persist a DataFrame as a managed Delta table (cloud) or Parquet folder (local) and return it re-read.

    Writes are idempotent (`overwrite`), so every notebook can be re-run safely.
    """
    if ON_DATABRICKS:
        (df.write.format("delta").mode("overwrite").option("overwriteSchema", "true")
           .saveAsTable(f"{NS}.{name}"))
        if comment:
            spark.sql(f"COMMENT ON TABLE {NS}.{name} IS '{comment}'")
    else:
        df.write.mode("overwrite").parquet(f"{TABLE_DIR}/{name}")
    return read_table(name)


def read_table(name: str) -> DataFrame:
    """Read a project table by its short name."""
    if ON_DATABRICKS:
        return spark.table(f"{NS}.{name}")
    return spark.read.parquet(f"{TABLE_DIR}/{name}")


def save_results(section: str, payload: dict) -> None:
    """Store the key numbers of a notebook as JSON so the report is generated from data, not retyped."""
    payload = dict(payload, _generated_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                   _on_databricks=ON_DATABRICKS, _sample_fraction=SAMPLE_FRACTION)
    with open(f"{RESULTS_DIR}/{section}.json", "w") as fh:
        json.dump(payload, fh, indent=2, default=_json_default)


def load_results(section: str) -> dict:
    with open(f"{RESULTS_DIR}/{section}.json") as fh:
        return json.load(fh)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.ndarray,)):
        return o.tolist()
    if isinstance(o, (dt.date, dt.datetime, pd.Timestamp)):
        return str(o)
    return str(o)


@contextmanager
def timed(label: str, store: dict = None):
    """Context manager that prints (and optionally stores) the wall-clock time of a step."""
    t0 = time.time()
    yield
    secs = time.time() - t0
    print(f"[timing] {label}: {secs:,.1f} s")
    if store is not None:
        store[label] = round(secs, 2)


def table_size_mb(name: str) -> float:
    """On-disk size of a project table in MB (Delta metadata on Databricks, folder size locally)."""
    if ON_DATABRICKS:
        return round(spark.sql(f"DESCRIBE DETAIL {NS}.{name}").first()["sizeInBytes"] / 1e6, 1)
    root = f"{TABLE_DIR}/{name}"
    return round(sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(root) for f in fs) / 1e6, 1)


def hash_bucket(col, buckets: int = 100):
    """Deterministic bucket id in [0, buckets) - used for reproducible sampling and train/test splits.

    Unlike `randomSplit`, a hash split does not depend on partitioning, so the cloud run and a re-run give
    exactly the same rows in each split.
    """
    return F.pmod(F.xxhash64(col, F.lit(SEED)), F.lit(buckets))


def log_mlflow(run_name: str, params: dict, metrics: dict) -> None:
    """Track an experiment run in MLflow when it is available (it is on Databricks); never fail the pipeline."""
    try:
        import mlflow
        with mlflow.start_run(run_name=run_name):
            mlflow.log_params({k: str(v)[:250] for k, v in params.items()})
            mlflow.log_metrics({k: float(v) for k, v in metrics.items() if v is not None})
        print(f"[mlflow] logged run '{run_name}'")
    except Exception as exc:  # MLflow not installed locally, or tracking disabled
        print(f"[mlflow] skipped ({type(exc).__name__})")


def show(df, n: int = 10):
    """Display a (small) DataFrame nicely on Databricks and as text elsewhere."""
    pdf = df.limit(n).toPandas() if isinstance(df, DataFrame) else df.head(n)
    if ON_DATABRICKS:
        display(pdf)  # noqa: F821
    else:
        with pd.option_context("display.width", 200, "display.max_columns", 30, "display.max_colwidth", 60):
            print(pdf.to_string(index=False))
    return pdf

# COMMAND ----------

# MAGIC %md
# MAGIC ### Visual style
# MAGIC
# MAGIC One colour-blind-safe palette for every figure. Colour is used for meaning only:
# MAGIC blue = the main series, orange = the comparison series, red = "negative / at risk", grey = context.

# COMMAND ----------

C = {
    "blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a", "yellow": "#eda100",
    "violet": "#6250d6", "red": "#d03b3b", "good": "#0ca30c",
    "ink": "#0b0b0b", "ink2": "#52514e", "muted": "#898781", "grid": "#e1e0d9", "surface": "#ffffff",
    "context": "#c9c7bf",
}

matplotlib.rcParams.update({
    "figure.facecolor": C["surface"], "axes.facecolor": C["surface"], "savefig.facecolor": C["surface"],
    "font.family": "DejaVu Sans", "font.size": 11,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 14,
    "axes.labelsize": 10.5, "axes.labelcolor": C["ink2"], "axes.edgecolor": C["muted"],
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": C["grid"], "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "xtick.color": C["ink2"], "ytick.color": C["ink2"], "xtick.labelsize": 10, "ytick.labelsize": 10,
    "ytick.left": False, "xtick.major.size": 3,
    "lines.linewidth": 2, "legend.frameon": False, "legend.fontsize": 10,
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def titled(ax, title: str, subtitle: str = None):
    """Left-aligned insight title with an optional grey subtitle (what is plotted, units, n)."""
    ax.set_title(title, color=C["ink"], pad=26 if subtitle else 12)
    if subtitle:
        ax.text(0, 1.03, subtitle, transform=ax.transAxes, fontsize=10, color=C["ink2"], va="bottom")


def save_fig(fig, name: str):
    """Save a figure to the project volume (PNG, 200 dpi) and show it inline."""
    path = f"{FIG_DIR}/{name}.png"
    fig.savefig(path)
    plt.show()
    plt.close(fig)
    print(f"[figure] {path}")


print(f"Running on Databricks: {ON_DATABRICKS} | namespace: {NS} | category: {CATEGORY} | "
      f"sample_fraction: {SAMPLE_FRACTION} | Spark {spark.version}")
print(f"Project volume: {VOLUME_ROOT}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part A · Mining data streams - catching product problems as they happen
# MAGIC
# MAGIC **Course module:** Mining Data Streams (CLO 3), integrated with Sentiment Analysis
# MAGIC
# MAGIC **Business question:** *A defective batch or a broken game patch shows up first as a burst of unhappy
# MAGIC reviews. Can we detect that burst within days, on a stream that is too large to store and re-scan?*
# MAGIC
# MAGIC | Part | Content |
# MAGIC |---|---|
# MAGIC | A | **Spark Structured Streaming**: the last 12 months of scored reviews are replayed as a stream of files; an incremental, checkpointed query maintains weekly sentiment KPIs per product |
# MAGIC | B | **Early-warning alerts**: a control-chart rule flags product-weeks whose unhappy share jumps above the product's own baseline |
# MAGIC | C | **Classic stream algorithms written from scratch** and validated against exact answers: Bloom filter, HyperLogLog (Flajolet–Martin family), Count-Min sketch, DGIM, reservoir sampling |
# MAGIC
# MAGIC Serverless compute only supports the `availableNow` trigger (process everything that has arrived, then stop),
# MAGIC which is the incremental-batch pattern Databricks recommends for scheduled streaming jobs.

# COMMAND ----------

import shutil
import sys

run_times = {}
REPLAY_DAYS = 365
N_DROPS = 12                                   # the replay arrives as 12 consecutive file drops
MIN_WEEK_REVIEWS = max(4, int(10 * SAMPLE_FRACTION ** 0.5))   # minimum weekly volume for an alert

sent = read_table("review_sentiment")
data_end = sent.agg(F.max("event_ts")).first()[0]
replay_start = data_end - dt.timedelta(days=REPLAY_DAYS)

events = (sent.filter(F.col("event_ts") > F.lit(replay_start))
          .select("review_id", "user_key", "parent_asin", "rating", "p_neg",
                  F.col("text_negative").cast("int").alias("is_unhappy"), "event_ts"))
n_events = events.count()
print(f"replay window: {replay_start:%Y-%m-%d} to {data_end:%Y-%m-%d} | {n_events:,} review events")

# COMMAND ----------

# MAGIC %md
# MAGIC ### A. Structured Streaming pipeline
# MAGIC
# MAGIC ```
# MAGIC  landing zone (files)  ──►  readStream  ──►  watermark 14 d  ──►  7-day tumbling window × product  ──►  Delta table
# MAGIC                                                   │
# MAGIC                                             checkpoint (exactly-once, restartable)
# MAGIC ```
# MAGIC
# MAGIC The replay is delivered in two phases to show that the query is truly incremental: after phase 1 the query
# MAGIC stops; when phase 2 files arrive, the same query restarts from its checkpoint and processes **only** the new files.

# COMMAND ----------

LANDING = f"{STREAM_DIR}/landing_reviews"
CHECKPOINT = f"{CHECKPOINT_DIR}/product_week"
SINK_TABLE = "stream_product_week"
SINK_PATH = f"{STREAM_DIR}/sink_product_week"       # only used by the local fallback


def reset_stream_state():
    """Make the notebook re-runnable: clear landing zone, checkpoint and sink."""
    for path in (LANDING, CHECKPOINT, SINK_PATH):
        if ON_DATABRICKS:
            dbutils.fs.rm(path, True)  # noqa: F821
        else:
            shutil.rmtree(path, ignore_errors=True)
    if ON_DATABRICKS:
        spark.sql(f"DROP TABLE IF EXISTS {NS}.{SINK_TABLE}")


def land_files(drop_ids):
    """Producer: append one Parquet file per drop to the landing zone, in chronological order."""
    for d in drop_ids:
        (events_with_drop.filter(F.col("drop_id") == d).drop("drop_id").coalesce(1)
         .write.mode("append").parquet(LANDING))


def run_stream() -> None:
    """Consumer: incremental windowed aggregation with a watermark. Processes what has arrived, then stops."""
    stream = spark.readStream.schema(events.schema).option("maxFilesPerTrigger", 2).parquet(LANDING)
    weekly = (stream.withWatermark("event_ts", "14 days")
              .groupBy(F.window("event_ts", "7 days").alias("w"), "parent_asin")
              .agg(F.count("*").alias("n_reviews"), F.sum("is_unhappy").alias("n_unhappy"),
                   F.sum((F.col("rating") <= NEGATIVE_MAX_RATING).cast("int")).alias("n_low_star"),
                   F.avg("p_neg").alias("avg_p_neg"))
              .select(F.col("w.start").alias("week_start"), F.col("w.end").alias("week_end"), "parent_asin",
                      "n_reviews", "n_unhappy", "n_low_star", "avg_p_neg"))
    writer = (weekly.writeStream.outputMode("append").option("checkpointLocation", CHECKPOINT)
              .trigger(availableNow=True).queryName("product_week_sentiment"))
    query = writer.toTable(f"{NS}.{SINK_TABLE}") if ON_DATABRICKS else writer.format("parquet").start(SINK_PATH)
    query.awaitTermination()


def read_sink() -> DataFrame:
    return spark.table(f"{NS}.{SINK_TABLE}") if ON_DATABRICKS else spark.read.parquet(SINK_PATH)


span_s = REPLAY_DAYS * 86400 / N_DROPS
events_with_drop = events.withColumn(
    "drop_id", F.least(F.floor((F.unix_timestamp("event_ts") - F.lit(int(replay_start.timestamp()))) / F.lit(span_s)),
                       F.lit(N_DROPS - 1)).cast("int")).cache()

drop_sizes = events_with_drop.groupBy("drop_id").count().toPandas().set_index("drop_id")["count"].sort_index()
half = N_DROPS // 2
landed_1, landed_2 = int(drop_sizes.iloc[:half].sum()), int(drop_sizes.iloc[half:].sum())

reset_stream_state()
with timed("stream_phase_1", run_times):
    land_files(range(0, half))
    run_stream()
rows_after_1 = read_sink().count()
events_after_1 = read_sink().agg(F.sum("n_reviews")).first()[0]
with timed("stream_phase_2", run_times):
    land_files(range(half, N_DROPS))
    run_stream()
stream_out = read_sink()
rows_after_2 = stream_out.count()
print(f"phase 1: {half} files landed ({landed_1:,} events) -> sink holds {rows_after_1:,} product-week rows covering {events_after_1:,} events")
print(f"phase 2: {N_DROPS - half} more files landed ({landed_2:,} events) -> sink holds {rows_after_2:,} product-week rows")

# COMMAND ----------

# MAGIC %md
# MAGIC #### Validation: the stream result equals the batch result
# MAGIC
# MAGIC For every week the stream has finalised, the streamed counts are compared with a plain batch aggregation of
# MAGIC the same events. Equal totals confirm exactly-once processing across the restart (no loss, no duplicates).

# COMMAND ----------

last_final_week = stream_out.agg(F.max("week_end")).first()[0]
batch_check = (events.filter(F.col("event_ts") < F.lit(last_final_week))
               .agg(F.count("*").alias("n"), F.sum("is_unhappy").alias("u")).first())
stream_check = stream_out.agg(F.sum("n_reviews").alias("n"), F.sum("n_unhappy").alias("u")).first()
stream_equals_batch = (batch_check["n"] == stream_check["n"]) and (batch_check["u"] == stream_check["u"])
pending = n_events - stream_check["n"]
print(f"finalised weeks up to {last_final_week:%Y-%m-%d}: stream {stream_check['n']:,} reviews / {stream_check['u']:,} unhappy | "
      f"batch {batch_check['n']:,} / {batch_check['u']:,} | identical: {stream_equals_batch}")
print(f"{pending:,} most recent events are still inside open windows (held back by the 14-day watermark)")

# COMMAND ----------

# MAGIC %md
# MAGIC ### B. Early-warning alerts
# MAGIC
# MAGIC For each product-week with enough volume, the unhappy share is compared with the product's **own baseline**
# MAGIC (its previous 8 weeks; the category average when the product has too little history). The test statistic is
# MAGIC the binomial z-score used in a p-chart: `z = (unhappy − n·p₀) / √(n·p₀·(1−p₀))`. A week is flagged when
# MAGIC `z ≥ 3` and it contains at least 5 unhappy reviews.

# COMMAND ----------

category_rate = stream_check["u"] / stream_check["n"]
hist_w = Window.partitionBy("parent_asin").orderBy("week_start").rowsBetween(-8, -1)
scored_weeks = (stream_out
    .withColumn("base_n", F.coalesce(F.sum("n_reviews").over(hist_w), F.lit(0)))
    .withColumn("base_u", F.coalesce(F.sum("n_unhappy").over(hist_w), F.lit(0)))
    .withColumn("p0", F.when(F.col("base_n") >= 2 * MIN_WEEK_REVIEWS, F.col("base_u") / F.col("base_n")).otherwise(F.lit(category_rate)))
    .withColumn("p0", F.least(F.greatest(F.col("p0"), F.lit(0.02)), F.lit(0.98)))
    .withColumn("unhappy_share", F.col("n_unhappy") / F.col("n_reviews"))
    .withColumn("z", (F.col("n_unhappy") - F.col("n_reviews") * F.col("p0"))
                / F.sqrt(F.col("n_reviews") * F.col("p0") * (1 - F.col("p0"))))
    .withColumn("alert", (F.col("n_reviews") >= MIN_WEEK_REVIEWS) & (F.col("z") >= 3) & (F.col("n_unhappy") >= 5)))

titles = read_table("products_silver").select("parent_asin", "product_title", "platform")
alerts = save_table(scored_weeks.filter("alert").join(titles, "parent_asin", "left"), "stream_alerts",
                    "Product-weeks flagged by the early-warning rule (Gold)")
n_alerts = alerts.count()
n_alert_products = alerts.select("parent_asin").distinct().count()
n_eligible = scored_weeks.filter(F.col("n_reviews") >= MIN_WEEK_REVIEWS).count()
print(f"{n_alerts:,} alerts on {n_alert_products:,} products, out of {n_eligible:,} product-weeks with ≥{MIN_WEEK_REVIEWS} reviews "
      f"({n_alerts / max(n_eligible, 1):.1%} flagged)")
top_alerts = (alerts.orderBy(F.desc("z")).select(F.substring("product_title", 1, 60).alias("product"), "week_start",
                                                 "n_reviews", "n_unhappy", F.round("p0", 3).alias("baseline"),
                                                 F.round("unhappy_share", 3).alias("unhappy_share"), F.round("z", 1).alias("z"))
              .limit(10).toPandas())
show(top_alerts)

# Do alerts point at real, lasting problems? Compare the 4 weeks after an alert with the pre-alert baseline.
nxt_w = Window.partitionBy("parent_asin").orderBy("week_start").rowsBetween(1, 4)
follow = (scored_weeks.withColumn("next_n", F.sum("n_reviews").over(nxt_w)).withColumn("next_u", F.sum("n_unhappy").over(nxt_w))
          .filter(F.col("alert") & (F.col("next_n") >= MIN_WEEK_REVIEWS))
          .withColumn("next_share", F.col("next_u") / F.col("next_n")))
persist = follow.agg(F.count("*").alias("n"), F.avg((F.col("next_share") > F.col("p0")).cast("int")).alias("still_elevated"),
                     F.avg("p0").alias("avg_baseline"), F.avg("unhappy_share").alias("avg_alert_week"),
                     F.avg("next_share").alias("avg_next_4w")).first()
if persist["n"]:
    print(f"of {persist['n']:,} alerts with follow-up data, {persist['still_elevated']:.0%} still had an above-baseline unhappy share "
          f"in the next 4 weeks (baseline {persist['avg_baseline']:.0%} -> alert week {persist['avg_alert_week']:.0%} -> next 4 weeks {persist['avg_next_4w']:.0%})")

# COMMAND ----------

# Timeline of the product with the strongest alert among products that have a long weekly history
best = (alerts.join(scored_weeks.groupBy("parent_asin").agg(F.count("*").alias("weeks")), "parent_asin")
        .filter("weeks >= 12").orderBy(F.desc("z")).first()) or alerts.orderBy(F.desc("z")).first()
if best is not None:
    tl = (scored_weeks.filter(F.col("parent_asin") == best["parent_asin"]).orderBy("week_start")
          .select("week_start", "n_reviews", "unhappy_share", "p0", "alert").toPandas())
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    ax.plot(tl.week_start, tl.unhappy_share * 100, color=C["context"], lw=1.6, marker="o", ms=4, label="Weekly unhappy share")
    ax.plot(tl.week_start, tl.p0 * 100, color=C["ink2"], lw=1.2, ls="--", label="Baseline (previous 8 weeks)")
    al = tl[tl.alert]
    ax.scatter(al.week_start, al.unhappy_share * 100, color=C["red"], s=70, zorder=3, label="Alert")
    ax.set_ylabel("Unhappy reviews (% of week)"); ax.set_ylim(0, 105); ax.legend(loc="upper left", ncol=3)
    name = (best["product_title"] or best["parent_asin"])[:55]
    titled(ax, f"Alert: unhappy share jumped to {best['unhappy_share']:.0%} against a {best['p0']:.0%} baseline",
           f"“{name}” - week of {best['week_start']:%d %b %Y}, {best['n_unhappy']} of {best['n_reviews']} reviews unhappy (z = {best['z']:.1f})")
    fig.autofmt_xdate()
    save_fig(fig, "06_alert_timeline")

# COMMAND ----------

# MAGIC %md
# MAGIC ### C. Stream algorithms from scratch
# MAGIC
# MAGIC A real review stream cannot be stored and re-scanned for every question. Each structure below answers one
# MAGIC question in **one pass and bounded memory**, and is checked against the exact answer computed the expensive
# MAGIC way. All hash functions derive from a single 128-bit BLAKE2 digest per key (double hashing).

# COMMAND ----------

def hash_pair(key: str):
    """Two independent 64-bit hashes of a key; h1 + i*h2 gives a family of hash functions."""
    d = hashlib.blake2b(key.encode(), digest_size=16).digest()
    return int.from_bytes(d[:8], "little"), int.from_bytes(d[8:], "little") | 1


class BloomFilter:
    """Set membership with no false negatives and a tunable false-positive rate."""

    def __init__(self, capacity: int, fp_rate: float = 0.01):
        self.m = int(-capacity * math.log(fp_rate) / math.log(2) ** 2)      # bits
        self.k = max(1, round(self.m / capacity * math.log(2)))            # hash functions
        self.bits = bytearray(self.m // 8 + 1)

    def _positions(self, key):
        h1, h2 = hash_pair(key)
        return [(h1 + i * h2) % self.m for i in range(self.k)]

    def add_and_check(self, key) -> bool:
        """Insert key; return True if it was (apparently) already present."""
        seen = True
        for pos in self._positions(key):
            byte, bit = pos >> 3, 1 << (pos & 7)
            if not self.bits[byte] & bit:
                seen = False
                self.bits[byte] |= bit
        return seen


class HyperLogLog:
    """Distinct count from the longest run of leading zeros per register (Flajolet–Martin family)."""

    def __init__(self, p: int = 12):
        self.p, self.m = p, 1 << p
        self.reg = bytearray(self.m)
        self.alpha = 0.7213 / (1 + 1.079 / self.m)

    def add(self, key):
        h, _ = hash_pair(key)
        idx, rest = h >> (64 - self.p), h & ((1 << (64 - self.p)) - 1)
        rank = (64 - self.p) - rest.bit_length() + 1
        if rank > self.reg[idx]:
            self.reg[idx] = rank

    def count(self) -> float:
        est = self.alpha * self.m ** 2 / sum(2.0 ** -r for r in self.reg)
        zeros = self.reg.count(0)
        return self.m * math.log(self.m / zeros) if est <= 2.5 * self.m and zeros else est


class CountMinSketch:
    """Frequency estimates that never under-count; error ≤ (e / width) · N with prob. 1 − e^(−depth)."""

    def __init__(self, width: int = 2048, depth: int = 5):
        self.w, self.d = width, depth
        self.table = np.zeros((depth, width), dtype=np.int64)

    def _cols(self, key):
        h1, h2 = hash_pair(key)
        return [(h1 + i * h2) % self.w for i in range(self.d)]

    def add(self, key) -> int:
        cols = self._cols(key)
        for i, c in enumerate(cols):
            self.table[i, c] += 1
        return int(min(self.table[i, c] for i, c in enumerate(cols)))

    def estimate(self, key) -> int:
        return int(min(self.table[i, c] for i, c in enumerate(self._cols(key))))


class DGIM:
    """Count of 1s in the last N bits with O(log² N) memory (Datar, Gionis, Indyk & Motwani, 2002)."""

    def __init__(self, window: int, max_same: int = 2):
        self.N, self.r, self.t = window, max_same, 0
        self.buckets = []                      # (timestamp of most recent 1, size), newest first

    def add(self, bit: int):
        self.t += 1
        if self.buckets and self.buckets[-1][0] <= self.t - self.N:
            self.buckets.pop()                 # oldest bucket fell out of the window
        if not bit:
            return
        self.buckets.insert(0, (self.t, 1))
        i = 0
        while i + self.r < len(self.buckets) and self.buckets[i][1] == self.buckets[i + self.r][1]:
            # more than r buckets of this size: merge the two oldest of them
            a, b = self.buckets[i + self.r - 1], self.buckets[i + self.r]
            self.buckets[i + self.r - 1:i + self.r + 1] = [(a[0], a[1] + b[1])]
            i += self.r - 1

    def count(self) -> float:
        if not self.buckets:
            return 0.0
        return sum(size for _, size in self.buckets) - self.buckets[-1][1] / 2

# COMMAND ----------

stream_pdf = events.orderBy("event_ts", "review_id").select("user_key", "parent_asin", "is_unhappy", "rating").toPandas()
N = len(stream_pdf)
DGIM_WINDOW = max(1000, N // 10)
RESERVOIR_K = 2000

bloom = BloomFilter(capacity=N, fp_rate=0.01)
hll = HyperLogLog(p=12)
cms = CountMinSketch(width=2048, depth=5)
dgim = DGIM(DGIM_WINDOW)                    # textbook version: at most 2 buckets of each size
dgim8 = DGIM(DGIM_WINDOW, max_same=8)       # more buckets per size -> tighter estimate, slightly more memory
rng = np.random.default_rng(SEED)
reservoir = []

exact_users, exact_products = set(), {}
bloom_false_pos = bloom_repeat = exact_repeat = 0
checkpoints, hll_track, dgim_track = set(np.linspace(N // 40, N, 40, dtype=int)), [], []
bits = stream_pdf.is_unhappy.to_numpy()
csum = np.concatenate([[0], np.cumsum(bits)])

with timed("one_pass_over_stream", run_times):
    for i, (user, product, unhappy, rating) in enumerate(stream_pdf.itertuples(index=False), start=1):
        # 1. Bloom filter: is this a returning reviewer?
        said_seen, truly_seen = bloom.add_and_check(user), user in exact_users
        bloom_repeat += said_seen; exact_repeat += truly_seen
        bloom_false_pos += said_seen and not truly_seen
        exact_users.add(user)
        # 2. HyperLogLog: how many distinct reviewers so far?
        hll.add(user)
        # 3. Count-Min sketch: how often has each product been reviewed?
        cms.add(product); exact_products[product] = exact_products.get(product, 0) + 1
        # 4. DGIM: how many unhappy reviews among the most recent DGIM_WINDOW reviews?
        dgim.add(int(unhappy)); dgim8.add(int(unhappy))
        # 5. Reservoir sampling: a uniform sample of fixed size
        if len(reservoir) < RESERVOIR_K:
            reservoir.append((unhappy, rating))
        else:
            j = int(rng.integers(0, i))
            if j < RESERVOIR_K:
                reservoir[j] = (unhappy, rating)
        if i in checkpoints:
            hll_track.append((i, len(exact_users), hll.count()))
            dgim_track.append((i, int(csum[i] - csum[max(0, i - DGIM_WINDOW)]), dgim.count(), dgim8.count()))

# COMMAND ----------

# --- accuracy and memory of each structure ---------------------------------------------------------------------
n_new = N - exact_repeat
bloom_fpr = bloom_false_pos / max(n_new, 1)
bloom_theory = (1 - math.exp(-bloom.k * len(exact_users) / bloom.m)) ** bloom.k

hll_est, hll_exact = hll.count(), len(exact_users)
spark_hll = events.agg(F.approx_count_distinct("user_key", 0.02)).first()[0]      # Spark's built-in HyperLogLog++

exact_top = sorted(exact_products.items(), key=lambda kv: -kv[1])[:20]
cms_top = sorted(((p, cms.estimate(p)) for p in exact_products), key=lambda kv: -kv[1])[:20]
cms_overlap = len({p for p, _ in exact_top} & {p for p, _ in cms_top})
cms_errors = np.array([cms.estimate(p) - c for p, c in exact_products.items()])
cms_bound = math.e / cms.w * N

dg = pd.DataFrame(dgim_track, columns=["events", "exact", "estimate", "estimate8"])
dgim_rel_err = float(((dg.estimate - dg.exact).abs() / dg.exact.clip(lower=1)).max())
dgim_mean_err = float(((dg.estimate - dg.exact).abs() / dg.exact.clip(lower=1)).mean())
dgim8_rel_err = float(((dg.estimate8 - dg.exact).abs() / dg.exact.clip(lower=1)).max())

res = np.array(reservoir)
res_share, true_share = float(res[:, 0].mean()), float(bits.mean())
res_ci = 1.96 * math.sqrt(res_share * (1 - res_share) / len(res))

exact_user_bytes = sys.getsizeof(exact_users) + sum(sys.getsizeof(u) for u in list(exact_users)[:1000]) / 1000 * len(exact_users)
exact_prod_bytes = sys.getsizeof(exact_products) + len(exact_products) * (sys.getsizeof(next(iter(exact_products))) + 28)
sketch_summary = pd.DataFrame([
    {"algorithm": "Bloom filter", "question": "Has this reviewer been seen before?",
     "exact": f"{exact_repeat:,} repeat events", "estimate": f"{bloom_repeat:,}",
     "error": f"false-positive rate {bloom_fpr:.2%} (theory {bloom_theory:.2%})",
     "sketch_kb": len(bloom.bits) / 1024, "exact_kb": exact_user_bytes / 1024},
    {"algorithm": "HyperLogLog", "question": "How many distinct reviewers?",
     "exact": f"{hll_exact:,}", "estimate": f"{hll_est:,.0f}", "error": f"{abs(hll_est - hll_exact) / hll_exact:.2%}",
     "sketch_kb": len(hll.reg) / 1024, "exact_kb": exact_user_bytes / 1024},
    {"algorithm": "Count-Min sketch", "question": "Which products are reviewed most?",
     "exact": "top-20 list", "estimate": f"{cms_overlap}/20 of the true top-20 recovered",
     "error": f"max over-count {cms_errors.max():,} (bound {cms_bound:,.0f}); never under-counts: {bool((cms_errors >= 0).all())}",
     "sketch_kb": cms.table.nbytes / 1024, "exact_kb": exact_prod_bytes / 1024},
    {"algorithm": "DGIM", "question": f"Unhappy reviews among the last {DGIM_WINDOW:,}?",
     "exact": f"{dg.exact.iloc[-1]:,}", "estimate": f"{dg.estimate.iloc[-1]:,.0f}",
     "error": f"max relative error {dgim_rel_err:.1%}, mean {dgim_mean_err:.1%} (guarantee ≤ 50%); {dgim8_rel_err:.1%} max with 8 buckets per size",
     "sketch_kb": len(dgim.buckets) * 16 / 1024, "exact_kb": DGIM_WINDOW / 8 / 1024},
    {"algorithm": "Reservoir sample", "question": "Share of unhappy reviews?",
     "exact": f"{true_share:.2%}", "estimate": f"{res_share:.2%} ± {res_ci:.2%}",
     "error": f"{abs(res_share - true_share):.2%} points", "sketch_kb": RESERVOIR_K * 16 / 1024, "exact_kb": N * 16 / 1024},
])
sketch_summary["memory_saving"] = (sketch_summary.exact_kb / sketch_summary.sketch_kb).round(0)
show(sketch_summary.round(1))
print(f"Spark built-in approx_count_distinct on the same events: {spark_hll:,} (exact {hll_exact:,})")

# COMMAND ----------

ht = pd.DataFrame(hll_track, columns=["events", "exact", "estimate"])
fig, axes = plt.subplots(1, 2, figsize=(12, 4.1))
for ax, df_, ttl, sub, ylab in [
    (axes[0], ht, f"HyperLogLog: {hll_exact / 1e3:,.0f}K distinct reviewers within {abs(hll_est - hll_exact) / hll_exact:.1%}, in 4 KB",
     "Distinct reviewers seen so far: exact count vs sketch estimate", "Distinct reviewers (thousands)"),
    (axes[1], dg, f"DGIM: sliding-window count, mean error {dgim_mean_err:.0%}",
     f"Unhappy reviews among the most recent {DGIM_WINDOW:,} reviews: exact vs {len(dgim.buckets)} DGIM buckets", "Unhappy reviews in window (thousands)")]:
    ax.plot(df_.events / 1e3, df_.exact / 1e3, color=C["context"], lw=5, label="Exact", solid_capstyle="round")
    ax.plot(df_.events / 1e3, df_.estimate / 1e3, color=C["blue"], lw=1.8, label="Sketch estimate")
    ax.set_xlabel("Events processed (thousands)"); ax.set_ylabel(ylab); ax.legend(loc="lower right" if ax is axes[0] else "best")
    ax.set_ylim(0, None)
    ax.set_title(ttl, color=C["ink"], fontsize=11.5, pad=24)
    ax.text(0, 1.03, sub, transform=ax.transAxes, fontsize=9.5, color=C["ink2"], va="bottom")
fig.tight_layout()
save_fig(fig, "06_sketch_accuracy")

# COMMAND ----------

save_results("06_streaming", {
    "replay_start": str(replay_start.date()), "replay_end": str(data_end.date()), "n_events": n_events, "n_drops": N_DROPS,
    "phase1_events_landed": landed_1, "phase2_events_landed": landed_2, "sink_events_after_phase1": int(events_after_1),
    "sink_rows_after_phase1": rows_after_1, "sink_rows_after_phase2": rows_after_2,
    "last_final_week_end": str(last_final_week), "stream_total_reviews": int(stream_check["n"]),
    "batch_total_reviews": int(batch_check["n"]), "stream_equals_batch": bool(stream_equals_batch), "pending_events": int(pending),
    "category_unhappy_rate": float(category_rate), "min_week_reviews": MIN_WEEK_REVIEWS,
    "n_alerts": n_alerts, "n_alert_products": n_alert_products, "n_eligible_product_weeks": n_eligible,
    "top_alerts": top_alerts.to_dict("records"),
    "alert_persistence": {k: (float(persist[k]) if persist[k] is not None else None)
                          for k in ("n", "still_elevated", "avg_baseline", "avg_alert_week", "avg_next_4w")},
    "example_alert": None if best is None else {"product": best["product_title"], "week_start": str(best["week_start"]),
                                                "n_reviews": int(best["n_reviews"]), "n_unhappy": int(best["n_unhappy"]),
                                                "baseline": float(best["p0"]), "unhappy_share": float(best["unhappy_share"]),
                                                "z": float(best["z"])},
    "alert_timeline": None if best is None else [
        {"week_start": str(r.week_start.date()), "n_reviews": int(r.n_reviews), "unhappy_share": float(r.unhappy_share),
         "baseline": float(r.p0), "alert": bool(r.alert)} for r in tl.itertuples()],
    "sketches": sketch_summary.to_dict("records"),
    "bloom": {"bits": bloom.m, "hashes": bloom.k, "fpr": bloom_fpr, "fpr_theory": bloom_theory},
    "hll": {"exact": hll_exact, "estimate": hll_est, "spark_builtin": int(spark_hll), "registers": hll.m},
    "cms": {"width": cms.w, "depth": cms.d, "top20_overlap": cms_overlap, "max_overcount": int(cms_errors.max()), "bound": cms_bound},
    "dgim": {"window": DGIM_WINDOW, "buckets": len(dgim.buckets), "max_rel_error": dgim_rel_err, "mean_rel_error": dgim_mean_err,
             "buckets_r8": len(dgim8.buckets), "max_rel_error_r8": dgim8_rel_err},
    "reservoir": {"k": RESERVOIR_K, "estimate": res_share, "exact": true_share, "ci95": res_ci},
    "run_times_s": run_times,
})
print("Streaming layer ready.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part B · Integration - from model outputs to decisions
# MAGIC
# MAGIC This notebook joins the outputs of the four analytical modules into the three artefacts a category manager
# MAGIC actually uses, and sizes the opportunity.
# MAGIC
# MAGIC | Decision | Artefact (Gold table) | Modules combined |
# MAGIC |---|---|---|
# MAGIC | Which products to fix or delist first? | `product_watchlist` | sentiment + complaint themes + stream alerts |
# MAGIC | Whom to contact, and with which offer? | `retention_targets` | survival risk score + recommender |
# MAGIC | What is it worth? | value scenario (transparent assumptions) | all |
# MAGIC
# MAGIC It also writes `all_results.json`, the single file from which the report's numbers are taken.

# COMMAND ----------

R = {name: load_results(name) for name in ("01_ingest", "02_silver_gold", "03_sentiment", "04_recommender",
                                            "05_survival", "06_streaming")}
sent = read_table("review_sentiment")
prods = read_table("product_summary")
data_end = sent.agg(F.max("event_ts")).first()[0]
RECENT_DAYS = 730
MIN_RECENT_REVIEWS = max(8, int(50 * SAMPLE_FRACTION ** 0.5))
ASPECT_LABELS = {a["column"]: a["theme"] for a in R["03_sentiment"]["aspects"]}

# COMMAND ----------

# MAGIC %md
# MAGIC ### 1. Product watchlist - where is dissatisfaction concentrated?
# MAGIC
# MAGIC Products are ranked by **excess unhappy reviews** over the last 24 months: the number of unhappy reviews
# MAGIC above what the product would have at the category-average rate. This favours products that are both
# MAGIC high-volume and worse than normal - the ones where a fix pays off most. Each product is annotated with its
# MAGIC most frequent complaint theme and the number of early-warning alerts it triggered in the stream replay.

# COMMAND ----------

recent = sent.filter(F.col("event_ts") > F.lit(data_end - dt.timedelta(days=RECENT_DAYS)))
category_rate = recent.agg(F.avg(F.col("text_negative").cast("int"))).first()[0]

aspect_cols = list(ASPECT_LABELS)
per_product = recent.groupBy("parent_asin").agg(
    F.count("*").alias("recent_reviews"), F.sum(F.col("text_negative").cast("int")).alias("recent_unhappy"),
    F.avg("rating").alias("recent_avg_rating"),
    *[F.sum((F.col("text_negative") & F.col(c)).cast("int")).alias(c) for c in aspect_cols])

# most frequent complaint theme among the product's unhappy reviews
theme_expr = F.greatest(*[F.col(c) for c in aspect_cols])
top_theme = F.coalesce(*[F.when(F.col(c) == theme_expr, F.lit(ASPECT_LABELS[c])) for c in aspect_cols])

alerts = read_table("stream_alerts").groupBy("parent_asin").agg(F.count("*").alias("alerts_12m"))
watchlist = (per_product.filter(F.col("recent_reviews") >= MIN_RECENT_REVIEWS)
             .withColumn("unhappy_share", F.col("recent_unhappy") / F.col("recent_reviews"))
             .withColumn("excess_unhappy", F.col("recent_unhappy") - F.col("recent_reviews") * F.lit(category_rate))
             .withColumn("top_complaint_theme", F.when(theme_expr > 0, top_theme).otherwise(F.lit("Other / unclassified")))
             .withColumn("theme_share_of_unhappy", theme_expr / F.greatest(F.col("recent_unhappy"), F.lit(1)))
             .join(prods.select("parent_asin", "product_title", "platform", "price", "store"), "parent_asin", "left")
             .join(alerts, "parent_asin", "left").fillna({"alerts_12m": 0})
             .filter(F.col("excess_unhappy") > 0)
             .select("parent_asin", "product_title", "platform", "store", "price", "recent_reviews", "recent_unhappy",
                     "unhappy_share", "excess_unhappy", "top_complaint_theme", "theme_share_of_unhappy",
                     "recent_avg_rating", "alerts_12m"))
wl = save_table(watchlist, "product_watchlist", "Products ranked by excess unhappy reviews, with top complaint theme (Gold)")

n_watch = wl.count()
n_eligible_products = per_product.filter(F.col("recent_reviews") >= MIN_RECENT_REVIEWS).count()
top_wl = wl.orderBy(F.desc("excess_unhappy")).limit(15).toPandas()
total_recent_unhappy = recent.filter("text_negative").count()
top50_excess = float(wl.orderBy(F.desc("excess_unhappy")).limit(50).agg(F.sum("excess_unhappy")).first()[0] or 0)
top50_unhappy = float(wl.orderBy(F.desc("excess_unhappy")).limit(50).agg(F.sum("recent_unhappy")).first()[0] or 0)
print(f"category unhappy rate (last 24 months): {category_rate:.1%} | products with ≥{MIN_RECENT_REVIEWS} recent reviews: "
      f"{n_eligible_products:,} | on the watchlist: {n_watch:,}")
print(f"the 50 worst products hold {top50_unhappy / total_recent_unhappy:.1%} of all recent unhappy reviews "
      f"({top50_excess:,.0f} excess unhappy reviews)")
show(top_wl[["product_title", "platform", "recent_reviews", "unhappy_share", "excess_unhappy", "top_complaint_theme", "alerts_12m"]]
     .assign(product_title=lambda d: d.product_title.str.slice(0, 55)).round(2), 15)

# COMMAND ----------

t10 = top_wl.head(10).iloc[::-1]
fig, ax = plt.subplots(figsize=(10.5, 5))
ax.barh(range(len(t10)), t10.excess_unhappy, color=C["red"], height=0.66)
ax.set_yticks(range(len(t10)))
ax.set_yticklabels([(t or "Unknown product")[:46] + ("…" if t and len(t) > 46 else "") for t in t10.product_title], fontsize=9.5)
for i, r in enumerate(t10.itertuples()):
    ax.text(r.excess_unhappy + t10.excess_unhappy.max() * 0.012, i,
            f"{r.unhappy_share:.0%} unhappy · {r.top_complaint_theme}", va="center", fontsize=9.3, color=C["ink"])
ax.set_xlim(0, t10.excess_unhappy.max() * 1.62)
ax.set_xlabel("Excess unhappy reviews in the last 24 months (above the category-average rate)")
ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True)
titled(ax, f"Ten products to fix first: each carries far more unhappy reviews than the {category_rate:.0%} category norm",
       f"Top 10 of {n_watch:,} watch-listed products; label = unhappy share and most frequent complaint theme")
save_fig(fig, "07_product_watchlist")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 2. Retention targets - whom to contact and what to offer
# MAGIC
# MAGIC Active customers are ranked by the survival model's return propensity. The recommender supplies a
# MAGIC personalised top-3 for those with enough history; the rest receive quality-filtered best-sellers for the
# MAGIC platform they bought for last (cold-start fallback).

# COMMAND ----------

risk = read_table("customer_churn_risk")
recs = read_table("user_recommendations").filter("rank <= 3")
titles = read_table("products_silver").select("parent_asin", F.substring("product_title", 1, 80).alias("product_title"))
recs_wide = (recs.join(titles, "parent_asin", "left").groupBy("user_key")
             .agg(F.sort_array(F.collect_list(F.struct("rank", "parent_asin", "product_title"))).alias("top3")))
targets = (risk.join(recs_wide, "user_key", "left")
           .withColumn("offer_type", F.when(F.col("top3").isNotNull(), "personalised").otherwise("platform best-sellers"))
           .withColumn("return_prob_12m", 1 - F.col("churn_prob_12m")))
tg = save_table(targets, "retention_targets", "Active customers with return propensity and recommended offer (Gold)")

seg = (tg.groupBy("segment").agg(F.count("*").alias("customers"), F.avg("return_prob_12m").alias("avg_return_prob"),
                                 F.avg((F.col("offer_type") == "personalised").cast("int")).alias("personalised_share"),
                                 F.avg("n_reviews").alias("avg_reviews"))
       .orderBy("segment").toPandas())
n_active = int(seg.customers.sum())
personalised_share = float((seg.customers * seg.personalised_share).sum() / n_active)
show(seg.round(3))
print(f"{n_active:,} active customers | personalised recommendations available for {personalised_share:.1%}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 3. What is it worth? A transparent value scenario
# MAGIC
# MAGIC Effect sizes come from the analysis (data-derived). Money values need inputs the dataset does not contain
# MAGIC (contact cost, campaign uplift, purchases per review); those are **assumptions**, listed in the table, with a
# MAGIC low / base / high range so the reader can see how much the conclusion depends on them.

# COMMAND ----------

S5, S4, S6 = R["05_survival"], R["04_recommender"], R["06_streaming"]
cal = pd.DataFrame(S5["landmark"]["calibration"])
overall_return = float((cal.observed_return * cal.n).sum() / cal.n.sum())
top2_return = float((cal.observed_return * cal.n).iloc[:2].sum() / cal.n.iloc[:2].sum())
targeting_lift = top2_return / overall_return

median_price = float(prods.filter("price is not null").agg(F.expr("percentile_approx(price, 0.5)")).first()[0])
new_customers_last_year = int(read_table("customer_lifetimes")
                              .filter(F.col("cohort_year") == F.lit(data_end.year - 1)).count())
unhappy_first_share = S5["unhappy_first_share"]
ret_happy, ret_unhappy = S5["km"]["first_happy"]["return_1y"], S5["km"]["first_unhappy"]["return_1y"]

ASSUMPTIONS = {   # low / base / high
    "customers_per_reviewer": (5, 10, 20),           # only a minority of buyers ever write a review
    "campaign_relative_uplift": (0.05, 0.10, 0.20),  # relative lift in 12-month return from a targeted offer
    "contact_cost_usd": (0.05, 0.02, 0.01),          # e-mail / on-site message cost per customer (low case = dearest)
    "unhappy_first_reduction": (0.10, 0.25, 0.40),   # share of unhappy first experiences avoided by fixing watch-list products
    "gross_margin": (0.15, 0.20, 0.25),
}

scenario = []
for i, case in enumerate(("low", "base", "high")):
    a = {k: v[i] for k, v in ASSUMPTIONS.items()}
    scale = a["customers_per_reviewer"] / SAMPLE_FRACTION             # reviewers -> customers (and undo dry-run sampling)
    # Lever A: targeted retention offer to the top 20% of active customers by return propensity
    contacted = 0.2 * n_active * scale
    extra_returns_targeted = contacted * top2_return * a["campaign_relative_uplift"]
    extra_returns_random = contacted * overall_return * a["campaign_relative_uplift"]
    margin_a = extra_returns_targeted * median_price * a["gross_margin"] - contacted * a["contact_cost_usd"]
    margin_a_random = extra_returns_random * median_price * a["gross_margin"] - contacted * a["contact_cost_usd"]
    # Lever B: fix the first experience on watch-list products
    avoided = new_customers_last_year * scale * unhappy_first_share * a["unhappy_first_reduction"]
    extra_returns_b = avoided * (ret_happy - ret_unhappy)
    margin_b = extra_returns_b * median_price * a["gross_margin"]
    # Break-even contact cost: the most a contact may cost before the campaign loses money (needs no volume assumption)
    breakeven_targeted = top2_return * a["campaign_relative_uplift"] * median_price * a["gross_margin"]
    breakeven_random = overall_return * a["campaign_relative_uplift"] * median_price * a["gross_margin"]
    scenario.append({"case": case, **a, "customers_contacted": contacted,
                     "breakeven_contact_cost_targeted_usd": breakeven_targeted,
                     "breakeven_contact_cost_untargeted_usd": breakeven_random,
                     "extra_repeat_orders_targeted": extra_returns_targeted, "extra_repeat_orders_untargeted": extra_returns_random,
                     "net_margin_targeted_usd": margin_a, "net_margin_untargeted_usd": margin_a_random,
                     "unhappy_first_experiences_avoided": avoided, "extra_repeat_customers_from_quality": extra_returns_b,
                     "margin_from_quality_usd": margin_b})
scenario = pd.DataFrame(scenario)
show(scenario.round(2))
print(f"data-derived inputs: median product price ${median_price:,.2f} | new customers in {data_end.year - 1}: {new_customers_last_year:,} | "
      f"targeting lift {targeting_lift:.1f}× | 1-year return happy {ret_happy:.1%} vs unhappy {ret_unhappy:.1%}")

# COMMAND ----------

base = scenario[scenario.case == "base"].iloc[0]
fig, ax = plt.subplots(figsize=(8.6, 3.9))
vals = [base.extra_repeat_orders_untargeted, base.extra_repeat_orders_targeted]
ax.barh(["Same budget, customers picked at random", "Same budget, top 20% by model score"], [v / 1e3 for v in vals],
        color=[C["context"], C["blue"]], height=0.55)
for y, v in enumerate(vals):
    ax.text(v / 1e3 + max(vals) / 1e3 * 0.015, y, f"{v / 1e3:,.1f}K", va="center", fontsize=11, color=C["ink"])
ax.set_xlim(0, max(vals) / 1e3 * 1.15); ax.set_xlabel("Extra repeat orders in 12 months (thousands, base-case assumptions)")
ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True)
titled(ax, f"Targeting with the risk score yields {targeting_lift:.1f}× the repeat orders for the same contact budget",
       f"Scenario: {base.customers_contacted / 1e6:,.2f}M customers contacted, {base.campaign_relative_uplift:.0%} relative uplift "
       f"(assumption); lift measured out-of-time")
save_fig(fig, "07_targeting_value")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 4. Executive scorecard and table inventory

# COMMAND ----------

S2, S3 = R["02_silver_gold"], R["03_sentiment"]
best_rec = S4["test_metrics"][S4["best_model"]]
scorecard = pd.DataFrame([
    ("Scale", "Reviews analysed", f"{S2['rows_silver']:,}"),
    ("Scale", "Customers / products", f"{S2['customers']:,} / {S2['products']:,}"),
    ("Voice of customer", "Unhappy-review detector: macro-F1 / ROC-AUC (out-of-time test)",
     f"{S3['test_metrics']['Logistic regression (TF-IDF)']['macro_f1']:.3f} / {S3['test_metrics']['Logistic regression (TF-IDF)']['roc_auc']:.3f}"),
    ("Voice of customer", "#1 complaint theme", f"{S3['aspects'][0]['theme']} ({S3['aspects'][0]['share_of_unhappy']:.0%} of unhappy reviews)"),
    ("Voice of customer", "3★+ reviews whose text is unhappy", f"{S3['hidden_negative_reviews']:,}"),
    ("Recommendations", f"Best model ({S4['best_model']}) hit rate @10", f"{best_rec['hr']:.1%} ({S4['hr_lift_vs_popularity']:.1f}× best-seller list)"),
    ("Retention", "New customers who come back within 1 year", f"{S5['km']['all']['return_1y']:.1%}"),
    ("Retention", "Return-rate penalty of an unhappy first review (1 year, relative)", f"{S5['relative_return_gap_1y']:.0%}"),
    ("Retention", "Risk-score AUC (out-of-time) / targeting lift, top 20%", f"{S5['landmark']['auc_full']:.2f} / {targeting_lift:.1f}×"),
    ("Early warning", "Alerts raised in the 12-month stream replay", f"{S6['n_alerts']:,} on {S6['n_alert_products']:,} products"),
    ("Early warning", "Stream result identical to batch", str(S6["stream_equals_batch"])),
], columns=["area", "metric", "value"])
show(scorecard, 20)

inventory = []
for name in ("reviews_bronze", "products_bronze", "reviews_silver", "products_silver", "user_summary", "product_summary",
             "monthly_kpis", "word_counts", "review_sentiment", "rec_interactions", "item_similarity", "user_recommendations",
             "popular_by_platform", "customer_lifetimes", "customer_churn_risk", "stream_alerts", "product_watchlist",
             "retention_targets"):
    inventory.append({"table": name, "rows": read_table(name).count(), "size_mb": table_size_mb(name)})
inventory = pd.DataFrame(inventory)
show(inventory, 25)

# COMMAND ----------

R["07_integration"] = {
    "category_unhappy_rate_recent": float(category_rate), "min_recent_reviews": MIN_RECENT_REVIEWS,
    "n_watchlist": n_watch, "n_eligible_products": n_eligible_products,
    "top50_share_of_unhappy": top50_unhappy / total_recent_unhappy, "top50_excess_unhappy": top50_excess,
    "watchlist_top15": top_wl.to_dict("records"),
    "segments": seg.to_dict("records"), "n_active": n_active, "personalised_share": personalised_share,
    "overall_return_12m": overall_return, "top2_decile_return_12m": top2_return, "targeting_lift": targeting_lift,
    "median_price": median_price, "new_customers_last_year": new_customers_last_year,
    "assumptions": {k: list(v) for k, v in ASSUMPTIONS.items()}, "scenario": scenario.to_dict("records"),
    "scorecard": scorecard.to_dict("records"), "table_inventory": inventory.to_dict("records"),
}
save_results("07_integration", R["07_integration"])
with open(f"{RESULTS_DIR}/all_results.json", "w") as fh:
    json.dump(R, fh, indent=2, default=_json_default)
print(f"All results written to {RESULTS_DIR}/all_results.json")
print(f"Figures: {sorted(f for f in os.listdir(FIG_DIR) if f.endswith('.png'))}")
