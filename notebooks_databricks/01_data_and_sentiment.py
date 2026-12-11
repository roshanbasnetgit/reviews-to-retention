# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 01 · Data preparation and sentiment analysis
# MAGIC
# MAGIC **Course modules:** Mining Large-Scale Datasets (MapReduce on Spark) · Natural Language Processing · Sentiment Analysis (CLO 2)
# MAGIC
# MAGIC | Part | Content | Main outputs |
# MAGIC |---|---|---|
# MAGIC | A | Ingest the raw Amazon Reviews 2023 files into the Bronze layer and profile data quality | `reviews_bronze`, `products_bronze` |
# MAGIC | B | Silver and Gold layers, MapReduce-style word count with a scalability benchmark, exploratory figures | `reviews_silver`, `products_silver`, `user_summary`, `product_summary`, `monthly_kpis`, `word_counts` |
# MAGIC | C | NLP and sentiment: score every review's text and tag complaint themes | `review_sentiment` |
# MAGIC
# MAGIC Notebooks 02 and 03 read the tables written here, so this notebook runs first.

# COMMAND ----------

# MAGIC %pip install -q vaderSentiment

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
# MAGIC ## Part A · Ingest raw files into the Bronze layer
# MAGIC
# MAGIC **Goal:** land the two raw Amazon Reviews 2023 files (reviews + product metadata) in a Unity Catalog
# MAGIC volume and load them, unchanged, into Bronze Delta tables with ingestion metadata.
# MAGIC
# MAGIC **Data source:** Hou et al. (2024), *Amazon Reviews 2023* (McAuley Lab, UC San Diego) -
# MAGIC https://amazon-reviews-2023.github.io
# MAGIC
# MAGIC | Step | What happens |
# MAGIC |---|---|
# MAGIC | 1 | Locate the raw `.jsonl.gz` files in the volume (download them if the workspace has internet access) |
# MAGIC | 2 | Read them with an **explicit schema** (no costly schema inference, no silent type drift) |
# MAGIC | 3 | Write `reviews_bronze` and `products_bronze` |
# MAGIC | 4 | Profile data quality and record the numbers for the report |

# COMMAND ----------

# MAGIC %md
# MAGIC ### 1. Locate (or download) the raw files
# MAGIC
# MAGIC Databricks Free Edition only allows outbound traffic to a short list of trusted domains, so the download
# MAGIC below may be blocked. In that case download the two files on your computer and upload them with
# MAGIC **Catalog → workspace → damo630_ecom → project_files → Upload to this volume**, into the `raw/` folder.

# COMMAND ----------

import urllib.request

SOURCES = {
    REVIEWS_FILE: f"{SOURCE_BASE_URL}/review_categories/{CATEGORY}.jsonl.gz",
    META_FILE: f"{SOURCE_BASE_URL}/meta_categories/meta_{CATEGORY}.jsonl.gz",
}

for local_path, url in SOURCES.items():
    if os.path.exists(local_path):
        print(f"found   {local_path}  ({os.path.getsize(local_path) / 1e6:,.0f} MB)")
        continue
    try:
        print(f"downloading {url} ...")
        urllib.request.urlretrieve(url, local_path)
        print(f"saved   {local_path}  ({os.path.getsize(local_path) / 1e6:,.0f} MB)")
    except Exception as exc:  # network egress is restricted on Free Edition
        raise FileNotFoundError(
            f"Could not download {url} ({exc}). Download it manually and upload it to {RAW_DIR}/"
        ) from exc

raw_sizes_mb = {os.path.basename(p): round(os.path.getsize(p) / 1e6, 1) for p in SOURCES}

# COMMAND ----------

# MAGIC %md
# MAGIC ### 2. Read with explicit schemas
# MAGIC
# MAGIC Only the fields used downstream are declared; Spark skips the rest (image URLs, long descriptions) while
# MAGIC parsing, which cuts memory use. `price` is read as a string because the raw file mixes numbers and text.

# COMMAND ----------

review_schema = T.StructType([
    T.StructField("rating", T.DoubleType()),
    T.StructField("title", T.StringType()),
    T.StructField("text", T.StringType()),
    T.StructField("asin", T.StringType()),
    T.StructField("parent_asin", T.StringType()),
    T.StructField("user_id", T.StringType()),
    T.StructField("timestamp", T.LongType()),          # epoch milliseconds
    T.StructField("helpful_vote", T.LongType()),
    T.StructField("verified_purchase", T.BooleanType()),
])

meta_schema = T.StructType([
    T.StructField("main_category", T.StringType()),
    T.StructField("title", T.StringType()),
    T.StructField("average_rating", T.DoubleType()),
    T.StructField("rating_number", T.LongType()),
    T.StructField("price", T.StringType()),
    T.StructField("store", T.StringType()),
    T.StructField("categories", T.ArrayType(T.StringType())),
    T.StructField("parent_asin", T.StringType()),
])

run_times = {}

reviews_raw = (spark.read.schema(review_schema).json(REVIEWS_FILE)
               .withColumn("_ingested_at", F.current_timestamp())
               .withColumn("_source_file", F.lit(os.path.basename(REVIEWS_FILE))))

# Optional down-sampling for dry runs: keep ALL reviews of a deterministic subset of customers,
# so that customer histories (needed for churn and recommendations) stay intact.
if SAMPLE_FRACTION < 1.0:
    reviews_raw = reviews_raw.filter(hash_bucket(F.col("user_id"), 10_000) < int(SAMPLE_FRACTION * 10_000))

products_raw = (spark.read.schema(meta_schema).json(META_FILE)
                .withColumn("_ingested_at", F.current_timestamp())
                .withColumn("_source_file", F.lit(os.path.basename(META_FILE))))

# COMMAND ----------

# MAGIC %md
# MAGIC ### 3. Write Bronze tables
# MAGIC
# MAGIC A gzip file cannot be split, so Spark parses it on a single task. Re-partitioning before the write turns
# MAGIC that one-off sequential read into a columnar table that every later job can scan in parallel.

# COMMAND ----------

with timed("bronze_reviews_write", run_times):
    reviews_bronze = save_table(reviews_raw.repartition(16), "reviews_bronze",
                                "Raw Amazon Reviews 2023 reviews, as ingested (Bronze)")
with timed("bronze_products_write", run_times):
    products_bronze = save_table(products_raw.repartition(4), "products_bronze",
                                 "Raw Amazon Reviews 2023 product metadata, as ingested (Bronze)")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 4. Data-quality profile of the raw data

# COMMAND ----------

profile = reviews_bronze.agg(
    F.count("*").alias("rows"),
    F.countDistinct("user_id").alias("customers"),
    F.countDistinct("parent_asin").alias("products"),
    F.sum(F.col("rating").isNull().cast("int")).alias("null_rating"),
    F.sum(F.col("user_id").isNull().cast("int")).alias("null_user"),
    F.sum(F.col("parent_asin").isNull().cast("int")).alias("null_product"),
    F.sum((F.col("text").isNull() | (F.length(F.trim("text")) == 0)).cast("int")).alias("empty_text"),
    F.sum(F.col("verified_purchase").cast("int")).alias("verified"),
    F.min(F.timestamp_millis("timestamp")).alias("first_review"),
    F.max(F.timestamp_millis("timestamp")).alias("last_review"),
).toPandas().iloc[0].to_dict()

exact_dupes = (reviews_bronze.groupBy("user_id", "parent_asin", "timestamp").count()
               .filter("count > 1").agg(F.sum(F.col("count") - 1)).first()[0]) or 0
profile["duplicate_rows"] = int(exact_dupes)
profile["products_in_metadata"] = products_bronze.count()

for k, v in profile.items():
    print(f"{k:>22}: {v:,}" if isinstance(v, (int, np.integer)) else f"{k:>22}: {v}")

# COMMAND ----------

save_results("01_ingest", {
    "category": CATEGORY, "raw_file_sizes_mb": raw_sizes_mb, "profile": profile, "run_times_s": run_times,
})
print("Bronze layer ready.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part B · Silver and Gold layers, large-scale mining and exploratory analysis
# MAGIC
# MAGIC **Course module:** Mining Large-Scale Datasets (MapReduce paradigm on Spark)
# MAGIC
# MAGIC | Step | Output |
# MAGIC |---|---|
# MAGIC | 1 | `reviews_silver`, `products_silver` - cleaned, de-duplicated, typed, **pseudonymised** |
# MAGIC | 2 | `user_summary`, `product_summary`, `monthly_kpis` - Gold aggregates reused by every later notebook |
# MAGIC | 3 | A MapReduce-style word count over every review, with a scalability benchmark |
# MAGIC | 4 | Four business-oriented exploratory figures |

# COMMAND ----------

# MAGIC %md
# MAGIC ### 1. Silver layer
# MAGIC
# MAGIC Cleaning rules (each one is counted so that the report can state exactly what was removed):
# MAGIC
# MAGIC 1. Drop rows without a customer, product, timestamp, or with a rating outside 1–5.
# MAGIC 2. Drop exact duplicates of *(customer, product, timestamp)* - the same review submitted twice.
# MAGIC 3. Replace the Amazon customer id by a salted SHA-256 pseudonym (`user_key`). The raw id never leaves Bronze.
# MAGIC 4. Build one clean text field (`title. text`), strip HTML, collapse whitespace.
# MAGIC 5. Derive the rating-based sentiment label used as weak supervision in Part C.

# COMMAND ----------

run_times = {}
bronze = read_table("reviews_bronze")
n_bronze = bronze.count()

valid = bronze.filter(
    F.col("user_id").isNotNull() & F.col("parent_asin").isNotNull() & F.col("timestamp").isNotNull()
    & F.col("rating").between(1, 5)
)
n_valid = valid.count()

text_clean = F.trim(F.regexp_replace(F.regexp_replace(
    F.concat_ws(". ", F.col("title"), F.col("text")), r"<[^>]+>", " "), r"\s+", " "))

silver = (
    valid
    .withColumn("user_key", F.substring(F.sha2(F.concat(F.lit(PSEUDONYM_SALT), F.col("user_id")), 256), 1, 16))
    .dropDuplicates(["user_key", "parent_asin", "timestamp"])
    .withColumn("event_ts", F.timestamp_millis("timestamp"))
    .withColumn("event_date", F.to_date("event_ts"))
    .withColumn("review_year", F.year("event_ts"))
    .withColumn("review_month", F.trunc("event_date", "month"))
    .withColumn("rating", F.col("rating").cast("int"))
    .withColumn("review_text", text_clean)
    .withColumn("n_words", F.size(F.split("review_text", " ")))
    .withColumn("sentiment_label",
                F.when(F.col("rating") <= NEGATIVE_MAX_RATING, "negative")
                 .when(F.col("rating") >= POSITIVE_MIN_RATING, "positive").otherwise("neutral"))
    .withColumn("review_id", F.substring(F.sha2(F.concat_ws("|", "user_key", "parent_asin", "timestamp"), 256), 1, 20))
    .select("review_id", "user_key", "parent_asin", "asin", "rating", "sentiment_label", "event_ts", "event_date",
            "review_year", "review_month", F.coalesce("verified_purchase", F.lit(False)).alias("verified_purchase"),
            F.coalesce("helpful_vote", F.lit(0)).alias("helpful_vote"), "review_text", "n_words")
)

with timed("silver_reviews_write", run_times):
    reviews = save_table(silver, "reviews_silver", "Cleaned, de-duplicated, pseudonymised reviews (Silver)")
n_silver = reviews.count()
print(f"bronze rows {n_bronze:,} -> valid {n_valid:,} -> silver (de-duplicated) {n_silver:,}")

# COMMAND ----------

products_bronze = read_table("products_bronze")
products_silver = (
    products_bronze.filter(F.col("parent_asin").isNotNull())
    .dropDuplicates(["parent_asin"])
    .withColumn("price", F.expr("try_cast(price AS DOUBLE)"))
    .withColumn("price", F.when((F.col("price") > 0) & (F.col("price") < 5000), F.col("price")))
    .withColumn("platform", F.get("categories", 1))        # e.g. "PlayStation 4", "Nintendo Switch", "PC"
    .withColumn("product_type", F.get("categories", 2))    # e.g. "Games", "Accessories", "Consoles"
    .select("parent_asin", F.col("title").alias("product_title"), "main_category", "store", "price",
            "platform", "product_type", "average_rating", "rating_number")
)
products = save_table(products_silver, "products_silver", "Cleaned product metadata (Silver)")
print(f"products with metadata: {products.count():,}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 2. Gold aggregates

# COMMAND ----------

user_summary = reviews.groupBy("user_key").agg(
    F.count("*").alias("n_reviews"),
    F.countDistinct("parent_asin").alias("n_products"),
    F.min("event_ts").alias("first_ts"),
    F.max("event_ts").alias("last_ts"),
    F.avg("rating").alias("avg_rating"),
    F.avg(F.col("verified_purchase").cast("int")).alias("verified_share"),
)
users = save_table(user_summary, "user_summary", "One row per customer: activity span and volume (Gold)")

product_summary = (
    reviews.groupBy("parent_asin").agg(
        F.count("*").alias("n_reviews"),
        F.countDistinct("user_key").alias("n_customers"),
        F.avg("rating").alias("avg_rating"),
        F.avg((F.col("rating") <= NEGATIVE_MAX_RATING).cast("int")).alias("neg_share"),
        F.min("event_date").alias("first_review_date"),
        F.max("event_date").alias("last_review_date"),
    ).join(products, "parent_asin", "left")
)
prods = save_table(product_summary, "product_summary", "One row per product: volume, rating, metadata (Gold)")

first_month = users.select(F.trunc(F.to_date("first_ts"), "month").alias("review_month")).groupBy("review_month") \
    .agg(F.count("*").alias("new_customers"))
monthly = (
    reviews.groupBy("review_month").agg(
        F.count("*").alias("n_reviews"),
        F.countDistinct("user_key").alias("active_customers"),
        F.avg("rating").alias("avg_rating"),
        F.avg((F.col("rating") <= NEGATIVE_MAX_RATING).cast("int")).alias("neg_share"),
    ).join(first_month, "review_month", "left").orderBy("review_month")
)
monthly_kpis = save_table(monthly, "monthly_kpis", "Monthly category KPIs (Gold)")

n_users, n_products = users.count(), prods.count()
date_min, date_max = reviews.agg(F.min("event_date"), F.max("event_date")).first()
density = n_silver / (n_users * n_products)
print(f"customers {n_users:,} | products {n_products:,} | {date_min} to {date_max} | matrix density {density:.6%}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 3. MapReduce-style mining of 4.6 million review texts
# MAGIC
# MAGIC The classic word count is written here in the three MapReduce phases, expressed with DataFrame operators
# MAGIC (Databricks serverless exposes the Spark Connect API, which has no RDDs):
# MAGIC
# MAGIC * **Map** - tokenise every review and emit one `(sentiment, word)` record per token (`explode`).
# MAGIC * **Shuffle** - Spark hash-partitions the records by key across executors (`groupBy`).
# MAGIC * **Reduce** - each partition sums the counts for its keys (`count`).
# MAGIC
# MAGIC The same job is timed on 10 %, 25 %, 50 % and 100 % of the reviews to check how run time scales with volume.

# COMMAND ----------

def word_count(df: DataFrame) -> DataFrame:
    """Map -> shuffle -> reduce: count words by sentiment label."""
    tokens = F.split(F.lower(F.regexp_replace("review_text", r"[^A-Za-z' ]", " ")), r"\s+")
    mapped = df.select("sentiment_label", F.explode(tokens).alias("word"))                 # MAP
    mapped = mapped.filter((F.length("word") >= 3) & (~F.col("word").isin(STOPWORDS)))
    return mapped.groupBy("sentiment_label", "word").count()                               # SHUFFLE + REDUCE


scaling = []
for frac in (0.10, 0.25, 0.50, 1.00):
    subset = reviews if frac == 1.0 else reviews.filter(hash_bucket(F.col("review_id"), 100) < int(frac * 100))
    t0 = time.time()
    n_keys = word_count(subset).count()          # action that forces the full job
    secs = time.time() - t0
    n_rows = n_silver if frac == 1.0 else subset.count()
    scaling.append({"fraction": frac, "reviews": n_rows, "seconds": round(secs, 1), "distinct_keys": n_keys})
    print(scaling[-1])

wc = save_table(word_count(reviews), "word_counts", "Word frequency by sentiment label (MapReduce-style job)")

# COMMAND ----------

# MAGIC %md
# MAGIC **Which words separate unhappy from happy customers?** Smoothed log-odds ratio of each word's frequency in
# MAGIC negative (1–2★) versus positive (4–5★) reviews, for words used at least 500 times (scaled by sample size).

# COMMAND ----------

min_count = max(20, int(500 * SAMPLE_FRACTION))
pivot = (wc.filter(F.col("sentiment_label").isin("negative", "positive"))
           .groupBy("word").pivot("sentiment_label", ["negative", "positive"]).sum("count").fillna(0))
tot = pivot.agg(F.sum("negative").alias("tn"), F.sum("positive").alias("tp")).first()
log_odds = (pivot.filter((F.col("negative") + F.col("positive")) >= min_count)
            .withColumn("log_odds_neg", F.log((F.col("negative") + 1) / (tot["tn"] + 1))
                        - F.log((F.col("positive") + 1) / (tot["tp"] + 1))))
top_neg_words = log_odds.orderBy(F.desc("log_odds_neg")).limit(15).toPandas()
top_pos_words = log_odds.orderBy(F.asc("log_odds_neg")).limit(15).toPandas()
print("Most negative-leaning words:", ", ".join(top_neg_words["word"]))
print("Most positive-leaning words:", ", ".join(top_pos_words["word"]))

# COMMAND ----------

# MAGIC %md
# MAGIC ### 4. Exploratory figures

# COMMAND ----------

yearly = (reviews.groupBy("review_year").agg(
    F.count("*").alias("n"), F.avg((F.col("rating") <= NEGATIVE_MAX_RATING).cast("int")).alias("neg_share"),
    F.avg("rating").alias("avg_rating")).orderBy("review_year").toPandas())
last_full_year = int(pd.Timestamp(date_max).year) - (0 if pd.Timestamp(date_max).month == 12 else 1)
yr = yearly[(yearly.review_year >= 2005) & (yearly.review_year <= last_full_year)]
peak = yr.loc[yr.n.idxmax()]

fig, ax = plt.subplots(figsize=(9, 4.2))
colors = [C["blue"] if y == peak.review_year else C["context"] for y in yr.review_year]
ax.bar(yr.review_year, yr.n / 1e3, color=colors, width=0.75)
ax.set_ylabel("Reviews per year (thousands)")
ax.set_xticks(yr.review_year[::2])
ax.text(peak.review_year, peak.n / 1e3, f"{peak.n/1e3:,.0f}K", ha="center", va="bottom", fontsize=10, color=C["ink"])
titled(ax, f"Review activity peaked in {int(peak.review_year)} at {peak.n/1e3:,.0f}K reviews a year",
       f"Amazon {CATEGORY.replace('_', ' ')} reviews per calendar year, 2005–{last_full_year} (full years only)")
save_fig(fig, "02_reviews_per_year")

# COMMAND ----------

rating_dist = reviews.groupBy("rating").count().orderBy("rating").toPandas()
rating_dist["share"] = rating_dist["count"] / rating_dist["count"].sum()
neg_share_all = float(rating_dist.loc[rating_dist.rating <= NEGATIVE_MAX_RATING, "share"].sum())
five_share = float(rating_dist.loc[rating_dist.rating == 5, "share"].iloc[0])

fig, ax = plt.subplots(figsize=(7.5, 3.8))
bar_colors = [C["red"] if r <= NEGATIVE_MAX_RATING else (C["context"] if r == 3 else C["blue"]) for r in rating_dist.rating]
ax.barh(rating_dist.rating.astype(str) + " ★", rating_dist.share * 100, color=bar_colors, height=0.7)
for y, s in enumerate(rating_dist.share):
    ax.text(s * 100 + 0.8, y, f"{s:.0%}", va="center", fontsize=10, color=C["ink"])
ax.set_xlabel("Share of all reviews (%)"); ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True)
ax.set_xlim(0, max(rating_dist.share) * 100 * 1.15)
titled(ax, f"{neg_share_all:.0%} of reviews are negative (1–2★): about 1 customer voice in {round(1/neg_share_all)}",
       f"Rating distribution of {n_silver/1e6:.1f}M reviews; ratings are J-shaped ({five_share:.0%} are 5★)")
save_fig(fig, "02_rating_distribution")

# COMMAND ----------

bucket = (F.when(F.col("n_reviews") == 1, "1").when(F.col("n_reviews") == 2, "2")
           .when(F.col("n_reviews") <= 4, "3–4").when(F.col("n_reviews") <= 9, "5–9").otherwise("10+"))
cust_dist = (users.withColumn("bucket", bucket).groupBy("bucket")
             .agg(F.count("*").alias("customers"), F.sum("n_reviews").alias("reviews")).toPandas()
             .set_index("bucket").loc[["1", "2", "3–4", "5–9", "10+"]])
cust_dist["cust_share"] = cust_dist.customers / cust_dist.customers.sum()
cust_dist["rev_share"] = cust_dist.reviews / cust_dist.reviews.sum()
one_time_share = float(cust_dist.loc["1", "cust_share"])
repeat_rev_share = 1 - float(cust_dist.loc["1", "rev_share"])

fig, ax = plt.subplots(figsize=(8.5, 4.2))
x = np.arange(len(cust_dist)); w = 0.38
ax.bar(x - w / 2 - 0.01, cust_dist.cust_share * 100, w, color=C["blue"], label="Share of customers")
ax.bar(x + w / 2 + 0.01, cust_dist.rev_share * 100, w, color=C["orange"], label="Share of reviews")
for i, (a, b) in enumerate(zip(cust_dist.cust_share, cust_dist.rev_share)):
    ax.text(i - w / 2 - 0.01, a * 100 + 1, f"{a:.0%}", ha="center", fontsize=9.5, color=C["ink"])
    ax.text(i + w / 2 + 0.01, b * 100 + 1, f"{b:.0%}", ha="center", fontsize=9.5, color=C["ink"])
ax.set_xticks(x); ax.set_xticklabels(cust_dist.index); ax.set_xlabel("Number of reviews written by the customer")
ax.set_ylabel("Share (%)"); ax.legend(loc="upper right")
titled(ax, f"{one_time_share:.0%} of customers wrote exactly one review",
       f"{n_users/1e6:.1f}M customers grouped by lifetime review count; repeat customers write {repeat_rev_share:.0%} of all reviews")
save_fig(fig, "02_customer_concentration")

# COMMAND ----------

yr2 = yr[yr.review_year >= 2010]
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(yr2.review_year, yr2.neg_share * 100, color=C["red"], marker="o", markersize=5)
ax.set_ylim(0, max(yr2.neg_share) * 100 * 1.25); ax.set_ylabel("Negative reviews (1–2★), % of year")
lo, hi = yr2.loc[yr2.neg_share.idxmin()], yr2.loc[yr2.neg_share.idxmax()]
for row in (lo, hi, yr2.iloc[-1]):
    ax.annotate(f"{row.neg_share:.1%}", (row.review_year, row.neg_share * 100), textcoords="offset points",
                xytext=(0, 9), ha="center", fontsize=10, color=C["ink"])
titled(ax, f"The negative-review rate rose from {lo.neg_share:.0%} ({int(lo.review_year)}) to {yr2.iloc[-1].neg_share:.0%} ({int(yr2.iloc[-1].review_year)})",
       "Share of 1–2★ reviews by calendar year, 2010 onward")
save_fig(fig, "02_negative_share_trend")

# COMMAND ----------

sc = pd.DataFrame(scaling)
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(sc.reviews / 1e6, sc.seconds, color=C["blue"], marker="o", markersize=7)
for _, r in sc.iterrows():
    ax.annotate(f"{r.seconds:,.0f}s", (r.reviews / 1e6, r.seconds), textcoords="offset points", xytext=(0, 9),
                ha="center", fontsize=10, color=C["ink"])
ax.set_xlabel("Reviews processed (millions)"); ax.set_ylabel("Run time (seconds)")
ax.set_xlim(0, sc.reviews.max() / 1e6 * 1.1); ax.set_ylim(0, sc.seconds.max() * 1.25)
ratio = sc.seconds.iloc[-1] / sc.seconds.iloc[0]
titled(ax, f"10× more data took {ratio:.1f}× the run time: the job scales out without a rewrite",
       "Word-count job (map → shuffle → reduce) timed on 10 %, 25 %, 50 % and 100 % of reviews")
save_fig(fig, "02_scalability")

# COMMAND ----------

table_sizes = {t: table_size_mb(t) for t in ("reviews_bronze", "reviews_silver", "products_silver",
                                              "user_summary", "product_summary", "monthly_kpis")}
save_results("02_silver_gold", {
    "rows_bronze": n_bronze, "rows_valid": n_valid, "rows_silver": n_silver,
    "rows_removed_invalid": n_bronze - n_valid, "rows_removed_duplicates": n_valid - n_silver,
    "customers": n_users, "products": n_products, "date_min": date_min, "date_max": date_max,
    "matrix_density": density, "neg_share": neg_share_all, "five_star_share": five_share,
    "one_time_customer_share": one_time_share, "repeat_customer_review_share": repeat_rev_share,
    "rating_distribution": rating_dist.to_dict("records"), "customer_distribution": cust_dist.reset_index().to_dict("records"),
    "yearly": yearly.to_dict("records"), "scaling_benchmark": scaling, "table_sizes_mb": table_sizes,
    "top_negative_words": top_neg_words["word"].tolist(), "top_positive_words": top_pos_words["word"].tolist(),
    "run_times_s": run_times,
})
print("Silver and Gold layers ready.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part C · NLP and sentiment analysis - the voice of the customer
# MAGIC
# MAGIC **Course modules:** Natural Language Processing · Sentiment Analysis (CLO 2)
# MAGIC
# MAGIC **Business question:** *What are unhappy customers complaining about, and can we detect an unhappy review
# MAGIC from its text alone (so that a 3-star or even 4-star review with a serious complaint is not missed)?*
# MAGIC
# MAGIC | Step | Content |
# MAGIC |---|---|
# MAGIC | 1 | Out-of-time train / validation / test split (no leakage from the future) |
# MAGIC | 2 | Text pipeline: remove rating phrases (leakage control) → tokenise → remove stop words (negations kept) → unigrams + bigrams → TF-IDF |
# MAGIC | 3 | Four models compared: majority baseline, VADER lexicon, Naive Bayes, Logistic Regression |
# MAGIC | 4 | Threshold selection on validation data, final test metrics, confusion matrix |
# MAGIC | 5 | Interpretation: the n-grams that drive the prediction |
# MAGIC | 6 | Score **every** review and tag complaint themes (aspect analysis) → `review_sentiment` |

# COMMAND ----------

from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression, NaiveBayes
from pyspark.ml.feature import IDF, CountVectorizer, NGram, RegexTokenizer, StopWordsRemover, VectorAssembler
from pyspark.ml.functions import vector_to_array
from sklearn import metrics as skm

run_times = {}
TRAIN_MAX_ROWS = 600_000     # cap on training rows (sampled by hash) - keeps the model fit to a few minutes
EVAL_MAX_ROWS = 200_000      # cap on validation / test rows used for model comparison
TEXT_MAX_CHARS = 2_000       # long reviews are truncated for feature extraction

# Leakage control: Amazon fills an empty review title with the rating itself ("Five Stars", "One Star").
# Those phrases restate the label, so they are removed from the text the model sees.
STAR_PHRASES = r"(?i)\b(one|two|three|four|five|[1-5])\s*-?\s*stars?\b"
reviews = read_table("reviews_silver").withColumn(
    "text_feat", F.substring(F.regexp_replace("review_text", STAR_PHRASES, " "), 1, TEXT_MAX_CHARS))

# COMMAND ----------

# MAGIC %md
# MAGIC ### 1. Out-of-time split
# MAGIC
# MAGIC The model will be used on *future* reviews, so it is tested on the most recent 10 % of reviews and tuned on
# MAGIC the 10 % before that. Star ratings supply the labels (weak supervision): 1–2★ = negative (the class of
# MAGIC interest, label 1), 4–5★ = positive (label 0). 3★ reviews are ambiguous and are left out of training, but
# MAGIC they are scored later.

# COMMAND ----------

q80, q90 = reviews.select(F.unix_timestamp("event_ts").alias("t")).approxQuantile("t", [0.80, 0.90], 0.0005)
cut_val, cut_test = pd.to_datetime(q80, unit="s"), pd.to_datetime(q90, unit="s")
print(f"train: before {cut_val.date()} | validation: {cut_val.date()} to {cut_test.date()} | test: after {cut_test.date()}")

labelled = (reviews.filter(F.col("sentiment_label") != "neutral")
            .withColumn("label", (F.col("sentiment_label") == "negative").cast("double"))
            .withColumn("t", F.unix_timestamp("event_ts"))
            .withColumn("split", F.when(F.col("t") < q80, "train").when(F.col("t") < q90, "val").otherwise("test"))
            .select("review_id", "text_feat", "label", "split"))

split_counts = labelled.groupBy("split").agg(F.count("*").alias("n"), F.avg("label").alias("neg_rate")).toPandas() \
    .set_index("split")
print(split_counts)


def capped(df: DataFrame, n_rows: int, cap: int) -> DataFrame:
    """Deterministic hash down-sample of df to roughly `cap` rows."""
    if n_rows <= cap:
        return df
    return df.filter(hash_bucket(F.col("review_id"), 100_000) < int(cap / n_rows * 100_000))


train = capped(labelled.filter("split = 'train'"), int(split_counts.loc["train", "n"]), TRAIN_MAX_ROWS)
val = capped(labelled.filter("split = 'val'"), int(split_counts.loc["val", "n"]), EVAL_MAX_ROWS)
test = capped(labelled.filter("split = 'test'"), int(split_counts.loc["test", "n"]), EVAL_MAX_ROWS)

# Class weights: negatives are the minority, so each negative review counts more during training.
neg_rate_train = float(split_counts.loc["train", "neg_rate"])
train = train.withColumn("weight", F.when(F.col("label") == 1, 0.5 / neg_rate_train).otherwise(0.5 / (1 - neg_rate_train)))

# COMMAND ----------

# MAGIC %md
# MAGIC ### 2. Text feature pipeline (fit on training data only)

# COMMAND ----------

feature_stages = [
    RegexTokenizer(inputCol="text_feat", outputCol="tok_raw", pattern="[^a-z']+", toLowercase=True, minTokenLength=2),
    StopWordsRemover(inputCol="tok_raw", outputCol="tok", stopWords=STOPWORDS),
    NGram(n=2, inputCol="tok", outputCol="bigrams"),
    CountVectorizer(inputCol="tok", outputCol="tf_uni", vocabSize=20_000, minDF=0.0003),
    CountVectorizer(inputCol="bigrams", outputCol="tf_bi", vocabSize=30_000, minDF=0.0003),
    IDF(inputCol="tf_uni", outputCol="tfidf_uni"),
    IDF(inputCol="tf_bi", outputCol="tfidf_bi"),
    VectorAssembler(inputCols=["tfidf_uni", "tfidf_bi"], outputCol="features"),
]
with timed("fit_text_features", run_times):
    feature_model = Pipeline(stages=feature_stages).fit(train)

vocab = list(feature_model.stages[3].vocabulary) + list(feature_model.stages[4].vocabulary)
print(f"vocabulary: {len(feature_model.stages[3].vocabulary):,} unigrams + {len(feature_model.stages[4].vocabulary):,} bigrams")

keep = ["review_id", "label", "features"]
train_f = feature_model.transform(train).select(*keep, "weight").cache()
val_f = feature_model.transform(val).select(*keep).cache()
test_f = feature_model.transform(test).select(*keep).cache()
n_train, n_val, n_test = train_f.count(), val_f.count(), test_f.count()
print(f"rows used - train {n_train:,} | validation {n_val:,} | test {n_test:,}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 3. Models
# MAGIC
# MAGIC All models are compared on the **same** validation and test rows with the same metric code.

# COMMAND ----------

def scores_to_pandas(model, df: DataFrame) -> pd.DataFrame:
    """Apply a fitted Spark classifier and return (label, p_neg) as pandas for metric computation."""
    return (model.transform(df)
            .select("review_id", "label", vector_to_array("probability").getItem(1).alias("p_neg"))
            .toPandas())


def evaluate(y, p, threshold: float) -> dict:
    """Threshold-free and thresholded metrics; the 'positive' class is a NEGATIVE review (label 1)."""
    pred = (p >= threshold).astype(int)
    return {
        "roc_auc": skm.roc_auc_score(y, p), "pr_auc": skm.average_precision_score(y, p),
        "accuracy": skm.accuracy_score(y, pred), "balanced_accuracy": skm.balanced_accuracy_score(y, pred),
        "macro_f1": skm.f1_score(y, pred, average="macro"),
        "precision_neg": skm.precision_score(y, pred, zero_division=0), "recall_neg": skm.recall_score(y, pred),
        "f1_neg": skm.f1_score(y, pred), "threshold": float(threshold),
    }


def best_threshold(y, p) -> float:
    """Threshold that maximises macro-F1 on validation data."""
    grid = np.unique(np.quantile(p, np.linspace(0.02, 0.98, 97)))
    return float(max(grid, key=lambda t: skm.f1_score(y, (p >= t).astype(int), average="macro")))

# COMMAND ----------

# --- Logistic regression: tune the L2 penalty on validation data ---------------------------------------------
lr_grid, lr_val_auc, lr_models = [0.003, 0.01, 0.03, 0.1], {}, {}
for reg in lr_grid:
    with timed(f"fit_logreg_reg{reg}", run_times):
        m = LogisticRegression(featuresCol="features", labelCol="label", weightCol="weight",
                               maxIter=40, regParam=reg, elasticNetParam=0.0).fit(train_f)
    v = scores_to_pandas(m, val_f)
    lr_val_auc[reg] = skm.average_precision_score(v.label, v.p_neg)
    lr_models[reg] = (m, v)
    print(f"regParam={reg}: validation PR-AUC = {lr_val_auc[reg]:.4f}")
best_reg = max(lr_val_auc, key=lr_val_auc.get)
lr_model, lr_val = lr_models[best_reg]
print(f"selected regParam = {best_reg}")

# --- Multinomial Naive Bayes on the same features ---------------------------------------------------------------
with timed("fit_naive_bayes", run_times):
    nb_model = NaiveBayes(featuresCol="features", labelCol="label", weightCol="weight", smoothing=1.0).fit(train_f)
nb_val = scores_to_pandas(nb_model, val_f)

# COMMAND ----------

# --- VADER: rule-based lexicon baseline that needs no training (Hutto & Gilbert, 2014) -----------------------
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

_vader = SentimentIntensityAnalyzer()


def vader_p_neg(texts: pd.Series) -> np.ndarray:
    """Map VADER's compound score (-1 = very negative .. +1 = very positive) to a 0..1 negativity score."""
    return np.array([(1 - _vader.polarity_scores(t or "")["compound"]) / 2 for t in texts])


val_text = val.select("review_id", "text_feat").toPandas()
test_text = test.select("review_id", "text_feat").toPandas()
with timed("score_vader", run_times):
    vader_val = lr_val[["review_id", "label"]].merge(
        val_text.assign(p_neg=vader_p_neg(val_text.text_feat))[["review_id", "p_neg"]], on="review_id")
    vader_test_scores = test_text.assign(p_neg=vader_p_neg(test_text.text_feat))[["review_id", "p_neg"]]

# COMMAND ----------

# MAGIC %md
# MAGIC ### 4. Test-set comparison
# MAGIC
# MAGIC Each model's decision threshold is chosen on validation data, then frozen and applied to the test period.

# COMMAND ----------

lr_test, nb_test = scores_to_pandas(lr_model, test_f), scores_to_pandas(nb_model, test_f)
vader_test = lr_test[["review_id", "label"]].merge(vader_test_scores, on="review_id")
neg_rate_test = float(lr_test.label.mean())

thr = {"VADER lexicon": best_threshold(vader_val.label, vader_val.p_neg),
       "Naive Bayes (TF-IDF)": best_threshold(nb_val.label, nb_val.p_neg),
       "Logistic regression (TF-IDF)": best_threshold(lr_val.label, lr_val.p_neg)}
results = {
    "Majority class (always positive)": {
        "roc_auc": 0.5, "pr_auc": neg_rate_test, "accuracy": 1 - neg_rate_test, "balanced_accuracy": 0.5,
        "macro_f1": skm.f1_score(lr_test.label, np.zeros(len(lr_test)), average="macro"),
        "precision_neg": 0.0, "recall_neg": 0.0, "f1_neg": 0.0, "threshold": None},
    "VADER lexicon": evaluate(vader_test.label, vader_test.p_neg, thr["VADER lexicon"]),
    "Naive Bayes (TF-IDF)": evaluate(nb_test.label, nb_test.p_neg, thr["Naive Bayes (TF-IDF)"]),
    "Logistic regression (TF-IDF)": evaluate(lr_test.label, lr_test.p_neg, thr["Logistic regression (TF-IDF)"]),
}
comparison = pd.DataFrame(results).T
show(comparison.reset_index().rename(columns={"index": "model"}).round(4))

LR_THRESHOLD = thr["Logistic regression (TF-IDF)"]
cm = skm.confusion_matrix(lr_test.label, (lr_test.p_neg >= LR_THRESHOLD).astype(int))

# Bootstrap 95 % confidence interval for the headline metric (macro-F1 of the selected model)
rng = np.random.default_rng(SEED)
y_arr, pred_arr = lr_test.label.to_numpy(), (lr_test.p_neg >= LR_THRESHOLD).astype(int).to_numpy()
boot = [skm.f1_score(y_arr[i], pred_arr[i], average="macro")
        for i in (rng.integers(0, len(y_arr), len(y_arr)) for _ in range(200))]
f1_ci = (float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)))
print(f"Logistic regression macro-F1 = {results['Logistic regression (TF-IDF)']['macro_f1']:.3f} "
      f"(95% CI {f1_ci[0]:.3f}–{f1_ci[1]:.3f})")

log_mlflow("sentiment_logreg", {"regParam": best_reg, "vocab": len(vocab), "train_rows": n_train,
                                "threshold": LR_THRESHOLD},
           {k: v for k, v in results["Logistic regression (TF-IDF)"].items() if k != "threshold"})

# COMMAND ----------

order = ["Majority class (always positive)", "VADER lexicon", "Naive Bayes (TF-IDF)", "Logistic regression (TF-IDF)"]
fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.9), sharey=True)
for ax, (metric, label) in zip(axes, [("recall_neg", "Unhappy reviews caught (recall, %)"),
                                      ("precision_neg", "Flags that are truly unhappy (precision, %)")]):
    vals = [results[m][metric] * 100 for m in order]
    ax.barh(order, vals, color=[C["context"]] * 3 + [C["blue"]], height=0.62)
    for y, v in enumerate(vals):
        ax.text(v + 1.2, y, f"{v:.0f}%", va="center", fontsize=10.5, color=C["ink"])
    ax.set_xlim(0, 108); ax.set_xlabel(label); ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True)
    ax.invert_yaxis()
best = results["Logistic regression (TF-IDF)"]
axes[0].set_title(f"The trained text model catches {best['recall_neg']:.0%} of unhappy reviews at {best['precision_neg']:.0%} precision",
                  color=C["ink"], pad=26)
axes[0].text(0, 1.03, f"Out-of-time test set ({n_test:,} reviews after {cut_test.date()}); thresholds fixed on validation data",
             transform=axes[0].transAxes, fontsize=10, color=C["ink2"], va="bottom")
save_fig(fig, "03_model_comparison")

# COMMAND ----------

fig, ax = plt.subplots(figsize=(5.6, 4.2))
cm_share = cm / cm.sum(axis=1, keepdims=True)
ax.imshow(cm_share, cmap="Blues", vmin=0, vmax=1)
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{cm[i, j]:,}\n({cm_share[i, j]:.0%})", ha="center", va="center", fontsize=11,
                color="white" if cm_share[i, j] > 0.55 else C["ink"])
ax.set_xticks([0, 1]); ax.set_xticklabels(["Predicted happy", "Predicted unhappy"])
ax.set_yticks([0, 1]); ax.set_yticklabels(["Actually happy\n(4–5★)", "Actually unhappy\n(1–2★)"])
ax.grid(False); ax.spines[:].set_visible(False)
titled(ax, "Confusion matrix of the selected model", f"Test set, threshold = {LR_THRESHOLD:.2f}")
save_fig(fig, "03_confusion_matrix")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 5. What the model learned - strongest n-grams

# COMMAND ----------

coefs = np.array(lr_model.coefficients.toArray())
terms = pd.DataFrame({"term": vocab, "coef": coefs})
top_unhappy = terms.nlargest(15, "coef"); top_happy = terms.nsmallest(15, "coef")

fig, axes = plt.subplots(1, 2, figsize=(11, 5))
for ax, df_, color, ttl in [(axes[0], top_unhappy.iloc[::-1], C["red"], "Phrases that signal an unhappy customer"),
                            (axes[1], top_happy.iloc[::-1], C["blue"], "Phrases that signal a happy customer")]:
    ax.barh(df_.term, df_.coef.abs(), color=color, height=0.65)
    ax.set_title(ttl, color=C["ink"]); ax.set_xlabel("Weight in the model (absolute coefficient)")
    ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True)
fig.tight_layout()
save_fig(fig, "03_top_terms")
print("unhappy:", ", ".join(top_unhappy.term)); print("happy:  ", ", ".join(top_happy.term))

# COMMAND ----------

# MAGIC %md
# MAGIC ### 6. Score every review and tag complaint themes
# MAGIC
# MAGIC * `p_neg` - model probability that the review text is negative (0–1).
# MAGIC * `text_negative` - `p_neg` above the validated threshold.
# MAGIC * Ten **complaint themes** (aspects) are tagged with transparent keyword rules, so a category manager can
# MAGIC   read *why* customers are unhappy, not only *that* they are.

# COMMAND ----------

ASPECTS = {
    "asp_defect": ("Defective / stopped working",
                   r"\b(broke|broken|stopped working|stop working|doesn'?t work|does not work|didn'?t work|not working|won'?t work|defective|faulty|dead on arrival|malfunction)"),
    "asp_controls": ("Controller drift / buttons / sticks",
                     r"\b(drift|drifting|sticky|stuck|joystick|analog stick|thumbstick|buttons? (stick|stuck|stopped))"),
    "asp_shipping": ("Shipping / packaging / arrived damaged",
                     r"\b(shipping|shipped|delivery|delivered|packag\w+|arrived (late|damaged|broken)|crushed|damaged box)"),
    "asp_notasdesc": ("Not as described / used / fake",
                      r"\b(not as described|wrong (item|game|version|product|color)|used|resealed|fake|counterfeit|knock ?off|scratched|missing|not new)\b"),
    "asp_digital": ("Digital code / download / account",
                    r"\b(code|redeem\w*|download\w*|activation|product key|dlc|account|drm|servers?)\b"),
    "asp_compat": ("Compatibility / region",
                   r"\b(compatib\w+|incompatib\w+|region|pal|ntsc|doesn'?t fit|not fit|drivers?|windows \d+)\b"),
    "asp_value": ("Price / value for money",
                  r"\b(overpriced|expensive|waste of money|rip ?off|not worth|money back|too much money|pricey)"),
    "asp_service": ("Seller / returns / customer service",
                    r"\b(customer service|seller|return\w*|refund\w*|replacement|warranty|support)\b"),
    "asp_gameplay": ("Gameplay / bugs / content",
                     r"\b(boring|repetitive|glitch\w*|bugs?|buggy|crash\w*|freez\w+|lag\w*|unplayable|graphics|controls)\b"),
    "asp_battery": ("Battery / charging",
                    r"\b(battery|batteries|charge|charging|charger|recharge\w*)\b"),
}

scored = (feature_model.transform(reviews.select("review_id", "user_key", "parent_asin", "rating", "sentiment_label",
                                                 "event_ts", "event_date", "verified_purchase", "n_words",
                                                 "review_text", "text_feat"))
          .select("review_id", "user_key", "parent_asin", "rating", "sentiment_label", "event_ts", "event_date",
                  "verified_purchase", "n_words", "review_text", "features"))
scored = (lr_model.transform(scored)
          .withColumn("p_neg", vector_to_array("probability").getItem(1).cast("float"))
          .withColumn("text_negative", F.col("p_neg") >= F.lit(LR_THRESHOLD))
          .withColumn("_lc", F.lower("review_text")))
for col_name, (_, pattern) in ASPECTS.items():
    scored = scored.withColumn(col_name, F.col("_lc").rlike(pattern))
scored = scored.drop("features", "rawPrediction", "probability", "prediction", "_lc", "review_text")

with timed("score_all_reviews", run_times):
    sent = save_table(scored, "review_sentiment", "Every review with text-sentiment score and complaint themes (Gold)")
n_scored = sent.count()

# COMMAND ----------

# MAGIC %md
# MAGIC #### Complaint themes: how much more often does each theme appear in unhappy reviews?

# COMMAND ----------

agg_exprs = [F.count("*").alias("n")] + [F.avg(F.col(c).cast("int")).alias(c) for c in ASPECTS]
asp = sent.groupBy("text_negative").agg(*agg_exprs).toPandas().set_index("text_negative")
aspect_table = pd.DataFrame({
    "theme": [ASPECTS[c][0] for c in ASPECTS],
    "share_of_unhappy": [float(asp.loc[True, c]) for c in ASPECTS],
    "share_of_happy": [float(asp.loc[False, c]) for c in ASPECTS],
}, index=list(ASPECTS))
aspect_table["lift"] = aspect_table.share_of_unhappy / aspect_table.share_of_happy
aspect_table = aspect_table.sort_values("share_of_unhappy", ascending=False)
show(aspect_table.round(3))

fig, ax = plt.subplots(figsize=(9.5, 4.8))
a = aspect_table.iloc[::-1]; y = np.arange(len(a)); h = 0.38
ax.barh(y + h / 2 + 0.01, a.share_of_unhappy * 100, h, color=C["red"], label="Unhappy reviews")
ax.barh(y - h / 2 - 0.01, a.share_of_happy * 100, h, color=C["context"], label="Happy reviews")
for i, (u, l) in enumerate(zip(a.share_of_unhappy, a.lift)):
    ax.text(u * 100 + 0.4, i + h / 2 + 0.01, f"{u:.0%}  ({l:.1f}× happy)", va="center", fontsize=9.5, color=C["ink"])
ax.set_yticks(y); ax.set_yticklabels(a.theme); ax.set_xlabel("Reviews mentioning the theme (%)")
ax.set_xlim(0, a.share_of_unhappy.max() * 100 * 1.35)
ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True); ax.legend(loc="lower right")
top = aspect_table.iloc[0]
titled(ax, f"“{top.theme}” is the #1 complaint: in {top.share_of_unhappy:.0%} of unhappy reviews",
       f"Share of reviews mentioning each theme, unhappy vs happy text ({int(asp.loc[True, 'n']):,} unhappy reviews)")
save_fig(fig, "03_complaint_themes")

# COMMAND ----------

# MAGIC %md
# MAGIC #### Hidden dissatisfaction: where the text disagrees with the stars

# COMMAND ----------

by_rating = (sent.groupBy("rating").agg(F.count("*").alias("n"), F.avg(F.col("text_negative").cast("int")).alias("text_neg_share"),
                                        F.avg("p_neg").alias("avg_p_neg")).orderBy("rating").toPandas())
show(by_rating.round(3))
hidden = sent.filter((F.col("rating") >= 3) & F.col("text_negative")).count()
hidden_share_3 = float(by_rating.loc[by_rating.rating == 3, "text_neg_share"].iloc[0])
print(f"{hidden:,} reviews with 3+ stars carry negative text; {hidden_share_3:.0%} of 3-star reviews read as negative.")

# COMMAND ----------

save_results("03_sentiment", {
    "cut_val": str(cut_val.date()), "cut_test": str(cut_test.date()),
    "rows": {"train": n_train, "val": n_val, "test": n_test},
    "split_counts": split_counts.reset_index().to_dict("records"),
    "vocab_unigrams": len(feature_model.stages[3].vocabulary), "vocab_bigrams": len(feature_model.stages[4].vocabulary),
    "lr_validation_pr_auc": {str(k): v for k, v in lr_val_auc.items()}, "best_reg": best_reg,
    "thresholds": thr, "test_metrics": results, "macro_f1_ci95": f1_ci, "confusion_matrix": cm.tolist(),
    "top_unhappy_terms": top_unhappy.term.tolist(), "top_happy_terms": top_happy.term.tolist(),
    "aspects": aspect_table.reset_index(names="column").to_dict("records"),
    "by_rating": by_rating.to_dict("records"), "hidden_negative_reviews": hidden, "hidden_share_3star": hidden_share_3,
    "rows_scored": n_scored, "run_times_s": run_times,
})
print("Sentiment layer ready.")
