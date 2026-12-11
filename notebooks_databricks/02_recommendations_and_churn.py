# Databricks notebook source
# MAGIC %md
# MAGIC # 02 · Recommendations and customer churn
# MAGIC
# MAGIC **Course modules:** Recommendation Systems (CLO 4) · Survival Analysis, both integrated with the sentiment score from notebook 01
# MAGIC
# MAGIC | Part | Content | Main outputs |
# MAGIC |---|---|---|
# MAGIC | A | Recommender system: popularity, item-kNN and three ALS variants, including a sentiment-aware model | `rec_interactions`, `item_similarity`, `user_recommendations`, `popular_by_platform` |
# MAGIC | B | Survival analysis: Kaplan–Meier, Cox and AFT models, landmark churn model | `customer_lifetimes`, `customer_churn_risk` |

# COMMAND ----------

# MAGIC %pip install -q lifelines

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
# MAGIC ## Part A · Recommender system - what should we show to whom?
# MAGIC
# MAGIC **Course module:** Recommendation Systems (CLO 4), integrated with Sentiment Analysis and large-scale mining
# MAGIC
# MAGIC **Business question:** *Which products should be recommended to each customer so that they come back -
# MAGIC and can the text sentiment from notebook 01 (Part C) stop us recommending things the customer is likely to dislike?*
# MAGIC
# MAGIC | Step | Content |
# MAGIC |---|---|
# MAGIC | 1 | Build the interaction matrix (5-core filter), temporal leave-last-out split |
# MAGIC | 2 | Item-to-item similarity as a MapReduce-style co-occurrence job in Spark |
# MAGIC | 3 | Five recommenders: popularity, item-kNN, explicit ALS, implicit ALS, **sentiment-aware** implicit ALS |
# MAGIC | 4 | Hyper-parameter tuning on the validation item, final comparison on the held-out test item |
# MAGIC | 5 | Top-10 recommendations for every eligible customer → `user_recommendations` |

# COMMAND ----------

from pyspark.ml.recommendation import ALS
from scipy import sparse

run_times = {}
K = 10                                              # length of the recommendation list
K_CORE = 5 if SAMPLE_FRACTION >= 0.5 else 3         # 5-core on the full data (3-core only for small dry runs)
MAX_HISTORY = 50                                    # most recent items per customer used for co-occurrence
N_NEIGHBOURS = 50                                   # neighbours kept per item

sent = read_table("review_sentiment")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 1. Interaction matrix and temporal split
# MAGIC
# MAGIC * One interaction per *(customer, product)* - the most recent review if there are several.
# MAGIC * **k-core filter:** keep customers and products with at least 5 interactions (applied repeatedly until
# MAGIC   stable). Collaborative filtering cannot learn from a customer with a single review.
# MAGIC * **Leave-last-out split:** for every customer the most recent interaction is the *test* item, the one before
# MAGIC   it the *validation* item, everything earlier is *training* data. This mimics the real task: predict the
# MAGIC   next product from the history.

# COMMAND ----------

latest = Window.partitionBy("user_key", "parent_asin").orderBy(F.desc("event_ts"))
inter = (sent.withColumn("rn", F.row_number().over(latest)).filter("rn = 1")
         .select("user_key", "parent_asin", "rating", "p_neg", "event_ts"))
n_inter_all = inter.count()

# The k-core filter is iterative. Each pass is materialised to a small work table (two tables used in
# alternation) so that Spark never has to re-plan the whole chain of earlier passes.
core = save_table(inter, "tmp_kcore_a")
prev = n_inter_all
for it in range(12):
    items_ok = core.groupBy("parent_asin").count().filter(F.col("count") >= K_CORE).select("parent_asin")
    step = core.join(items_ok, "parent_asin")
    users_ok = step.groupBy("user_key").count().filter(F.col("count") >= K_CORE).select("user_key")
    core = save_table(step.join(users_ok, "user_key"), "tmp_kcore_b" if it % 2 == 0 else "tmp_kcore_a")
    n_now = core.count()
    print(f"k-core pass {it + 1}: {n_now:,} interactions")
    if n_now == prev:
        break
    prev = n_now

# Dense integer ids (ALS needs integers)
user_ids = core.select("user_key").distinct().withColumn("user_idx", F.row_number().over(Window.orderBy("user_key")) - 1)
item_ids = core.select("parent_asin").distinct().withColumn("item_idx", F.row_number().over(Window.orderBy("parent_asin")) - 1)

recency = Window.partitionBy("user_key").orderBy(F.desc("event_ts"), F.desc("parent_asin"))
core_split = (core.join(user_ids, "user_key").join(item_ids, "parent_asin")
              .withColumn("recency_rank", F.row_number().over(recency))
              .withColumn("split", F.when(F.col("recency_rank") == 1, "test")
                                    .when(F.col("recency_rank") == 2, "val").otherwise("train"))
              # satisfaction in [0, 1]: half star rating, half text sentiment from notebook 01
              .withColumn("satisfaction", 0.5 * (F.col("rating") - 1) / 4 + 0.5 * (1 - F.col("p_neg"))))
interactions = save_table(core_split, "rec_interactions", f"{K_CORE}-core interaction matrix with temporal split (Gold)")

n_users = interactions.select("user_idx").distinct().count()
n_items = interactions.select("item_idx").distinct().count()
n_inter = interactions.count()
print(f"{K_CORE}-core: {n_users:,} customers × {n_items:,} products, {n_inter:,} interactions "
      f"(density {n_inter / (n_users * n_items):.4%}); kept {n_inter / n_inter_all:.1%} of all interactions")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 2. Item-to-item similarity as a MapReduce-style job
# MAGIC
# MAGIC "Customers who reviewed X also reviewed Y":
# MAGIC
# MAGIC * **Map** - for every customer emit all pairs *(item i, item j)* from their history (self-join on customer).
# MAGIC * **Reduce** - count how many customers share each pair.
# MAGIC * **Normalise** - cosine similarity = co-count / √(count_i · count_j); keep each item's 50 nearest neighbours.

# COMMAND ----------

def item_similarity(train_df: DataFrame) -> DataFrame:
    """Cosine item-item similarity from co-occurrence, computed entirely in Spark."""
    hist = train_df.filter(F.col("recency_rank") <= MAX_HISTORY + 2).select("user_idx", "item_idx")
    a, b = hist.alias("a"), hist.alias("b")
    pairs = (a.join(b, (F.col("a.user_idx") == F.col("b.user_idx")) & (F.col("a.item_idx") != F.col("b.item_idx")))
             .groupBy(F.col("a.item_idx").alias("i"), F.col("b.item_idx").alias("j")).agg(F.count("*").alias("co")))
    cnt = hist.groupBy("item_idx").agg(F.count("*").alias("n"))
    sims = (pairs.filter("co >= 2")
            .join(cnt.withColumnRenamed("item_idx", "i").withColumnRenamed("n", "ni"), "i")
            .join(cnt.withColumnRenamed("item_idx", "j").withColumnRenamed("n", "nj"), "j")
            .withColumn("sim", F.col("co") / F.sqrt(F.col("ni") * F.col("nj"))))
    top = Window.partitionBy("i").orderBy(F.desc("sim"), F.col("j"))
    return sims.withColumn("r", F.row_number().over(top)).filter(F.col("r") <= N_NEIGHBOURS).select("i", "j", "sim", "co")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 3. Evaluation harness
# MAGIC
# MAGIC Every model is reduced to a function *customers → score for every product*. One shared routine then masks
# MAGIC products the customer has already interacted with, takes the top 10 and computes:
# MAGIC
# MAGIC * **HR@10** (hit rate) - share of customers whose held-out next product is in their top 10.
# MAGIC * **NDCG@10** - like HR but rewards hits near the top of the list.
# MAGIC * **Liked-HR@10** - hit rate only for customers who *liked* the held-out product (4–5★).
# MAGIC * **Disliked-in-top-10** - share of customers who *disliked* the held-out product (1–2★) and would
# MAGIC   nevertheless have been shown it. Lower is better: this is a wasted or harmful recommendation.
# MAGIC * **Catalogue coverage** - share of products that appear in at least one top-10 list.

# COMMAND ----------

pdf = interactions.select("user_idx", "item_idx", "rating", "p_neg", "satisfaction", "split").toPandas()
print(f"interaction matrix on the driver: {len(pdf):,} rows, {pdf.memory_usage(deep=True).sum() / 1e6:.0f} MB")


def csr(df_: pd.DataFrame, values=None) -> sparse.csr_matrix:
    v = np.ones(len(df_), dtype=np.float32) if values is None else df_[values].to_numpy(np.float32)
    return sparse.csr_matrix((v, (df_.user_idx.to_numpy(), df_.item_idx.to_numpy())), shape=(n_users, n_items))


def evaluate_topk(score_fn, seen: sparse.csr_matrix, target: pd.DataFrame, batch: int = 2000) -> dict:
    """Rank all unseen products for every customer in `target` and score the held-out product."""
    tgt = target.sort_values("user_idx")
    users, items, ratings = tgt.user_idx.to_numpy(), tgt.item_idx.to_numpy(), tgt.rating.to_numpy()
    ranks = np.full(len(users), K + 1, dtype=np.int32)
    recommended = np.zeros(n_items, dtype=bool)
    for s in range(0, len(users), batch):
        u = users[s:s + batch]
        scores = np.asarray(score_fn(u), dtype=np.float32)
        seen_b = seen[u].tocoo()
        scores[seen_b.row, seen_b.col] = -np.inf                       # never recommend what they already have
        top = np.argpartition(-scores, K, axis=1)[:, :K]
        top_sorted = np.take_along_axis(top, np.argsort(-np.take_along_axis(scores, top, 1), axis=1), 1)
        recommended[np.unique(top_sorted)] = True
        hit = top_sorted == items[s:s + batch, None]
        ranks[s:s + batch] = np.where(hit.any(1), hit.argmax(1) + 1, K + 1)
    hits = ranks <= K
    liked, disliked = ratings >= POSITIVE_MIN_RATING, ratings <= NEGATIVE_MAX_RATING
    return {
        "hr": float(hits.mean()), "ndcg": float(np.where(hits, 1 / np.log2(ranks + 1), 0).mean()),
        "liked_hr": float(hits[liked].mean()), "disliked_in_topk": float(hits[disliked].mean()),
        "coverage": float(recommended.mean()), "n_users": int(len(users)),
        "hr_se": float(np.sqrt(hits.mean() * (1 - hits.mean()) / len(hits))),
    }


def fit_als(train_sdf: DataFrame, rating_col: str, implicit: bool, rank: int, reg: float, alpha: float = 1.0):
    """Train ALS on Spark and return the factor matrices as NumPy arrays (U: customers, V: products)."""
    als = ALS(userCol="user_idx", itemCol="item_idx", ratingCol=rating_col, rank=rank, regParam=reg, alpha=alpha,
              implicitPrefs=implicit, maxIter=15, seed=SEED, coldStartStrategy="drop", nonnegative=False)
    model = als.fit(train_sdf)
    U, V = np.zeros((n_users, rank), np.float32), np.zeros((n_items, rank), np.float32)
    uf, vf = model.userFactors.toPandas(), model.itemFactors.toPandas()
    U[uf.id.to_numpy()] = np.stack(uf.features.to_numpy())
    V[vf.id.to_numpy()] = np.stack(vf.features.to_numpy())
    return U, V


def als_scorer(U, V):
    return lambda users: U[users] @ V.T


def knn_scorer(sim_sdf: DataFrame, history: sparse.csr_matrix):
    s = sim_sdf.select("i", "j", "sim").toPandas()
    S = sparse.csr_matrix((s.sim.to_numpy(np.float32), (s.i.to_numpy(), s.j.to_numpy())), shape=(n_items, n_items))
    return lambda users: (history[users] @ S).toarray()


def pop_scorer(history: sparse.csr_matrix):
    pop = np.asarray(history.sum(axis=0)).ravel().astype(np.float32)
    return lambda users: np.tile(pop, (len(users), 1))

# COMMAND ----------

# MAGIC %md
# MAGIC ### 4. Hyper-parameter tuning on the validation item
# MAGIC
# MAGIC Models are trained on the *train* interactions only and asked to rank the *validation* item.
# MAGIC The sentiment-aware model re-uses the implicit-ALS settings so that the comparison isolates the effect of
# MAGIC the sentiment signal.
# MAGIC
# MAGIC **Sentiment-aware signal.** Standard implicit ALS treats every interaction as "liked". Here each interaction
# MAGIC gets a *satisfaction* score in [0, 1] (half star rating, half text sentiment from notebook 01, Part C). Satisfying
# MAGIC interactions (≥ 0.5) keep the weight +1; dissatisfying ones get a **negative** weight between 0 and −1.
# MAGIC Spark's implicit ALS reads a negative value as *"confidently not preferred"*, so a product the customer
# MAGIC complained about pushes similar products **down** the list instead of up.

# COMMAND ----------

# +1 for a satisfying interaction; for a dissatisfying one a negative value that grows with the dissatisfaction
SIGNED_SATISFACTION = (F.when(F.col("satisfaction") >= 0.5, F.lit(1.0))
                        .otherwise(-(1 - 2 * F.col("satisfaction"))).cast("float"))

train_sdf = (interactions.filter("split = 'train'")
             .withColumn("one", F.lit(1.0))
             .withColumn("signed_satisfaction", SIGNED_SATISFACTION)
             .withColumn("rating_f", F.col("rating").cast("float")).cache())
train_pdf, val_pdf, test_pdf = (pdf[pdf.split == s] for s in ("train", "val", "test"))
R_train = csr(train_pdf)

tuning = []
for rank in (32, 64):
    for alpha in (5.0, 20.0):
        with timed(f"als_implicit_rank{rank}_alpha{alpha}", run_times):
            U, V = fit_als(train_sdf, "one", True, rank, 0.1, alpha)
        m = evaluate_topk(als_scorer(U, V), R_train, val_pdf)
        tuning.append({"model": "implicit", "rank": rank, "reg": 0.1, "alpha": alpha, **m})
        print(tuning[-1])
for reg in (0.05, 0.2):
    with timed(f"als_explicit_reg{reg}", run_times):
        U, V = fit_als(train_sdf, "rating_f", False, 32, reg)
    m = evaluate_topk(als_scorer(U, V), R_train, val_pdf)
    tuning.append({"model": "explicit", "rank": 32, "reg": reg, "alpha": None, **m})
    print(tuning[-1])

tuning_df = pd.DataFrame(tuning)
best_imp = tuning_df[tuning_df.model == "implicit"].sort_values("ndcg", ascending=False).iloc[0]
best_exp = tuning_df[tuning_df.model == "explicit"].sort_values("ndcg", ascending=False).iloc[0]
print(f"best implicit: rank={int(best_imp['rank'])}, alpha={best_imp['alpha']} | best explicit: reg={best_exp['reg']}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 5. Final comparison on the held-out test item
# MAGIC
# MAGIC Models are refitted on train + validation interactions with the selected settings and asked to rank each
# MAGIC customer's **most recent** product.

# COMMAND ----------

trainval_sdf = (interactions.filter("split != 'test'")
                .withColumn("one", F.lit(1.0))
                .withColumn("signed_satisfaction", SIGNED_SATISFACTION)
                .withColumn("rating_f", F.col("rating").cast("float")).cache())
trainval_pdf = pdf[pdf.split != "test"]
R_tv = csr(trainval_pdf)

final, scorers = {}, {}

scorers["Popularity"] = pop_scorer(R_tv)
with timed("item_similarity_job", run_times):
    sim_sdf = save_table(item_similarity(trainval_sdf), "item_similarity",
                         "Top-50 cosine neighbours per product from co-occurrence (Gold)")
scorers["Item-kNN (co-occurrence)"] = knn_scorer(sim_sdf, R_tv)

with timed("als_explicit_final", run_times):
    scorers["ALS explicit (stars)"] = als_scorer(*fit_als(trainval_sdf, "rating_f", False, 32, float(best_exp["reg"])))
with timed("als_implicit_final", run_times):
    U_imp, V_imp = fit_als(trainval_sdf, "one", True, int(best_imp["rank"]), 0.1, float(best_imp["alpha"]))
    scorers["ALS implicit"] = als_scorer(U_imp, V_imp)
with timed("als_sentiment_final", run_times):
    U_sen, V_sen = fit_als(trainval_sdf, "signed_satisfaction", True, int(best_imp["rank"]), 0.1, float(best_imp["alpha"]))
    scorers["ALS implicit + sentiment"] = als_scorer(U_sen, V_sen)

for name, fn in scorers.items():
    final[name] = evaluate_topk(fn, R_tv, test_pdf)
    print(f"{name:28s} HR@10={final[name]['hr']:.4f}  NDCG@10={final[name]['ndcg']:.4f}  "
          f"liked-HR={final[name]['liked_hr']:.4f}  disliked-in-top10={final[name]['disliked_in_topk']:.4f}  "
          f"coverage={final[name]['coverage']:.3f}")

final_df = pd.DataFrame(final).T
best_model = final_df.ndcg.idxmax()
lift_vs_pop = final_df.loc[best_model, "hr"] / final_df.loc["Popularity", "hr"]
print(f"best model on NDCG@10: {best_model} ({lift_vs_pop:.1f}× the hit rate of the popularity baseline)")
log_mlflow("recommender_comparison", {"k_core": K_CORE, "rank": int(best_imp["rank"]), "alpha": float(best_imp["alpha"]),
                                      "best_model": best_model},
           {f"{n.split(' (')[0].replace(' ', '_').replace('+', 'plus')}_ndcg10": v["ndcg"] for n, v in final.items()})

# COMMAND ----------

names = list(final_df.index)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
for ax, (col, label) in zip(axes, [("hr", "Hit rate @10 - next product found in the top 10 (%)"),
                                   ("disliked_in_topk", "Disliked next product shown anyway (%) - lower is better")]):
    vals = final_df[col].to_numpy() * 100
    colors = [C["blue"] if n == best_model else C["context"] for n in names]
    ax.barh(names, vals, color=colors, height=0.62)
    for y, v in enumerate(vals):
        ax.text(v + vals.max() * 0.02, y, f"{v:.1f}%", va="center", fontsize=10.5, color=C["ink"])
    ax.set_xlim(0, vals.max() * 1.18); ax.set_xlabel(label); ax.invert_yaxis()
    ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True)
axes[0].set_title(f"{best_model} finds the customer's next product {lift_vs_pop:.1f}× as often as a best-seller list",
                  color=C["ink"], pad=26)
axes[0].text(0, 1.03, f"Leave-last-out test on {final_df.n_users.iloc[0]:,.0f} customers; each model ranks all {n_items:,} products",
             transform=axes[0].transAxes, fontsize=10, color=C["ink2"], va="bottom")
save_fig(fig, "04_recommender_comparison")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 6. Recommendations for every eligible customer
# MAGIC
# MAGIC The model with the best NDCG@10 is refitted on **all** interactions and the top-10 list of every customer in the k-core
# MAGIC is written to `user_recommendations`. Customers outside the k-core (too little history) are served by the
# MAGIC item-to-item table (`item_similarity`) and by quality-filtered best-sellers per platform (`popular_by_platform`).

# COMMAND ----------

all_sdf = (interactions.withColumn("one", F.lit(1.0)).withColumn("signed_satisfaction", SIGNED_SATISFACTION))
R_all = csr(pdf)
pop_all = np.asarray(R_all.sum(axis=0)).ravel().astype(np.float32)
pop_tiebreak = 1e-6 * pop_all / pop_all.max()       # breaks ties (e.g. items without neighbours) by popularity

if best_model.startswith("Item-kNN"):
    # The co-occurrence model wins: recompute item similarities on ALL interactions and serve from them.
    serving_signal = "item-kNN (co-occurrence, all interactions)"
    with timed("knn_serving_fit", run_times):
        serve_fn = knn_scorer(item_similarity(all_sdf), R_all)
else:
    use_sentiment = "sentiment" in best_model or final["ALS implicit + sentiment"]["ndcg"] >= 0.98 * final_df.ndcg.max()
    serving_signal = "ALS implicit, " + ("signed_satisfaction" if use_sentiment else "one")
    with timed("als_serving_fit", run_times):
        U_all, V_all = fit_als(all_sdf, "signed_satisfaction" if use_sentiment else "one", True,
                               int(best_imp["rank"]), 0.1, float(best_imp["alpha"]))
    serve_fn = als_scorer(U_all, V_all)

rows = []
for s in range(0, n_users, 2000):
    u = np.arange(s, min(s + 2000, n_users))
    scores = np.asarray(serve_fn(u), dtype=np.float32) + pop_tiebreak
    seen_b = R_all[u].tocoo(); scores[seen_b.row, seen_b.col] = -np.inf
    top = np.argpartition(-scores, K, axis=1)[:, :K]
    top_scores = np.take_along_axis(scores, top, 1)
    order = np.argsort(-top_scores, axis=1)
    rows.append(pd.DataFrame({"user_idx": np.repeat(u, K), "rank": np.tile(np.arange(1, K + 1), len(u)),
                              "item_idx": np.take_along_axis(top, order, 1).ravel(),
                              "score": np.take_along_axis(top_scores, order, 1).ravel()}))
recs_pdf = pd.concat(rows, ignore_index=True)
recs_sdf = (spark.createDataFrame(recs_pdf).join(user_ids, "user_idx").join(item_ids, "item_idx")
            .select("user_key", "rank", "parent_asin", F.col("score").cast("float").alias("score")))
user_recs = save_table(recs_sdf, "user_recommendations", "Top-10 personalised recommendations per customer (Gold)")
print(f"user_recommendations: {user_recs.count():,} rows for {n_users:,} customers (serving signal: {serving_signal})")

# Cold-start fallback: best-sellers per platform with good text sentiment
prod = read_table("product_summary")
prod_sent = sent.groupBy("parent_asin").agg(F.avg("p_neg").alias("avg_p_neg"))
pop_rank = Window.partitionBy("platform").orderBy(F.desc("n_reviews"))
popular = (prod.join(prod_sent, "parent_asin").filter((F.col("n_reviews") >= max(5, int(50 * SAMPLE_FRACTION)))
                                                      & (F.col("avg_p_neg") <= 0.25) & F.col("platform").isNotNull())
           .withColumn("rank", F.row_number().over(pop_rank)).filter("rank <= 20")
           .select("platform", "rank", "parent_asin", "product_title", "n_reviews", "avg_rating", "avg_p_neg"))
save_table(popular, "popular_by_platform", "Quality-filtered best-sellers per platform: cold-start fallback (Gold)")

# COMMAND ----------

# MAGIC %md
# MAGIC #### Example: one customer's history and recommendations

# COMMAND ----------

titles = read_table("products_silver").select("parent_asin", "product_title", "platform")
example_user = (interactions.filter("split = 'train'").groupBy("user_key").count()
                .filter("count between 6 and 12").orderBy("user_key").first()["user_key"])
history = (interactions.filter(F.col("user_key") == example_user).join(titles, "parent_asin", "left")
           .orderBy(F.desc("event_ts")).select(F.substring("product_title", 1, 70).alias("product_title"), "platform", "rating")
           .limit(6).toPandas())
example_recs = (user_recs.filter(F.col("user_key") == example_user).join(titles, "parent_asin", "left")
                .orderBy("rank").select("rank", F.substring("product_title", 1, 70).alias("product_title"), "platform").limit(5).toPandas())
print("Recent history:"); show(history)
print("Top-5 recommendations:"); show(example_recs)

# COMMAND ----------

save_results("04_recommender", {
    "k_core": K_CORE, "n_users": n_users, "n_items": n_items, "n_interactions": n_inter,
    "n_interactions_all": n_inter_all, "share_interactions_kept": n_inter / n_inter_all,
    "density": n_inter / (n_users * n_items), "tuning": tuning,
    "best_implicit": {"rank": int(best_imp["rank"]), "alpha": float(best_imp["alpha"]), "reg": 0.1},
    "best_explicit": {"rank": 32, "reg": float(best_exp["reg"])},
    "test_metrics": final, "best_model": best_model, "hr_lift_vs_popularity": float(lift_vs_pop),
    "serving_signal": serving_signal,
    "example_history": history.to_dict("records"), "example_recommendations": example_recs.to_dict("records"),
    "run_times_s": run_times,
})
print("Recommender layer ready.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part B · Survival analysis - who comes back, how fast, and who is about to go silent?
# MAGIC
# MAGIC **Course module:** Survival Analysis, integrated with Sentiment Analysis and large-scale mining
# MAGIC
# MAGIC **Business questions**
# MAGIC 1. *How many first-time customers come back, and how quickly?* (Kaplan–Meier on every customer, via Spark)
# MAGIC 2. *Does a bad first experience reduce the chance of coming back?* (log-rank test, Cox proportional hazards)
# MAGIC 3. *Which currently active customers will go silent for the next 12 months?* (landmark Cox model with
# MAGIC    recency, frequency and sentiment history → `customer_churn_risk`)
# MAGIC
# MAGIC **Why survival analysis.** The outcome is a *time until an event* - the customer's next review - and it is
# MAGIC **right-censored**: a customer who joined three months before the data end has had only three months to
# MAGIC return. Treating "has not returned yet" as "never returns" would bias every comparison against recent
# MAGIC customers. Survival methods use the partial information correctly.
# MAGIC
# MAGIC **Definitions.** Review activity is the observable proxy for purchase activity. The *event* is a **return**:
# MAGIC a review on a later calendar date. The survival function S(t) is the share of customers who have **not**
# MAGIC returned t days after their previous activity, so `1 − S(t)` is the cumulative return rate and `S(365)` is
# MAGIC the probability of **churn**, defined as 12 months of silence.

# COMMAND ----------

from lifelines import CoxPHFitter, LogLogisticAFTFitter, LogNormalAFTFitter, WeibullAFTFitter
from lifelines.statistics import proportional_hazard_test
from lifelines.utils import concordance_index
from scipy import stats
from sklearn.metrics import roc_auc_score as skm_auc

run_times = {}
COHORT_START = "2013-01-01"       # modern-era customers only (review volume before 2013 is thin)
COX_SAMPLE = 300_000              # customers sampled (by hash) for model fitting on the driver
HORIZON = CHURN_GAP_DAYS          # churn = no activity for 365 days
TEXT_THRESHOLD = load_results("03_sentiment")["thresholds"]["Logistic regression (TF-IDF)"]

sent = read_table("review_sentiment")
products = read_table("products_silver")
product_pop = read_table("product_summary").select("parent_asin", F.col("n_reviews").alias("product_reviews"))

data_end = sent.agg(F.max("event_ts")).first()[0]
end_date = data_end.date()
print(f"observation window ends {end_date} (administrative censoring date)")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 1. Time to first return, with censoring

# COMMAND ----------

first_w = Window.partitionBy("user_key").orderBy("event_ts", "review_id")
first_review = (sent.withColumn("rn", F.row_number().over(first_w)).filter("rn = 1")
                .select("user_key", F.col("event_date").alias("first_date"), F.col("rating").alias("first_rating"),
                        F.col("p_neg").alias("first_p_neg"), F.col("verified_purchase").alias("first_verified"),
                        F.col("n_words").alias("first_words"), F.col("parent_asin").alias("first_item")))

# First later activity, under three definitions of "a later occasion" (≥1, ≥7, ≥30 days after the first review).
# The 1-day definition is the main one; 7 and 30 days are used in the sensitivity analysis.
later = (sent.select("user_key", "event_date").join(first_review.select("user_key", "first_date"), "user_key")
         .withColumn("gap", F.datediff("event_date", "first_date"))
         .groupBy("user_key").agg(*[F.min(F.when(F.col("gap") >= g, F.col("event_date"))).alias(f"return_date_{g}")
                                    for g in (1, 7, 30)],
                                  F.count("*").alias("n_reviews")))


def with_outcome(df: DataFrame, origin_col: str, event_date_col: str) -> DataFrame:
    """Add (duration, event): days from `origin_col` to the event date, censored at the end of the data."""
    return (df.withColumn("event", F.col(event_date_col).isNotNull().cast("int"))
              .withColumn("duration", F.datediff(F.coalesce(F.col(event_date_col), F.lit(end_date)), F.col(origin_col))))


platform_family = (F.when(F.lower("platform").rlike("playstation|ps[0-9]|sony psp|vita"), "playstation")
                    .when(F.lower("platform").rlike("xbox"), "xbox")
                    .when(F.lower("platform").rlike("nintendo|wii|game ?boy|gamecube"), "nintendo")
                    .when(F.lower("platform").rlike("pc|mac|linux"), "pc").otherwise("other"))

lifetimes = (first_review.join(later, "user_key")
             .filter(F.col("first_date") >= F.lit(COHORT_START))
             .join(products.select(F.col("parent_asin").alias("first_item"), "price", "platform"), "first_item", "left")
             .join(product_pop.withColumnRenamed("parent_asin", "first_item"), "first_item", "left")
             .withColumn("platform_family", platform_family)
             .withColumn("first_text_negative", (F.col("first_p_neg") >= TEXT_THRESHOLD).cast("int"))
             .withColumn("first_low_star", (F.col("first_rating") <= NEGATIVE_MAX_RATING).cast("int"))
             .withColumn("cohort_year", F.year("first_date")))
lifetimes = with_outcome(lifetimes, "first_date", "return_date_1").filter("duration >= 1")
life = save_table(lifetimes.drop("platform"), "customer_lifetimes",
                  "One row per customer: time to first return, censoring flag, first-review covariates (Gold)")

n_cust = life.count()
tot = life.agg(F.avg("event").alias("event_rate"), F.avg("first_text_negative").alias("unhappy_share"),
               F.expr("percentile_approx(duration, 0.5)").alias("median_followup")).first()
print(f"cohort: {n_cust:,} customers first seen since {COHORT_START} | returned (event) {tot['event_rate']:.1%} | "
      f"censored {1 - tot['event_rate']:.1%} | median follow-up {tot['median_followup']:,} days | "
      f"unhappy first review {tot['unhappy_share']:.1%}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 2. Kaplan–Meier at full scale
# MAGIC
# MAGIC The Kaplan–Meier estimator only needs, for each day *t*, the number of events and the number of customers
# MAGIC still at risk. Spark computes those counts over **all** customers (a group-by on `duration`), and the
# MAGIC product-limit formula is then applied to a table of a few thousand rows on the driver. This scales to any
# MAGIC number of customers, unlike fitting on a pandas sample. The result is cross-checked against `lifelines`.

# COMMAND ----------

def km_counts(df: DataFrame, by: str = None) -> pd.DataFrame:
    cols = ([by] if by else []) + ["duration"]
    return df.groupBy(*cols).agg(F.sum("event").alias("d"), F.count("*").alias("n")).toPandas()


def km_curve(counts: pd.DataFrame) -> pd.DataFrame:
    """Product-limit estimate S(t) = Π (1 − d_i / n_i) with Greenwood standard errors, from grouped counts."""
    g = counts.sort_values("duration").reset_index(drop=True)
    at_risk = g.n.sum() - g.n.cumsum().shift(fill_value=0)
    S = (1 - g.d / at_risk).cumprod()
    greenwood = (g.d / (at_risk * (at_risk - g.d).clip(lower=1))).cumsum()
    return pd.DataFrame({"t": g.duration, "at_risk": at_risk, "d": g.d, "S": S, "se": S * np.sqrt(greenwood)})


def s_at(curve: pd.DataFrame, t: int) -> float:
    prior = curve[curve.t <= t]
    return float(prior.S.iloc[-1]) if len(prior) else 1.0


def logrank(c1: pd.DataFrame, c2: pd.DataFrame):
    """Two-sample log-rank test computed from grouped counts (exact, no sampling)."""
    k1, k2 = km_curve(c1), km_curve(c2)
    m = pd.merge(k1[["t", "at_risk", "d"]], k2[["t", "at_risk", "d"]], on="t", how="outer", suffixes=("1", "2")).sort_values("t")
    m[["d1", "d2"]] = m[["d1", "d2"]].fillna(0)
    # at-risk count at a time with no exits in a group = the next known at-risk count of that group
    m["at_risk1"] = m["at_risk1"].bfill().fillna(0); m["at_risk2"] = m["at_risk2"].bfill().fillna(0)
    n, d = m.at_risk1 + m.at_risk2, m.d1 + m.d2
    ok = n > 1
    e1 = (d * m.at_risk1 / n)[ok]
    var = (m.at_risk1 * m.at_risk2 * d * (n - d) / (n ** 2 * (n - 1)))[ok]
    chi2 = float((m.d1[ok].sum() - e1.sum()) ** 2 / var.sum())
    return chi2, float(stats.chi2.sf(chi2, 1))


with timed("km_full_scale", run_times):
    km_all = km_curve(km_counts(life))
    grp = km_counts(life, "first_text_negative")
    km_bad, km_good = km_curve(grp[grp.first_text_negative == 1]), km_curve(grp[grp.first_text_negative == 0])
    lr_chi2, lr_p = logrank(grp[grp.first_text_negative == 1], grp[grp.first_text_negative == 0])

km_summary = {name: {"n": int(c.at_risk.iloc[0]), "return_90d": 1 - s_at(c, 90), "return_1y": 1 - s_at(c, 365),
                     "return_2y": 1 - s_at(c, 730), "return_5y": 1 - s_at(c, 1825),
                     "se_1y": float(c[c.t <= 365].se.iloc[-1])}
              for name, c in [("all", km_all), ("first_unhappy", km_bad), ("first_happy", km_good)]}
show(pd.DataFrame(km_summary).T.reset_index().rename(columns={"index": "group"}).round(4))
rel_1y = 1 - km_summary["first_unhappy"]["return_1y"] / km_summary["first_happy"]["return_1y"]
print(f"log-rank test, unhappy vs happy first review: chi2 = {lr_chi2:,.0f}, p = {lr_p:.3g}")
print(f"1-year return rate is {rel_1y:.1%} lower (relative) after an unhappy first review")

# COMMAND ----------

# MAGIC %md
# MAGIC #### Sensitivity: does the result depend on how a "return" is defined?
# MAGIC
# MAGIC Several reviews written within a few days may belong to the same order. The comparison is repeated when a
# MAGIC return must be at least 7 or at least 30 days after the first review.

# COMMAND ----------

sensitivity = {}
for g in (1, 7, 30):
    cohort_g = with_outcome(life.drop("event", "duration"), "first_date", f"return_date_{g}").filter("duration >= 1")
    cg = km_counts(cohort_g, "first_text_negative")
    bad, good = km_curve(cg[cg.first_text_negative == 1]), km_curve(cg[cg.first_text_negative == 0])
    sensitivity[g] = {"return_1y_unhappy": 1 - s_at(bad, 365), "return_1y_happy": 1 - s_at(good, 365),
                      "relative_gap": 1 - (1 - s_at(bad, 365)) / (1 - s_at(good, 365))}
    print(f"return = review ≥{g:>2} days later: 1-year return unhappy {sensitivity[g]['return_1y_unhappy']:.1%} vs happy "
          f"{sensitivity[g]['return_1y_happy']:.1%}  (unhappy is {sensitivity[g]['relative_gap']:.0%} lower)")

# COMMAND ----------

horizon = 1825
fig, ax = plt.subplots(figsize=(9.2, 4.6))
for curve, color, label in [(km_good, C["blue"], "Happy first review"), (km_bad, C["red"], "Unhappy first review")]:
    c = curve[curve.t <= horizon]
    ax.step(np.r_[0, c.t], (1 - np.r_[1, c.S]) * 100, where="post", color=color, lw=2.2)
    ax.text(horizon + 20, (1 - c.S.iloc[-1]) * 100, label, color=C["ink"], va="center", fontsize=10.5)
for t in (365, 1095):
    ax.axvline(t, color=C["grid"], lw=1, zorder=0)
    g_, b_ = 1 - s_at(km_good, t), 1 - s_at(km_bad, t)
    ax.annotate(f"{g_:.1%}", (t, g_ * 100), xytext=(-6, 7), textcoords="offset points", ha="right", fontsize=10, color=C["ink"])
    ax.annotate(f"{b_:.1%}", (t, b_ * 100), xytext=(6, -14), textcoords="offset points", fontsize=10, color=C["ink"])
ax.set_xticks([0, 365, 730, 1095, 1460, 1825]); ax.set_xticklabels(["0", "1 yr", "2 yr", "3 yr", "4 yr", "5 yr"])
ax.set_xlim(0, horizon + 420); ax.set_ylim(0, (1 - s_at(km_good, horizon)) * 100 * 1.2)
ax.set_xlabel("Time since first review"); ax.set_ylabel("Customers who have come back (%)")
titled(ax, f"After an unhappy first review, customers are {rel_1y:.0%} less likely to come back within a year",
       f"Kaplan–Meier cumulative return curves, {n_cust / 1e6:.2f}M customers first seen since 2013 (log-rank p < 0.001)"
       if lr_p < 0.001 else f"Kaplan–Meier cumulative return curves, {n_cust / 1e6:.2f}M customers (log-rank p = {lr_p:.3f})")
save_fig(fig, "05_km_first_experience")

# COMMAND ----------

fig, ax = plt.subplots(figsize=(9, 4.3))
c = km_all[km_all.t <= horizon]
ax.step(np.r_[0, c.t], (1 - np.r_[1, c.S]) * 100, where="post", color=C["blue"], lw=2.2)
ax.set_xticks([0, 365, 730, 1095, 1460, 1825]); ax.set_xticklabels(["0", "1 yr", "2 yr", "3 yr", "4 yr", "5 yr"])
ax.set_xlim(0, horizon + 60); ax.set_ylim(0, (1 - s_at(km_all, horizon)) * 100 * 1.25)
ax.set_xlabel("Time since first review"); ax.set_ylabel("Customers who have come back (%)")
for t in (90, 365, 1095, 1825):
    v = 1 - s_at(km_all, t)
    ax.plot([t], [v * 100], "o", color=C["blue"], ms=6)
    lab = f"{v:.0%} within {t} days" if t < 365 else f"{v:.0%} within {t // 365} yr"
    ax.annotate(lab, (t, v * 100), xytext=(8, -14), textcoords="offset points", fontsize=10, color=C["ink"])
titled(ax, f"Only {1 - s_at(km_all, 365):.0%} of new customers come back within a year; {s_at(km_all, 1825):.0%} are still silent after five",
       f"Kaplan–Meier cumulative return curve, all {n_cust / 1e6:.2f}M customers; {1 - tot['event_rate']:.0%} are right-censored")
save_fig(fig, "05_km_overall")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 3. Cox proportional-hazards model - what predicts coming back?
# MAGIC
# MAGIC Only information known **at the time of the first review** is used, so the model cannot peek into the
# MAGIC future. Four nested models show how much the star rating and the text sentiment each add. The event is a
# MAGIC *return*, so a hazard ratio (HR) **below 1 means the customer is less likely to come back**.

# COMMAND ----------

sample_frac = min(1.0, COX_SAMPLE / n_cust)
cox_pdf = (life.filter(hash_bucket(F.col("user_key"), 100_000) < int(sample_frac * 100_000))
           .select("user_key", "duration", "event", "first_text_negative", "first_low_star",
                   F.col("first_verified").cast("int").alias("verified"), "first_words", "price", "product_reviews",
                   "platform_family", "cohort_year", (hash_bucket(F.col("user_key"), 10) < 8).alias("is_train"))
           .toPandas())
print(f"Cox sample: {len(cox_pdf):,} customers ({cox_pdf.is_train.mean():.0%} train), {cox_pdf.event.mean():.1%} events")

# Cross-check of the Spark Kaplan–Meier against lifelines on the sample
from lifelines import KaplanMeierFitter
kmf = KaplanMeierFitter().fit(cox_pdf.duration, cox_pdf.event)
km_check = {"spark_full_return_1y": 1 - s_at(km_all, 365), "lifelines_sample_return_1y": float(1 - kmf.predict(365))}
print(f"KM cross-check, 1-year return: Spark (all customers) {km_check['spark_full_return_1y']:.4f} vs "
      f"lifelines (sample) {km_check['lifelines_sample_return_1y']:.4f}")

X = pd.DataFrame({
    "duration": cox_pdf.duration.astype(float), "event": cox_pdf.event.astype(int),
    "first_text_negative": cox_pdf.first_text_negative, "first_low_star": cox_pdf.first_low_star,
    "verified_purchase": cox_pdf.verified,
    "log_review_length": np.log1p(cox_pdf.first_words.fillna(0)),
    "log_price": np.log1p(cox_pdf.price.fillna(cox_pdf.price.median())),
    "price_missing": cox_pdf.price.isna().astype(int),
    "log_product_popularity": np.log10(cox_pdf.product_reviews.fillna(1).clip(lower=1)),
    "cohort_2016_2018": cox_pdf.cohort_year.between(2016, 2018).astype(int),
    "cohort_2019_plus": (cox_pdf.cohort_year >= 2019).astype(int),
})
for fam in ("playstation", "xbox", "nintendo", "pc"):
    X[f"platform_{fam}"] = (cox_pdf.platform_family == fam).astype(int)
for col in ("log_review_length", "log_price", "log_product_popularity"):   # standardise: HR per 1 SD
    X[col] = (X[col] - X[col].mean()) / X[col].std()

controls = [c for c in X.columns if c not in ("duration", "event", "first_text_negative", "first_low_star")]
model_specs = {
    "M0 controls only": controls,
    "M1 + star rating": controls + ["first_low_star"],
    "M2 + text sentiment": controls + ["first_text_negative"],
    "M3 + stars and text": controls + ["first_low_star", "first_text_negative"],
}
tr, te = X[cox_pdf.is_train.to_numpy()], X[~cox_pdf.is_train.to_numpy()]
cox_models, cox_compare = {}, []
for name, cols in model_specs.items():
    with timed(f"cox_{name.split()[0]}", run_times):
        cph = CoxPHFitter().fit(tr[cols + ["duration", "event"]], "duration", "event")
    c_test = concordance_index(te.duration, -cph.predict_partial_hazard(te[cols]), te.event)
    cox_models[name] = cph
    cox_compare.append({"model": name, "n_covariates": len(cols), "AIC_partial": cph.AIC_partial_,
                        "log_likelihood": cph.log_likelihood_, "c_index_train": cph.concordance_index_, "c_index_test": c_test})
cox_compare = pd.DataFrame(cox_compare)
# likelihood-ratio test: does text sentiment add information beyond the star rating? (M3 vs M1, 1 d.f.)
lrt = 2 * (cox_models["M3 + stars and text"].log_likelihood_ - cox_models["M1 + star rating"].log_likelihood_)
lrt_p = float(stats.chi2.sf(lrt, 1))
show(cox_compare.round(4))
print(f"likelihood-ratio test M3 vs M1 (adds text sentiment): chi2 = {lrt:.1f}, p = {lrt_p:.3g}")

cph = cox_models["M3 + stars and text"]
hr = cph.summary[["exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]].rename(
    columns={"exp(coef)": "HR", "exp(coef) lower 95%": "HR_low", "exp(coef) upper 95%": "HR_high"})
show(hr.reset_index().round(4), 20)
hr_m2 = float(cox_models["M2 + text sentiment"].hazard_ratios_["first_text_negative"])

# COMMAND ----------

# MAGIC %md
# MAGIC #### Checking the proportional-hazards assumption
# MAGIC
# MAGIC Schoenfeld-residual test on a 20,000-customer subsample. With large samples the test flags even small
# MAGIC departures, so the statistic is read together with a robustness check: the model is refitted **stratified**
# MAGIC by the flagged covariates (each stratum gets its own baseline hazard) and the remaining hazard ratios are
# MAGIC compared with the unstratified fit.

# COMMAND ----------

m3_cols = model_specs["M3 + stars and text"]
ph_sample = tr[m3_cols + ["duration", "event"]].sample(min(20_000, len(tr)), random_state=SEED)
cph_small = CoxPHFitter().fit(ph_sample, "duration", "event")
ph_test = proportional_hazard_test(cph_small, ph_sample, time_transform="rank").summary[["test_statistic", "p"]]
show(ph_test.reset_index().round(4), 20)
ph_violations = ph_test[ph_test.p < 0.01].index.tolist()

strata = [c for c in ph_violations if c.startswith("cohort_") or c.startswith("platform_") or c in ("verified_purchase", "price_missing")]
if strata:
    keep_cols = [c for c in m3_cols if c not in strata]
    cph_strat = CoxPHFitter().fit(tr[keep_cols + strata + ["duration", "event"]], "duration", "event", strata=strata)
    shift = (np.log(cph_strat.hazard_ratios_) - np.log(cph.hazard_ratios_[keep_cols])).abs()
    max_shift = float(shift.max())
    hr_text_strat = float(cph_strat.hazard_ratios_.get("first_text_negative", np.nan))
else:
    max_shift, hr_text_strat = 0.0, float(hr.loc["first_text_negative", "HR"])
print(f"covariates flagged by the PH test (p < 0.01): {ph_violations}")
print(f"stratified by {strata}: largest change in any remaining log-HR = {max_shift:.3f}; "
      f"HR of unhappy first review = {hr_text_strat:.3f} (unstratified {hr.loc['first_text_negative', 'HR']:.3f})")

# COMMAND ----------

# MAGIC %md
# MAGIC #### Method comparison: semi-parametric Cox vs parametric accelerated-failure-time (AFT) models

# COMMAND ----------

aft_tr = tr[m3_cols + ["duration", "event"]].sample(min(60_000, len(tr)), random_state=SEED)
aft_compare = []
for name, Fitter in [("Weibull AFT", WeibullAFTFitter), ("Log-normal AFT", LogNormalAFTFitter),
                     ("Log-logistic AFT", LogLogisticAFTFitter)]:
    try:
        with timed(f"aft_{name.split()[0].lower()}", run_times):
            aft = Fitter(penalizer=0.01).fit(aft_tr, "duration", "event")
        c_aft = concordance_index(te.duration, aft.predict_median(te[m3_cols]), te.event)
        aft_compare.append({"model": name, "AIC": aft.AIC_, "c_index_test": c_aft})
    except Exception as exc:  # a parametric family may fail to converge
        aft_compare.append({"model": name, "AIC": None, "c_index_test": None, "note": type(exc).__name__})
aft_compare.append({"model": "Cox PH (M3)", "AIC": None,
                    "c_index_test": float(cox_compare.loc[cox_compare.model == "M3 + stars and text", "c_index_test"].iloc[0])})
aft_compare = pd.DataFrame(aft_compare)
show(aft_compare.round(4))

# COMMAND ----------

labels = {"first_text_negative": "Unhappy first review (text)", "first_low_star": "First review 1–2★",
          "verified_purchase": "Verified purchase", "log_review_length": "Longer first review (+1 SD)",
          "log_price": "Higher price (+1 SD)", "price_missing": "Price not listed",
          "log_product_popularity": "More popular first product (+1 SD)",
          "cohort_2016_2018": "Joined 2016–2018 (vs 2013–2015)", "cohort_2019_plus": "Joined 2019 or later (vs 2013–2015)",
          "platform_playstation": "PlayStation (vs other)", "platform_xbox": "Xbox (vs other)",
          "platform_nintendo": "Nintendo (vs other)", "platform_pc": "PC (vs other)"}
f = hr.sort_values("HR")
fig, ax = plt.subplots(figsize=(9, 5.2))
y = np.arange(len(f))
colors = [C["context"] if lo_ <= 1 <= hi_ else (C["red"] if v < 1 else C["blue"]) for v, lo_, hi_ in zip(f.HR, f.HR_low, f.HR_high)]  # grey = CI includes 1 (not significant)
ax.hlines(y, f.HR_low, f.HR_high, color=colors, lw=2)
ax.scatter(f.HR, y, color=colors, s=46, zorder=3)
ax.axvline(1, color=C["muted"], lw=1)
for yi, v in zip(y, f.HR):
    ax.text(f.HR_high.max() * 1.02, yi, f"{v:.2f}", va="center", fontsize=10, color=C["ink"])
ax.set_yticks(y); ax.set_yticklabels([labels.get(i, i) for i in f.index])
ax.set_xlabel("Hazard ratio for coming back (95 % CI)  -  left of 1 = less likely to return, right of 1 = more likely")
ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True)
hr_text, hr_star = float(hr.loc["first_text_negative", "HR"]), float(hr.loc["first_low_star", "HR"])
combined = hr_text * hr_star
titled(ax, f"Low stars plus unhappy text on the first review: {1 - combined:.0%} lower return rate",
       f"Cox model, {len(tr):,} customers, first-review covariates only; stars HR {hr_star:.2f} × text HR {hr_text:.2f} = {combined:.2f}")
save_fig(fig, "05_cox_forest")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 4. Operational model: who is about to go silent? (landmark analysis)
# MAGIC
# MAGIC The model above explains; this one **targets**. At a landmark date, every customer who was active in the
# MAGIC preceding 12 months is described by what was known *on that date*: recency, frequency, tenure and their
# MAGIC sentiment history. The outcome is the time from the landmark to their next review.
# MAGIC `S(365)` from this model is the probability of **churn** (12 months of silence).
# MAGIC
# MAGIC | Landmark | Used for |
# MAGIC |---|---|
# MAGIC | data end − 730 days | **fit** on 80 % of customers, test on the other 20 % (follow-up: 730 days) |
# MAGIC | data end − 365 days | **out-of-time validation**: predicted churn vs what actually happened in the next 12 months |
# MAGIC | data end | **scoring** of today's active customers |

# COMMAND ----------

def snapshot(as_of) -> DataFrame:
    """Customer features using only reviews up to `as_of`, for customers active in the previous 365 days,
    plus the date of their next review after `as_of` (null if none) for outcome construction."""
    as_of_d = F.lit(as_of).cast("date")
    past = sent.filter(F.col("event_date") <= as_of_d)
    feats = (past.groupBy("user_key").agg(
                F.count("*").alias("n_reviews"), F.min("event_date").alias("first_date"), F.max("event_date").alias("last_date"),
                F.avg("rating").alias("avg_rating"), F.avg(F.col("text_negative").cast("int")).alias("neg_text_share"),
                F.avg(F.col("verified_purchase").cast("int")).alias("verified_share"),
                F.max_by("p_neg", "event_ts").alias("last_p_neg"))
             .withColumn("tenure_days", F.datediff(as_of_d, "first_date"))
             .withColumn("recency_days", F.datediff(as_of_d, "last_date"))
             .withColumn("as_of", as_of_d)
             .filter(F.col("recency_days") < HORIZON))
    nxt = sent.filter(F.col("event_date") > as_of_d).groupBy("user_key").agg(F.min("event_date").alias("next_date"))
    return with_outcome(feats.join(nxt, "user_key", "left"), "as_of", "next_date")


def design(pdf_: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "log_n_reviews": np.log1p(pdf_.n_reviews), "log_tenure_days": np.log1p(pdf_.tenure_days),
        "recency_months": pdf_.recency_days / 30.0, "avg_rating": pdf_.avg_rating,
        "verified_share": pdf_.verified_share, "neg_text_share": pdf_.neg_text_share,
        "last_review_unhappy": (pdf_.last_p_neg >= TEXT_THRESHOLD).astype(int),
    }, index=pdf_.index)


def sampled(df: DataFrame, cap: int):
    n = df.count()
    return df.filter(hash_bucket(F.col("user_key"), 100_000) < int(min(1.0, cap / n) * 100_000)), n


keep = ["user_key", "n_reviews", "tenure_days", "recency_days", "avg_rating", "verified_share", "neg_text_share",
        "last_p_neg", "duration", "event"]
lm_fit_date, lm_val_date = end_date - dt.timedelta(days=2 * HORIZON), end_date - dt.timedelta(days=HORIZON)

fit_sdf, n_lm = sampled(snapshot(lm_fit_date), COX_SAMPLE)
lm_pdf = fit_sdf.select(*keep, (hash_bucket(F.col("user_key"), 10) < 8).alias("is_train")).toPandas()
print(f"fit landmark {lm_fit_date}: {n_lm:,} active customers, {len(lm_pdf):,} sampled; "
      f"{lm_pdf.event.mean():.1%} returned within {2 * HORIZON} days")

D = design(lm_pdf); D["duration"] = lm_pdf.duration.astype(float); D["event"] = lm_pdf.event.astype(int)
d_tr, d_te = D[lm_pdf.is_train.to_numpy()], D[~lm_pdf.is_train.to_numpy()]
rfm_cols = ["log_n_reviews", "log_tenure_days", "recency_months", "avg_rating", "verified_share"]
full_cols = rfm_cols + ["neg_text_share", "last_review_unhappy"]

with timed("landmark_cox", run_times):
    lm_rfm = CoxPHFitter().fit(d_tr[rfm_cols + ["duration", "event"]], "duration", "event")
    lm_full = CoxPHFitter().fit(d_tr[full_cols + ["duration", "event"]], "duration", "event")
c_rfm = concordance_index(d_te.duration, -lm_rfm.predict_partial_hazard(d_te[rfm_cols]), d_te.event)
c_full = concordance_index(d_te.duration, -lm_full.predict_partial_hazard(d_te[full_cols]), d_te.event)
lm_lrt = 2 * (lm_full.log_likelihood_ - lm_rfm.log_likelihood_)
print(f"held-out C-index - recency/frequency only: {c_rfm:.4f} | + sentiment history: {c_full:.4f} "
      f"(likelihood-ratio chi2 = {lm_lrt:.1f}, p = {stats.chi2.sf(lm_lrt, 2):.3g})")
lm_hr = lm_full.summary[["exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]].rename(
    columns={"exp(coef)": "HR", "exp(coef) lower 95%": "HR_low", "exp(coef) upper 95%": "HR_high"})
show(lm_hr.reset_index().round(4))


def churn_prob(model, Xd: pd.DataFrame, cols) -> np.ndarray:
    """P(no return within 365 days) = S(365), computed in chunks to bound driver memory."""
    return np.concatenate([model.predict_survival_function(Xd.iloc[s:s + 100_000][cols], times=[HORIZON]).iloc[0].to_numpy()
                           for s in range(0, len(Xd), 100_000)])

# COMMAND ----------

# MAGIC %md
# MAGIC #### Out-of-time validation
# MAGIC
# MAGIC The model fitted at the earlier landmark is applied, unchanged, to customers active one year later, and its
# MAGIC predicted churn probability is compared with what those customers actually did in the following 12 months
# MAGIC (fully observed, so no censoring is involved).

# COMMAND ----------

val_sdf, n_val = sampled(snapshot(lm_val_date), COX_SAMPLE)
val_pdf = val_sdf.select(*keep).toPandas()
val_pdf["churned_12m"] = 1 - val_pdf.event            # follow-up is exactly 365 days, so event = returned in time
val_pdf["pred"] = churn_prob(lm_full, design(val_pdf), full_cols)
val_pdf["pred_rfm"] = churn_prob(lm_rfm, design(val_pdf), rfm_cols)
auc_full = float(skm_auc(val_pdf.churned_12m, val_pdf.pred)); auc_rfm = float(skm_auc(val_pdf.churned_12m, val_pdf.pred_rfm))
base_churn = float(val_pdf.churned_12m.mean())
val_pdf["decile"] = pd.qcut(val_pdf.pred.rank(method="first"), 10, labels=False) + 1
calibration = val_pdf.groupby("decile").agg(predicted=("pred", "mean"), observed=("churned_12m", "mean"),
                                            n=("pred", "size")).reset_index()
calibration["observed_return"] = 1 - calibration.observed
show(calibration.round(3))
return_lift = float(calibration.observed_return.iloc[0] / (1 - base_churn))
print(f"validation landmark {lm_val_date}: {n_val:,} active customers, {len(val_pdf):,} sampled | base churn {base_churn:.1%} | "
      f"AUC {auc_full:.3f} (recency/frequency only {auc_rfm:.3f}) | mean predicted {val_pdf.pred.mean():.1%}")
log_mlflow("churn_landmark_cox", {"horizon_days": HORIZON, "fit_landmark": str(lm_fit_date), "n_train": len(d_tr)},
           {"c_index_test_rfm": c_rfm, "c_index_test_full": c_full, "oot_auc": auc_full})

# COMMAND ----------

fig, ax = plt.subplots(figsize=(8.8, 4.3))
x = calibration.decile
ax.bar(x, calibration.observed_return * 100, color=[C["blue"]] * 2 + [C["context"]] * 8, width=0.7,
       label="Observed: came back within 12 months")
ax.plot(x, (1 - calibration.predicted) * 100, color=C["ink"], marker="o", ms=5, lw=1.5, label="Predicted by the model a year earlier")
for xi, o in zip(x, calibration.observed_return):
    ax.text(xi, o * 100 + calibration.observed_return.max() * 3, f"{o:.0%}", ha="center", fontsize=9.5, color=C["ink"])
ax.set_xticks(x); ax.set_xlabel("Score decile (1 = highest predicted chance of coming back, 10 = lowest)")
ax.set_ylabel("Customers who came back (%)"); ax.set_ylim(0, calibration.observed_return.max() * 100 * 1.3)
ax.legend(loc="upper right")
top2_capture = float((calibration.observed_return * calibration.n).iloc[:2].sum() / (calibration.observed_return * calibration.n).sum())
titled(ax, f"The top 20% of customers by score account for {top2_capture:.0%} of everyone who comes back",
       f"Out-of-time validation on {len(val_pdf):,} customers active at {lm_val_date}; AUC {auc_full:.2f}; "
       f"return rate {calibration.observed_return.iloc[0]:.0%} (decile 1) vs {calibration.observed_return.iloc[-1]:.0%} (decile 10)")
save_fig(fig, "05_risk_calibration")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 5. Score today's active customers → `customer_churn_risk`

# COMMAND ----------

cur_pdf = snapshot(end_date).select(*[c for c in keep if c not in ("duration", "event")]).toPandas()
cur_pdf["churn_prob_12m"] = churn_prob(lm_full, design(cur_pdf), full_cols).astype("float32")
cur_pdf["risk_decile"] = (pd.qcut(cur_pdf.churn_prob_12m.rank(method="first"), 10, labels=False) + 1).astype("int32")
cur_pdf["segment"] = np.where(cur_pdf.risk_decile <= 2, "1 high return propensity (deciles 1-2)",
                              np.where(cur_pdf.risk_decile <= 6, "2 medium (deciles 3-6)", "3 low (deciles 7-10)"))
risk = save_table(spark.createDataFrame(cur_pdf), "customer_churn_risk",
                  "Active customers with predicted probability of 12 months of silence (Gold)")

n_active = len(cur_pdf)
expected_churners = float(cur_pdf.churn_prob_12m.sum())
tier_summary = (cur_pdf.groupby("segment").agg(customers=("user_key", "size"), avg_churn_prob=("churn_prob_12m", "mean"),
                                               avg_reviews=("n_reviews", "mean"), avg_recency_days=("recency_days", "mean"))
                .reset_index())
show(tier_summary.round(3))
print(f"{n_active:,} active customers; expected to go silent for 12 months: {expected_churners:,.0f} ({expected_churners / n_active:.0%})")

# COMMAND ----------

save_results("05_survival", {
    "data_end": str(end_date), "cohort_start": COHORT_START, "n_customers": n_cust,
    "event_rate": float(tot["event_rate"]), "unhappy_first_share": float(tot["unhappy_share"]),
    "median_followup_days": int(tot["median_followup"]),
    "km": km_summary, "km_check": km_check, "logrank": {"chi2": lr_chi2, "p": lr_p},
    "relative_return_gap_1y": float(rel_1y), "return_definition_sensitivity": {str(k): v for k, v in sensitivity.items()},
    "cox_sample": {"n": len(cox_pdf), "train": int(len(tr)), "test": int(len(te)), "event_rate": float(cox_pdf.event.mean())},
    "cox_compare": cox_compare.to_dict("records"), "lrt_text_given_stars": {"chi2": float(lrt), "p": lrt_p},
    "cox_hr": hr.reset_index(names="covariate").to_dict("records"), "hr_text_only_model": hr_m2,
    "hr_text": hr_text, "hr_star": hr_star, "hr_combined": float(combined),
    "ph_test": ph_test.reset_index(names="covariate").to_dict("records"), "ph_violations": ph_violations,
    "strata": strata, "stratified_max_log_hr_shift": max_shift, "hr_text_stratified": hr_text_strat,
    "aft_compare": aft_compare.to_dict("records"),
    "landmark": {"fit_date": str(lm_fit_date), "val_date": str(lm_val_date), "n_active_fit": n_lm, "n_sampled_fit": len(lm_pdf),
                 "return_rate_fit": float(lm_pdf.event.mean()), "c_index_rfm": c_rfm, "c_index_full": c_full,
                 "lrt_sentiment": {"chi2": float(lm_lrt), "p": float(stats.chi2.sf(lm_lrt, 2))},
                 "hr": lm_hr.reset_index(names="covariate").to_dict("records"),
                 "n_active_val": n_val, "n_sampled_val": len(val_pdf), "base_churn_val": base_churn,
                 "mean_predicted_val": float(val_pdf.pred.mean()), "auc_full": auc_full, "auc_rfm": auc_rfm,
                 "calibration": calibration.to_dict("records"), "top_decile_return_lift": return_lift,
                 "top2_decile_capture": top2_capture},
    "current": {"n_active": n_active, "expected_churners": expected_churners, "segments": tier_summary.to_dict("records")},
    "run_times_s": run_times,
})
print("Survival layer ready.")
