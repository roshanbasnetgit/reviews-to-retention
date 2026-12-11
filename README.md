# From Reviews to Retention

**A cloud-scale customer-intelligence pipeline for e-commerce, built on Databricks.**

End-to-end analytics on **4.6 million Amazon Video Games reviews** (Amazon Reviews 2023) that answers four
questions an online store faces every week:

1. **Fix the first experience:** do unhappy first purchases stop customers from coming back, and which products cause them?
2. **Recommend personally:** can we predict a customer's next product better than a best-seller list?
3. **Win back the right customers:** who is most likely to return, so a campaign budget is not wasted?
4. **Catch problems early:** can we spot a product whose reviews suddenly turn negative within a week?

Final group project for **DAMO630 Advanced Data Analytics**, Master of Data Analytics,
University of Niagara Falls Canada (December 2026).

## Key results

| Question | Result |
|---|---|
| Customer return | Only **11%** of new customers review again within a year; 73% write a single review. |
| First experience | An unhappy first purchase means **20% fewer** repeat customers, and the gap does not close (Kaplan–Meier, log-rank and Cox model). |
| Complaints | Text model catches **90%** of unhappy reviews (macro-F1 0.925, out-of-time test) vs 74% for the VADER lexicon. “Defective / stopped working” is the top theme; 269K reviews with 3+ stars are complaints in the text. |
| Recommendations | Item-to-item co-occurrence finds the next purchase **2.8×** more often than a popularity baseline; adding review sentiment to ALS shows 32% fewer later-disliked products. |
| Targeting | A landmark survival model (AUC 0.70, validated one year ahead) puts **47%** of returning customers in the top 20% of scores: 2.3× the return rate of an untargeted list. |
| Early warning | A Structured Streaming control chart raised **36 alerts on 32 products** in a one-year replay, with totals identical to a full batch recount. |

All models were evaluated on held-out or later-in-time data against a simple baseline.

## Tech stack

Databricks (serverless compute, Unity Catalog, Delta Lake, Asset Bundles) · PySpark · Spark ML
(TF-IDF, logistic regression, Naive Bayes, ALS) · Structured Streaming · lifelines (Kaplan–Meier, Cox, AFT) ·
vaderSentiment · pandas · scikit-learn · matplotlib

## Pipeline

```
 notebook 01 ─ A: raw .jsonl.gz ──► Unity Catalog Volume ──► BRONZE (as ingested)
               B: clean · de-duplicate · pseudonymise ──► SILVER ──► GOLD aggregates · MapReduce word count
               C: sentiment model (Spark ML) ──► text-sentiment score for every review
                                    │
             ┌──────────────────────┼───────────────────────────┐
             ▼                      ▼                           ▼
 notebook 02 ─ A: recommender   B: survival / churn    notebook 03 ─ A: streaming alerts
              (Spark ALS)          (Spark + lifelines)               (Structured Streaming)
             └──────────────────────┴───────────► notebook 03 ─ B: integration ──► decisions
```

| # | Notebook | Topics | Main outputs (Delta tables) |
|---|---|---|---|
| 01 | `01_data_and_sentiment` | Large-scale data processing (MapReduce on Spark), NLP, sentiment analysis | `reviews_silver`, `products_silver`, `user_summary`, `product_summary`, `monthly_kpis`, `review_sentiment` |
| 02 | `02_recommendations_and_churn` | Recommendation systems, survival analysis | `rec_interactions`, `item_similarity`, `user_recommendations`, `customer_lifetimes`, `customer_churn_risk` |
| 03 | `03_streaming_and_business_insights` | Data-stream mining, integration | `stream_alerts`, `product_watchlist`, `retention_targets`, `all_results.json` |

## Repository contents

| Path | What it is |
|---|---|
| `notebooks/` | The three notebooks as Jupyter notebooks |
| `notebooks_databricks/` | The same notebooks in Databricks source format (import these to run) |
| `databricks.yml` | Databricks Asset Bundle job that runs notebooks 01 → 03 in order |
| `dashboard_queries.sql` | SQL for a Databricks dashboard on the Gold tables |
| `requirements.txt` | Library versions |

## Data

The raw data is not stored in this repository (about 0.9 GB compressed). It is the public **Amazon Reviews 2023**
dataset from the McAuley Lab, UC San Diego, Video Games category: https://amazon-reviews-2023.github.io

* Reviews: https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/Video_Games.jsonl.gz (≈ 814 MB)
* Product metadata: https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/meta_categories/meta_Video_Games.jsonl.gz (≈ 103 MB)

> Hou, Y., Li, J., He, Z., Yan, A., Chen, X., & McAuley, J. (2024). *Bridging language and items for retrieval and
> recommendation.* arXiv:2403.03952.

## How to run on Databricks (Free Edition works)

1. **Import the notebooks:** Workspace ▸ Import ▸ the files in `notebooks_databricks/` (keep them in one folder).
2. **Create the workspace objects:** open `01_data_and_sentiment`, attach **Serverless** compute and run its
   *Shared setup* section. It creates the schema `workspace.damo630_ecom` and the volume `project_files`.
3. **Upload the data:** download the two files above and upload them to
   `Catalog ▸ workspace ▸ damo630_ecom ▸ project_files ▸ raw/`. (With open internet access, notebook 01 downloads them itself.)
4. **Run in order** `01` → `02` → `03` with **Run all**, or deploy `databricks.yml` and run the whole pipeline as one job.

Notebook parameters: `catalog` (default `workspace`), `schema` (`damo630_ecom`), `category` (`Video_Games`; any
Amazon Reviews 2023 category works) and `sample_fraction` (`1.0`; use `0.1` for a quick dry run).

## Reproducibility and privacy

* One seed (`SEED = 630`) and hash-based sampling and splits, so the same rows land in the same split on every run.
* Idempotent overwrite writes; every notebook can be re-run on its own.
* Customer IDs are replaced by salted SHA-256 pseudonyms in the Silver layer; no table after Bronze holds an Amazon customer ID.

## Team

Roshan Basnet · Sayema Islam · Basil Emeka Ofili · Jonel Oliquino · Rithik Roy Pakki
