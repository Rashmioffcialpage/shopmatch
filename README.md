# ShopMatch

A two-stage e-commerce recommendation engine combining **PyTorch collaborative embeddings**, **FAISS vector retrieval**, **product-content features**, and **LightGBM LambdaRank**.

Includes a **FastAPI service**, **Docker packaging**, and an interactive **Streamlit demo**.

## Interactive demo

Explore recommendations for a new visitor or an existing dataset user.

![ShopMatch recommendation demo](screenshots/shopmatch-demo.png)

The demo displays ranked products, candidate sources, and ranking scores. New visitors receive popularity candidates with learned reranking.

The demo currently runs locally and requires the API to remain running.

## Final test results

Evaluated on **34,144 eligible users** from January 10–September 29, 2018.

| Model | Recall@50 | NDCG@10 |
|---|---:|---:|
| Popularity baseline | 0.08520 | 0.01173 |
| Collaborative retrieval with popularity fallback | 0.08395 | 0.01175 |
| Two-stage without content | 0.08573 | 0.01798 |
| **Content-aware two-stage** | **0.09021** | **0.02016** |

The selected model improved **NDCG@10 by approximately 71.8% relative to popularity**.

These are offline ranking results. Conversion, revenue, and customer satisfaction were not measured.

### Results by user cohort

| Cohort | Model | Recall@50 | NDCG@10 |
|---|---|---:|---:|
| Warm users | Popularity | 0.05993 | 0.00799 |
| Warm users | Content-aware two-stage | **0.12128** | **0.03116** |
| Cold users | Popularity | 0.08745 | 0.01206 |
| Cold users | Content-aware two-stage | 0.08745 | **0.01918** |

- **Warm users:** present in the training split.
- **Cold users:** absent from the training split.

For cold users, learned reranking improves ordering within the popularity candidate pool. Retrieval remains non-personalized because no user history is available.

## Architecture

### Stage 1: Candidate retrieval

Generate and deduplicate up to:

- **50 popularity candidates**, ranked by distinct positive training users.
- **50 collaborative candidates**, retrieved using learned user and item embeddings.
- **50 content candidates**, retrieved using similarity to the user's positive training history.

Previously reviewed training items are excluded.

Users without suitable history receive popularity candidates.

### Stage 2: Learning-to-rank

LightGBM LambdaRank scores the candidate union using 11 features:

| Feature | Meaning |
|---|---|
| `embedding_score` | Collaborative user-item inner product |
| `has_user_embedding` | Whether the user has a learned embedding |
| `positive_users` | Distinct positive training users for the item |
| `popularity_rank` | Item position in the training popularity ranking |
| `from_popularity` | Candidate returned by popularity retrieval |
| `from_embeddings` | Candidate returned by collaborative retrieval |
| `history_items` | Distinct items reviewed by the user during training |
| `positive_history_items` | Distinct positively reviewed training items |
| `content_score` | Similarity between the user profile and item content |
| `has_content_score` | Whether a content similarity can be computed |
| `from_content` | Candidate returned by content retrieval |

The API returns up to **50 ranked recommendations**.

### Why use two stages?

Candidate retrieval limits the number of products passed to the more expensive reranker. This reduces reranking work compared with applying the ranking model to every catalog item.

The current implementation uses **exact FAISS search** over 10,919 training-observed products. Exact search still scans indexed vectors; approximate retrieval and large-catalog performance have not been benchmarked.

FAISS retrieval and LightGBM ranking run in separate processes to avoid conflicting OpenMP runtimes observed on macOS.

## Technology stack

| Component | Tools |
|---|---|
| Collaborative embeddings | PyTorch, BPR matrix factorization |
| Vector retrieval | FAISS |
| Content representation | TF-IDF, truncated SVD, L2 normalization |
| Reranking | LightGBM LambdaRank |
| Data processing | pandas, NumPy, PyArrow |
| REST API | FastAPI, Pydantic, Uvicorn |
| Interactive demo | Streamlit, HTTPX |
| Containerization | Docker |
| Integration testing | pytest, HTTPX |

## Dataset

**Amazon Reviews 2018 — Luxury Beauty**

Dataset information: [UCSD Amazon Review Data](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/)

| Measure | Count |
|---|---:|
| Source interaction rows | 574,628 |
| Exact duplicate rows removed | 36,546 |
| Retained interaction rows | 538,082 |
| Source users | 416,174 |
| Source interaction products | 12,120 |
| Unique metadata products | 12,111 |
| Training-observed products | 10,919 |

Ratings represent review feedback. They are not click, cart, or purchase events.

**Positive feedback:** rating of at least 4.

Raw data is not included in this repository. Review the source dataset's applicable terms before use.

### Dataset citation

Jianmo Ni, Jiacheng Li, and Julian McAuley.  
*Justifying Recommendations using Distantly-Labeled Reviews and Fine-Grained Aspects.* EMNLP, 2019.

## Chronological evaluation

Interactions are split chronologically using whole UTC days.

| Split | Period | Purpose |
|---|---|---|
| Train | January 28, 2004–January 5, 2017 | Collaborative training, popularity, and history features |
| Rerank | January 6–June 21, 2017 | Ranking-model training |
| Validation | June 22, 2017–January 9, 2018 | Model comparison and selection |
| Test | January 10–September 29, 2018 | Final evaluation |

User histories and popularity remain frozen at the training cutoff throughout evaluation.

### Evaluation rules

- Relevant targets are unique positive user-item pairs not previously reviewed during training.
- Recall@50 and NDCG@10 are macro-averaged across eligible users.
- Users with retrieval misses remain in evaluation.
- Relevant items outside the training catalog remain in metric denominators as misses.
- Users without positive novel-item targets are excluded and counted separately.
- Model comparisons use the same eligible users.
- Positive targets are not injected into candidate pools.

Ranking training excludes query groups without differing relevance labels because those groups provide no pairwise learning signal. Evaluation retains eligible users even when their candidate pools contain no relevant items.

Model settings and artifact hashes were recorded before the final test. **The test has now been evaluated and must not be treated as unseen data for further model selection.**

## Cold-start handling

### New users

New users receive popularity candidates with learned reranking.

This provides recommendations without an interaction history, but it does not personalize retrieval. Preference collection or session signals would be needed for additional personalization.

### Items without collaborative history

The content encoder represents products using:

- Titles.
- Brands.
- Categories.
- Descriptions.

TF-IDF and truncated SVD are fitted on training-catalog metadata. The resulting encoder also produced vectors for **1,199 metadata products absent from training interactions**.

An exploratory expanded-catalog experiment retrieved **35 validation targets** for items absent from training.

However, metadata lacks reliable historical availability timestamps. That experiment assumes those products were available at the cutoff and does not establish launch-time cold-item performance.

**The selected model, final test, and current API use the training-observed catalog. Expanded-catalog serving is not implemented.**

## Local API latency

Measured against the local Docker API with:

- Concurrency: **1**.
- Requests per cohort: **100**.
- Recommendations per request: **10**.
- Model and worker already loaded.

| Cohort | Median | P95 |
|---|---:|---:|
| Cold user | 1.90 ms | 2.61 ms |
| Warm users | 3.76 ms | 5.04 ms |

Measurements include the local HTTP round trip, candidate retrieval, and reranking.

Warm-user requests cycle through the first 50 learned user IDs. Cold-user requests repeat one unseen ID.

These measurements do not establish production throughput, representative population latency, or large-catalog performance.

## Setup

Development was tested with **Python 3.14 on macOS Apple Silicon**. The Docker API was also tested locally.

```bash
git clone https://github.com/Rashmioffcialpage/shopmatch.git
cd shopmatch

python3.14 -m venv .venv
source .venv/bin/activate

python -m pip install -r requirements.txt
python -m pip check
```

On macOS, LightGBM may require the OpenMP runtime:

```bash
brew install libomp
```

### Download the data

```bash
mkdir -p data/raw data/processed models reports

curl --fail --location \
  --connect-timeout 20 \
  --max-time 180 \
  --retry 2 \
  "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/categoryFilesSmall/Luxury_Beauty.csv" \
  --output data/raw/Luxury_Beauty.csv.part \
&& mv data/raw/Luxury_Beauty.csv.part data/raw/Luxury_Beauty.csv

curl --fail --location \
  --connect-timeout 20 \
  --max-time 180 \
  --retry 2 \
  "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/metaFiles2/meta_Luxury_Beauty.json.gz" \
  --output data/raw/meta_Luxury_Beauty.json.gz.part \
&& mv data/raw/meta_Luxury_Beauty.json.gz.part data/raw/meta_Luxury_Beauty.json.gz
```

## Training workflow

Run the following scripts in order:

```bash
python prepare_data.py
python evaluate_baseline.py

python train_retrieval.py
python evaluate_retrieval.py

python build_candidates.py
python train_ranker.py

python retrieve_validation.py
python evaluate_validation.py

python build_content.py
python retrieve_content.py
python evaluate_content_candidates.py

python build_content_candidates.py
python train_content_ranker.py
python evaluate_content_ranker.py
```

Generated artifacts are stored in:

- `data/processed/`: prepared interactions, popularity rankings, and candidates.
- `models/`: learned vectors, mappings, encoders, indexes, and rankers.
- `reports/`: evaluation summaries and diagnostics.

The offline pipeline was rebuilt in a separate clone using a fresh
virtual environment on macOS Apple Silicon with Python 3.14.
Data-preparation and validation reports matched the original.
Seven selected model artifacts matched byte-for-byte, and both
final test reports matched exactly. Model artifacts remained
unchanged during test evaluation. Cross-platform reproducibility
has not yet been verified.

### Repeat the final evaluation

With prepared data and trained artifacts available:

```bash
python retrieve_test.py
python retrieve_content_test.py
python evaluate_test.py
python evaluate_content_test.py
```

These commands repeat an already-consumed test evaluation.

The original pre-test specification and artifact fingerprints are recorded in:

`reports/final_evaluation_specification.json`

## Run the API locally

Prepared data and trained model artifacts must exist before starting the API.

```bash
source .venv/bin/activate

python -m uvicorn api:app \
  --host 127.0.0.1 \
  --port 8000
```

| Endpoint | Purpose |
|---|---|
| `GET /` | Service information |
| `GET /health` | Ranker and retrieval-worker readiness |
| `GET /model-info` | Features and serving policies |
| `POST /recommendations` | Ranked product recommendations |
| `GET /docs` | Interactive API documentation |

Open [API documentation](http://127.0.0.1:8000/docs).

### Example request

```bash
curl --fail-with-body \
  -X POST http://127.0.0.1:8000/recommendations \
  -H "Content-Type: application/json" \
  -d '{"user_id":"new-demo-user","top_k":10}'
```

Responses include:

- User cohort.
- Embedding and content-profile availability.
- Candidate count.
- Ranked product IDs and titles.
- Candidate sources.
- Ranking scores.

**Ranking scores are not probabilities.**

## Run the API with Docker

Use Docker instead of the local Uvicorn command when running the containerized API.

Build the image from the project directory:

```bash
docker build -t shopmatch-api:local .
```

Start the API:

```bash
docker run --rm --init \
  --name shopmatch-api \
  -p 127.0.0.1:8000:8000 \
  --mount "type=bind,source=$(pwd)/models,target=/app/models,readonly" \
  --mount "type=bind,source=$(pwd)/data/processed,target=/app/data/processed,readonly" \
  shopmatch-api:local
```

Keep this terminal running.

Models and prepared data are mounted read-only. They are not bundled into the image.

`requirements-api.txt` contains serving dependencies. PyTorch is used for training and is not required by the serving process.

### Check the running service

In another terminal:

```bash
docker ps --filter name=shopmatch-api

curl --fail http://127.0.0.1:8000/health
```

## Run the Streamlit demo

Keep the local or Docker API running on port 8000.

Open a separate terminal in the project directory:

```bash
source .venv/bin/activate

python -m streamlit run demo.py --server.port 8501
```

Open [ShopMatch demo](http://localhost:8501).

The demo supports:

- New-user recommendations.
- Sample existing users.
- Adjustable recommendation count.
- Product cards with titles and candidate sources.
- Candidate-count and content-profile indicators.
- Recommendation downloads.

Both the **API** and **Streamlit** processes must remain running.

Product titles come from historical metadata. Current prices, inventory, and availability are not provided.

## Tests

With the API running:

```bash
python -m pytest tests/test_api.py -v
```

All **10 API integration tests passed**, including tests against the local Docker service.

Coverage includes:

- Service health.
- Cold-user recommendations.
- Warm-user recommendations.
- Exclusion of previously reviewed items.
- Unique recommendations.
- Ordered, finite ranking scores.
- Invalid request rejection.

These tests require the running service and locally generated artifacts.

### Latency benchmark

```bash
python benchmark_api.py
```

Results are saved to:

`reports/api_latency.json`

## Repository contents

| Path | Purpose |
|---|---|
| `prepare_data.py` | Deduplication and chronological splits |
| `train_retrieval.py` | PyTorch BPR training |
| `build_candidates.py` | Collaborative and popularity candidate construction |
| `train_ranker.py` | Original LambdaRank training |
| `build_content.py` | Product-content encoder |
| `retrieve_content.py` | Content candidate retrieval |
| `build_content_candidates.py` | Content-aware ranking dataset |
| `train_content_ranker.py` | Content-aware LambdaRank training |
| `evaluate_*.py` | Baseline, retrieval, and ranking evaluations |
| `retrieve_*.py` | Separate-process retrieval scripts |
| `retrieval_worker.py` | Persistent FAISS serving worker |
| `api.py` | FastAPI recommendation service |
| `demo.py` | Streamlit interface |
| `benchmark_api.py` | Sequential API latency benchmark |
| `tests/` | API integration tests |
| `reports/` | Aggregate metrics and feature importance |
| `screenshots/` | Demo screenshots |
| `Dockerfile` | API container definition |
| `requirements.txt` | Development dependencies |
| `requirements-api.txt` | Serving dependencies |

Raw data, prepared datasets, trained artifacts, and individual-user evaluation CSVs are excluded from Git.

A fresh clone requires data preparation and model generation before serving.
## Candidate versus full-catalog scoring

A local benchmark compared candidate reranking with scoring every
unseen training-catalog item using the same LightGBM model.

| Path | Mean items scored | Median | P95 |
|---|---:|---:|---:|
| Candidate reranking | 140.65 | 2.90 ms | 3.41 ms |
| Full unseen catalog | 10,917.85 | 83.37 ms | 110.69 ms |

Candidate reranking achieved a 28.75× median speedup across 60 measured
runs covering 20 warm users, with concurrency 1.

Both paths include retrieval, feature construction, prediction, and
top-10 sorting. Both pay the same retrieval cost because the ranker
uses retrieval-source indicators. HTTP and startup are excluded.

Mean top-10 overlap was 89%. This measures agreement, not relevance
quality. Full-catalog scoring also includes items outside the ranker's
candidate-training distribution.

Results apply to this implementation and its 10,919-item catalog.
They do not establish million-item performance or an advantage over
an optimized full-catalog implementation.
## Limitations and future work

- Evaluation covers one product category with sparse user histories.
- Review ratings are an imperfect proxy for recommendation relevance.
- Unobserved candidates are not confirmed dislikes.
- Most evaluation users have no training history.
- Histories and popularity remain frozen at the training cutoff.
- Metadata is a snapshot and may contain information unavailable at historical cutoffs.
- New-user retrieval is not personalized without additional preferences.
- The current API does not serve newly introduced catalog items.
- Content retrieval uses a larger candidate pool than the original two-stage model.
- Exact vector search is used; approximate retrieval remains unbenchmarked.
- API requests are serialized through one retrieval worker.
- Reproducibility was verified on the same Mac; cross-platform
  reproducibility remains unverified.
- Public deployment, concurrent load testing, and online experiments remain future work.
### Checks requiring local artifacts

```bash
python check_candidates.py
python check_feature_consistency.py
[Live demo](https://shopmatch-62ixsmmmcq46ng8yzxxfei.streamlit.app/) · [API documentation](https://shopmatch-api.onrender.com/docs)

The interactive demo supports new visitors and existing dataset users.
The Streamlit frontend calls a Dockerized FastAPI service hosted on Render.

The free backend may take several minutes to wake after inactivity.
If the first request times out, wait briefly and try again.

**Rashmi Thimmaraju**

## Redesigned demo screenshots

### Discovery interface

![Discovery interface](screenshots/shopmatch-discovery.png)

### Recommendation results

![Recommendation results](screenshots/shopmatch-results.png)

### How ShopMatch works

![How ShopMatch works](screenshots/shopmatch-how-it-works.png)
