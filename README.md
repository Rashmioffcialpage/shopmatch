# ShopMatch

A two-stage e-commerce recommendation engine combining PyTorch embeddings, FAISS candidate retrieval, product-content features, and LightGBM learning-to-rank.

Served through FastAPI and packaged with Docker.

## Final test results

Evaluated on 34,144 eligible users from January 10–September 29, 2018.

| Model | Recall@50 | NDCG@10 |
|---|---:|---:|
| Popularity | 0.08520 | 0.01173 |
| Embeddings with popularity fallback | 0.08395 | 0.01175 |
| Two-stage without content | 0.08573 | 0.01798 |
| Content-aware two-stage | **0.09021** | **0.02016** |

The selected model improved NDCG@10 by approximately **71.8% relative to popularity**.

These are offline ranking results, not measured conversion or revenue improvements.

### Results by user cohort

| Cohort | Model | Recall@50 | NDCG@10 |
|---|---|---:|---:|
| Warm users | Popularity | 0.05993 | 0.00799 |
| Warm users | Content-aware two-stage | **0.12128** | **0.03116** |
| Cold users | Popularity | 0.08745 | 0.01206 |
| Cold users | Content-aware two-stage | 0.08745 | **0.01918** |

Warm users have interactions in the training split. Cold users do not.

Cold users receive popularity candidates with learned reranking. This changes ordering but does not provide personalized retrieval without additional preferences.

## Architecture

### Stage 1: Candidate retrieval

Generate and deduplicate up to:

- 50 popularity candidates.
- 50 collaborative embedding candidates.
- 50 product-content candidates.

Previously reviewed training items are excluded.

### Stage 2: Ranking

LightGBM LambdaRank scores the candidate union using 11 features:

- Collaborative embedding score and availability.
- Item popularity count and rank.
- Candidate-source indicators.
- User history size and positive-history size.
- Content similarity and availability.

The API returns up to 50 ranked recommendations.

### Why two stages?

An expensive reranker can score a limited candidate pool instead of every catalog item.

The current implementation uses exact FAISS search over approximately 11,000 training-observed products. Approximate search and large-catalog scaling have not yet been benchmarked.

FAISS retrieval and LightGBM ranking run in separate processes to avoid conflicting OpenMP runtimes observed on macOS.

## Technology stack

| Component | Tools |
|---|---|
| Collaborative embeddings | PyTorch, BPR matrix factorization |
| Vector retrieval | FAISS |
| Content representation | TF-IDF, truncated SVD, cosine similarity |
| Reranking | LightGBM LambdaRank |
| Data processing | pandas, NumPy, PyArrow |
| API | FastAPI, Pydantic, Uvicorn |
| Packaging | Docker |
| Integration testing | pytest, HTTPX |

## Dataset

Amazon Reviews 2018, Luxury Beauty category.

Source: [UCSD Amazon Review Data](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/).

| Measure | Count |
|---|---:|
| Source interaction rows | 574,628 |
| Exact duplicates removed | 36,546 |
| Retained interaction rows | 538,082 |
| Source users | 416,174 |
| Source interaction products | 12,120 |
| Unique metadata products | 12,111 |

Ratings are review feedback, not click or purchase events.

Positive feedback is defined as a rating of at least 4.

Place these files in `data/raw/`:

- `Luxury_Beauty.csv`
- `meta_Luxury_Beauty.json.gz`

Review the dataset's applicable terms and attribution requirements before use. Raw data is not included in this repository.

### Dataset citation

Jianmo Ni, Jiacheng Li, and Julian McAuley.  
*Justifying Recommendations using Distantly-Labeled Reviews and Fine-Grained Aspects.* EMNLP, 2019.

## Chronological evaluation

| Split | Period | Purpose |
|---|---|---|
| Train | January 28, 2004–January 5, 2017 | Retrieval training and history features |
| Rerank | January 6–June 21, 2017 | Ranking-model training |
| Validation | June 22, 2017–January 9, 2018 | Model comparison and selection |
| Test | January 10–September 29, 2018 | Final evaluation |

All models use histories frozen at the training cutoff.

Evaluation:

- Uses unique positive user-item targets not reviewed during training.
- Computes macro-average Recall@50 and NDCG@10.
- Retains users whose relevant items were missed by retrieval.
- Retains targets outside the training catalog as misses.
- Excludes users without positive novel-item targets.
- Uses the same eligible users across model comparisons.

Ranking training excludes groups with no differing relevance labels because they provide no pairwise learning signal. Such users remain included in evaluation.

Model settings and artifact hashes were recorded before the final test. The final test has now been evaluated and should not be reused for further model selection.

## Cold-start handling

### New users

Use popularity candidates with learned reranking.

Users with training interactions but no positive embedding history also fall back to popularity where required.

### Items without interaction embeddings

A content encoder can represent products using titles, brands, categories, and descriptions.

The encoder was fitted on training-catalog metadata and transformed 1,199 additional metadata products.

An expanded-catalog candidate experiment retrieved 35 validation targets for items absent from training. This is exploratory: metadata has no reliable availability timestamps, so it assumes those products were already available.

The selected model, final test, and current API use the training-observed catalog. Expanded-catalog cold-item serving is not implemented.

## Local API latency

Measured against the Docker service with concurrency 1, 100 requests per cohort, and 10 recommendations per request.

| Cohort | Median | P95 |
|---|---:|---:|
| Cold user | 1.90 ms | 2.61 ms |
| Warm users | 3.76 ms | 5.04 ms |

Includes the local HTTP round trip, retrieval, and ranking.

Warm-user requests cycle through the first 50 learned user IDs. Cold-user requests repeat one unseen ID. These measurements do not establish production throughput, representative population latency, or large-catalog performance.

## Local setup

Development was tested with Python 3.14 on macOS Apple Silicon.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

On macOS, LightGBM may require:

```bash
brew install libomp
```

## Training workflow

After downloading the raw data:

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

The scripts write local artifacts to `data/processed/`, `models/`, and `reports/`.

### Reproduce the final evaluation

With the trained models and prepared data available:

```bash
python retrieve_test.py
python retrieve_content_test.py
python evaluate_test.py
python evaluate_content_test.py
```

Re-running these scripts repeats an already-consumed test evaluation; it does not create a new unseen test set.

The final evaluation specification and artifact fingerprints are recorded in:

`reports/final_evaluation_specification.json`

A complete clean-environment rebuild of the training pipeline has not yet been verified.

## Run the API

The API requires locally generated model artifacts and prepared data.

```bash
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

- Documentation: http://127.0.0.1:8000/docs
- Health: http://127.0.0.1:8000/health
- Model information: http://127.0.0.1:8000/model-info

### Request example

```bash
curl -X POST http://127.0.0.1:8000/recommendations \
  -H "Content-Type: application/json" \
  -d '{"user_id":"new-demo-user","top_k":10}'
```

Responses include product IDs, titles, ranking scores, and candidate sources.

Scores are ranking values, not probabilities.

## Run with Docker

Build the serving image:

```bash
docker build -t shopmatch-api:local .
```

From the project directory:

```bash
docker run --rm --init \
  --name shopmatch-api \
  -p 127.0.0.1:8000:8000 \
  --mount "type=bind,source=$(pwd)/models,target=/app/models,readonly" \
  --mount "type=bind,source=$(pwd)/data/processed,target=/app/data/processed,readonly" \
  shopmatch-api:local
```

Models and prepared data are mounted read-only and are not included in the image.

`requirements-api.txt` contains the serving dependencies. PyTorch is used during training but is not required by the serving process.

## Tests

With the local or Docker API running:

```bash
python -m pytest tests/test_api.py -v
```

All 10 integration tests passed against the Docker API, covering:

- Service health.
- Cold-user recommendations.
- Warm-user recommendations and history exclusion.
- Unique, ordered recommendations with finite scores.
- Invalid request rejection.

Run the sequential latency benchmark with:

```bash
python benchmark_api.py
```

## Repository contents

- Python scripts: preparation, training, evaluation, and serving.
- `tests/`: API integration tests.
- `reports/`: aggregate evaluation summaries, feature importance, and latency.
- `Dockerfile`: API image definition.
- `requirements.txt`: development dependency versions.
- `requirements-api.txt`: serving dependency versions.

Raw data, prepared datasets, trained artifacts, and individual-user evaluation CSVs are not included in Git.
## Interactive demo

Explore recommendations for new visitors and existing dataset users.

![ShopMatch recommendation demo](screenshots/shopmatch-demo.png)

Start the Docker API using the instructions above. In a separate terminal:

```bash
source .venv/bin/activate
python -m streamlit run demo.py
```

Open http://localhost:8501. Both the API and Streamlit must remain running.
## Limitations

- One product category with sparse user histories.
- Reviews are an imperfect proxy for recommendation relevance.
- Unobserved items are not confirmed dislikes.
- Most evaluation users have no training history.
- Histories and popularity remain frozen at the training cutoff.
- Metadata is a snapshot and may differ from historical product information.
- The final system does not serve new catalog items.
- Exact vector search is used; approximate search remains unbenchmarked.
- API requests are serialized through one retrieval worker.
- No frontend, public deployment, online experiment, or load test is included yet.

## Author

Rashmi Thimmaraju