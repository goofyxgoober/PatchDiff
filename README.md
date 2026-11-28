# PatchDiff

> **A domain-specific search and intelligence platform for video game patch notes.**  
> PatchDiff ingests raw developer announcements from Steam, filters out non-patch news with custom-built NLP classifiers, extracts structured change records (item, stat, change type, old/new values) using LLMs and deterministic regex validators, and surfaces them through a custom BM25 search engine with query expansion, timeline tracking, and aggregation queries.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Current Features](#current-features)
3. [System Architecture & Data Flow](#system-architecture--data-flow)
4. [File-by-File Guide](#file-by-file-guide)
   - [Root Directory](#root-directory)
   - [`patchdiff/` Core Library](#patchdiff-core-library)
   - [`patchdiff/classifiers/` Classifier Suite](#patchdiffclassifiers-classifier-suite)
   - [`app/` Web Application & User Interface](#app-web-application--user-interface)
   - [`lambda_ingest/` Serverless Cloud Ingestion](#lambda_ingest-serverless-cloud-ingestion)
   - [`models/` Trained Classifier Artifacts](#models-trained-classifier-artifacts)
   - [`data/` Data Storage & Corpus](#data-data-storage--corpus)
   - [`tests/` Test Suite](#tests-test-suite)
5. [Database Schema (`records`)](#database-schema-records)
6. [Machine Learning & Classifier Benchmarks](#machine-learning--classifier-benchmarks)
7. [Installation & Setup](#installation--setup)
8. [CLI Usage & Developer Workflows](#cli-usage--developer-workflows)

---

## Project Overview

Competitive video games receive frequent balancing updates, hotfixes, and major gameplay patches. However, reading patch notes across multiple seasons or years is notoriously difficult:
- **Noise:** Developers post esports schedules, store promotions, skins, anti-cheat updates, and trailers to the same Steam announcement channels as patch notes.
- **Unstructured Text:** Changelogs are written in inconsistent BBCode or HTML with varying levels of hierarchy (e.g. `Weapons > Rifles > M4A4`).
- **Semantic Disconnect:** Gamers search for *"recoil nerf"* or *"AUG cooldown"*, whereas changelogs often say *"Reduced recovery rate by 15%"*.
- **Scattered History:** Determining how many times an item was nerfed or tracing its complete history requires reading dozens of individual articles.

**PatchDiff** solves this by transforming unstructured Steam developer posts into an atomic, structured relational database of distinct game modifications, queryable via full-text search, item timeline analysis, and aggregate analytics.

### Supported Games (Preset Configurations)
- **Counter-Strike 2** (`appid: 730`)
- **Dota 2** (`appid: 570`)
- **Apex Legends** (`appid: 1172470`)
- **PUBG: Battlegrounds** (`appid: 578080`)
- **Rainbow Six Siege** (`appid: 359550`)

---

## Current Features

- **Automated Steam Announcement Harvester:**
  - Multi-threaded, rate-limited scraper (`scrape_steam_news.py`) fetching from the official Steam News API (`GetNewsForApp/v2`).
  - Automatic pagination, timestamp checkpoints, and incremental crawling to avoid duplicate downloads.
- **Custom-Built NLP Classification Engine:**
  - 4 text classification models implemented from scratch in pure Python without third-party ML libraries:
    1. **Keyword Baseline:** Frequency heuristic counting patch vocabulary.
    2. **Multinomial Naive Bayes:** Laplace-smoothed log-probability classifier.
    3. **Rocchio Centroid:** Vector-space classifier using sparse TF-IDF centroids.
    4. **k-Nearest Neighbors (kNN):** Non-parametric classifier using TF-IDF cosine similarity.
  - Evaluated on a 200-post hand-annotated gold standard dataset. Naive Bayes achieved **0.870 F1** and **88% accuracy**.
- **Context-Aware Hierarchical Parser:**
  - Tokenizer and BBCode/HTML segmenter (`patchdiff/records.py`) that parses bullet hierarchy (`section > parent > item > bullet`), ensuring nested items like `Abaddon > Mist Coil` inherit their parent entity context.
- **LLM-Powered Semantic Extraction with Anti-Hallucination Guardrails:**
  - Batched extraction pipeline calling LLMs (e.g., via OpenRouter/OpenAI API) to extract:
    - `item`: Entity being modified (weapon, hero, perk, operator).
    - `stat`: Specific attribute altered (damage, recoil, cooldown, blast radius).
    - `change_type`: Categorization into `buff`, `nerf`, `bug_fix`, `new_content`, or `other`.
    - `old_value` & `new_value`: Before-and-after metrics (numbers, percentages, or units).
  - Deterministic post-validation layer: verifies values and items exist verbatim in the source text; uses regex patterns (`from X to Y`, `X -> Y`) to override LLM hallucinations; flags unverified extractions with explicit warning badges.
- **Okapi BM25 Ranking Engine:**
  - In-memory BM25 retrieval system (`patchdiff/bm25.py`) with length normalization ($k_1=1.5, b=0.75$) and smoothed IDF scoring.
- **Domain Synonym Expansion:**
  - Maps gamer colloquialisms to official developer terminology (e.g., `nerf` $\rightarrow$ `reduced`, `decreased`, `lowered`; `cd` $\rightarrow$ `cooldown`; `dmg` $\rightarrow$ `damage`).
- **Natural Language Intent Router:**
  - Dynamically routes user queries to the appropriate view:
    - **Ranked Search:** Standard keyword matching with highlighted terms and relevance scores.
    - **Item Timelines:** Aggregates all historical modifications for a specific weapon or hero across patches (e.g., *"how many times was the aug changed"*).
    - **Aggregate Leaderboards:** Computes counts of items meeting specific criteria (e.g., *"which items were nerfed 2 or more times"*).
- **Responsive Web Interface & REST API:**
  - Single-page application built with Flask, vanilla JavaScript, and modern CSS variables (full light/dark mode support).
  - Sidebar filters for game title, release year ranges (from/to), and change types (`buff`, `nerf`, `bug_fix`, `new_content`).
  - Interactive clickable tags that pivot directly into full entity timelines.
- **Serverless Ingest Architecture:**
  - AWS Lambda-compatible handler (`lambda_ingest/handler.py`) for weekly scheduled executions.

---

## System Architecture & Data Flow

```
Steam News API (ISteamNews)
        │
        ▼
scrape_steam_news.py  ──────────►  data/<appid>_<game>/posts.jsonl (Raw Posts)
                                                │
                                                ▼
                                    patchdiff/evaluate.py
                                 (Train 4 Classifiers on Dev /
                                   Evaluate on Gold Standard)
                                                │
                                                ▼
                                       models/best.json
                                   (Multinomial Naive Bayes)
                                                │
                                                ▼
                                    patchdiff/records.py
                                 (Filter Posts with Classifier
                                  -> Segment Bullets & Hierarchy
                                  -> Call LLM for Structured Diff
                                  -> Regex Guardrail Validation)
                                                │
                                                ▼
                                       data/patchdiff.db
                                        (SQLite Database)
                                                │
                                                ▼
                                       patchdiff/bm25.py
                                   (In-Memory BM25 Indexing)
                                                │
                                                ▼
                                         app/server.py
                               (Flask API + Intent Router + Expansion)
                                                │
                                                ▼
                                   Browser (HTML/CSS/JS UI)
```

---

## File-by-File Guide

### Root Directory

#### `scrape_steam_news.py`
- **Purpose:** Standalone CLI tool and scraping library for fetching public developer announcements from the Steam News API (`https://api.steampowered.com/ISteamNews/GetNewsForApp/v2/`).
- **Key Components:**
  - `RateLimiter`: Thread-safe rate limiter ensuring requests across all parallel threads respect `--max-rps` (default: 3.0 req/s).
  - `fetch_page(session, appid, enddate, feeds, retries)`: Requests a single page of 100 items from Steam with exponential backoff on HTTP 429 and network errors.
  - `load_existing(posts_path)`: Reads existing `posts.jsonl` files to gather known Global IDs (`gid`) and timestamp boundaries (`oldest`, `newest`) for incremental syncing.
  - `scrape_game(...)`: Two-phase scraper: fetches all announcements newer than the latest local record, then walks backward in time from the oldest known record until the API is exhausted.
  - `main()`: Thread pool runner (`ThreadPoolExecutor`) managing concurrent scraping across configured games.

#### `requirements.txt`
- **Purpose:** Dependency manifest specifying exact pinned versions for project libraries, including:
  - `Flask` (web server)
  - `requests` (HTTP client for scraping)
  - `openai`, `langchain-openai`, `langchain-core` (LLM communication)
  - `pydantic` (data validation)
  - `python-dotenv` (environment variable loading)

#### `.env`
- **Purpose:** Local environment configuration file containing API credentials:
  - `OPENAI_API_KEY`: API key for OpenRouter or OpenAI.
  - `OPENAI_BASE_URL`: Endpoint URL (defaults to `https://openrouter.ai/api/v1`).
  - `LLM_MODEL`: Extraction model identifier (defaults to `openai/gpt-oss-120b`).

#### `.gitignore`
- **Purpose:** Specifies untracked files and directories, including Python caches (`__pycache__`), virtual environments (`venv/`), API credentials (`.env`), database files (`*.db`), and test artifacts.

---

### `patchdiff/` Core Library

#### `patchdiff/__init__.py`
- **Purpose:** Marks `patchdiff` as a Python package.

#### `patchdiff/preprocess.py`
- **Purpose:** Text processing and tokenization utilities tailored for game changelogs.
- **Key Components:**
  - Regex patterns: `IMG_PATTERN`, `URL_PATTERN`, `BBCODE_PATTERN`, `HTML_PATTERN`, and `TOKEN_PATTERN`.
  - `STOPWORDS`: Set of common English words excluded during standard tokenization.
  - `strip_markup(text)`: Strips images, Steam clan asset URLs, BBCode tags (`[b]`, `[list]`), and HTML tags (`<p>`, `<div>`), while converting bullet tags (`[*]`, `<li>`) into line breaks to preserve structure.
  - `tokenize(text, remove_stopwords=True)`: Converts text to lowercase tokens, retaining domain-critical tokens such as version numbers (`7.36a`), decimals (`1.5`), and percentages (`15%`).
  - `post_tokens(post)`: Convenience wrapper extracting tokens strictly from the post body (`contents`), intentionally ignoring titles to prevent data leakage during classification.
  - `load_posts(data_dir="data")`: Scans and parses all `posts.jsonl` files across game directories.

#### `patchdiff/vectorize.py`
- **Purpose:** Custom vector space modeling implementation using sparse dictionaries (`{term: weight}`).
- **Key Components:**
  - `TfidfVectorizer`:
    - `fit(docs)`: Calculates document frequencies (`df`) and computes inverse document frequency as $\text{idf}(t) = \log_{10}(N / \text{df}(t))$ for terms meeting `min_df`.
    - `transform(tokens)`: Produces TF-IDF vectors where term frequency is weighted logarithmically: $w = (1 + \log_{10}(\text{tf})) \times \text{idf}$.
    - `to_dict()` / `from_dict()`: Serialization helpers for model persistence.
  - `normalize(vec)`: Normalizes a sparse vector to unit length ($L_2$ norm).
  - `cosine(a, b)`: Computes cosine similarity between two normalized sparse vectors via the dot product of overlapping terms.

#### `patchdiff/labels.py`
- **Purpose:** Dataset creation, weak supervision heuristics, and gold-standard ground truth loading.
- **Key Components:**
  - `PATCH_TITLE` & `NOT_PATCH_TITLE`: Heuristic regex patterns used for weak labeling. Positive patterns match words like `patch`, `release notes`, `hotfix`, and `update`. Negative patterns reject titles mentioning `store`, `sale`, `bans`, `esports`, `tournament`, and `battle pass`.
  - `weak_label(post)`: Returns `"patch_notes"` if the title matches positive heuristics and does not match negative ones; otherwise returns `"other"`.
  - `load_gold(path)`: Loads hand-annotated post labels from `data/labels/gold_posts.csv`.
  - `make_gold_candidates(posts, per_game=40, seed=470)`: Samples a balanced set of posts (half positive, half negative by title) across all games to produce `data/labels/gold_candidates.csv` for human annotation.

#### `patchdiff/bm25.py`
- **Purpose:** Full-text information retrieval engine implementing the Okapi BM25 ranking algorithm.
- **Key Components:**
  - `BM25(k1=1.5, b=0.75)`:
    - `fit(records)`: Builds in-memory document statistics: token frequencies (`tf`), document lengths (`lens`), document frequencies (`df`), and average length (`avg_len`).
    - `idf(word)`: Calculates Robertson-Spärck Jones IDF: $\log\left(1 + \frac{N - \text{df} + 0.5}{\text{df} + 0.5}\right)$.
    - `score(query_tokens, i)`: Computes the BM25 score of document $i$ with length normalization:
      $$\text{Score} = \sum_{w \in Q} \text{idf}(w) \cdot \frac{\text{tf}(w, D) \cdot (k_1 + 1)}{\text{tf}(w, D) + k_1 \cdot \left(1 - b + b \cdot \frac{|D|}{\text{avg\_len}}\right)}$$
    - `search(query, k=10)`: Tokenizes query and returns top-$k$ ranked results.
  - `load_records(db)`: Helper to load rows from SQLite.
  - `main()`: Command-line search interface for querying the database directly.

#### `patchdiff/records.py`
- **Purpose:** Core extraction pipeline converting raw patch post text into atomic records stored in SQLite.
- **Key Components:**
  - `SCHEMA`: Defines the SQLite table `records` (see schema section below).
  - `segment(raw)`: Parses raw post markup into hierarchical items `(section, depth, parent, text)` using tag stack tracking.
  - `make_records(post)`: Converts segmented items into candidate dictionary records, generating a SHA-1 `record_id`, formatting dates, and resolving versions.
  - `save(conn, r, o)`: Validates LLM output against the raw text. Verifies `item`, `old_value`, and `new_value` presence, applies regex override (`FROM_TO`), computes canonical item names, sets validation flags, and updates the record in SQLite.
  - `extract(conn, llm, n=20)`: Batches unextracted records, issues structured prompts to the LLM, parses the returned JSON array, and calls `save()`.
  - `main()`: CLI workflow to filter posts using the classifier, segment bullet points, insert raw records, and trigger LLM extraction.

#### `patchdiff/evaluate.py`
- **Purpose:** Training and evaluation harness for the classification models.
- **Key Components:**
  - `split(posts, labels, dev_frac=0.15, test_frac=0.15, seed=470)`: Stratified train/dev/test split preserving class ratios.
  - `score(gold, pred)`: Calculates Precision, Recall, F1 score, Accuracy, True Positives (TP), False Positives (FP), False Negatives (FN), and True Negatives (TN) for the `patch_notes` class.
  - `main()`:
    - Trains and tunes `KeywordClassifier`, `NaiveBayesClassifier`, `RocchioClassifier`, and `KnnClassifier` on the training set.
    - Tunes hyperparameters (keyword hit thresholds, k-values) on the dev set.
    - Evaluates final models on the held-out test set and the hand-labeled gold dataset.
    - Serializes the best-performing model on the dev set to `models/best.json`.

---

### `patchdiff/classifiers/` Classifier Suite

#### `patchdiff/classifiers/__init__.py`
- **Purpose:** Exposes uniform interfaces for all models and provides serialization helpers:
  - `save_model(model, path)`: Writes model parameters and vocabulary to JSON.
  - `load_model(path)`: Reconstructs the appropriate model instance from JSON.

#### `patchdiff/classifiers/baseline.py` (`KeywordClassifier`)
- **Purpose:** Rule-based baseline classifier.
- **Mechanism:** Inspects tokens in the post body against a curated list of patch keywords (`fixed`, `bug`, `crash`, `nerf`, `buff`, `cooldown`, etc.). Predicts `patch_notes` if hits exceed `min_hits` (default: 5).

#### `patchdiff/classifiers/naive_bayes.py` (`NaiveBayesClassifier`)
- **Purpose:** Multinomial Naive Bayes text classifier with Laplace smoothing.
- **Mechanism:**
  - Computes class priors: $\log P(c) = \log(N_c / N)$.
  - Calculates word likelihoods with add-1 smoothing:
    $$\log P(w \mid c) = \log\left(\frac{\text{count}(w, c) + 1}{\sum_{w'} \text{count}(w', c) + |V|}\right)$$
  - Operates entirely in log-space to prevent numerical underflow.
  - `predict_proba(post)`: Softmax transformation of log scores into calibrated class probabilities.

#### `patchdiff/classifiers/rocchio.py` (`RocchioClassifier`)
- **Purpose:** Nearest-centroid classifier in vector space.
- **Mechanism:**
  - Converts training posts into normalized TF-IDF vectors using `TfidfVectorizer`.
  - Computes the mean centroid vector for each class.
  - Classifies new posts by measuring Euclidean distance to each centroid (simplified via dot product).

#### `patchdiff/classifiers/knn.py` (`KnnClassifier`)
- **Purpose:** k-Nearest Neighbors classifier based on cosine similarity.
- **Mechanism:**
  - Stores all training post TF-IDF vectors in memory.
  - For a query post, calculates cosine similarity against every stored vector.
  - Selects the top $k$ nearest neighbors and performs majority voting (with cumulative similarity tie-breaking).

---

### `app/` Web Application & User Interface

#### `app/server.py`
- **Purpose:** Flask web server providing the HTML user interface and REST API endpoints.
- **Key Endpoints:**
  - `GET /`: Renders the single-page application template `index.html`.
  - `GET /api/stats`: Returns database statistics (total records, unique posts, date ranges, and breakdown per game).
  - `GET /api/search`: Core search router. Accepts query `q`, `game`, `type`, `from`, `to`, and `k`:
    - **Intent Routing:** If query contains aggregate words (`how many`, `history`, `timeline`, `which`), routes to `timeline_for()` or `leaderboard()`.
    - **Synonym Expansion:** Expands player terms via `EXPANSIONS` dictionary (`nerf` $\rightarrow$ `reduced, decreased, lowered`).
    - **BM25 Search & Filtering:** Scores documents, applies game/type/year filters, and returns paginated result cards.
  - `GET /api/timeline`: Returns the complete chronological history of changes for a specific item.

#### `app/templates/index.html`
- **Purpose:** Clean, modern, accessible semantic HTML layout.
- **Structure:**
  - Header with wordmark branding.
  - Full-width search bar with clear button and autofocus.
  - Left rail with filters: Game selector dropdown, Year range numeric inputs (`from`/`to`), Change type pill buttons (`Buff`, `Nerf`, `Bug Fix`, `New Content`), and Suggested query links.
  - Main sheet container rendering either the landing page specimen, search results, item timelines, or leaderboard tables.

#### `app/static/app.js`
- **Purpose:** Client-side user interface controller.
- **Key Features:**
  - Asynchronous querying via `fetch()` to `/api/search` and `/api/timeline`.
  - Real-time search term highlighting using regex word-boundary replacement.
  - Dynamic rendering of change cards, value transitions (`old_value → new_value`), breadcrumb trails (`section > parent`), and validation warning badges.
  - Interactive item tags enabling one-click drilldown into an item's complete balance history.
  - URL synchronization using `history.replaceState` so search filters, queries, and views can be shared or refreshed.

#### `app/static/style.css`
- **Purpose:** Bespoke CSS stylesheet designed around a technical changelog/ledger theme.
- **Key Features:**
  - Full dark mode and light mode theming via CSS custom properties (`--paper`, `--sheet`, `--ink`, `--buff`, `--nerf`).
  - Strict typographic hierarchy using Google Fonts (*Big Shoulders Display* and *Public Sans*).
  - Responsive flexbox and grid layouts supporting desktop and mobile viewports.

---

### `lambda_ingest/` Serverless Cloud Ingestion

#### `lambda_ingest/__init__.py`
- **Purpose:** Marks `lambda_ingest` as a Python package.

#### `lambda_ingest/handler.py`
- **Purpose:** Scheduled ingestion worker designed for deployment as an AWS Lambda function or cron job.
- **Mechanism:**
  - Loads the serialized Naive Bayes classifier (`models/best.json`) into container memory.
  - Queries Steam for news published within the last $N$ days (default: 7 days).
  - Runs model inference on each post body to distinguish real patch notes from general marketing announcements.
  - Returns identified patch notes ready for downstream bullet segmentation and LLM extraction.
  - Includes CLI mode (`--dry-run`, `--appid`, `--days`) for local testing.

---

### `models/` Trained Classifier Artifacts

#### `models/best.json`
- **Purpose:** Serialized production classification model generated by `patchdiff.evaluate`.
- **Contents:** Contains the trained `NaiveBayesClassifier` state:
  - Class labels (`"patch_notes"`, `"other"`).
  - Document counts per class ($N_{\text{patch}} = 733$, $N_{\text{other}} = 1922$).
  - Per-class vocabulary word counts and overall vocabulary index.

---

### `data/` Data Storage & Corpus

#### `data/patchdiff.db`
- **Purpose:** SQLite relational database containing parsed, extracted, and validated patch note records.
- **Included Dataset:** Pre-populated sample of extracted records from Counter-Strike 2 and Dota 2 ready for immediate local testing.

#### `data/labels/gold_posts.csv`
- **Purpose:** 200 hand-verified, ground-truth labeled Steam posts across all 5 games used as the benchmark test set for classifier evaluation.
- **Fields:** `gid`, `game`, `title`, `url`, `snippet`, `label` (`patch_notes` or `other`).

#### `data/labels/gold_candidates.csv`
- **Purpose:** Stratified sample of posts generated by `patchdiff.labels` to facilitate human labeling.

#### `data/<appid>_<game>/`
- **Purpose:** Raw post archives per game:
  - `posts.jsonl`: Line-delimited JSON file where each line stores a full Steam post record (`gid`, `title`, `url`, `author`, `date`, `date_iso`, `contents`, `tags`, `fetched_at`).
  - `raw/page_<timestamp>_<index>.json`: Exact raw API JSON responses preserved for auditing and replay.

---

### `tests/` Test Suite

#### `tests/__init__.py`
- **Purpose:** Marks `tests` as a Python package.

#### `tests/test_classifiers.py`
- **Purpose:** Automated unit tests executed via `unittest` or `pytest`.
- **Test Cases:**
  - `PreprocessTest`: Verifies removal of BBCode tags, images, Steam asset URLs, HTML entity unescaping, and token retention of version numbers and percentages.
  - `VectorizeTest`: Verifies TF-IDF calculation and ensures cosine self-similarity equals 1.0 while orthogonal documents yield 0.0.
  - `ClassifierTest`: Trains and evaluates all four classifiers (`Keyword`, `NaiveBayes`, `Rocchio`, `Knn`) on synthetic test data; validates JSON serialization and probability outputs.
  - `WeakLabelTest`: Verifies that title heuristic rules correctly label patches and filter out marketing announcements.

---

## Database Schema (`records`)

Extracted patch items are stored in the `records` table in `data/patchdiff.db`:

| Column | Type | Description |
|---|---|---|
| `record_id` | TEXT (PK) | 16-character SHA-1 hash of `gid + index + full_text` |
| `appid` | TEXT | Steam Application ID (e.g. `730`) |
| `game` | TEXT | Slugified game name (e.g. `counter-strike-2`) |
| `gid` | TEXT | Steam announcement unique Global ID |
| `url` | TEXT | Direct link to original Steam community announcement |
| `date` | TEXT | ISO-8601 release date (`YYYY-MM-DD`) |
| `post_title` | TEXT | Original announcement title |
| `version` | TEXT | Parsed game patch version (e.g. `7.36a`, if present) |
| `section` | TEXT | Top-level header under which bullet appeared |
| `parent` | TEXT | Hierarchical parent context chain (e.g. `Abaddon > Mist Coil`) |
| `text` | TEXT | Raw bullet text |
| `full_text` | TEXT | Combined context string (`Parent: Text`) |
| `item` | TEXT | Entity modified (e.g. `AUG`, `Smoke Grenade`, `Pudge`) |
| `item_canon` | TEXT | Lowercased, alphanumeric normalized item name |
| `stat` | TEXT | Modified stat (e.g. `damage`, `cooldown`, `blast radius`) |
| `change_type` | TEXT | Categorization: `buff`, `nerf`, `bug_fix`, `new_content`, `other` |
| `old_value` | TEXT | Numeric or textual value prior to patch |
| `new_value` | TEXT | Numeric or textual value after patch |
| `validated` | INTEGER | `1` if all checks passed; `0` if discrepancies were flagged |
| `flags` | TEXT | Comma-delimited validation warning flags |
| `extracted` | INTEGER | `1` if processed by extraction pipeline; `0` if pending |

### Validation Flags
- `item_not_in_text`: The LLM extracted an item name that does not appear in the bullet text.
- `old_value_not_in_text` / `new_value_not_in_text`: Extracted values do not match numbers or text in the source post.
- `bad_change_type`: The LLM returned an invalid category string.
- `regex_override`: The deterministic regex (`from X to Y`) contradicted the LLM and took precedence.

---

## Machine Learning & Classifier Benchmarks

Steam developer announcements frequently contain non-patch news. PatchDiff trains classifiers solely on post body text (`contents`) to separate patch notes from news.

### Benchmark on 200 Hand-Labeled Gold Posts

| Classifier Model | Precision | Recall | F1 Score | Accuracy |
|---|---|---|---|---|
| **Keyword Baseline** | 0.764 | 0.756 | 0.760 | 0.785 |
| **Multinomial Naive Bayes** | **0.851** | **0.889** | **0.870** | **0.880** |
| **Rocchio Centroid** | 0.822 | 0.822 | 0.822 | 0.840 |
| **k-Nearest Neighbors (k=3)** | 0.743 | 0.867 | 0.800 | 0.805 |

*The winning model (`NaiveBayesClassifier`) is saved to `models/best.json` and used across the ingestion and record generation pipelines.*

---

## Installation & Setup

### Prerequisites
- Python 3.10 or higher
- Git

### 1. Clone & Set Up Virtual Environment

```bash
git clone https://github.com/your-username/PatchDiff.git
cd PatchDiff

python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure Environment Variables (Optional for Extraction)

If you plan to run LLM-powered extraction to build or expand the database:

Create a `.env` file in the project root:
```env
OPENAI_API_KEY=your-api-key-here
OPENAI_BASE_URL=https://openrouter.ai/api/v1
LLM_MODEL=openai/gpt-oss-120b
```

*(Note: Running the search UI does not require an API key; it uses the bundled `data/patchdiff.db` database.)*

### 3. Launch the Web Application

```bash
python -m app.server --db data/demo.db
```

Open [http://localhost:5000](http://localhost:5000) in your browser.

- Custom port: `python -m app.server --port 8080`
- Custom database: `python -m app.server --db data/my_custom.db`

---

## CLI Usage & Developer Workflows

### Execute Test Suite
```bash
python -m unittest discover tests
```

### Scrape Steam News
Fetch developer announcements for default games or specific App IDs:
```bash
# Scrape default 5 games
python scrape_steam_news.py

# Scrape specific App IDs with custom rate limit
python scrape_steam_news.py --games 730 570 --max-rps 2.0 --workers 2
```

### Train & Evaluate Classifiers
Retrain models on scraped posts and evaluate against gold labels:
```bash
python -m patchdiff.evaluate
```

### Generate Extraction Candidates & Build Database
Extract structured changes from posts into SQLite:
```bash
# Extract newest post per game into test database
python -m patchdiff.records --per-game 1 --db data/test.db

# Extract without LLM (segment bullets only)
python -m patchdiff.records --no-llm --db data/test.db
```

### Command-Line BM25 Search
Query the indexed patch database directly from your terminal:
```bash
python -m patchdiff.bm25 "aug recoil nerf"
python -m patchdiff.bm25 "c4 blast radius" --k 5
```

### Test AWS Lambda Ingestion Locally
Simulate a scheduled weekly cloud ingestion run:
```bash
python -m lambda_ingest.handler --days 7 --dry-run
```
