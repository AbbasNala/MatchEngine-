# MatchEngine — Startup–Investor Semantic Matchmaker

> **Hybrid AI matchmaking engine:** Indexes investor theses in **FAISS**, combines semantic vector similarity with structured metadata filtering (`stage`, `sector`, `check size`, `geography`), and generates concise 2-line **Gemini LLM** fit explanations.

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)
![FAISS](https://img.shields.io/badge/Vector%20DB-FAISS-0467DF)
![Google Gemini](https://img.shields.io/badge/LLM-Google%20Gemini-4285F4?logo=google&logoColor=white)

---

## Why MatchEngine Exists (Meaning & Use Case)

Matching early-stage startups with the right investors is rarely just keyword search. A founder building *"AI vision farm-gate produce grading"* needs investors whose **thesis** covers cold-chain agritech or Bharat supply chains, **and** whose **metadata constraints** (stage, check size, sector, geography) actually fit the round.

**MatchEngine** solves this with a transparent, hybrid **Match Score (0–100)** pipeline:
- **For Startup–Investor Matchmaking Platforms:** Ranks the best-fit VCs, micro-VCs, and angel syndicates for any incoming startup profile and explains *why* each investor matches in 2 concise lines.
- **For Founders Preparing Outreach:** Lets founders filter strictly by stage or check size, inspect metadata alignment (`Sector ✓`, `Stage ✓`, `Check Size ✓`), and add new investor theses dynamically to the vector index.

---

## Tech Stack & Why Each Technology Was Chosen

| Layer | Technology | Role & Why It Is Used in MatchEngine |
| :--- | :--- | :--- |
| **API & Web Server** | **FastAPI** + **Uvicorn** | Exposes typed matching and investor-index endpoints, interactive Swagger UI (`/docs`), and the single-page Web Dashboard (`/`). |
| **Data Validation** | **Pydantic v2** + **pydantic-settings** | Validates startup profiles, investor records, strict filter flags, and structured LLM outputs (`StartupMatchRequest`, `MatchResponse`). |
| **Vector Database** | **FAISS (`IndexFlatIP`)** | Indexes L2-normalized investor thesis embeddings (`data/investor_index/index.faiss`) for fast cosine-similarity retrieval across all investor theses. |
| **Embeddings & LLM** | **Google Gemini (`google-genai`)** | Uses `gemini-embedding-001` to embed startup pitches and investor theses into a shared vector space, and `gemini-3.5-flash` with JSON `response_schema` to generate batched 2-line fit explanations. |
| **Hybrid Scoring** | **Custom Python Ranker** | Combines normalized semantic similarity (`55%` weight) with structured metadata fit (`45%` weight: `15%` sector, `13%` stage, `12%` check size, `5%` geography) and supports strict boolean filters. |
| **Offline Fallback** | **Deterministic Mock Client** | Automatically activates when `GEMINI_API_KEY` is unset (`LLM_MODE=auto`), using domain-concept hashing (384-dim vectors) and rule-based 2-line explanations for zero-key testing. |
| **Testing & Sample Data** | **pytest** + **JSON Seed Dataset** | Includes 12 realistic Indian/global VC & angel profiles (`sample_data/investors.json`) and automated integration tests (`tests/test_matcher_and_api.py`). |

---

## Architecture & Scoring Flow

```text
Startup Profile JSON (sector, stage, funding_ask_usd, geography, traction, pitch_summary)
   │
   ├──► Embeddings (gemini-embedding-001 / 384-d mock) ──► FAISS IndexFlatIP (12+ Investor Theses)
   │                                                               │
   └──► Metadata Filter & Hybrid Scorer ◄──────────────────────────┘
          • 55% Normalized Semantic Thesis Similarity
          • 45% Metadata Fit (Sector 15% + Stage 13% + Check Size 12% + Geo 5%)
          • Optional strict filters (strict_stage_filter, strict_check_filter, strict_sector_filter)
          │
          ▼
     Gemini 3.5 Flash (Batched Structured JSON: 2-line fit explanations)
          │
          ▼
     POST /match  ──► Ranked Investor Match Scores (0–100) + Metadata Badges + Explanations
```

---

## UI Screenshots

### 1. Startup–Investor Matchmaker Overview
Displays the 4-column KPI strip (`Investors Indexed`, `Top Match Score`, `Top Thesis Sim`, `Active Engine`), 1-click startup presets (*AgroGrid*, *LedgerPulse*, *MedSight AI*), strict metadata filter toggles, and the interactive Match Score curve.

![MatchEngine Overview Matchmaker](docs/screenshots/overview-matchmaker.png)

### 2. Indexed Investor Directory (FAISS Vector Store)
Lists all investor theses currently embedded in the local FAISS `IndexFlatIP` store along with target stages, sectors, and check-size ranges.

![MatchEngine Investor Directory](docs/screenshots/investor-directory.jpg)

### 3. Add Investor to FAISS Index
Allows adding new investor profiles and investment theses on the fly, automatically embedding and indexing them for immediate semantic matching.

![MatchEngine Add Investor](docs/screenshots/add-investor.png)

---

## Key Endpoints

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/` | Interactive Web Dashboard with 1-click sample startups (*AgroGrid*, *LedgerPulse*, *MedSight AI*), filter checkboxes, and ranked Match Score cards. |
| `POST` | `/match` | Evaluates a startup profile against all FAISS-indexed investors and returns ranked Match Scores with metadata fit flags and 2-line explanations. |
| `GET` | `/investors` | Lists all indexed investor profiles (auto-seeds 12 sample VCs/angels from `sample_data/investors.json` on first call). |
| `POST` | `/investors` | Adds or updates an investor thesis and rebuilds the persisted FAISS index. |
| `GET` | `/health` | Reports API health, active mode (`gemini` or `mock`), model names, and indexed investor count. |

---

## My Role

**Solo Developer (End-to-End Architecture & Implementation)**
- Designed the hybrid **Match Score** ranking formula combining FAISS cosine similarity with structured metadata alignment (`app/services/matcher.py`).
- Built persistent FAISS thesis indexing and dynamic investor upsert (`app/services/vector_store.py`).
- Implemented batched structured JSON explanation generation via **Google Gemini (`google-genai`)** with deterministic offline `mock` fallback (`app/services/llm_client.py`).
- Built typed **FastAPI** routes (`app/main.py`), interactive single-page Web Dashboard (`app/static/index.html`), 12-investor seed dataset (`sample_data/investors.json`), and `pytest` suite (`tests/`).

---

## Local Setup & Quickstart

```bash
git clone https://github.com/AbbasNala/MatchEngine.git
cd MatchEngine
python -m venv .venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate # macOS/Linux

pip install -r requirements.txt
cp .env.example .env
uvicorn main:app --reload
```

- **Interactive Web Dashboard:** Open **http://127.0.0.1:8000/** to test 1-click sample startups (*AgroGrid*, *LedgerPulse*, *MedSight AI*) or enter a custom startup profile.
- **Swagger API Docs:** Open **http://127.0.0.1:8000/docs**.
- Leave `GEMINI_API_KEY` blank for instant offline `mock` mode, or add your Google AI Studio key (`GEMINI_MODEL=gemini-3.5-flash`) for live Gemini embeddings & explanations.

---

## Sample Match Request & Output

```bash
curl -X POST "http://127.0.0.1:8000/match" \
  -H "Content-Type: application/json" \
  -d '{
    "startup_name": "AgroGrid",
    "sector": "AgriTech",
    "stage": "Seed",
    "funding_ask_usd": 750000,
    "geography": "India",
    "pitch_summary": "AI vision produce grading and cold-chain logistics for FPOs.",
    "top_k": 3
  }'
```

<details>
<summary>Sample JSON Output — Ranked Investor Matches</summary>

```json
{
  "startup_name": "AgroGrid",
  "mode": "mock",
  "total_investors_evaluated": 12,
  "matches": [
    {
      "rank": 1,
      "investor_id": "omnivore-vc",
      "name": "Omnivore",
      "firm_type": "Venture Capital",
      "match_score": 96,
      "semantic_similarity": 0.4215,
      "metadata_fit": {
        "stage_match": true,
        "sector_match": true,
        "check_size_match": true,
        "geography_match": true
      },
      "explanation": "Strong thesis overlap with Omnivore's focus on AgriTech, ClimateTech, Supply Chain.\nFits Seed stage and $750,000 ask within their $250,000-$3,000,000 check range."
    }
  ]
}
```

</details>

---

## Project Structure

```text
MatchEngine/
├── app/
│   ├── config.py                  # Pydantic settings & Gemini/mock mode resolution
│   ├── main.py                    # FastAPI app, Web UI route, and matching endpoints
│   ├── schemas.py                 # Typed startup, investor, and match response schemas
│   ├── static/
│   │   └── index.html             # Single-page Web Dashboard UI
│   └── services/
│       ├── llm_client.py          # Google Gemini (google-genai) + deterministic mock client
│       ├── matcher.py             # Hybrid FAISS similarity + metadata filter scorer
│       └── vector_store.py        # Persistent FAISS IndexFlatIP investor store
├── sample_data/
│   └── investors.json             # 12 seeded VC & angel investor profiles
├── tests/
│   └── test_matcher_and_api.py    # Integration & mocked Gemini tests
├── main.py                        # Root uvicorn entrypoint
├── pyproject.toml                 # Pytest configuration
├── .env.example
└── requirements.txt
```

---

## Running Tests

```bash
pytest -v
```
