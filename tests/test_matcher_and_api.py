"""End-to-end tests for MatchEngine FAISS indexing, hybrid scoring, and FastAPI endpoints."""

from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest

from app.config import Settings, get_settings
from app.main import app
from app.schemas import InvestorProfile, MetadataFit, StartupMatchRequest
from app.services.llm_client import GeminiLLMClient


SAMPLE_INVESTORS = Path(__file__).resolve().parent.parent / "sample_data" / "investors.json"


@pytest.fixture()
def client(tmp_path: Path):
    cfg = Settings(
        llm_mode="mock",
        gemini_api_key="",
        index_dir=tmp_path / "investor_index",
        sample_investors_path=SAMPLE_INVESTORS,
    )
    app.dependency_overrides[get_settings] = lambda: cfg
    with TestClient(app) as tc:
        yield tc
    app.dependency_overrides.clear()


def test_health_ui_and_seeded_investors(client: TestClient) -> None:
    ui = client.get("/")
    assert ui.status_code == 200
    assert "MatchEngine" in ui.text

    health = client.get("/health")
    assert health.status_code == 200
    h = health.json()
    assert h["status"] == "ok"
    assert h["indexed_investors"] == 12

    inv = client.get("/investors")
    assert inv.status_code == 200
    assert inv.json()["count"] == 12


def test_semantic_match_and_strict_filters(client: TestClient) -> None:
    resp = client.post(
        "/match",
        json={
            "startup_name": "AgroGrid",
            "sector": "AgriTech",
            "stage": "Seed",
            "funding_ask_usd": 750000,
            "geography": "India",
            "traction_summary": "$18K MRR across 42 FPOs, 22% MoM growth.",
            "pitch_summary": (
                "AI vision farm-gate produce grading and cold-chain logistics for FPOs "
                "and rural agri-supply chains across Bharat."
            ),
            "top_k": 4,
            "strict_stage_filter": True,
            "strict_check_filter": True,
            "strict_sector_filter": True,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_investors_evaluated"] == 12
    assert len(data["matches"]) >= 1
    top = data["matches"][0]
    assert top["name"] in {"Omnivore", "Bharat Innovation Fund", "Rainmatter by Zerodha"}
    assert top["metadata_fit"]["stage_match"] is True
    assert top["metadata_fit"]["check_size_match"] is True
    assert top["metadata_fit"]["sector_match"] is True
    assert "\n" in top["explanation"]


def test_upsert_new_investor(client: TestClient) -> None:
    add_resp = client.post(
        "/investors",
        json={
            "investor_id": "jaipur-agri-seed",
            "name": "Jaipur Agri Seed Fund",
            "firm_type": "Micro-VC",
            "stages": ["Seed"],
            "sectors": ["AgriTech", "Supply Chain"],
            "min_check_usd": 200000,
            "max_check_usd": 1000000,
            "geographies": ["India", "Rajasthan"],
            "thesis": "Dedicated seed fund for Rajasthan FPO cold-chain and post-harvest agritech.",
        },
    )
    assert add_resp.status_code == 201
    assert add_resp.json()["count"] == 13

    match_resp = client.post(
        "/match",
        json={
            "startup_name": "AgroGrid",
            "sector": "AgriTech",
            "stage": "Seed",
            "funding_ask_usd": 500000,
            "geography": "Rajasthan",
            "pitch_summary": "Post-harvest cold-chain and FPO mandi platform in Rajasthan.",
            "top_k": 3,
        },
    )
    assert match_resp.status_code == 200
    names = [m["name"] for m in match_resp.json()["matches"]]
    assert "Jaipur Agri Seed Fund" in names


def test_gemini_client_explain_matches_mocked(monkeypatch) -> None:
    class FakeModels:
        def embed_content(self, **kwargs):
            return SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0, 0.0])])

        def generate_content(self, **kwargs):
            return SimpleNamespace(
                text=(
                    '{"items": [{"investor_id": "omnivore-vc", '
                    '"explanation": "Strong agritech and cold-chain thesis alignment.\\n'
                    'Fits Seed stage and $750K ask within check range."}]}'
                )
            )

    monkeypatch.setattr("app.services.llm_client.genai.Client", lambda api_key: SimpleNamespace(models=FakeModels()))
    cfg = Settings(llm_mode="gemini", gemini_api_key="test-key")
    client = GeminiLLMClient(cfg)

    startup = StartupMatchRequest(
        startup_name="AgroGrid",
        sector="AgriTech",
        stage="Seed",
        funding_ask_usd=750000,
        pitch_summary="AI cold-chain platform for smallholder FPOs.",
    )
    inv = InvestorProfile(
        investor_id="omnivore-vc",
        name="Omnivore",
        stages=["Seed"],
        sectors=["AgriTech"],
        min_check_usd=250000,
        max_check_usd=3000000,
        thesis="Invests in agritech and cold-chain startups.",
    )
    fit = MetadataFit(stage_match=True, sector_match=True, check_size_match=True, geography_match=True)
    result = client.explain_matches(startup, [(inv, 0.91, 92, fit)])
    assert "omnivore-vc" in result
    assert "agritech" in result["omnivore-vc"].lower()
