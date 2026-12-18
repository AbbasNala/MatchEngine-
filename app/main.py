"""FastAPI application and endpoints for MatchEngine."""

from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from app.config import Settings, get_settings
from app.schemas import (
    HealthResponse,
    InvestorListResponse,
    InvestorProfile,
    MatchResponse,
    StartupMatchRequest,
)
from app.services.matcher import ensure_seeded_index, match_startup_to_investors
from app.services.vector_store import InvestorVectorStore

settings = get_settings()

app = FastAPI(
    title="MatchEngine — Startup–Investor Semantic Matchmaker API",
    description=(
        "Matches startup profiles against investor theses using FAISS vector similarity, "
        "metadata filtering (stage, sector, check size, geography), and concise LLM explanations."
    ),
    version=settings.app_version,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_STATIC_DIR = Path(__file__).resolve().parent / "static"


def get_vector_store(cfg: Annotated[Settings, Depends(get_settings)]) -> InvestorVectorStore:
    """Provide configured FAISS investor vector store."""
    return InvestorVectorStore(cfg.index_dir)


@app.get("/", include_in_schema=False)
def serve_dashboard() -> FileResponse:
    """Serve the interactive MatchEngine web UI."""
    return FileResponse(_STATIC_DIR / "index.html")


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check(
    cfg: Annotated[Settings, Depends(get_settings)],
    store: Annotated[InvestorVectorStore, Depends(get_vector_store)],
) -> HealthResponse:
    """Return service health, active LLM mode, and indexed investor count."""
    if not store.is_initialized():
        try:
            ensure_seeded_index(cfg, store)
        except Exception:
            pass
    return HealthResponse(
        status="ok",
        app_name=cfg.app_name,
        version=cfg.app_version,
        mode=cfg.resolved_mode,
        llm_model=cfg.gemini_model if cfg.resolved_mode == "gemini" else "mock-heuristic-v1",
        embedding_model=(
            cfg.gemini_embedding_model if cfg.resolved_mode == "gemini" else "mock-domain-hash-384d"
        ),
        indexed_investors=len(store.list_investors()),
    )


@app.post("/match", response_model=MatchResponse, tags=["Matchmaking"])
def match_investors(
    payload: StartupMatchRequest,
    cfg: Annotated[Settings, Depends(get_settings)],
    store: Annotated[InvestorVectorStore, Depends(get_vector_store)],
) -> MatchResponse:
    """Compute ranked investor Match Scores with metadata filters and 2-line LLM explanations."""
    try:
        return match_startup_to_investors(startup=payload, settings=cfg, store=store)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Failed to compute investor matches: {exc}",
        ) from exc


@app.get("/investors", response_model=InvestorListResponse, tags=["Investor Index"])
def list_investors(
    cfg: Annotated[Settings, Depends(get_settings)],
    store: Annotated[InvestorVectorStore, Depends(get_vector_store)],
) -> InvestorListResponse:
    """List all investor profiles indexed in FAISS (auto-seeds sample investors on first call)."""
    ensure_seeded_index(cfg, store)
    investors = store.list_investors()
    return InvestorListResponse(count=len(investors), investors=investors)


@app.post(
    "/investors",
    response_model=InvestorListResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Investor Index"],
)
def add_or_update_investor(
    investor: InvestorProfile,
    cfg: Annotated[Settings, Depends(get_settings)],
    store: Annotated[InvestorVectorStore, Depends(get_vector_store)],
) -> InvestorListResponse:
    """Add or update an investor thesis in the FAISS index."""
    try:
        llm_client = ensure_seeded_index(cfg, store)
        updated = store.upsert_investor(investor, llm_client)
        return InvestorListResponse(count=len(updated), investors=updated)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Failed to index investor: {exc}",
        ) from exc
