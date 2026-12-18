"""Hybrid semantic + metadata investor matching service."""

import json
from pathlib import Path

from app.config import Settings
from app.schemas import (
    InvestorMatchResult,
    InvestorProfile,
    MatchResponse,
    MetadataFit,
    StartupMatchRequest,
)
from app.services.llm_client import BaseLLMClient, build_llm_client
from app.services.vector_store import InvestorVectorStore


def ensure_seeded_index(settings: Settings, store: InvestorVectorStore) -> BaseLLMClient:
    """Ensure the FAISS investor index exists and matches active embedding mode."""
    target_mode = settings.resolved_mode
    meta = store.get_meta()
    if store.is_initialized() and meta.get("mode") == target_mode:
        return build_llm_client(settings, force_mode=target_mode)

    llm_client = build_llm_client(settings, force_mode=target_mode)
    if store.is_initialized():
        investors = store.list_investors()
    else:
        sample_path = Path(settings.sample_investors_path)
        if not sample_path.exists():
            raise FileNotFoundError(f"Sample investors file not found: {sample_path}")
        raw = json.loads(sample_path.read_text(encoding="utf-8"))
        investors = [InvestorProfile.model_validate(item) for item in raw]

    store.rebuild_index(investors, llm_client)
    return llm_client


def _evaluate_metadata_fit(startup: StartupMatchRequest, inv: InvestorProfile) -> MetadataFit:
    stage_norm = startup.stage.strip().lower()
    sector_norm = startup.sector.strip().lower()
    geo_norm = startup.geography.strip().lower()

    stage_match = any(s.strip().lower() == stage_norm for s in inv.stages)
    sector_match = any(
        sector_norm in s.strip().lower() or s.strip().lower() in sector_norm
        for s in inv.sectors
    )
    check_size_match = inv.min_check_usd <= startup.funding_ask_usd <= inv.max_check_usd
    geography_match = any(
        geo_norm in g.strip().lower() or g.strip().lower() in geo_norm or g.strip().lower() == "global"
        for g in inv.geographies
    )
    return MetadataFit(
        stage_match=stage_match,
        sector_match=sector_match,
        check_size_match=check_size_match,
        geography_match=geography_match,
    )


def _compute_hybrid_score(sim: float, fit: MetadataFit, sims_min: float, sims_max: float) -> int:
    """Combine normalized semantic similarity (55%) with metadata alignment (45%)."""
    if sims_max > sims_min:
        norm_sim = (sim - sims_min) / (sims_max - sims_min)
        semantic_pts = 55.0 * (0.35 + 0.65 * norm_sim)
    else:
        semantic_pts = 55.0 * max(0.4, sim)

    meta_pts = (
        (15.0 if fit.sector_match else 0.0)
        + (13.0 if fit.stage_match else 0.0)
        + (12.0 if fit.check_size_match else 0.0)
        + (5.0 if fit.geography_match else 0.0)
    )
    return int(round(max(0.0, min(100.0, semantic_pts + meta_pts))))


def match_startup_to_investors(
    startup: StartupMatchRequest,
    settings: Settings,
    store: InvestorVectorStore,
) -> MatchResponse:
    """Rank investors using FAISS thesis similarity, metadata filters, and 2-line LLM explanations."""
    llm_client = ensure_seeded_index(settings, store)

    startup_text = (
        f"{startup.startup_name} | Sector: {startup.sector} | Stage: {startup.stage} | "
        f"Geography: {startup.geography} | Traction: {startup.traction_summary} | "
        f"Pitch: {startup.pitch_summary}"
    )
    query_vec = llm_client.embed_texts([startup_text], task_type="RETRIEVAL_QUERY")
    raw_matches = store.search_all(query_vec)

    if not raw_matches:
        return MatchResponse(
            startup_name=startup.startup_name,
            mode=llm_client.mode,
            total_investors_evaluated=0,
            matches=[],
        )

    sims = [sim for _, sim in raw_matches]
    sims_min, sims_max = min(sims), max(sims)

    scored: list[tuple[InvestorProfile, float, int, MetadataFit]] = []
    for inv, sim in raw_matches:
        fit = _evaluate_metadata_fit(startup, inv)
        if startup.strict_stage_filter and not fit.stage_match:
            continue
        if startup.strict_check_filter and not fit.check_size_match:
            continue
        if startup.strict_sector_filter and not fit.sector_match:
            continue
        hybrid = _compute_hybrid_score(sim, fit, sims_min, sims_max)
        scored.append((inv, sim, hybrid, fit))

    scored.sort(key=lambda item: (-item[2], -item[1], item[0].name))
    top_candidates = scored[: startup.top_k]

    explanations = llm_client.explain_matches(startup, top_candidates)

    results = [
        InvestorMatchResult(
            rank=idx,
            investor_id=inv.investor_id,
            name=inv.name,
            firm_type=inv.firm_type,
            match_score=score,
            semantic_similarity=sim,
            metadata_fit=fit,
            explanation=explanations.get(
                inv.investor_id,
                f"Matches {inv.name}'s {', '.join(inv.sectors[:2])} thesis.",
            ),
            stages=inv.stages,
            sectors=inv.sectors,
            min_check_usd=inv.min_check_usd,
            max_check_usd=inv.max_check_usd,
            thesis=inv.thesis,
        )
        for idx, (inv, sim, score, fit) in enumerate(top_candidates, start=1)
    ]

    return MatchResponse(
        startup_name=startup.startup_name,
        mode=llm_client.mode,
        total_investors_evaluated=len(raw_matches),
        matches=results,
    )
