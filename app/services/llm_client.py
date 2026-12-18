"""LLM and embedding clients for MatchEngine (Google Gemini + deterministic local mock)."""

from abc import ABC, abstractmethod
import hashlib
import re
from typing import Literal

from google import genai
from google.genai import types
import numpy as np
from pydantic import BaseModel, Field

from app.config import Settings
from app.schemas import InvestorProfile, MetadataFit, StartupMatchRequest


class MatchExplanationItem(BaseModel):
    """Single investor 2-line explanation returned by LLM."""

    investor_id: str
    explanation: str


class BatchedMatchExplanations(BaseModel):
    """Structured batch of 2-line investor fit explanations."""

    items: list[MatchExplanationItem] = Field(default_factory=list)


class BaseLLMClient(ABC):
    """Interface for investor/startup embeddings and match explanations."""

    mode: Literal["gemini", "mock"]

    @abstractmethod
    def embed_texts(self, texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT") -> np.ndarray:
        """Generate float32 embeddings for a list of strings."""

    @abstractmethod
    def explain_matches(
        self,
        startup: StartupMatchRequest,
        candidates: list[tuple[InvestorProfile, float, int, MetadataFit]],
    ) -> dict[str, str]:
        """Return a concise 2-line explanation per investor_id."""


class GeminiLLMClient(BaseLLMClient):
    """Google Gemini client using google-genai SDK."""

    mode: Literal["gemini", "mock"] = "gemini"

    def __init__(self, settings: Settings) -> None:
        if not settings.gemini_api_key.strip():
            raise ValueError("GEMINI_API_KEY is required when running in gemini mode.")
        self._client = genai.Client(api_key=settings.gemini_api_key.strip())
        self._model = settings.gemini_model
        self._embedding_model = settings.gemini_embedding_model

    def embed_texts(self, texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT") -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        response = self._client.models.embed_content(
            model=self._embedding_model,
            contents=texts,
            config=types.EmbedContentConfig(task_type=task_type),
        )
        return np.asarray([e.values for e in response.embeddings], dtype=np.float32)

    def explain_matches(
        self,
        startup: StartupMatchRequest,
        candidates: list[tuple[InvestorProfile, float, int, MetadataFit]],
    ) -> dict[str, str]:
        if not candidates:
            return {}

        candidate_lines = "\n".join(
            f"- investor_id={inv.investor_id} | name={inv.name} | match_score={score}/100 | "
            f"semantic_sim={sim:.2f} | stage_match={fit.stage_match} | sector_match={fit.sector_match} | "
            f"check_match={fit.check_size_match} | thesis={inv.thesis}"
            for inv, sim, score, fit in candidates
        )
        prompt = f"""You are an AI investment analyst at Venture Launcher.
For each candidate investor below, write a concise 2-line explanation of why they match (or partially mismatch) the startup.

Rules:
- Line 1: Explain the specific thesis/sector/traction alignment.
- Line 2: Note stage/check-size/geography fit or any key caveat.
- Keep each explanation under 45 words total.

STARTUP PROFILE:
- Name: {startup.startup_name}
- Sector: {startup.sector}
- Stage: {startup.stage}
- Funding Ask: ${startup.funding_ask_usd:,}
- Geography: {startup.geography}
- Traction: {startup.traction_summary or 'Not specified'}
- Pitch Summary: {startup.pitch_summary}

CANDIDATE INVESTORS:
{candidate_lines}
"""
        response = self._client.models.generate_content(
            model=self._model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.2,
                response_mime_type="application/json",
                response_schema=BatchedMatchExplanations,
            ),
        )
        parsed = BatchedMatchExplanations.model_validate_json(response.text)
        return {item.investor_id: item.explanation for item in parsed.items}


_TOKEN_RE = re.compile(r"[a-z0-9]+")

_DOMAIN_BUCKETS: dict[str, list[str]] = {
    "agritech": ["agri", "agritech", "farm", "farmer", "fpo", "mandi", "cold", "harvest", "crop", "rural"],
    "fintech": ["fintech", "upi", "credit", "payment", "invoice", "lending", "gst", "nbfc", "treasury", "banking"],
    "healthtech": ["health", "healthtech", "medtech", "clinical", "hospital", "diagnostic", "patient", "care"],
    "ai_saas": ["ai", "ml", "llm", "saas", "copilot", "workflow", "automation", "developer", "enterprise", "vision"],
    "manufacturing": ["manufacturing", "industrial", "iot", "supply", "logistics", "robotics", "textile", "factory"],
    "climate": ["climate", "climatetech", "cleantech", "energy", "sustainable", "spoilage", "waste"],
    "tier2_bharat": ["bharat", "tier", "rajasthan", "regional", "msme", "smb", "smallholder"],
}


class MockLLMClient(BaseLLMClient):
    """Deterministic offline embeddings and 2-line match explanation generator."""

    mode: Literal["gemini", "mock"] = "mock"

    def __init__(self, dim: int = 384) -> None:
        self._dim = dim

    def _embed_single(self, text: str) -> np.ndarray:
        vec = np.zeros(self._dim, dtype=np.float32)
        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            vec[0] = 1.0
            return vec

        for bucket_idx, keywords in enumerate(_DOMAIN_BUCKETS.values()):
            hits = sum(1 for tok in tokens if tok in keywords)
            if hits:
                vec[bucket_idx] += 2.5 * np.log1p(hits)

        offset = 24
        span = self._dim - offset
        features = list(tokens) + [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]
        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(digest, "little")
            idx = offset + (val % span)
            sign = 1.0 if ((val >> 32) & 1) == 0 else -1.0
            vec[idx] += sign * (1.5 if "_" in feat else 1.0)

        norm = float(np.linalg.norm(vec))
        return (vec / norm).astype(np.float32) if norm > 0 else vec

    def embed_texts(self, texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT") -> np.ndarray:
        if not texts:
            return np.empty((0, self._dim), dtype=np.float32)
        return np.vstack([self._embed_single(t) for t in texts]).astype(np.float32)

    def explain_matches(
        self,
        startup: StartupMatchRequest,
        candidates: list[tuple[InvestorProfile, float, int, MetadataFit]],
    ) -> dict[str, str]:
        out: dict[str, str] = {}
        for inv, sim, _, fit in candidates:
            line1 = (
                f"Strong thesis overlap ({round(sim * 100)}% semantic match) with {inv.name}'s focus on "
                f"{', '.join(inv.sectors[:3])}."
            )
            gaps = []
            if not fit.stage_match:
                gaps.append(f"stage ({startup.stage} vs {', '.join(inv.stages)})")
            if not fit.check_size_match:
                gaps.append(f"check size (${startup.funding_ask_usd:,} vs ${inv.min_check_usd:,}-${inv.max_check_usd:,})")
            if not gaps:
                line2 = (
                    f"Fits {startup.stage} stage and ${startup.funding_ask_usd:,} ask within their "
                    f"${inv.min_check_usd:,}-${inv.max_check_usd:,} check range."
                )
            else:
                line2 = f"Note metadata gap on {' and '.join(gaps)}; verify mandate flexibility before outreach."
            out[inv.investor_id] = f"{line1}\n{line2}"
        return out


def build_llm_client(settings: Settings, force_mode: Literal["gemini", "mock"] | None = None) -> BaseLLMClient:
    """Instantiate the configured LLM client."""
    mode = force_mode or settings.resolved_mode
    if mode == "gemini":
        return GeminiLLMClient(settings)
    return MockLLMClient(dim=settings.mock_embedding_dim)
