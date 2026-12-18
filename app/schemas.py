"""Pydantic schemas for MatchEngine API requests and responses."""

from typing import Literal

from pydantic import BaseModel, Field


class InvestorProfile(BaseModel):
    """Investor thesis and metadata record indexed in FAISS."""

    investor_id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    firm_type: str = "Venture Capital"
    stages: list[str] = Field(default_factory=list)
    sectors: list[str] = Field(default_factory=list)
    min_check_usd: int = Field(default=50000, ge=0)
    max_check_usd: int = Field(default=5000000, ge=0)
    geographies: list[str] = Field(default_factory=lambda: ["India"])
    thesis: str = Field(..., min_length=10)


class StartupMatchRequest(BaseModel):
    """Startup profile and optional metadata filter settings for investor matching."""

    startup_name: str = Field(..., min_length=1, examples=["AgroGrid"])
    sector: str = Field(..., min_length=1, examples=["AgriTech"])
    stage: str = Field(..., min_length=1, examples=["Seed"])
    funding_ask_usd: int = Field(..., ge=10000, examples=[750000])
    geography: str = Field(default="India", examples=["India"])
    traction_summary: str = Field(
        default="",
        examples=["$18K MRR across 42 FPOs, 22% MoM growth, 11.4x LTV:CAC."],
    )
    pitch_summary: str = Field(
        ...,
        min_length=10,
        examples=[
            "AI vision farm-gate grading and dynamic cold-chain routing platform connecting "
            "smallholder FPOs in Rajasthan to institutional food processors with T+1 payouts."
        ],
    )
    top_k: int = Field(default=5, ge=1, le=20)
    strict_stage_filter: bool = Field(
        default=False,
        description="If true, only return investors whose target stages include the startup stage",
    )
    strict_check_filter: bool = Field(
        default=False,
        description="If true, only return investors whose check size covers funding_ask_usd",
    )
    strict_sector_filter: bool = Field(
        default=False,
        description="If true, only return investors whose sectors include the startup sector",
    )


class MetadataFit(BaseModel):
    """Structured breakdown of metadata alignment between startup and investor."""

    stage_match: bool
    sector_match: bool
    check_size_match: bool
    geography_match: bool


class InvestorMatchResult(BaseModel):
    """Ranked investor match with hybrid score and concise 2-line LLM explanation."""

    rank: int = Field(..., ge=1)
    investor_id: str
    name: str
    firm_type: str
    match_score: int = Field(..., ge=0, le=100)
    semantic_similarity: float = Field(..., ge=0.0, le=1.0)
    metadata_fit: MetadataFit
    explanation: str = Field(..., description="Concise 2-line LLM explanation of investor fit")
    stages: list[str]
    sectors: list[str]
    min_check_usd: int
    max_check_usd: int
    thesis: str


class MatchResponse(BaseModel):
    """Ranked investor matchmaker response."""

    startup_name: str
    mode: Literal["gemini", "mock"]
    total_investors_evaluated: int
    matches: list[InvestorMatchResult]


class InvestorListResponse(BaseModel):
    """List of investors currently indexed in FAISS."""

    count: int
    investors: list[InvestorProfile]


class HealthResponse(BaseModel):
    """API health and active mode status."""

    status: Literal["ok"]
    app_name: str
    version: str
    mode: Literal["gemini", "mock"]
    llm_model: str
    embedding_model: str
    indexed_investors: int
