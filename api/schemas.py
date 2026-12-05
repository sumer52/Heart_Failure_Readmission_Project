"""Strict request/response contracts for research-only inference."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt

NonNegativeInt = Annotated[StrictInt, Field(ge=0)]


class PatientFeatures(BaseModel):
    """Only the approved provisional model inputs; no identifier fields."""

    model_config = ConfigDict(extra="forbid", strict=True)

    Age: NonNegativeInt | None = Field(..., description="Age value; source unit/definition unverified.")
    Gender: Literal["Female", "Male"] | None = Field(..., description="Encoded category from the supplied data.")
    Previous_HF_Admissions: NonNegativeInt | None = Field(..., description="Count; source definition unverified.")
    Previous_Hospital_Admissions: NonNegativeInt | None = Field(..., description="Count; source definition unverified.")


class BatchPredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    records: list[PatientFeatures] = Field(min_length=1, max_length=500)


class PredictionExplanation(BaseModel):
    method: str
    items: list[dict[str, float | str]]
    limitations: str


class PredictionResult(BaseModel):
    probability: float = Field(ge=0.0, le=1.0)
    risk_category: str
    threshold: float = Field(ge=0.0, le=1.0)
    research_flag: bool
    model_name: str
    model_version: str
    warnings: list[str]
    uncertainty_note: str
    explanation: PredictionExplanation | None = None


class SinglePredictionResponse(BaseModel):
    disclaimer: str
    prediction: PredictionResult


class BatchPredictionResponse(BaseModel):
    disclaimer: str
    predictions: list[PredictionResult]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_version: str | None
    disclaimer: str
