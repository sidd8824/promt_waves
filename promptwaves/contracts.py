"""Shared request and response contracts for the research desk."""
from datetime import date, datetime
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator

Mode = Literal["replay", "live"]


class Company(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    symbol: str = Field(pattern=r"^[A-Z0-9][A-Z0-9&_.-]{0,23}$")
    name: str = Field(min_length=1, max_length=100)
    sector: str = Field(min_length=1, max_length=60)


class Evidence(BaseModel):
    id: str
    publisher: str
    kind: Literal["filing", "macro", "price", "news", "sentiment"]
    scope: str
    url: str | None = None
    published_at: datetime | None = None
    retrieved_at: datetime
    locator: str
    excerpt: str
    synthetic: bool = False
    freshness: Literal["fresh", "delayed", "stale", "historical", "unknown"] = "unknown"
    facts: dict[str, str] = Field(default_factory=dict)
    verification: Literal["verified", "pending", "quarantined"] = "verified"


class PriceRow(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    session: date
    stock: float = Field(gt=0)
    benchmark: float = Field(gt=0)


class Snapshot(BaseModel):
    id: str
    mode: Mode
    company: Company
    benchmark: str
    as_of: datetime
    prices: list[PriceRow]
    missing_sessions: list[date] = Field(default_factory=list)
    evidence: list[Evidence]
    status: str


class ShockInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    text: str = Field(min_length=1, max_length=2000)
    url: str = Field(default="", max_length=500)
    symbol: str = Field(default="", max_length=24)


class Decision(BaseModel):
    fingerprint: str
    status: Literal["verified", "pending", "quarantined"]
    reason: str
    evidence: list[Evidence] = Field(default_factory=list)


class Forecast(BaseModel, frozen=True):
    id: str
    parent_id: str | None = None
    symbol: str
    benchmark: str
    issued_at: datetime
    start_session: date | None = None
    end_convention: str = "20th trading session after the start close"
    horizon: int = 20
    forecast_mode: Mode | None = None
    max_gap_days: int = 7
    start_after_issue: bool = False
    event: str = "Stock close-to-close return exceeds benchmark return"
    return_basis: str = "Comparable close-to-close returns"
    snapshot_id: str
    method: str
    probability: float | None = Field(default=None, ge=0, le=1)
    evidence_ids: tuple[str, ...] = ()
    rationale: str


class Brief(BaseModel):
    role: str
    claim: str
    evidence_ids: list[str]
    uncertainty: str
    change_condition: str
    rebuttal: str


class Analysis(BaseModel):
    forecast: Forecast
    thesis: str
    risk: str
    briefs: list[Brief]
    evaluation: dict = Field(default_factory=dict)
    model_status: str


class RiskLimits(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    starting_cash: float = Field(default=100000, gt=0)
    position_cap: float = Field(default=.25, gt=0, le=1)
    sector_cap: float = Field(default=.40, gt=0, le=1)
    drawdown_trigger: float = Field(default=.10, gt=0, le=1)
    cash_floor: float = Field(default=.65, ge=0, le=1)
    sizing_probability_floor: float = Field(default=.50, ge=0, le=1)
    sizing_scale: float = Field(default=2, ge=0, le=100)


class ForecastPolicy(BaseModel):
    """Deployment-configured parameters for price history and policy scenarios."""
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")
    horizon: int = Field(default=20, ge=1, le=250)
    max_gap_days: int = Field(default=7, ge=1, le=60)
    minimum_training_windows: int = Field(default=2, ge=1, le=100)
    policy_max_age_days: int = Field(default=7, ge=0, le=365)
    repo_sensitivity_by_sector: dict[str, float] = Field(
        default_factory=lambda: {"Banking": 0.001}
    )
    min_probability: float = Field(default=.01, ge=0, lt=1)
    max_probability: float = Field(default=.99, gt=0, le=1)

    @model_validator(mode="after")
    def validate_policy(self):
        if self.min_probability >= self.max_probability:
            raise ValueError("The probability floor must be below the ceiling.")
        sectors = [sector.strip().casefold() for sector in self.repo_sensitivity_by_sector]
        if not all(sectors) or len(set(sectors)) != len(sectors):
            raise ValueError("Use unique nonempty policy sensitivity sector names.")
        if any(abs(value) > 1 for value in self.repo_sensitivity_by_sector.values()):
            raise ValueError("Policy sensitivity must be between -1 and 1 per basis point.")
        return self
