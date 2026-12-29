from typing import Any, Dict, List, Literal, Optional
from uuid import UUID

from pydantic import BaseModel, Field, StrictBool, root_validator


class EventCreate(BaseModel):
    user_id: str = Field(..., min_length=1)
    session_id: str = Field(..., min_length=1)
    role: Literal["user", "assistant"]
    text: str
    metadata_json: Optional[Dict[str, Any]] = None


class EventResponse(BaseModel):
    event_id: UUID


class ChatRequest(BaseModel):
    user_id: str = Field(..., min_length=1)
    session_id: str = Field(..., min_length=1)
    message: str = Field(..., min_length=1)
    input_budget_tokens: Optional[int] = Field(None, gt=0)
    max_output_tokens: Optional[int] = Field(None, gt=0)


class ChatResponse(BaseModel):
    response_text: str
    request_id: UUID


class CompileRequest(BaseModel):
    user_id: str = Field(..., min_length=1)
    session_id: str = Field(..., min_length=1)
    message: str = Field(..., min_length=1)
    input_budget_tokens: Optional[int] = Field(None, gt=0)
    max_output_tokens: Optional[int] = Field(None, gt=0)


class CompileResponse(BaseModel):
    compiled_prompt: str
    trace_id: UUID
    token_counts: Dict[str, int]
    total_input_tokens: int
    count_unit: str
    effective_budget: int
    included_ids: Dict[str, Any]
    dropped_ids: Dict[str, List[str]]


class SummaryRunRequest(BaseModel):
    user_id: str = Field(..., min_length=1)
    session_id: str = Field(..., min_length=1)


class SummaryRunResponse(BaseModel):
    summary_id: UUID
    summary_json: Dict[str, Any]


class MemoryExportResponse(BaseModel):
    memories: List[Dict[str, Any]]
    summaries: List[Dict[str, Any]]


class MemoryDeleteRequest(BaseModel):
    user_id: str = Field(..., min_length=1)
    session_id: Optional[str] = Field(None, min_length=1)

    all_sessions: StrictBool = False

    @root_validator
    def explicit_scope(cls, values):
        if bool(values.get("session_id")) == bool(values.get("all_sessions")):
            raise ValueError("Specify one session_id or all_sessions=true")
        return values


class MemorySettings(BaseModel):
    user_id: str = Field(..., min_length=1)
    enable_memory: StrictBool
    redaction_enabled: StrictBool = True


class EvalRunRequest(BaseModel):
    suite_name: Optional[str] = None


class EvalRunResponse(BaseModel):
    scorecard: Dict[str, Dict[str, Any]]
