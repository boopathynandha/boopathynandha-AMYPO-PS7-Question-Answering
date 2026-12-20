from typing import Literal, Optional

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    user_id: Optional[str] = Field(default=None, max_length=100)

    model_config = {
        "json_schema_extra": {
            "examples": [{"question": "What is the minimum attendance required?", "user_id": "student-042"}]
        }
    }


class SourceItem(BaseModel):
    record_id: str = Field(..., description="Identifier of the cited record: <file>#chunkN or <file>#rowN")
    snippet: str = Field(..., description="Passage text the answer is grounded in")


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceItem]
    confidence: float = Field(..., ge=0.0, le=1.0)


class RetrieveRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    top_k: int = Field(default=4, ge=1, le=20)


class RetrievedPassage(BaseModel):
    record_id: str
    source: str
    similarity: float
    text: str


class RetrieveResponse(BaseModel):
    passages: list[RetrievedPassage]


class DocumentInfo(BaseModel):
    source: str
    chunks: int


class UploadResponse(BaseModel):
    filename: str
    chunks_indexed: int


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    llm_model: str
    embedding_model: str
    hosted_llm_configured: bool
    llm_available: bool
    indexed_documents: int
    indexed_chunks: int


class SQLAskRequest(BaseModel):
    database: str = Field(..., min_length=1, max_length=120)
    question: str = Field(..., min_length=1, max_length=1000)

class SQLAskResponse(BaseModel):
    sql: str
    columns: list[str]
    rows: list[list]
    truncated: bool = False
