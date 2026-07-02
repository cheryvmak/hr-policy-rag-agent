from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)


class Source(BaseModel):
    document: str
    page: str | int | None = None
    score: float
    excerpt: str

class QueryResponse(BaseModel):
    answer: str
    sources: list[Source]
    grounded: bool

class IngestResponse(BaseModel):
    files_ingested: int
    chunks_added: int
    collection: str


class HealthResponse(BaseModel):
    status: str
    collection_count: int | None = None
