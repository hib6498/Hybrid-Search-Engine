from pydantic import BaseModel


class SearchRequest(BaseModel):
    query: str
    top_k: int = 5
    mode: str = "hybrid"


class SearchResult(BaseModel):
    title: str
    tags: str
    score: float
    method: str


class SearchResponse(BaseModel):
    query: str
    mode: str
    results: list[SearchResult]
    cached: bool = False
    cache_type: str | None = None
