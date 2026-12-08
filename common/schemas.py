from pydantic import BaseModel, Field
from typing import Literal

class DocumentPage(BaseModel):
    """Represents a single extracted page from a document."""
    file_name: str = Field(..., description="Name of the source file")
    file_type: str = Field(..., description="File type of the source file")
    page_number: int = Field(..., ge=1, description="1 Indexed Page number of the source file")
    text: str = Field(..., description="Text of the source file")
    is_ocr: bool = Field(default=False, description="Whether the source text is OCR")

class DocumentChunk(BaseModel):
    chunk_id: str = Field(..., description="Chunk ID of the source file")
    file_name: str = Field(..., description="Name of the source file")
    page_number: int = Field(..., ge=1, description="1 Indexed Page number of the source file")
    chunk_index: int = Field(..., ge=0, description="Chunk ID of the source file")
    text: str = Field(..., description="Text of the source file")

class RetrievedChunk(BaseModel):
    chunk: DocumentChunk = Field(..., description="The retrieved document chunk")
    vector_score: float = Field(default=0.0, description="Cosine similarity score from Chroma")
    bm25_score: float = Field(default=0.0, description="Lexical keyword score from BM25")
    rrf_score: float = Field(default=0.0, description="Combined Reciprocal Rank Fusion score")
    rerank_score: float = Field(default=0.0, description="Cross-Encoder relevance score (0 to 1)")

class SourceCitation(BaseModel):
    citation_id: int = Field(..., ge=1, description="Citation ID of the source file")
    file_name: str = Field(..., description="Name of the source file")
    page_number: int = Field(..., ge=1, description="1 Indexed Page number of the source file")
    chunk_id: str = Field(..., description="Chunk ID of the source file")
    quote_snippet: str = Field(..., description="Quote snippet of the source file")
    score: float = Field(..., description="Score of the retrieved chunk")

class VerificationReport(BaseModel):
    grounding_score: float = Field(..., ge=0.0, le=1.0, description="Fraction of answer claims strictly supported by the cited chunks (0.0 to 1.0)")
    citation_accuracy: float = Field(..., ge=0.0, le=1.0, description="Fraction of inline citations that map to valid retrieved chunks and support the claim (0.0 to 1.0)")
    hallucination_detected: bool = Field(..., description="True if any claim in the answer is unsupported by or contradicts the retrieved chunks")
    invalid_citations: list[str] = Field(default_factory=list, description="List of invalid, missing, or misattributed citation errors")
    verdict: Literal["verified", "partially_supported", "unsupported"] = Field(..., description="Overall grounding verdict for the generated answer")

class GroundedAnswer(BaseModel):
    answer: str = Field(..., description="Final grounded answer with inline citations like [1], or an abstention message if unanswerable")
    sources: list[SourceCitation] = Field(default_factory=list, description="Verified source citations referenced in the answer")
    is_unanswerable: bool = Field(default=False, description="True if the uploaded documents lack enough context to answer")
    rewritten_query: str = Field(..., description="Standalone retrieval query after resolving conversation history")
    verification: VerificationReport | None = Field(default=None, description="Grounding and citation verification report for the answer")