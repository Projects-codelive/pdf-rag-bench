import re

from common.schemas import RetrievedChunk, SourceCitation, VerificationReport


# ==========================================
# 1. HELPER FUNCTIONS
# ==========================================

def _make_quote_snippet(text: str, max_chars: int = 220) -> str:
    """Returns a clean, short preview of a chunk for the UI sources panel."""
    cleaned = " ".join((text or "").split())
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[:max_chars].rsplit(" ", 1)[0] + "..."


def _format_chunks_for_judge(retrieved_chunks: list[RetrievedChunk]) -> str:
    """Formats retrieved chunks as numbered blocks [1], [2], ... for the LLM judge."""
    blocks = []
    for idx, item in enumerate(retrieved_chunks, start=1):
        blocks.append(
            f"[{idx}] File: {item.chunk.file_name} | Page: {item.chunk.page_number}\n"
            f"{item.chunk.text}"
        )
    return "\n\n---\n\n".join(blocks)


# ==========================================
# 2. LAYER 1: PYTHON CITATION CHECKER
# ==========================================

def extract_citations(answer_text: str) -> list[int]:
    """
    Extracts all unique inline citation numbers from the answer.
    Handles both single markers like [1] and grouped markers like [1, 2].
    """
    if not answer_text:
        return []

    found: set[int] = set()
    # Matches [1], [2], or [1, 2, 3]
    for group in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", answer_text):
        for num in group.split(","):
            num = num.strip()
            if num.isdigit():
                found.add(int(num))

    return sorted(found)


def validate_citations(
    cited_ids: list[int],
    retrieved_chunks: list[RetrievedChunk],
) -> tuple[list[SourceCitation], list[str]]:
    """
    Maps every valid citation number [n] to its real file_name & page_number,
    and flags any out-of-range citation numbers as errors.
    """
    valid_sources: list[SourceCitation] = []
    invalid_errors: list[str] = []
    total_chunks = len(retrieved_chunks)

    for cid in cited_ids:
        if cid < 1 or cid > total_chunks:
            invalid_errors.append(
                f"Citation [{cid}] does not exist (only {total_chunks} sources retrieved)."
            )
            continue

        item = retrieved_chunks[cid - 1]  # Convert 1-based [n] to 0-based list index
        score = item.rerank_score if item.rerank_score > 0 else item.vector_score
        valid_sources.append(
            SourceCitation(
                citation_id=cid,
                file_name=item.chunk.file_name,
                page_number=item.chunk.page_number,
                chunk_id=item.chunk.chunk_id,
                quote_snippet=_make_quote_snippet(item.chunk.text),
                score=round(float(score), 4),
            )
        )

    return valid_sources, invalid_errors


# ==========================================
# 3. LAYER 2: MASTER GROUNDING VERIFIER
# ==========================================

def verify_grounding(
    answer_text: str,
    retrieved_chunks: list[RetrievedChunk],
    is_unanswerable: bool,
    llm,
) -> tuple[list[SourceCitation], VerificationReport]:
    """
    Runs Layer 1 (Python citation validation) + Layer 2 (LLM grounding judge)
    to return verified SourceCitations and a VerificationReport.
    """
    # Fast path: graceful "I don't know" needs no citations or LLM judge call
    if is_unanswerable:
        report = VerificationReport(
            grounding_score=1.0,
            citation_accuracy=1.0,
            hallucination_detected=False,
            invalid_citations=[],
            verdict="verified",
        )
        return [], report

    # Step 1: Deterministic Python citation check
    cited_ids = extract_citations(answer_text)
    valid_sources, invalid_errors = validate_citations(cited_ids, retrieved_chunks)

    if not cited_ids:
        invalid_errors.append("Answer contains no inline citations.")

    # Calculate deterministic citation accuracy
    det_citation_acc = (len(valid_sources) / len(cited_ids)) if cited_ids else 0.0

    # If no chunks were provided at all, we cannot ground the answer
    if not retrieved_chunks:
        report = VerificationReport(
            grounding_score=0.0,
            citation_accuracy=0.0,
            hallucination_detected=True,
            invalid_citations=invalid_errors or ["No retrieved sources available to support the answer."],
            verdict="unsupported",
        )
        return [], report

    # Step 2: LLM Judge check using structured output (Pydantic VerificationReport)
    context_text = _format_chunks_for_judge(retrieved_chunks)
    system_prompt = (
        "You are a strict RAG fact-checker. Compare EVERY factual claim in the Answer "
        "against the numbered Sources.\n"
        "- grounding_score: fraction (0.0 to 1.0) of factual claims strictly supported by the Sources.\n"
        "- citation_accuracy: fraction (0.0 to 1.0) of inline citations [n] that accurately support the claim.\n"
        "- hallucination_detected: true if ANY claim is unsupported, invented, or contradicts the Sources.\n"
        "- invalid_citations: list any wrong, unsupported, or missing citations.\n"
        "- verdict: 'verified' if fully supported with accurate citations, "
        "'partially_supported' if mostly supported with minor issues, or "
        "'unsupported' if major claims are hallucinated or ungrounded."
    )
    user_prompt = f"Sources:\n{context_text}\n\nAnswer:\n{answer_text}"
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    try:
        report = llm.generate_structured(messages, VerificationReport)
    except Exception:
        # Safe fallback so a JSON formatting hiccup never crashes the Flask chat
        report = VerificationReport(
            grounding_score=1.0 if (valid_sources and not invalid_errors) else 0.5,
            citation_accuracy=round(det_citation_acc, 4),
            hallucination_detected=bool(invalid_errors),
            invalid_citations=list(invalid_errors),
            verdict="partially_supported" if valid_sources else "unsupported",
        )

    # Step 3: Merge Layer 1 deterministic errors into the LLM report
    merged_errors = list(dict.fromkeys(invalid_errors + report.invalid_citations))
    report.invalid_citations = merged_errors
    report.citation_accuracy = round(min(report.citation_accuracy, det_citation_acc), 4)

    # Never allow 'verified' if Layer 1 caught invalid/missing citations or hallucinations
    if merged_errors or report.hallucination_detected:
        if report.verdict == "verified":
            report.verdict = "partially_supported" if valid_sources and report.grounding_score >= 0.5 else "unsupported"

    return valid_sources, report


# ==========================================
# 4. QUICK TERMINAL TEST
# ==========================================

if __name__ == "__main__":
    from common.providers import get_llm
    from common.schemas import DocumentChunk

    sample_chunks = [
        RetrievedChunk(
            chunk=DocumentChunk(
                chunk_id="python_guide.pdf_p2_c0",
                file_name="python_guide.pdf",
                page_number=2,
                chunk_index=0,
                text="Python was created by Guido van Rossum and first released in 1991. It emphasizes code readability.",
            ),
            vector_score=0.91,
            rerank_score=0.96,
        ),
        RetrievedChunk(
            chunk=DocumentChunk(
                chunk_id="python_guide.pdf_p5_c1",
                file_name="python_guide.pdf",
                page_number=5,
                chunk_index=1,
                text="Flask is a lightweight WSGI web application framework written in Python.",
            ),
            vector_score=0.82,
            rerank_score=0.85,
        ),
    ]

    llm = get_llm("ollama")

    print("--- Test 1: Good Grounded Answer ---")
    sources1, report1 = verify_grounding(
        answer_text="Python was created by Guido van Rossum in 1991 [1], and Flask is a lightweight Python web framework [2].",
        retrieved_chunks=sample_chunks,
        is_unanswerable=False,
        llm=llm,
    )
    print("Valid sources:", [(s.citation_id, s.file_name, s.page_number) for s in sources1])
    print("Report:", report1)

    print("\n--- Test 2: Hallucinated Answer + Fake Citation [9] ---")
    sources2, report2 = verify_grounding(
        answer_text="Python was created in 2025 on Mars [1][9].",
        retrieved_chunks=sample_chunks,
        is_unanswerable=False,
        llm=llm,
    )
    print("Valid sources:", [(s.citation_id, s.file_name, s.page_number) for s in sources2])
    print("Report:", report2)

    print("\n--- Test 3: Graceful 'I Don't Know' (Unanswerable) ---")
    sources3, report3 = verify_grounding(
        answer_text="I don't know based on the uploaded documents.",
        retrieved_chunks=[],
        is_unanswerable=True,
        llm=llm,
    )
    print("Valid sources:", sources3)
    print("Report:", report3)