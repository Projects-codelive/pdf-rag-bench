import pickle
import re
from pathlib import Path

import chromadb
import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from common.providers import get_embedder
from common.schemas import DocumentChunk, RetrievedChunk
from config import (
    BM25_DIR,
    CHROMA_DIR,
    DEFAULT_TOP_K,
    MIN_RELEVANCE_SCORE,
    RERANKER_MODEL,
)

# Module-level caches so Chroma and CrossEncoder only load once
_CHROMA_CLIENT = None
_RERANKER_CACHE: dict[str, CrossEncoder] = {}


def _get_chroma_client():
    global _CHROMA_CLIENT
    if _CHROMA_CLIENT is None:
        _CHROMA_CLIENT = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return _CHROMA_CLIENT


def _get_reranker(model_name: str = RERANKER_MODEL) -> CrossEncoder:
    if model_name not in _RERANKER_CACHE:
        _RERANKER_CACHE[model_name] = CrossEncoder(
            model_name, activation_fn=torch.nn.Sigmoid()
        )
    return _RERANKER_CACHE[model_name]


def _tokenize(text: str) -> list[str]:
    if not text:
        return []
    return re.findall(r"\w+", text.lower())


def _bm25_path(collection_name: str) -> Path:
    BM25_DIR.mkdir(parents=True, exist_ok=True)
    return BM25_DIR / f"{collection_name}.pkl"


def _load_bm25_chunks(collection_name: str) -> tuple[BM25Okapi | None, list[DocumentChunk]]:
    file_path = _bm25_path(collection_name)
    if not file_path.exists():
        return None, []
    with open(file_path, "rb") as f:
        data = pickle.load(f)
    return data["bm25"], data["chunks"]


def _save_bm25_chunks(collection_name: str, chunks: list[DocumentChunk]) -> None:
    # 1. Load existing chunks so previous files in this notebook are preserved
    _, existing_chunks = _load_bm25_chunks(collection_name)

    # 2. Deduplicate and replace by chunk_id
    merged_map: dict[str, DocumentChunk] = {}
    for chunk in existing_chunks:
        merged_map[chunk.chunk_id] = chunk
    for chunk in chunks:
        merged_map[chunk.chunk_id] = chunk

    all_chunks = list(merged_map.values())
    if not all_chunks:
        return

    # 3. Tokenize consistently using _tokenize() and build BM25 index
    tokenized_corpus = [_tokenize(chunk.text) for chunk in all_chunks]
    bm25_index = BM25Okapi(tokenized_corpus)

    # 4. Save index + chunks together
    payload = {
        "bm25": bm25_index,
        "chunks": all_chunks,
    }
    with open(_bm25_path(collection_name), "wb") as f:
        pickle.dump(payload, f)


def _build_chroma_where(file_filter: list[str] | None) -> dict | None:
    if not file_filter:
        return None
    if len(file_filter) == 1:
        return {"file_name": file_filter[0]}
    return {"file_name": {"$in": file_filter}}


def _reciprocal_rank_fusion(
    dense_hits: list[RetrievedChunk],
    bm25_hits: list[RetrievedChunk],
    k: int = 60,
) -> list[RetrievedChunk]:
    merged: dict[str, RetrievedChunk] = {}

    # 1. Process dense (vector) hits
    for rank, hit in enumerate(dense_hits, start=1):
        cid = hit.chunk.chunk_id
        rrf_contrib = 1.0 / (k + rank)

        if cid not in merged:
            merged[cid] = RetrievedChunk(
                chunk=hit.chunk,
                vector_score=hit.vector_score,
                bm25_score=0.0,
                rrf_score=rrf_contrib,
            )
        else:
            merged[cid].vector_score = hit.vector_score
            merged[cid].rrf_score += rrf_contrib

    # 2. Process lexical (BM25) hits
    for rank, hit in enumerate(bm25_hits, start=1):
        cid = hit.chunk.chunk_id
        rrf_contrib = 1.0 / (k + rank)

        if cid not in merged:
            merged[cid] = RetrievedChunk(
                chunk=hit.chunk,
                vector_score=0.0,
                bm25_score=hit.bm25_score,
                rrf_score=rrf_contrib,
            )
        else:
            merged[cid].bm25_score = hit.bm25_score
            merged[cid].rrf_score += rrf_contrib

    # 3. Sort descending by combined rrf_score
    return sorted(merged.values(), key=lambda c: c.rrf_score, reverse=True)


def make_collection_name(
    user_id: str,
    notebook_id: str,
    embed_provider: str,
    embed_model: str,
) -> str:
    raw = f"u{user_id}_nb{notebook_id}_{embed_provider}_{embed_model}".lower()
    cleaned = re.sub(r"[^a-z0-9_-]", "_", raw)
    cleaned = re.sub(r"_+", "_", cleaned).strip("_-")
    return cleaned[:63].strip("_-")


def index_chunks(
    chunks: list[DocumentChunk],
    user_id: str,
    notebook_id: str,
    embed_provider: str,
    embed_model: str,
    progress_cb=None,
) -> int:
    if not chunks:
        return 0

    client = _get_chroma_client()
    col_name = make_collection_name(user_id, notebook_id, embed_provider, embed_model)
    collection = client.get_or_create_collection(
        name=col_name, metadata={"hnsw:space": "cosine"}
    )
    embedder = get_embedder(embed_provider, embed_model)

    batch_size = 64
    total = len(chunks)
    done = 0

    for i in range(0, total, batch_size):
        batch = chunks[i : i + batch_size]
        ids = [c.chunk_id for c in batch]
        texts = [c.text for c in batch]
        metadatas = [
            {
                "file_name": c.file_name,
                "page_number": c.page_number,
                "chunk_index": c.chunk_index,
            }
            for c in batch
        ]
        embeddings = embedder.embed_documents(texts)
        collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        done += len(batch)
        if progress_cb is not None:
            progress_cb(done, total)

    _save_bm25_chunks(col_name, chunks)
    return done


def hybrid_search(
    query: str,
    user_id: str,
    notebook_id: str,
    embed_provider: str,
    embed_model: str,
    top_k: int = DEFAULT_TOP_K,
    file_filter: list[str] | None = None,
) -> list[RetrievedChunk]:
    if not query or not query.strip():
        return []

    candidate_k = max(top_k * 3, 15)
    col_name = make_collection_name(user_id, notebook_id, embed_provider, embed_model)
    client = _get_chroma_client()
    collection = client.get_or_create_collection(
        name=col_name, metadata={"hnsw:space": "cosine"}
    )

    dense_hits: list[RetrievedChunk] = []
    total_docs = collection.count()

    # 1. Dense Search (Chroma)
    if total_docs > 0:
        embedder = get_embedder(embed_provider, embed_model)
        q_vec = embedder.embed_query(query)
        where_clause = _build_chroma_where(file_filter)
        results = collection.query(
            query_embeddings=[q_vec],
            n_results=min(candidate_k, total_docs),
            where=where_clause,
        )
        ids = results.get("ids", [[]])[0]
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        for chunk_id, text, meta, distance in zip(ids, documents, metadatas, distances):
            vector_score = max(0.0, 1.0 - float(distance))
            doc_chunk = DocumentChunk(
                chunk_id=chunk_id,
                file_name=meta.get("file_name", ""),
                page_number=max(1, int(meta.get("page_number", 1))),
                chunk_index=max(0, int(meta.get("chunk_index", 0))),
                text=text,
            )
            dense_hits.append(
                RetrievedChunk(chunk=doc_chunk, vector_score=vector_score)
            )

    # 2. Lexical Search (BM25)
    bm25_hits: list[RetrievedChunk] = []
    bm25, bm25_chunks = _load_bm25_chunks(col_name)
    if bm25 is not None and bm25_chunks:
        scores = bm25.get_scores(_tokenize(query))
        scored_chunks = []
        for chunk, score in zip(bm25_chunks, scores):
            score = float(score)
            if score <= 0:
                continue
            if file_filter and chunk.file_name not in file_filter:
                continue
            scored_chunks.append((score, chunk))

        scored_chunks.sort(key=lambda x: x[0], reverse=True)
        for score, chunk in scored_chunks[:candidate_k]:
            bm25_hits.append(RetrievedChunk(chunk=chunk, bm25_score=score))

    # 3. Merge and rank using Reciprocal Rank Fusion
    if not dense_hits and not bm25_hits:
        return []
    return _reciprocal_rank_fusion(dense_hits, bm25_hits)


def rerank_and_gate(
    query: str,
    candidates: list[RetrievedChunk],
    top_k: int = DEFAULT_TOP_K,
    min_score: float = MIN_RELEVANCE_SCORE,
) -> tuple[list[RetrievedChunk], bool]:
    if not candidates:
        return [], False

    pairs = [(query, item.chunk.text) for item in candidates]
    scores = _get_reranker().predict(pairs)

    for item, score in zip(candidates, scores):
        item.rerank_score = float(score)

    candidates.sort(key=lambda c: c.rerank_score, reverse=True)
    top_candidates = candidates[:top_k]
    passed = [c for c in top_candidates if c.rerank_score >= min_score]
    has_answer = len(passed) > 0
    return passed, has_answer


def delete_file_from_index(
    file_name: str,
    user_id: str,
    notebook_id: str,
    embed_provider: str,
    embed_model: str,
) -> bool:
    try:
        col_name = make_collection_name(user_id, notebook_id, embed_provider, embed_model)
        client = _get_chroma_client()
        collection = client.get_or_create_collection(
            name=col_name, metadata={"hnsw:space": "cosine"}
        )
        collection.delete(where={"file_name": file_name})

        _, existing_chunks = _load_bm25_chunks(col_name)
        if not existing_chunks:
            return True

        remaining_chunks = [c for c in existing_chunks if c.file_name != file_name]
        file_path = _bm25_path(col_name)

        if not remaining_chunks:
            if file_path.exists():
                file_path.unlink()
            return True

        tokenized_corpus = [_tokenize(c.text) for c in remaining_chunks]
        payload = {
            "bm25": BM25Okapi(tokenized_corpus),
            "chunks": remaining_chunks,
        }
        with open(file_path, "wb") as f:
            pickle.dump(payload, f)
        return True
    except Exception as e:
        print(f"Error deleting {file_name}: {e}")
        return False


def delete_collection(
    user_id: str,
    notebook_id: str,
    embed_provider: str,
    embed_model: str,
) -> bool:
    try:
        col_name = make_collection_name(user_id, notebook_id, embed_provider, embed_model)
        client = _get_chroma_client()
        try:
            client.delete_collection(name=col_name)
        except Exception:
            pass

        file_path = _bm25_path(col_name)
        if file_path.exists():
            file_path.unlink()
        return True
    except Exception as e:
        print(f"Error deleting collection: {e}")
        return False