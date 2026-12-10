import pickle
import re
from pathlib import Path

import chromadb
import torch
from sentence_transformers import CrossEncoder
from rank_bm25 import BM25Okapi

from common.providers import get_embedder
from common.schemas import DocumentChunk, RetrievedChunk
from config import CHROMA_DIR, RERANKER_MODEL, BM25_DIR, DEFAULT_TOP_K, MIN_RELEVANCE_SCORE


def _get_chroma_client():
    client = chromadb.PersistentClient(path=Path(CHROMA_DIR))
    return client

def _get_reranker(model_name=RERANKER_MODEL):
    encoder = CrossEncoder(model_name=model_name, activation_fn=torch.nn.Sigmoid())
    return encoder

def _tokenize(text: str) -> list[str]:
    if text is None:
        return None
    text = re.findall(r"\w+", text.lower())
    return text

def _bm25_path(collection_name: str) -> Path:
    BM25_DIR.mkdir(parents=True, exist_ok=True)
    file_path = BM25_DIR / f"{collection_name}.pkl"
    return file_path

def _load_bm25_chunks(collection_name: str) -> tuple[BM25Okapi | None, list[DocumentChunk]]:
    file_path = _bm25_path(collection_name)
    if not file_path.exists():
        return None, []
    with open(file_path, "rb") as f:
        data = pickle.load(file=f)
    return data["bm25"], data["chunks"]

def _save_bm25_chunks(collection_name: str, chunks: list[DocumentChunk]) -> None:
    # 1. Load any existing chunks so we don't lose previous files in this collection
    _, existing_chunks = _load_bm25_chunks(collection_name)
    # 2. Deduplicate and replace by chunk_id using a dictionary
    # Existing chunks go in first; new chunks overwrite matching IDs or get added
    merged_map: dict[str, DocumentChunk] = {}
    for chunk in existing_chunks:
        merged_map[chunk["chunk_id"]] = chunk
    for chunk in chunks:
        merged_map[chunk["chunk_id"]] = chunk
    all_chunks = list(merged_map.values())
    # 3. Handle edge case if no chunks exist
    if not all_chunks:
        return None
    # 4. Tokenize each chunk's text into words for BM25Okapi
    # Note: Change chunk["text"] if your dict uses a different key like chunk["page_content"]
    tokenized_corpus = [chunk["text"].lower().split() for chunk in all_chunks]
    bm25_index = BM25Okapi(tokenized_corpus)
    # 5. Bundle both the index and the chunks together and save with pickle
    payload = {
        "bm25": bm25_index,
        "chunks": all_chunks,
    }
    file_path = _bm25_path(collection_name)
    with open(file_path, "wb") as f:
        pickle.dump(payload, f)

def _build_chroma_where(file_filter: list[str] | None) -> dict | None:
    if file_filter is None:
        return None
    if len(file_filter) == 1:
        return {"file_name": file_filter[0]}
    else:
        return {"file_name": {"$in": file_filter}}

def _reciprocal_rank_fusion(
    dense_hits: list[RetrievedChunk],
    bm25_hits: list[RetrievedChunk],
    k: int = 60,
) -> list[RetrievedChunk]:
    merged: dict[str, RetrievedChunk] = {}

    # 1. Process dense (vector) hits
    for rank, hit in enumerate(dense_hits, start=1):
        rrf_contrib = 1.0 / (k + rank)

        if hit.chunk_id not in merged:
            merged[hit.chunk_id] = RetrievedChunk(
                chunk_id=hit.chunk_id,
                text=hit.text,
                file_name=hit.file_name,
                page_number=hit.page_number,
                chunk_index=hit.chunk_index,
                vector_score=hit.vector_score,
                bm25_score=0.0,
                rrf_score=rrf_contrib,
            )
        else:
            merged[hit.chunk_id].vector_score = hit.vector_score
            merged[hit.chunk_id].rrf_score += rrf_contrib

    # 2. Process lexical (BM25) hits
    for rank, hit in enumerate(bm25_hits, start=1):
        rrf_contrib = 1.0 / (k + rank)
        if hit.chunk_id not in merged:
            merged[hit.chunk_id] = RetrievedChunk(
                chunk_id=hit.chunk_id,
                text=hit.text,
                file_name=hit.file_name,
                page_number=hit.page_number,
                chunk_index=hit.chunk_index,
                vector_score=0.0,
                bm25_score=hit.bm25_score,
                rrf_score=rrf_contrib,
            )
        else:
            merged[hit.chunk_id].bm25_score = hit.bm25_score
            merged[hit.chunk_id].rrf_score += rrf_contrib

    # 3. Sort descending by combined rrf_score
    return sorted(merged.values(), key=lambda c: c.rrf_score, reverse=True)

def make_collection_name(user_id: str, notebook_id: str, embed_provider: str, embed_model: str) -> str:
    clean_provider = re.sub(r"[^a-z0-9_-]", "", embed_provider.lower().strip())
    clean_provider = clean_provider.strip("_-")
    name = f"u{user_id}_nb{notebook_id}_{embed_provider}_{embed_model}"
    return name[:63].strip('_-')

def index_chunks(chunks: list[DocumentChunk], user_id: str, notebook_id: str, embed_provider: str, embed_model: str, progress_cb=None) -> int:
    if not chunks:
        return 0
    client = _get_chroma_client()
    col_name = make_collection_name(user_id, notebook_id, embed_provider, embed_model)
    collection = client.get_or_create_collection(name=col_name, metadata={"hnsw:space": "cosine"})
    embedder = get_embedder(embed_provider)
    batch_size = 64
    total = len(chunks)
    done = 0
    for i in range(0, total, batch_size):
        batch = chunks[i: i+batch_size]
        ids = [c.chunk_id for c in batch]
        texts = [c.text for c in batch]
        metadats=[
            {
                "file_name": c.file_name,
                "page_number": c.page_number,
                "chunk_index": c.chunk_index,
            } for c in batch
        ]
        embeddings = embedder.embed(texts)
        collection.upsert(
            ids=ids,
            texts=texts,
            embeddings=embeddings,
            metadatas=metadats
        )
        # Update progress for the UI
        done += len(batch)
        if progress_cb is not None:
            progress_cb(done, total)
    _save_bm25_chunks(col_name, chunks)
    return done

def hybrid_search(query: str, user_id: str, notebook_id: str, embed_provider: str, embed_model: str, top_k: int = DEFAULT_TOP_K, file_filter: list[str] | None = None) -> list[RetrievedChunk]:
    if not query or not query.strip():
        return []
    candidate_k = max(top_k * 3, 15)
    col_name = make_collection_name(user_id, notebook_id, embed_provider, embed_model)
    client = _get_chroma_client()
    dense_hits: list[RetrievedChunk] = []
    collection = client.get_or_create_collection(name=col_name, metadata={"hnsw:space": "cosine"})
    total_docs = collection.count()
    if total_docs > 0:
        embedder = get_embedder(embed_provider)
        q_vec = embedder.embed_query(query)
        where_clause = _build_chroma_where(file_filter)
        results = collection.query(query_embeddings=[q_vec], n_results=min(candidate_k, total_docs), where=where_clause)
        ids = results.get("ids", [[]])[0]
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]
        for chunk_id, text, meta, distance in zip(ids, documents, metadatas, distances):
            vector_score = max(0.0, 1.0 - float(distance))
            dense_hits.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    text=text,
                    file_name=meta.get("file_name", ""),
                    page_number=meta.get("page_number", 0),
                    chunk_index=meta.get("chunk_index", 0),
                    vector_score=vector_score,
                )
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
                bm25_hits.append(
                    RetrievedChunk(
                        chunk_id=chunk.chunk_id,
                        text=chunk.text,
                        file_name=chunk.file_name,
                        page_number=chunk.page_number,
                        chunk_index=chunk.chunk_index,
                        bm25_score=score,
                    )
                )
        # 3. Merge and rank using Reciprocal Rank Fusion
        return _reciprocal_rank_fusion(dense_hits, bm25_hits)

def rerank_and_gate(query: str, candidates: list[RetrievedChunk], top_k:int = DEFAULT_TOP_K, min_score: float = MIN_RELEVANCE_SCORE) -> tuple[list[RetrievedChunk], bool]:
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
        # Step 1: Find the exact collection name for this notebook
        col_name = make_collection_name(user_id, notebook_id, embed_provider, embed_model)

        # Step 2: Open Chroma and delete all chunks that belong to this file
        client = _get_chroma_client()
        collection = client.get_or_create_collection(
            name=col_name,
            metadata={"hnsw:space": "cosine"},
        )
        collection.delete(where={"file_name": file_name})

        # Step 3: Load the saved BM25 chunks from disk
        _, existing_chunks = _load_bm25_chunks(col_name)

        # If there is nothing saved in BM25, we are already done
        if not existing_chunks:
            return True

        # Step 4: Keep only the chunks from OTHER files
        remaining_chunks = []
        for chunk in existing_chunks:
            if chunk.file_name != file_name:
                remaining_chunks.append(chunk)

        file_path = _bm25_path(col_name)

        # Step 5: If no chunks are left at all, delete the BM25 file
        if len(remaining_chunks) == 0:
            if file_path.exists():
                file_path.unlink()
            return True

        # Step 6: Otherwise, rebuild the BM25 index with the remaining chunks
        tokenized_corpus = []
        for chunk in remaining_chunks:
            words = _tokenize(chunk.text)
            tokenized_corpus.append(words)

        new_bm25 = BM25Okapi(tokenized_corpus)

        # Step 7: Save the updated BM25 index back to disk
        payload = {
            "bm25": new_bm25,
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
        # Step 1: Get the collection name for this notebook
        col_name = make_collection_name(user_id, notebook_id, embed_provider, embed_model)

        # Step 2: Delete the entire collection from Chroma
        client = _get_chroma_client()
        try:
            client.delete_collection(name=col_name)
        except Exception:
            # Ignore if the collection was never created (e.g., an empty notebook)
            pass

        # Step 3: Delete the matching BM25 .pkl file if it exists
        file_path = _bm25_path(col_name)
        if file_path.exists():
            file_path.unlink()

        return True

    except Exception as e:
        print(f"Error deleting collection: {e}")
        return False