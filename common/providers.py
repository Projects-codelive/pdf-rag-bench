import json
import os
import re
import ollama
import openai
from huggingface_hub import InferenceClient
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from config import OPENAI_API_KEY, HF_TOKEN, OLLAMA_BASE_URL, EMBEDDING_MODELS, LLM_MODELS

# Cache local HuggingFace embedding models so they only load once
_HF_CACHE = {}

def _clean_json(text: str) -> str:
    """Strips markdown ```json fences so Pydantic can parse the JSON cleanly."""
    text = re.sub(r"```(?:json)?|```", "", text).strip()
    start, end = text.find("{"), text.rfind("}")
    return text[start : end + 1] if start != -1 and end != -1 else text

# ==========================================
# 1. EMBEDDERS
# ==========================================

class OpenAIEmbedder:
    def __init__(self, model_name: str):
        self.model = model_name
        self.client = openai.OpenAI(api_key=OPENAI_API_KEY)
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        all_embeddings = []
        for i in range(0, len(texts), 64):   # 64 is batch size
            batch = texts[i : i + 64]
            res = self.client.embeddings.create(model=self.model, input=batch)
            all_embeddings.extend(item.embedding for item in res.data)
        print("OpenAi embedding response: ", res)
        return all_embeddings
    def embed_query(self, query: str) -> list[float]:
        if not query:
            return []
        return self.embed_documents([query])[0]

class OllamaEmbedder:
    def __init__(self, model_name: str):
        self.model = model_name
        self.client = ollama.Client(host=OLLAMA_BASE_URL)
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        all_embeddings = []
        for i in range(0, len(texts), 32):
            batch = texts[i: i + 32]
            res = self.client.embed(model=self.model, input=batch)
            all_embeddings.extend(res["embeddings"])
        print("Ollama embedding response: ", res)
        return all_embeddings
    def embed_query(self, query: str) -> list[float]:
        if not query:
            return []
        return self.embed_documents([query])[0]

class HuggingFaceEmbedder:
    def __init__(self, model_name: str):
        if model_name not in _HF_CACHE:
            _HF_CACHE[model_name] = SentenceTransformer(model_name)
        self.model = _HF_CACHE[model_name]
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return self.model.encode(texts, normalize_embeddings=True).tolist()
    def embed_query(self, query: str) -> list[float]:
        return self.model.encode(query, normalize_embeddings=True).tolist()

# ==========================================
# 2. CHAT LLMs
# ==========================================
class OpenAILLM:
    def __init__(self, model_name: str):
        self.model = model_name
        self.client = openai.OpenAI(api_key=OPENAI_API_KEY)
    def generate(self, messages: list[dict]):
        res = self.client.chat.completions.create(model=self.model, messages=messages)
        return res.choices[0].message.content or ""
    def stream(self, messages: list[dict]):
        res = self.client.chat.completions.create(model=self.model, messages=messages, stream=True)
        for chunk in res:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
    def generate_structured(self, messages: list[dict], schema_cls: type[BaseModel]):
        res = self.client.chat.completions.parse(model=self.model, messages=messages, response_format=schema_cls)
        return res.choices[0].message.parsed

class OllamaLLM:
    def __init__(self, model_name: str):
        self.model = model_name
        self.client = ollama.Client(host=OLLAMA_BASE_URL)

    def generate(self, messages: list[dict]) -> str:
        res = self.client.chat(model=self.model, messages=messages)
        return res["message"]["content"]

    def stream(self, messages: list[dict]):
        res = self.client.chat(model=self.model, messages=messages, stream=True)
        for chunk in res:
            yield chunk["message"]["content"]

    def generate_structured(self, messages: list[dict], schema_cls: type[BaseModel]):
        res = self.client.chat(
            model=self.model,
            messages=messages,
            format=schema_cls.model_json_schema(),
        )
        return schema_cls.model_validate_json(res["message"]["content"])

class HuggingFaceLLM:
    def __init__(self, model_name: str):
        self.model = model_name
        self.client = InferenceClient(api_key=HF_TOKEN)

    def generate(self, messages: list[dict]) -> str:
        res = self.client.chat_completion(model=self.model, messages=messages, max_tokens=1024)
        return res.choices[0].message.content or ""

    def stream(self, messages: list[dict]):
        res = self.client.chat_completion(
            model=self.model, messages=messages, max_tokens=1024, stream=True
        )
        for chunk in res:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    def generate_structured(self, messages: list[dict], schema_cls: type[BaseModel]):
        schema = json.dumps(schema_cls.model_json_schema())
        system_msg = {
            "role": "system",
            "content": f"Reply ONLY with valid JSON matching this schema: {schema}",
        }
        raw = self.generate([system_msg] + messages)
        return schema_cls.model_validate_json(_clean_json(raw))

# ==========================================
# 3. FACTORY FUNCTIONS
# ==========================================
def get_embedder(provider: str, model_name: str | None = None):
    provider = provider.strip().lower()
    if provider == "hf":
        provider = "huggingface"
    if provider not in EMBEDDING_MODELS:
        raise ValueError(f"Unknown embedder provider: {provider}")
    model_name = model_name or EMBEDDING_MODELS[provider]
    if provider == "ollama":
        return OllamaEmbedder(model_name)
    if provider == "openai":
        return OpenAIEmbedder(model_name)
    return HuggingFaceEmbedder(model_name)

def get_llm(provider: str, model_name: str | None = None):
    provider = provider.strip().lower()
    if provider == "hf":
        provider = "huggingface"
    if provider not in LLM_MODELS:
        raise ValueError(f"Unknown embedder provider: {provider}")
    model_name = model_name or LLM_MODELS[provider]
    if provider == "openai":
        return OpenAILLM(model_name)
    if provider == "ollama":
        return OllamaLLM(model_name)
    return HuggingFaceLLM(model_name)


if __name__ == "__main__":
    from common.schemas import VerificationReport
    from config import OPENAI_API_KEY, HF_TOKEN

    test_texts = ["RAG combines retrieval with generation.", "Page numbers help verify citations."]
    test_messages = [{"role": "user", "content": "Reply in one short sentence: what is RAG?"}]

    # 1. Test HuggingFace Embedder (local, free)
    print("--- Testing HuggingFace Embedder ---")
    hf_embedder = get_embedder("huggingface")
    hf_vecs = hf_embedder.embed_documents(test_texts)
    hf_q = hf_embedder.embed_query("What is RAG?")
    print(f"HF docs: {len(hf_vecs)} vectors, dim={len(hf_vecs[0])}, query_dim={len(hf_q)}")

    # 2. Test Ollama Embedder + LLM (requires Ollama running locally)
    print("\n--- Testing Ollama Embedder & LLM ---")
    try:
        ol_embedder = get_embedder("ollama")
        ol_vecs = ol_embedder.embed_documents(test_texts)
        print(f"Ollama docs: {len(ol_vecs)} vectors, dim={len(ol_vecs[0])}")
    except Exception as e:
        print(f"Ollama Embedder failed (did you run `ollama pull nomic-embed-text`?): {e}")

    try:
        ol_llm = get_llm("ollama")
        print("Ollama generate:", ol_llm.generate(test_messages))

        print("Ollama stream: ", end="", flush=True)
        for token in ol_llm.stream(test_messages):
            print(token, end="", flush=True)
        print()

        structured_prompt = [
            {
                "role": "user",
                "content": (
                    "Return a sample VerificationReport where grounding_score is 0.95, "
                    "citation_accuracy is 1.0, hallucination_detected is false, "
                    "invalid_citations is empty, and verdict is 'verified'."
                ),
            }
        ]
        report = ol_llm.generate_structured(structured_prompt, VerificationReport)
        print("Ollama structured:", report)
    except Exception as e:
        print(f"Ollama LLM failed: {e}")

    # 3. Test OpenAI (only runs if OPENAI_API_KEY is set in .env)
    if OPENAI_API_KEY:
        print("\n--- Testing OpenAI ---")
        oa_embedder = get_embedder("openai")
        oa_vec = oa_embedder.embed_query("What is RAG?")
        print(f"OpenAI query_dim={len(oa_vec)}")

        oa_llm = get_llm("openai")
        print("OpenAI generate:", oa_llm.generate(test_messages))
    else:
        print("\nSkipping OpenAI test (OPENAI_API_KEY not set in .env)")

    # 4. Test HuggingFace LLM (only runs if HF_TOKEN is set in .env)
    if HF_TOKEN:
        print("\n--- Testing HuggingFace LLM ---")
        hf_llm = get_llm("huggingface")
        print("HF generate:", hf_llm.generate(test_messages))
    else:
        print("Skipping HuggingFace LLM test (HF_TOKEN not set in .env)")