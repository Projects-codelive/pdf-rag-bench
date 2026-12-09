from langchain_huggingface import (
    ChatHuggingFace,
    HuggingFaceEmbeddings,
    HuggingFaceEndpoint,
)
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pydantic import BaseModel

from config import (
    EMBEDDING_MODELS,
    HF_TOKEN,
    LLM_MODELS,
    OLLAMA_BASE_URL,
    OPENAI_API_KEY,
)


# ==========================================
# 1. UNIFIED LANGCHAIN LLM WRAPPER
# ==========================================


class LangChainLLM:
    """Thin adapter giving every LangChain chat model the same 3 methods."""

    def __init__(self, chat_model):
        self.model = chat_model

    def generate(self, messages: list[dict]) -> str:
        res = self.model.invoke(messages)
        return res.content if isinstance(res.content, str) else str(res.content)

    def stream(self, messages: list[dict]):
        for chunk in self.model.stream(messages):
            if chunk.content:
                yield chunk.content

    def generate_structured(self, messages: list[dict], schema_cls: type[BaseModel]):
        return self.model.with_structured_output(schema_cls).invoke(messages)


# ==========================================
# 2. FACTORY FUNCTIONS
# ==========================================


def get_embedder(provider: str, model_name: str | None = None):
    provider = provider.strip().lower()
    if provider == "hf":
        provider = "huggingface"
    if provider not in EMBEDDING_MODELS:
        raise ValueError(f"Unknown embedder provider: {provider}")

    model_name = model_name or EMBEDDING_MODELS[provider]

    if provider == "openai":
        return OpenAIEmbeddings(model=model_name, api_key=OPENAI_API_KEY)
    if provider == "ollama":
        return OllamaEmbeddings(model=model_name, base_url=OLLAMA_BASE_URL)
    return HuggingFaceEmbeddings(
        model_name=model_name,
        encode_kwargs={"normalize_embeddings": True},
    )


def get_llm(provider: str, model_name: str | None = None) -> LangChainLLM:
    provider = provider.strip().lower()
    if provider == "hf":
        provider = "huggingface"
    if provider not in LLM_MODELS:
        raise ValueError(f"Unknown LLM provider: {provider}")

    model_name = model_name or LLM_MODELS[provider]

    if provider == "openai":
        chat_model = ChatOpenAI(model=model_name, api_key=OPENAI_API_KEY)
    elif provider == "ollama":
        chat_model = ChatOllama(model=model_name, base_url=OLLAMA_BASE_URL)
    else:
        endpoint = HuggingFaceEndpoint(
            repo_id=model_name,
            task="text-generation",
            max_new_tokens=1024,
            huggingfacehub_api_token=HF_TOKEN,
            provider="auto",
        )
        chat_model = ChatHuggingFace(llm=endpoint)

    return LangChainLLM(chat_model)


# ==========================================
# 3. QUICK TEST
# ==========================================

if __name__ == "__main__":
    from common.schemas import VerificationReport

    test_texts = [
        "RAG combines retrieval with generation.",
        "Page numbers help verify citations.",
    ]
    test_messages = [
        {"role": "user", "content": "Reply in one short sentence: what is RAG?"}
    ]

    print("--- Testing HuggingFace Embedder ---")
    hf_embedder = get_embedder("huggingface")
    hf_vecs = hf_embedder.embed_documents(test_texts)
    hf_q = hf_embedder.embed_query("What is RAG?")
    print(f"HF docs: {len(hf_vecs)} vectors, dim={len(hf_vecs[0])}, query_dim={len(hf_q)}")

    print("\n--- Testing Ollama Embedder & LLM ---")
    try:
        ol_embedder = get_embedder("ollama")
        ol_vecs = ol_embedder.embed_documents(test_texts)
        print(f"Ollama docs: {len(ol_vecs)} vectors, dim={len(ol_vecs[0])}")
    except Exception as e:
        print(f"Ollama Embedder failed: {e}")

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
        print("Ollama structured:", ol_llm.generate_structured(structured_prompt, VerificationReport))
    except Exception as e:
        print(f"Ollama LLM failed: {e}")

    if OPENAI_API_KEY:
        print("\n--- Testing OpenAI ---")
        oa_embedder = get_embedder("openai")
        print(f"OpenAI query_dim={len(oa_embedder.embed_query('What is RAG?'))}")
        print("OpenAI generate:", get_llm("openai").generate(test_messages))

    if HF_TOKEN:
        print("\n--- Testing HuggingFace LLM ---")
        try:
            print("HF generate:", get_llm("huggingface").generate(test_messages))
        except Exception as e:
            print(f"HF LLM skipped/failed: {e}")