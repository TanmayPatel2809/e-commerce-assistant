from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Sequence

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langgraph.prebuilt import create_react_agent

load_dotenv()

BASE_DIR = Path(__file__).resolve().parents[1]
CATALOG_DB_DIR = BASE_DIR / "vectorstores" / "product_catalog_db"
_CATALOG_DB_LOCK = Lock()
_CATALOG_DB: Chroma | None = None


@lru_cache(maxsize=1)
def get_embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(model="text-embedding-3-small")


def get_catalog_db() -> Chroma:
    global _CATALOG_DB

    if _CATALOG_DB is not None:
        return _CATALOG_DB

    with _CATALOG_DB_LOCK:
        if _CATALOG_DB is not None:
            return _CATALOG_DB

        if not CATALOG_DB_DIR.exists():
            raise FileNotFoundError(
                f"Catalog vector store not found at {CATALOG_DB_DIR}. "
                "Run ingest.py to rebuild vector data."
            )

        _CATALOG_DB = Chroma(
            collection_name="abc_product_catalog",
            persist_directory=str(CATALOG_DB_DIR),
            embedding_function=get_embeddings(),
        )
        return _CATALOG_DB


@lru_cache(maxsize=1)
def get_recommendation_llm() -> ChatOpenAI:
    return ChatOpenAI(
        model="gpt-5-nano",
        model_kwargs={"parallel_tool_calls": False},
    )


def _docs_to_context(docs: list[Document]) -> str:
    if not docs:
        return "No matching products found in catalog context."

    return "\n\n".join(f"[{index + 1}] {doc.page_content}" for index, doc in enumerate(docs))


def _format_chat_history(chat_history: Sequence[BaseMessage] | None, max_messages: int = 8) -> str:
    if not chat_history:
        return "No prior conversation context."

    lines: list[str] = []
    for msg in chat_history[-max_messages:]:
        if not isinstance(msg, HumanMessage):
            continue

        content = msg.content if isinstance(msg.content, str) else str(msg.content)
        if content.strip():
            lines.append(f"User: {content.strip()}")

    return "\n".join(lines) if lines else "No prior conversation context."


@tool
def catalog_vector_search(query: str, k: int = 12) -> str:
    """Search the product catalog with vector similarity and return relevant product snippets."""
    safe_k = max(1, min(k, 20))
    try:
        docs = get_catalog_db().similarity_search(query, k=safe_k)
        return _docs_to_context(docs)
    except Exception as exc:
        return (
            "Catalog search is temporarily unavailable. "
            f"Reason: {exc.__class__.__name__}: {exc}."
        )


@lru_cache(maxsize=1)
def get_recommendation_react_agent():
    system_prompt = (
        "You are ABC product recommendation assistant.\n"
        "You must use the catalog_vector_search tool before recommending products.\n"
        "Use conversation context to resolve follow-up references like 'cheap one', 'another one', or 'this model'.\n"
        "Recommend only products found in tool results. Never invent products.\n"
        "Return 1 to 5 options in a readable list with: Name, Price, In Stock, and a short reason.\n"
        "Prefer in-stock items. If the requested category is unavailable, say so clearly and suggest closest alternatives from tool results.\n"
        "If user query is irrelevant to shopping/recommendations, reply exactly: "
        "'Sorry, I can't help with that. Please ask a relevant question.'"
    )

    return create_react_agent(
        model=get_recommendation_llm(),
        tools=[catalog_vector_search],
        prompt=system_prompt,
    )


def _message_to_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks: list[str] = []
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                chunks.append(part["text"])
            else:
                chunks.append(str(part))
        return "\n".join(chunks).strip()
    return str(content)


def run_recommendation_agent(query: str, chat_history: Sequence[BaseMessage] | None = None) -> str:
    history = _format_chat_history(chat_history)
    user_prompt = (
        "Conversation context (recent):\n"
        f"{history}\n\n"
        f"Current user query: {query}\n\n"
        "If the current query is ambiguous, infer missing product type from context before searching."
    )

    result = get_recommendation_react_agent().invoke(
        {"messages": [("user", user_prompt)]}
    )
    messages = result.get("messages", [])
    if not messages:
        return "Sorry, I can't find suitable recommendations right now."

    return _message_to_text(messages[-1].content)
