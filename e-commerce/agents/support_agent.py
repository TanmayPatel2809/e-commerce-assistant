from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

load_dotenv()

BASE_DIR = Path(__file__).resolve().parents[1]
COMPANY_DB_DIR = BASE_DIR / "vectorstores" / "company_info_db"

OPERATIONAL_RESPONSES = {
	"track": (
		"I cannot access live order systems or track a specific shipment from here.\n"
		"You can track it in ABC app/site:\n"
		"1. Go to My Orders\n"
		"2. Select your order\n"
		"3. Click Track Package"
	),
	"cancel": (
		"I cannot cancel orders directly from this assistant.\n"
		"You can do it in ABC app/site before shipment:\n"
		"1. Go to My Orders\n"
		"2. Open the order item\n"
		"3. Click Cancel Item"
	),
	"contact_seller": (
		"I cannot connect you to a seller directly from this assistant.\n"
		"You can contact seller from order details:\n"
		"1. Go to My Orders\n"
		"2. Open the delivered/active order\n"
		"3. Select Contact Seller"
	),
}


@lru_cache(maxsize=1)
def get_embeddings() -> OpenAIEmbeddings:
	return OpenAIEmbeddings(model="text-embedding-3-small")


@lru_cache(maxsize=1)
def get_company_db() -> Chroma:
	return Chroma(
		collection_name="abc_company_info",
		persist_directory=str(COMPANY_DB_DIR),
		embedding_function=get_embeddings(),
	)


@lru_cache(maxsize=1)
def get_support_llm() -> ChatOpenAI:
	return ChatOpenAI(model="gpt-5-nano")


def _docs_to_context(docs: list[Document]) -> str:
	if not docs:
		return "No relevant support context found."

	return "\n\n".join(f"[{index + 1}] {doc.page_content}" for index, doc in enumerate(docs))


def _detect_operational_intent(query: str) -> str | None:
	lowered = query.lower()

	if "track" in lowered or "where is my order" in lowered or "order status" in lowered:
		return "track"
	if "cancel" in lowered:
		return "cancel"
	if "contact seller" in lowered or "seller" in lowered:
		return "contact_seller"

	return None


def run_support_agent(query: str) -> str:
	intent = _detect_operational_intent(query)
	if intent is not None:
		return OPERATIONAL_RESPONSES[intent]

	docs = get_company_db().similarity_search(query, k=5)
	context = _docs_to_context(docs)

	prompt = (
		"You are ABC customer support assistant.\n"
		"Answer only using the context below.\n"
		"You do not have access to user accounts, order management systems, payment systems, or shipment systems.\n"
		"Never claim you performed actions like tracking, canceling, refunding, or modifying an order.\n"
		"For action requests, clearly state this limitation and provide policy/help steps only.\n"
		"If context is not enough, say you do not have enough information and suggest support@abc.example.\n"
		"Keep the response concise and practical, Somewhat creative.\n\n"
        "If any other totally irrelevant query is asked, reply with 'Sorry, I can't help with that. Please ask a relevant question.'\n\n"
        "If it's general greetings or non-specific query, provide a friendly response and suggest asking specific questions about products or support.\n\n"
		f"User question: {query}\n\n"
		f"Context:\n{context}"
	)

	return get_support_llm().invoke(prompt).content

