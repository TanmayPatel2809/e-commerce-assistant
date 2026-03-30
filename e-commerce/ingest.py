import json
import shutil
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

load_dotenv()


BASE_DIR = Path(__file__).resolve().parent
KB_DIR = BASE_DIR / "knowlege_base"
VECTOR_DIR = BASE_DIR / "vectorstores"

COMPANY_DB_DIR = VECTOR_DIR / "company_info_db"
CATALOG_DB_DIR = VECTOR_DIR / "product_catalog_db"


def read_text_file(file_path: Path) -> str:
	return file_path.read_text(encoding="utf-8")


def load_company_documents() -> list[Document]:
	docs: list[Document] = []

	company_info = read_text_file(KB_DIR / "company_info.md")
	kb_faq = read_text_file(KB_DIR / "abc_knowledge_base.md")

	splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)

	for chunk in splitter.split_text(company_info):
		docs.append(
			Document(
				page_content=chunk,
				metadata={"source": "company_info.md", "doc_type": "company_overview"},
			)
		)

	for chunk in splitter.split_text(kb_faq):
		docs.append(
			Document(
				page_content=chunk,
				metadata={"source": "abc_knowledge_base.md", "doc_type": "policy_faq"},
			)
		)

	return docs


def load_catalog_documents() -> list[Document]:
	catalog_raw = read_text_file(KB_DIR / "product_catalog.json")
	catalog = json.loads(catalog_raw)

	docs: list[Document] = []

	docs.append(
		Document(
			page_content=(
				f"Company: {catalog.get('company')}\n"
				f"Currency: {catalog.get('currency')}\n"
				f"Last Updated: {catalog.get('last_updated')}\n"
				f"Catalog Version: {catalog.get('catalog_version')}\n"
				f"Total Products: {catalog.get('total_products', len(catalog.get('products', [])))}"
			),
			metadata={"source": "product_catalog.json", "doc_type": "catalog_summary"},
		)
	)

	for product in catalog.get("products", []):
		tags = ", ".join(product.get("tags", []))
		content = (
			f"SKU: {product.get('sku')}\n"
			f"Name: {product.get('name')}\n"
			f"Category: {product.get('category')}\n"
			f"Brand: {product.get('brand')}\n"
			f"Price: {product.get('price')}\n"
			f"MRP: {product.get('mrp')}\n"
			f"Rating: {product.get('rating')}\n"
			f"In Stock: {product.get('in_stock')}\n"
			f"Stock Qty: {product.get('stock_qty')}\n"
			f"Warranty: {product.get('warranty')}\n"
			f"Tags: {tags}"
		)

		docs.append(
			Document(
				page_content=content,
				metadata={
					"source": "product_catalog.json",
					"doc_type": "product",
					"sku": product.get("sku"),
					"category": product.get("category"),
					"brand": product.get("brand"),
					"in_stock": product.get("in_stock"),
				},
			)
		)

	return docs


def build_chroma_db(documents: list[Document], collection_name: str, persist_dir: Path) -> None:
	if persist_dir.exists():
		shutil.rmtree(persist_dir)
	persist_dir.mkdir(parents=True, exist_ok=True)

	embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
	Chroma.from_documents(
		documents=documents,
		embedding=embeddings,
		collection_name=collection_name,
		persist_directory=str(persist_dir),
	)


def main() -> None:
	company_docs = load_company_documents()
	catalog_docs = load_catalog_documents()

	build_chroma_db(company_docs, "abc_company_info", COMPANY_DB_DIR)
	build_chroma_db(catalog_docs, "abc_product_catalog", CATALOG_DB_DIR)

	print(f"Company DB created at: {COMPANY_DB_DIR}")
	print(f"Product DB created at: {CATALOG_DB_DIR}")
	print(f"Company chunks indexed: {len(company_docs)}")
	print(f"Catalog docs indexed: {len(catalog_docs)}")


if __name__ == "__main__":
	main()

