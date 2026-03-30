from functools import lru_cache

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from config.schema import RouteType

load_dotenv()


class ClassifierOutput(BaseModel):
    route: RouteType = Field(description="Routing label: support or recommendation")
    reason: str = Field(description="Short reason for the selected route")


@lru_cache(maxsize=1)
def get_classifier_llm() -> ChatOpenAI:
    return ChatOpenAI(model="gpt-5-nano", temperature=0)


@lru_cache(maxsize=1)
def get_structured_classifier():
    return get_classifier_llm().with_structured_output(ClassifierOutput)


def classify_query(query: str) -> RouteType:
    prompt = (
        "You are a query routing classifier for ABC e-commerce assistant.\n"
        "Choose exactly one label for the user query:\n"
        "- support: policies, refunds, returns, order status, shipping, payment, account issues (Only policies , we dont track any orders)\n"
        "- recommendation: product suggestions, comparisons, budget shopping, category discovery\n\n"
        "Anything that is not clearly in recommendation category should be classified as support, even if it's borderline.\n"
        "If it's general greetings or non-specific query, classify as support.\n"
        "Return structured output with route and reason.\n"
        f"User query: {query}\n\n"
        "Choose route carefully."
    )

    try:
        result = get_structured_classifier().invoke(prompt)
        return result.route
    except Exception:
        response = get_classifier_llm().invoke(
            f"{prompt}\nReply with exactly one word: support or recommendation."
        ).content.strip().lower()
        if "support" in response:
            return "support"
        return "recommendation"
