from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph

from agents.classifier_agent import classify_query
from agents.recommendation_agent import run_recommendation_agent
from agents.support_agent import run_support_agent
from config.schema import GraphState, RouteType

load_dotenv()

def latest_user_query(state: GraphState) -> str:
    messages = state.get("messages", [])

    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return message.content

    if not messages:
        return ""
    return messages[-1].content


def classifier_node(state: GraphState) -> GraphState:
    query = latest_user_query(state)
    route = classify_query(query)
    return {"route": route}


def support_node(state: GraphState) -> GraphState:
    query = latest_user_query(state)
    response = run_support_agent(query)
    return {"messages": [AIMessage(content=response)]}


def recommendation_node(state: GraphState) -> GraphState:
    messages = state.get("messages", [])
    query = latest_user_query(state)
    response = run_recommendation_agent(query, messages)
    return {"messages": [AIMessage(content=response)]}


def select_route(state: GraphState) -> RouteType:
    return state.get("route", "recommendation")


graph_builder = StateGraph(GraphState)
graph_builder.add_node("classifier", classifier_node)
graph_builder.add_node("support", support_node)
graph_builder.add_node("recommendation", recommendation_node)

graph_builder.add_edge(START, "classifier")
graph_builder.add_conditional_edges(
    "classifier",
    select_route,
    {
        "support": "support",
        "recommendation": "recommendation",
    },
)
graph_builder.add_edge("support", END)
graph_builder.add_edge("recommendation", END)

app = graph_builder.compile()