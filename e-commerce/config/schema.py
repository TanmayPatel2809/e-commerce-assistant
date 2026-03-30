from typing import Annotated, Literal, NotRequired, TypedDict

from langgraph.graph import add_messages

RouteType = Literal["support", "recommendation"]


class GraphState(TypedDict):
    messages: Annotated[list, add_messages]
    route: NotRequired[RouteType]
