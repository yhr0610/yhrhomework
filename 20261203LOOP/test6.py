# langgraph 版 tool_loop + 多轮记忆（极简版）

from typing import Annotated, TypedDict

from langchain.tools import tool
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, ToolMessage

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver

model = ChatOllama(model="qwen3.5:9b", base_url="http://192.168.1.105:11434")


@tool
def get_weather(city: str) -> str:
    """获取城市天气"""
    return f"The weather in {city} is sunny."


@tool
def add(a: int, b: int) -> int:
    """相加"""
    return a + b


tools = [get_weather, add]
model_with_tools = model.bind_tools(tools)


class State(TypedDict):
    # add_messages 表示新消息追加进历史，而不是覆盖，这就是记忆
    messages: Annotated[list, add_messages]


def chat_node(state: State):
    return {"messages": [model_with_tools.invoke(state["messages"])]}


def tool_node(state: State):
    outputs = []
    for call in state["messages"][-1].tool_calls:
        result = {t.name: t for t in tools}[call["name"]].invoke(call["args"])
        outputs.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
    return {"messages": outputs}


def should_continue(state: State) -> str:
    # 条件边：还要调工具就回 tools，否则这一轮结束
    return "tools" if state["messages"][-1].tool_calls else END


graph = StateGraph(State)
graph.add_node("chat", chat_node)
graph.add_node("tools", tool_node)
graph.add_edge(START, "chat")
graph.add_conditional_edges("chat", should_continue, ["tools", END])
graph.add_edge("tools", "chat")

app = graph.compile(checkpointer=InMemorySaver())

# 同一个 thread_id 就是同一段记忆，换一个 id 就是新会话
config = {"configurable": {"thread_id": "1"}}

while True:
    user_input = input("请输入你的问题: ")
    if user_input == "exit":
        break
    res = app.invoke({"messages": [HumanMessage(content=user_input)]}, config=config)
    print(res["messages"][-1].content)
