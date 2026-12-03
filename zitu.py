from typing import Annotated, TypedDict
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver

llm = ChatOllama(model="qwen3.5:9b", base_url="http://192.168.1.105:11434")

class State(TypedDict):
    messages: Annotated[list, add_messages]
    agent_type: str

# ---------- 子图1：计算 Agent ----------
def calc_node(state: State):
    prompt = "你是计算助手，负责回答数学计算问题。"
    res = llm.invoke([HumanMessage(content=prompt), *state["messages"]])
    return {"messages": [res]}

g_calc = StateGraph(State)
g_calc.add_node("calc", calc_node)
g_calc.add_edge(START, "calc")
g_calc.add_edge("calc", END)
sub_calc = g_calc.compile()

# ---------- 子图2：天气 Agent ----------
def weather_node(state: State):
    prompt = "你是天气助手，负责回答天气相关问题。"
    res = llm.invoke([HumanMessage(content=prompt), *state["messages"]])
    return {"messages": [res]}

g_weather = StateGraph(State)
g_weather.add_node("weather", weather_node)
g_weather.add_edge(START, "weather")
g_weather.add_edge("weather", END)
sub_weather = g_weather.compile()

# ---------- 子图3：总结 Agent ----------
def summary_node(state: State):
    prompt = "你是总结助手，把对话内容简洁总结。"
    res = llm.invoke([HumanMessage(content=prompt), *state["messages"]])
    return {"messages": [res]}

g_summary = StateGraph(State)
g_summary.add_node("summary", summary_node)
g_summary.add_edge(START, "summary")
g_summary.add_edge("summary", END)
sub_summary = g_summary.compile()

# ---------- 子图4：兜底 Agent ----------
def fallback_node(state: State):
    prompt = "你是通用助手，回答用户的各种问题。"
    res = llm.invoke([HumanMessage(content=prompt), *state["messages"]])
    return {"messages": [res]}

g_fallback = StateGraph(State)
g_fallback.add_node("fallback", fallback_node)
g_fallback.add_edge(START, "fallback")
g_fallback.add_edge("fallback", END)
sub_fallback = g_fallback.compile()

# ---------- 主 Agent：分类 + 路由 ----------
def master_node(state: State):
    prompt = """判断用户问题类型，只输出一个词，不要解释：
    calc / weather / summary
    如果不属于这三类，输出 other
    """
    res = llm.invoke([HumanMessage(content=prompt), *state["messages"]])
    return {"agent_type": res.content.strip()}

def route(state: State):
    t = state["agent_type"]
    if t == "calc":
        return "sub_calc"
    elif t == "weather":
        return "sub_weather"
    elif t == "summary":
        return "sub_summary"
    return "sub_fallback"

# ---------- 父图 ----------
root = StateGraph(State)
root.add_node("master", master_node)
root.add_node("sub_calc", sub_calc)
root.add_node("sub_weather", sub_weather)
root.add_node("sub_summary", sub_summary)
root.add_node("sub_fallback", sub_fallback)

root.add_edge(START, "master")
root.add_conditional_edges(
    "master",
    route,
    ["sub_calc", "sub_weather", "sub_summary", "sub_fallback"]
)

app = root.compile(checkpointer=InMemorySaver())
config = {"configurable": {"thread_id": "1"}}

while True:
    q = input("用户：")
    if q == "exit":
        break
    res = app.invoke({"messages": [HumanMessage(content=q)]}, config=config)
    print("Agent：", res["messages"][-1].content)
