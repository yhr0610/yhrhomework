from typing import Callable
from dataclasses import dataclass

from langchain.agents import create_agent
from langchain.agents.middleware import (
    wrap_model_call,
    wrap_tool_call,
    dynamic_prompt,
    SummarizationMiddleware,
    ModelRequest,
    ModelResponse,
    ToolCallRequest,
)
from langchain.messages import ToolMessage, HumanMessage
from langchain_ollama import ChatOllama
from langchain_core.tools import tool

# ========== 1. 模型 ==========
model_ds = ChatOllama(model="deepseek-r1:8b", base_url="http://192.168.1.105:11434")
model_qwen = ChatOllama(model="qwen3.5:9b", base_url="http://192.168.1.105:11434")

# ========== 2. 运行时上下文 ==========
@dataclass
class Context:
    user_id: str = "default"

# ========== 3. 黑名单 ==========
BLOCKED_TOOLS = {
    "user_001": ["get_weather"],
}

# ========== 4. 基础工具（子 Agent 用）==========
@tool
def get_weather(city: str) -> str:
    """查询城市天气"""
    return f"{city} 今天晴天，22℃。"

@tool
def add(a: int, b: int) -> int:
    """两个整数相加"""
    return a + b

# ========== 5. 中间件①：模型重试 3 次，失败降级到 qwen ==========
@wrap_model_call
def retry_model(
    request: ModelRequest,
    handler: Callable[[ModelRequest], ModelResponse],
) -> ModelResponse:
    error_count = 0
    for _ in range(3):
        try:
            res = handler(request)
            return res
        except Exception as e:
            error_count += 1
            if error_count >= 3:
                request = request.override(model=model_qwen)
                res = handler(request)
                return res
            continue

# ========== 6. 中间件②：工具黑名单 + 重试 3 次，返回真实报错 ==========
@wrap_tool_call
def retry_tool(
    request: ToolCallRequest,
    handler: Callable[[ToolCallRequest], ToolMessage],
) -> ToolMessage:
    user_id = request.runtime.context.user_id
    if user_id in BLOCKED_TOOLS and request.tool_call["name"] in BLOCKED_TOOLS[user_id]:
        return ToolMessage(
            content="工具被禁止调用",
            tool_call_id=request.tool_call["id"],
        )

    error_count = 0
    for _ in range(3):
        try:
            res = handler(request)
            return res
        except Exception as e:
            error_count += 1
            print(f"[工具重试] 第 {error_count} 次失败: {e}")
            if error_count >= 3:
                return ToolMessage(
                    content=f"工具调用失败：{type(e).__name__}: {e}",
                    tool_call_id=request.tool_call["id"],
                    status="error",
                )
            continue

# ========== 7. 中间件③：动态系统提示 ==========
@dynamic_prompt
def system_prompt(request: ModelRequest) -> str:
    return "你是主管，负责判断用户意图，把任务派给合适的子 Agent，拿到结果后汇总回答。"

# ========== 8. 中间件④：上下文压缩 ==========
summarization_middleware = SummarizationMiddleware(
    model=model_qwen,
    trigger=("messages", 10),
    keep=("messages", 4),
)

# ========== 9. 子 Agent：天气专家 ==========
weather_agent = create_agent(
    model=model_qwen,
    tools=[get_weather],
    system_prompt="你是天气专家，只负责回答天气问题。",
)

# ========== 10. 子 Agent：计算专家 ==========
calc_agent = create_agent(
    model=model_qwen,
    tools=[add],
    system_prompt="你是数学计算专家，只负责做加减计算。",
)

# ========== 11. 把子 Agent 包装成工具，给主 Agent 调 ==========
@tool
def ask_weather_agent(task: str) -> str:
    """把天气相关问题交给天气专家子 Agent 处理"""
    res = weather_agent.invoke({"messages": [("user", task)]})
    return res["messages"][-1].content

@tool
def ask_calc_agent(task: str) -> str:
    """把计算相关问题交给计算专家子 Agent 处理"""
    res = calc_agent.invoke({"messages": [("user", task)]})
    return res["messages"][-1].content

# ========== 12. 主 Agent：挂中间件，负责派活 + 汇总 ==========
main_agent = create_agent(
    model=model_ds,
    tools=[ask_weather_agent, ask_calc_agent],
    middleware=[retry_model, retry_tool, system_prompt, summarization_middleware],
    system_prompt="你是主管，负责判断用户意图，把任务派给合适的子 Agent，拿到结果后汇总回答。",
    context_schema=Context,
)

# ========== 13. 调用 ==========
result = main_agent.invoke(
    {"messages": [HumanMessage(content="成都天气怎么样，顺便算一下 1+1")]},
    context=Context(user_id="user_001"),
)
print(result["messages"][-1].content)
