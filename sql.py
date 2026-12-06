from typing import TypedDict
from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, START, END

llm = ChatOllama(
    model="qwen3.5:9b",
    temperature=0,
    base_url="http://localhost:11434"
)

class SqlState(TypedDict):
    question: str
    pass_check: bool
    schema: str
    sql: str
    sql_valid: bool
    result: str
    answer: str
    error: str
    retry: int

# 1. 意图/权限校验
def check_permission(state: SqlState) -> SqlState:
    ans = llm.invoke(f"用户问题：{state['question']}\n判断是否为只读查询请求，只回答 yes/no。").content.strip().lower()
    state["pass_check"] = ans == "yes"
    return state

# 2. Schema 检索
def get_schema(state: SqlState) -> SqlState:
    state["schema"] = "customers(id,name,city); orders(id,customer_id,amount,order_date)"
    return state

# 3. SQL 生成
def gen_sql(state: SqlState) -> SqlState:
    msg = llm.invoke(f"表结构：{state['schema']}\n问题：{state['question']}\n只输出一条 SELECT SQL。")
    state["sql"] = msg.content.strip().replace("```sql","").replace("```","")
    return state

# 4. 多层 SQL 校验
def sql_validator(state: SqlState) -> SqlState:
    sql = state["sql"].lower()
    if not sql.startswith("select"):
        state["sql_valid"] = False
        state["error"] = "只允许查询"
        return state
    if any(w in sql for w in ["drop","delete","update","insert","alter","truncate"]):
        state["sql_valid"] = False
        state["error"] = "危险操作"
        return state
    state["sql_valid"] = True
    state["error"] = ""
    return state

# 5. EXPLAIN + 执行（模拟）
def explain_and_run(state: SqlState) -> SqlState:
    state["result"] = "[(张三, 成都), (王五, 成都)]"
    state["error"] = ""
    return state

# 6. 结果校验
def result_check(state: SqlState) -> str:
    if state["error"] == "" and state["result"]:
        return "answer"
    state["retry"] += 1
    return "give_up" if state["retry"] >= 3 else "retry"

# 7. 自然语言回答
def answer(state: SqlState) -> SqlState:
    state["answer"] = llm.invoke(f"问题：{state['question']}\n结果：{state['result']}\n一句中文回答。").content
    return state

def reject(state: SqlState) -> SqlState:
    state["answer"] = "权限不允许，无法查询。"
    return state

def fail(state: SqlState) -> SqlState:
    state["answer"] = "查询失败，请换个问题。"
    return state

graph = StateGraph(SqlState)
graph.add_node("check_permission", check_permission)
graph.add_node("get_schema", get_schema)
graph.add_node("gen_sql", gen_sql)
graph.add_node("sql_validator", sql_validator)
graph.add_node("explain_and_run", explain_and_run)
graph.add_node("answer", answer)
graph.add_node("reject", reject)
graph.add_node("fail", fail)

graph.add_edge(START, "check_permission")
graph.add_conditional_edges("check_permission", lambda s: "get_schema" if s["pass_check"] else "reject",
                            {"get_schema":"get_schema","reject":"reject"})
graph.add_edge("get_schema", "gen_sql")
graph.add_edge("gen_sql", "sql_validator")
graph.add_conditional_edges("sql_validator", lambda s: "explain_and_run" if s["sql_valid"] else "gen_sql",
                            {"explain_and_run":"explain_and_run","gen_sql":"gen_sql"})
graph.add_conditional_edges("explain_and_run", result_check,
                            {"answer":"answer","retry":"gen_sql","give_up":"fail"})
graph.add_edge("answer", END)
graph.add_edge("reject", END)
graph.add_edge("fail", END)

app = graph.compile()

if __name__ == "__main__":
    out = app.invoke({
        "question": "成都有哪些客户？",
        "pass_check": False, "schema": "", "sql": "",
        "sql_valid": False, "result": "", "answer": "",
        "error": "", "retry": 0
    })
    print("SQL:", out["sql"])
    print("回答:", out["answer"])

