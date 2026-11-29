"""极简本地对话：FastAPI + LangChain + Ollama(qwen3:8b)。"""

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from langchain_core.messages import AIMessage, HumanMessage
from langchain_ollama import ChatOllama
from pydantic import BaseModel

app = FastAPI()
llm = ChatOllama(model="qwen3:8b", base_url="http://127.0.0.1:11434", reasoning=False)
history = []


class ChatRequest(BaseModel):
    message: str


@app.get("/")
def index():
    return FileResponse(Path(__file__).parent / "index.html")


@app.post("/api/chat")
async def chat(req: ChatRequest):
    human = HumanMessage(req.message)
    reply = await llm.ainvoke([*history, human])
    history.extend([human, AIMessage(reply.content)])
    del history[:-20]  # 只保留最近 10 轮
    return {"reply": reply.content}
