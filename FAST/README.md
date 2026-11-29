# 本地千问极简对话

两个文件：`main.py` 是 FastAPI 后端，`index.html` 是聊天页面。

## 运行

```powershell
cd FAST
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 另开一个终端启动 Ollama（若未运行）
ollama serve

.\.venv\Scripts\python.exe -m uvicorn main:app --port 8000
```

打开 <http://127.0.0.1:8000>。

## 说明

- `GET /` 返回 `index.html`，`POST /api/chat` 接收 `{"message": "..."}`，返回 `{"reply": "..."}`。
- 对话历史存在内存里，只保留最近 10 轮；重启服务即清空。
- `reasoning=False` 关闭 Qwen3 思考过程，回复更快。
