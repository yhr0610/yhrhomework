# yhr-homework · 本地大模型对话应用

一个跑在自己电脑上的 AI 对话网页：**FastAPI** 提供后端，**LangChain** 编排，模型是本地 **Ollama** 上的 **Qwen3-8B**，浏览器打开就能聊。

全程离线推理，不需要 API Key，不产生任何调用费用，数据不出本机。

## 功能

- 极简聊天界面（单个 `index.html`，原生 HTML + JS，不依赖前端框架）
- 后端把对话历史带入上下文，自动保留最近 10 轮
- 关闭 Qwen3 的思考过程（`reasoning=False`），回复更快
- 纯本地推理，支持在 8 GB 显存的消费级显卡上流畅运行（实测约 66–74 tokens/s）

## 技术栈

| 层 | 选型 |
| --- | --- |
| Web 后端 | FastAPI + Uvicorn |
| LLM 编排 | LangChain（`langchain-ollama`） |
| 模型 | Qwen3-8B，Ollama 加载，Q4_K_M 量化（约 5 GB） |
| 前端 | 单文件 `index.html` |

## 目录结构

```
.
├── FAST/
│   ├── main.py            # FastAPI 后端：/ 返回页面，/api/chat 对话接口
│   ├── index.html         # 聊天页面
│   ├── requirements.txt   # Python 依赖
│   └── README.md          # 子目录运行说明
├── .gitignore
├── LICENSE
└── README.md
```

## 环境要求

- Python 3.10+
- [Ollama](https://ollama.com/) 已安装并启动（默认监听 `http://127.0.0.1:11434`）
- 已拉取模型：`ollama pull qwen3:8b`

## 运行

```powershell
cd FAST

# 1) 创建虚拟环境并装依赖
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2) 另开一个终端启动 Ollama（如果还没启动）
ollama serve

# 3) 启动 Web 服务
.\.venv\Scripts\python.exe -m uvicorn main:app --port 8000
```

浏览器打开 <http://127.0.0.1:8000> 即可对话。

## 接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/` | 返回聊天页面 `index.html` |
| `POST` | `/api/chat` | 请求体 `{"message": "你好"}`，返回 `{"reply": "..."}` |

```powershell
curl.exe -X POST http://127.0.0.1:8000/api/chat `
  -H "Content-Type: application/json" `
  -d '{"message":"用一句话介绍你自己"}'
```

## 已知限制

- 对话历史保存在**进程内存**里，服务重启即清空
- 单用户设计，没有鉴权，也**不要**直接暴露到公网
- 每次请求都会把历史拼进 prompt，对话越长越慢、越吃显存
- `num_ctx` 默认 4096，超长对话会被截断

## License

[MIT](LICENSE)
