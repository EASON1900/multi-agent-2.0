# 畅扫机器人 Multi-Agent 智能客服

基于 LangGraph Supervisor 编排的多 Agent 智能客服系统，专注于扫地/扫拖一体机器人的产品咨询、故障排查、售后工单与使用报告生成。

## 架构

```
用户 → FastAPI (SSE 流式) → Supervisor Agent
                                 │
         ┌───────────────────────┼───────────────────────┐
         ▼                       ▼                       ▼
   Intent Router          Knowledge RAG           Ticket Handler
   (意图识别/闲聊)         (ChromaDB 知识检索)      (工单创建/查询)
         │                       │                       │
         └───────────────────────┼───────────────────────┘
                                 ▼
                        Compliance Checker
                        (合规审查/风险拦截)
                                 │
                                 ▼
                        Report Generator
                        (使用报告生成)
                                 │
                                 ▼
                           Synthesize
                        (汇总最终回复)
```

**技术栈：**
- **编排框架：** LangGraph (StateGraph + Supervisor 模式)
- **LLM：** 通义千问 (Qwen-Plus) via DashScope
- **短期记忆：** Redis
- **长期记忆 / RAG：** ChromaDB + DashScope Embeddings
- **工具协议：** MCP (Model Context Protocol)
- **链路追踪：** OpenTelemetry
- **Web 框架：** FastAPI + SSE 流式响应

## 快速开始

### 环境要求

- Python 3.10+
- Redis（短期记忆，可选）
- DashScope API Key（通义千问）

### 安装

```bash
# 克隆项目
git clone <repo-url>
cd multi-agent-2.0-main

# 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# 安装依赖
pip install -r requirements.txt

# 配置环境变量
cp .env.example .env
# 编辑 .env，填入你的 DASHSCOPE_API_KEY
```

### 运行

```bash
python -m api.main
```

访问 `http://localhost:8000` 打开 Web 聊天界面。

### Docker

```bash
docker build -t smart-cs-bot .
docker run -p 8000:8000 --env-file .env smart-cs-bot
```

## API

| 端点 | 方法 | 说明 |
|------|------|------|
| `/` | GET | Web 聊天界面 |
| `/api/chat` | POST | 非流式聊天 |
| `/api/chat/stream` | POST | SSE 流式聊天（含 Agent 思考过程） |
| `/api/history/{session_id}` | GET | 获取对话历史 |
| `/api/tools` | GET | MCP 工具发现 |
| `/api/tools/call` | POST | MCP 工具调用 |
| `/api/metrics` | GET | 系统指标 |
| `/health` | GET | 健康检查 |

## 项目结构

```
├── agents/            # Agent 实现
│   ├── supervisor.py       # 编排节点（路由/汇总）
│   ├── intent_router.py    # 意图识别
│   ├── knowledge_rag.py    # RAG 知识检索
│   ├── ticket_handler.py   # 工单处理
│   ├── report_generator.py # 报告生成
│   └── compliance_checker.py # 合规审查
├── api/               # FastAPI 入口
├── config/            # YAML 配置文件
├── data/              # 知识库文档 & 外部数据
├── mcp/               # MCP 工具服务端
├── memory/            # 记忆系统（短期/长期/工作记忆）
├── model/             # LLM/Embedding 模型工厂
├── prompts/           # Prompt 模板
├── static/            # 前端静态文件
├── tracing/           # OpenTelemetry 配置
└── utils/             # 工具函数
```

## License

MIT
