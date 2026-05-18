"""
FastAPI入口 — 扫地机器人Multi-Agent智能客服
提供 REST API + SSE 流式响应
"""
from __future__ import annotations

import json
import os
import uuid
from contextlib import asynccontextmanager
from typing import Any, AsyncGenerator

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from model.factory import chat_model
from agents.supervisor import create_supervisor_graph
from memory.working_memory import WorkingMemory
from memory.short_term import ShortTermMemory
from memory.long_term import LongTermMemory
from mcp.mcp_server import MCPToolServer, create_default_tools
from tracing.otel_config import init_tracer, AgentMetrics

load_dotenv()

working_memory = WorkingMemory()
short_term_memory = ShortTermMemory(redis_url=os.getenv("REDIS_URL", "redis://localhost:6379/0"))
long_term_memory = LongTermMemory(
    persist_directory=os.getenv("CHROMA_PERSIST_DIR", "./chroma_db"),
    collection_name=os.getenv("CHROMA_COLLECTION_NAME", "robot_vacuum"),
)
mcp_server = create_default_tools(MCPToolServer())
metrics = AgentMetrics()
graph = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global graph

    init_tracer(
        service_name=os.getenv("OTEL_SERVICE_NAME", "smart-cs-robot-vacuum"),
        otlp_endpoint=os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT"),
    )

    loaded = long_term_memory.load_document("data")
    print(f"[启动] 知识库加载完成，共导入 {loaded} 条文档片段")

    graph = create_supervisor_graph(
        llm=chat_model,
        working_memory=working_memory,
        short_term_memory=short_term_memory,
        long_term_memory=long_term_memory,
    )
    print("[启动] Multi-Agent Graph 构建完成")

    yield


app = FastAPI(
    title="畅扫机器人智能客服 — Multi-Agent版",
    description="基于LangGraph Supervisor编排的多Agent扫地机器人智能客服系统",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="static", html=True), name="static")


class ChatRequest(BaseModel):
    message: str
    user_id: str = "anonymous"
    session_id: str | None = None


class ChatResponse(BaseModel):
    response: str
    session_id: str
    intent: str
    compliance_passed: bool


@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """主聊天接口 — 非流式"""
    if graph is None:
        raise HTTPException(status_code=503, detail="系统初始化中")

    session_id = request.session_id or str(uuid.uuid4())
    await short_term_memory.add_message(session_id, "user", request.message)

    from langchain_core.messages import HumanMessage

    initial_state = {
        "messages": [HumanMessage(content=request.message)],
        "user_id": request.user_id,
        "session_id": session_id,
        "intent": "",
        "sub_results": {},
        "compliance_passed": True,
        "final_response": "",
        "current_agent": "",
        "retry_count": 0,
    }

    config = {"configurable": {"thread_id": session_id}}

    try:
        result = await graph.ainvoke(initial_state, config=config)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"处理失败: {str(e)}")

    final_response = result.get("final_response", "系统处理异常，请稍后重试")
    await short_term_memory.add_message(session_id, "assistant", final_response)

    return ChatResponse(
        response=final_response,
        session_id=session_id,
        intent=result.get("intent", "unknown"),
        compliance_passed=result.get("compliance_passed", True),
    )


AGENT_LABELS = {
    "supervisor_route": ("supervisor", "正在分析意图..."),
    "knowledge_rag": ("knowledge_rag", "正在检索知识库..."),
    "ticket_handler": ("ticket_handler", "正在创建工单..."),
    "report_generator": ("report_generator", "正在生成报告..."),
    "direct_answer": ("direct_answer", "正在思考回答..."),
    "compliance_check": ("compliance_check", "正在合规审查..."),
    "synthesize": ("supervisor", "正在汇总回复..."),
}


def _sse(data: dict[str, Any]) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.post("/api/chat/stream")
async def chat_stream(request: ChatRequest):
    """主聊天接口 — SSE 流式输出，包含Agent思考过程"""
    if graph is None:
        raise HTTPException(status_code=503, detail="系统初始化中")

    session_id = request.session_id or str(uuid.uuid4())
    await short_term_memory.add_message(session_id, "user", request.message)

    from langchain_core.messages import HumanMessage

    initial_state = {
        "messages": [HumanMessage(content=request.message)],
        "user_id": request.user_id,
        "session_id": session_id,
        "intent": "",
        "sub_results": {},
        "compliance_passed": True,
        "final_response": "",
        "current_agent": "",
        "retry_count": 0,
    }

    config = {"configurable": {"thread_id": session_id}}

    async def generate():
        final_response = ""
        intent = ""
        compliance_passed = True
        try:
            async for event in graph.astream_events(initial_state, config=config, version="v2"):
                kind = event.get("event", "")
                name = event.get("name", "")

                # Emit thinking event when a node starts
                if kind == "on_chain_start" and name in AGENT_LABELS:
                    agent, msg = AGENT_LABELS[name]
                    yield _sse({"type": "thinking", "agent": agent, "message": msg})

                # Capture final state from synthesize node
                if kind == "on_chain_end" and name == "synthesize":
                    output = event.get("data", {}).get("output", {})
                    if isinstance(output, dict):
                        final_response = output.get("final_response", "")
                        intent = output.get("intent", "")
                        compliance_passed = output.get("compliance_passed", True)

            if not final_response:
                final_response = "抱歉，暂时无法处理您的请求，请稍后重试。"

            await short_term_memory.add_message(session_id, "assistant", final_response)
            yield _sse({
                "type": "response",
                "intent": intent,
                "compliance": compliance_passed,
                "content": final_response,
                "session_id": session_id,
            })
            yield _sse({"type": "done"})
        except Exception as e:
            yield _sse({"type": "error", "message": f"抱歉，服务暂时不可用：{str(e)}"})
            yield _sse({"type": "done"})

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/history/{session_id}")
async def get_history(session_id: str):
    """获取对话历史"""
    history = await short_term_memory.get_history(session_id)
    return {"session_id": session_id, "messages": history}


@app.get("/api/tools")
async def list_tools():
    """MCP工具发现接口"""
    return {"tools": mcp_server.list_tools()}


@app.post("/api/tools/call")
async def call_tool(request: dict):
    """MCP工具调用接口"""
    result = await mcp_server.call_tool(
        name=request.get("name", ""),
        arguments=request.get("arguments", {}),
    )
    return {
        "success": result.success,
        "result": result.result,
        "error": result.error,
        "duration_ms": result.duration_ms,
    }


@app.get("/api/metrics")
async def get_metrics():
    """获取系统指标"""
    return {
        "agent_metrics": metrics.get_summary(),
        "tool_call_log": mcp_server.get_call_log(last_n=20),
    }


@app.get("/")
async def root():
    return RedirectResponse(url="/static/index.html")


@app.post("/api/test/compliance")
async def test_compliance(request: dict):
    """直接测试合规审查（绕过聊天管道）"""
    content = request.get("content", "")
    if not content:
        return {"error": "content required"}

    from agents.compliance_checker import ComplianceCheckerAgent
    checker = ComplianceCheckerAgent(chat_model)
    result = await checker.full_check(content)
    return {
        "passed": result.passed,
        "risk_level": result.risk_level,
        "violations": result.violations,
        "suggestions": result.suggestions,
    }


@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "畅扫机器人智能客服 Multi-Agent", "version": "2.0.0"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api.main:app",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
        reload=True,
    )
