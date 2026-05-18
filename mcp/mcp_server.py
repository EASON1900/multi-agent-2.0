"""
MCP工具协议服务端 — 扫地机器人客服工具集
遵循Anthropic MCP标准，通过JSON-RPC 2.0提供工具注册/发现/调用能力。
"""
from __future__ import annotations

import os
import json
import uuid
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Awaitable
from datetime import datetime

import requests


@dataclass
class ToolDefinition:
    name: str
    description: str
    input_schema: dict[str, Any]
    handler: Callable[..., Awaitable[Any]]
    category: str = "general"
    requires_auth: bool = False


@dataclass
class ToolCallResult:
    tool_name: str
    success: bool
    result: Any = None
    error: str | None = None
    duration_ms: float = 0.0
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


class MCPToolServer:
    """MCP工具服务端。"""

    def __init__(self):
        self._tools: dict[str, ToolDefinition] = {}
        self._call_log: list[ToolCallResult] = []

    def register_tool(self, tool: ToolDefinition) -> None:
        self._tools[tool.name] = tool

    def register(self, name: str, description: str, input_schema: dict[str, Any],
                 category: str = "general", requires_auth: bool = False) -> Callable:
        def decorator(func: Callable[..., Awaitable[Any]]) -> Callable:
            tool = ToolDefinition(name=name, description=description,
                                  input_schema=input_schema, handler=func,
                                  category=category, requires_auth=requires_auth)
            self._tools[name] = tool
            return func
        return decorator

    def list_tools(self, category: str | None = None) -> list[dict]:
        tools = []
        for tool in self._tools.values():
            if category and tool.category != category:
                continue
            tools.append({
                "name": tool.name,
                "description": tool.description,
                "inputSchema": tool.input_schema,
                "category": tool.category,
            })
        return tools

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> ToolCallResult:
        import time
        tool = self._tools.get(name)
        if tool is None:
            result = ToolCallResult(tool_name=name, success=False,
                                    error=f"Tool '{name}' not found. Available: {list(self._tools.keys())}")
            self._call_log.append(result)
            return result

        start = time.time()
        try:
            output = await tool.handler(**arguments)
            duration_ms = (time.time() - start) * 1000
            result = ToolCallResult(tool_name=name, success=True, result=output, duration_ms=duration_ms)
        except Exception as e:
            duration_ms = (time.time() - start) * 1000
            result = ToolCallResult(tool_name=name, success=False, error=str(e), duration_ms=duration_ms)

        self._call_log.append(result)
        return result

    async def handle_jsonrpc(self, request: dict) -> dict:
        method = request.get("method", "")
        params = request.get("params", {})
        req_id = request.get("id", 1)

        try:
            if method == "tools/list":
                result = self.list_tools(category=params.get("category"))
            elif method == "tools/call":
                call_result = await self.call_tool(params.get("name", ""), params.get("arguments", {}))
                result = {"success": call_result.success, "result": call_result.result, "error": call_result.error}
            elif method == "ping":
                result = {"status": "ok"}
            else:
                return {"jsonrpc": "2.0", "error": {"code": -32601, "message": f"Method not found: {method}"}, "id": req_id}
            return {"jsonrpc": "2.0", "result": result, "id": req_id}
        except Exception as e:
            return {"jsonrpc": "2.0", "error": {"code": -32603, "message": str(e)}, "id": req_id}

    def get_call_log(self, last_n: int = 100) -> list[dict]:
        return [{"tool": r.tool_name, "success": r.success, "duration_ms": r.duration_ms,
                 "timestamp": r.timestamp, "error": r.error} for r in self._call_log[-last_n:]]


def create_default_tools(server: MCPToolServer) -> MCPToolServer:
    """注册扫地机器人MCP工具集"""

    AMAP_KEY = os.getenv("AMAP_API_KEY", "")

    @server.register(
        name="rag_search",
        description="从扫地机器人知识库检索专业资料（故障排查、选购指南、保养维护等）",
        input_schema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "检索查询词"},
                "top_k": {"type": "integer", "description": "返回数量", "default": 3},
            },
            "required": ["query"],
        },
        category="knowledge",
    )
    async def rag_search(query: str, top_k: int = 3) -> list[dict]:
        return [{"content": f"关于'{query}'的知识库检索结果", "source": "knowledge_base", "score": 0.95}]

    @server.register(
        name="get_weather",
        description="通过高德地图API获取指定城市的实时天气（温度、湿度、风向等），用于判断环境是否适合机器人使用",
        input_schema={
            "type": "object",
            "properties": {"city": {"type": "string", "description": "城市名称或城市编码(adcode)"}},
            "required": ["city"],
        },
        category="utility",
    )
    async def get_weather(city: str) -> str:
        url = "https://restapi.amap.com/v3/weather/weatherInfo"
        resp = requests.get(url, params={"key": AMAP_KEY, "city": city, "extensions": "base"}, timeout=5)
        data = resp.json()
        if data.get("status") == "1" and data.get("lives"):
            live = data["lives"][0]
            return (f"城市：{live.get('city', city)}，天气：{live.get('weather', '未知')}，"
                    f"温度：{live.get('temperature', '未知')}℃，湿度：{live.get('humidity', '未知')}%，"
                    f"风向：{live.get('winddirection', '未知')}，风力：{live.get('windpower', '未知')}级")
        return f"查询{city}天气失败"

    @server.register(
        name="get_user_location",
        description="通过IP定位获取用户当前所在城市",
        input_schema={"type": "object", "properties": {}},
        category="utility",
    )
    async def get_user_location() -> str:
        url = "https://restapi.amap.com/v3/ip"
        resp = requests.get(url, params={"key": AMAP_KEY}, timeout=5)
        data = resp.json()
        if data.get("status") == "1":
            city = data.get("city", "") or data.get("province", "")
            adcode = data.get("adcode", "")
            return f"城市：{city if city else '未知'}，城市编码：{adcode if adcode else '未知'}"
        return "无法获取当前位置"

    @server.register(
        name="ticket_create",
        description="创建售后工单（维修/换货/退货/保养/配件购买）",
        input_schema={
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "description": {"type": "string"},
                "priority": {"type": "string", "enum": ["low", "medium", "high", "urgent"]},
                "category": {"type": "string", "enum": ["repair", "replacement", "return", "maintenance", "parts_purchase", "complaint"]},
            },
            "required": ["title", "description"],
        },
        category="ticket",
    )
    async def ticket_create(title: str, description: str, priority: str = "medium", category: str = "repair") -> dict:
        return {
            "ticket_id": f"TK-{uuid.uuid4().hex[:8].upper()}",
            "title": title, "status": "created",
            "priority": priority, "category": category,
        }

    @server.register(
        name="device_error_lookup",
        description="查询扫地机器人错误码含义及解决方法",
        input_schema={
            "type": "object",
            "properties": {"error_code": {"type": "string", "description": "错误码"}},
            "required": ["error_code"],
        },
        category="knowledge",
    )
    async def device_error_lookup(error_code: str) -> dict:
        error_db = {
            "E001": {"meaning": "激光雷达异常", "solution": "请检查激光雷达是否被遮挡或卡住，重启机器尝试恢复"},
            "E002": {"meaning": "边刷过载", "solution": "请清理边刷上缠绕的毛发和异物"},
            "E003": {"meaning": "滚刷过载", "solution": "请清理滚刷两端的毛发缠绕，确保滚刷能自由转动"},
            "E004": {"meaning": "风机异常", "solution": "请检查尘盒是否安装到位，出风口是否堵塞"},
            "E005": {"meaning": "充电故障", "solution": "请清理充电座和机器底部的充电触点，确保接触良好"},
            "E006": {"meaning": "悬崖传感器异常", "solution": "请清洁机器底部的悬崖传感器，避免在深色地毯上使用"},
            "E007": {"meaning": "轮组过载", "solution": "请检查驱动轮是否有异物卡住，清理轮子上的毛发"},
            "E008": {"meaning": "水箱异常", "solution": "请检查水箱是否安装到位，水路是否有堵塞"},
        }
        return error_db.get(error_code.upper(), {"meaning": "未知错误码", "solution": "请联系人工客服获取帮助"})

    return server
