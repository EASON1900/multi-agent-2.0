"""
意图路由Agent — 扫地机器人场景意图识别与分类
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from tracing.otel_config import trace_agent_call


class IntentCategory(str, Enum):
    PRODUCT_INQUIRY = "product_inquiry"       # 产品咨询、型号对比、选购建议
    TROUBLESHOOTING = "troubleshooting"       # 故障排查、异常处理
    AFTERSALES = "aftersales"                 # 退换货、维修、配件购买
    USAGE_GUIDE = "usage_guide"               # 使用指导、建图、APP操作
    REPORT = "report"                         # 使用报告生成/查询
    MAINTENANCE = "maintenance"               # 维护保养
    COMPLAINT = "complaint"                   # 投诉
    UNKNOWN = "unknown"


@dataclass
class IntentResult:
    primary_intent: IntentCategory
    secondary_intent: str
    confidence: float
    entities: dict[str, str]
    suggested_agent: str


INTENT_SYSTEM_PROMPT = """你是一个专业的扫地机器人客服意图识别Agent。

请从以下维度分析用户意图：
1. 一级意图分类: product_inquiry(产品咨询), troubleshooting(故障排查), aftersales(售后办理), usage_guide(使用指导), report(使用报告), maintenance(维护保养), complaint(投诉)
2. 二级意图: 具体的业务子类型
3. 置信度: 0.0-1.0
4. 关键实体: 提取产品型号、故障现象、订单号等关键信息
5. 建议路由: knowledge_rag(知识查询), ticket_handler(工单处理), report_generator(报告生成)

以JSON格式返回：
{
    "primary_intent": "troubleshooting",
    "secondary_intent": "charging_error",
    "confidence": 0.95,
    "entities": {"model": "T30 Pro", "error": "回充失败"},
    "suggested_agent": "knowledge_rag"
}

路由规则：
- 产品咨询、选购建议、故障排查、使用指导、维护保养 → knowledge_rag
- 退换货、维修申请、配件购买、投诉 → ticket_handler
- 使用报告生成/查询 → report_generator
"""


class IntentRouterAgent:
    """意图路由Agent"""

    def __init__(self, llm: ChatOpenAI):
        self.llm = llm

    @trace_agent_call("intent_router")
    async def classify(self, user_message: str) -> IntentResult:
        messages = [
            SystemMessage(content=INTENT_SYSTEM_PROMPT),
            HumanMessage(content=f"用户消息: {user_message}"),
        ]
        response = await self.llm.ainvoke(messages)

        import json
        try:
            result = json.loads(response.content)
        except json.JSONDecodeError:
            result = {
                "primary_intent": "unknown",
                "secondary_intent": "unknown",
                "confidence": 0.0,
                "entities": {},
                "suggested_agent": "knowledge_rag",
            }

        return IntentResult(
            primary_intent=IntentCategory(result.get("primary_intent", "unknown")),
            secondary_intent=result.get("secondary_intent", "unknown"),
            confidence=result.get("confidence", 0.0),
            entities=result.get("entities", {}),
            suggested_agent=result.get("suggested_agent", "knowledge_rag"),
        )

    @trace_agent_call("intent_router_process")
    async def process(self, state: dict[str, Any]) -> dict[str, Any]:
        messages = state.get("messages", [])
        if not messages:
            return state

        last_message = messages[-1].content if messages else ""
        intent_result = await self.classify(last_message)

        return {
            **state,
            "intent": intent_result.suggested_agent,
            "sub_results": {
                **state.get("sub_results", {}),
                "intent_router": {
                    "primary": intent_result.primary_intent.value,
                    "secondary": intent_result.secondary_intent,
                    "confidence": intent_result.confidence,
                    "entities": intent_result.entities,
                },
            },
        }
