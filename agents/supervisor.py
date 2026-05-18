"""
Supervisor编排Agent — 扫地机器人多Agent协调者
基于LangGraph StateGraph实现，负责路由决策和结果汇总。
"""
from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver

from agents.intent_router import IntentRouterAgent
from agents.knowledge_rag import KnowledgeRAGAgent
from agents.ticket_handler import TicketHandlerAgent
from agents.compliance_checker import ComplianceCheckerAgent
from agents.report_generator import ReportGeneratorAgent
from memory.working_memory import WorkingMemory
from memory.short_term import ShortTermMemory
from memory.long_term import LongTermMemory
from tracing.otel_config import trace_agent_call


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    user_id: str
    session_id: str
    intent: str
    sub_results: dict[str, Any]
    compliance_passed: bool
    final_response: str
    current_agent: str
    retry_count: int


SUPERVISOR_SYSTEM_PROMPT = """你是一个扫地/扫拖机器人智能客服系统的Supervisor（主管编排Agent）。
你的职责是：
1. 分析用户意图，决定分发给哪个子Agent处理
2. 汇总子Agent的处理结果，生成最终回复
3. 确保所有回复都经过质检审查

可用的子Agent：
- knowledge_rag: 产品咨询、故障排查、选购建议、使用指导、维护保养
- ticket_handler: 退换货、维修申请、配件购买、投诉工单
- report_generator: 使用报告生成与查询
- direct_answer: 闲聊、打招呼、问身份、感谢、告别等与业务无关的对话

根据用户消息，决定下一步路由到哪个Agent。
如果用户仅仅是打招呼（你好、hi）、询问身份（你是谁、你叫什么）、感谢、告别等闲聊内容，请路由到 direct_answer。
"""


class SupervisorNode:
    """Supervisor决策节点"""

    def __init__(self, llm, working_memory: WorkingMemory):
        self.llm = llm
        self.working_memory = working_memory

    @trace_agent_call("supervisor")
    async def route_decision(self, state: AgentState) -> AgentState:
        messages = state["messages"]
        session_id = state.get("session_id", "default")
        context = self.working_memory.get_context(session_id)

        routing_prompt = [
            SystemMessage(content=SUPERVISOR_SYSTEM_PROMPT),
            SystemMessage(content=f"当前工作记忆上下文: {context}"),
            *messages,
            HumanMessage(content=(
                "请分析用户的最新消息，返回应该路由到的Agent名称。"
                "只返回以下之一: knowledge_rag, ticket_handler, report_generator, direct_answer"
            )),
        ]

        response = await self.llm.ainvoke(routing_prompt)
        intent = response.content.strip().lower()

        valid_intents = {"knowledge_rag", "ticket_handler", "report_generator", "direct_answer"}
        if intent not in valid_intents:
            intent = "knowledge_rag"

        self.working_memory.update(session_id, {"last_intent": intent})
        return {**state, "intent": intent, "current_agent": "supervisor"}

    @trace_agent_call("supervisor_direct_answer")
    async def direct_answer(self, state: AgentState) -> AgentState:
        messages = state["messages"]
        session_id = state.get("session_id", "default")

        direct_prompt = [
            SystemMessage(content=(
                "你是畅扫（SmartClean）品牌的智能客服助手。"
                "你专注于扫地机器人、扫拖一体机的产品咨询、故障排查、选购建议和售后支持。"
                "请用友好、热情、简洁的中文回答用户。"
                "如果用户询问超出扫地机范畴的问题，礼貌说明你的服务范围并引导用户提出相关问题。"
            )),
            *messages,
        ]

        response = await self.llm.ainvoke(direct_prompt)
        return {
            **state,
            "sub_results": {
                **state.get("sub_results", {}),
                "direct_answer": response.content,
            },
        }

    @trace_agent_call("supervisor_synthesize")
    async def synthesize_response(self, state: AgentState) -> AgentState:
        sub_results = state.get("sub_results", {})
        compliance_info = sub_results.get("compliance", {})
        compliance_passed = compliance_info.get("passed", True) if isinstance(compliance_info, dict) else state.get("compliance_passed", True)
        risk_level = compliance_info.get("risk_level", "low") if isinstance(compliance_info, dict) else "low"

        # 只有 high risk 才拦截回复
        if not compliance_passed and risk_level == "high":
            violations_str = "；".join(compliance_info.get("violations", [])) if isinstance(compliance_info, dict) else ""
            final_response = (
                "抱歉，您的请求涉及安全风险或敏感信息，已转交人工客服处理。"
                f"如有疑问请联系客服热线。"
            )
        else:
            result_parts = []
            for agent_name, result in sub_results.items():
                if isinstance(result, str) and result:
                    result_parts.append(result)
            final_response = "\n\n".join(result_parts) if result_parts else "抱歉，暂时无法处理您的请求，请稍后重试。"

            # medium risk 只记录不拦截，在日志中标注
            if not compliance_passed and risk_level == "medium":
                violations_str = "；".join(compliance_info.get("violations", [])) if isinstance(compliance_info, dict) else ""
                print(f"[合规提醒] 会话{state.get('session_id', '?')} 回复存在中等风险: {violations_str}")

        return {
            **state,
            "final_response": final_response,
            "messages": [AIMessage(content=final_response)],
        }


def route_to_agent(state: AgentState) -> str:
    intent = state.get("intent", "knowledge_rag")
    route_map = {
        "knowledge_rag": "knowledge_rag",
        "ticket_handler": "ticket_handler",
        "report_generator": "report_generator",
        "direct_answer": "direct_answer",
    }
    return route_map.get(intent, "knowledge_rag")


def create_supervisor_graph(
    llm=None,
    working_memory: WorkingMemory | None = None,
    short_term_memory: ShortTermMemory | None = None,
    long_term_memory: LongTermMemory | None = None,
    enable_checkpointing: bool = True,
) -> StateGraph:
    """构建扫地机器人Supervisor编排的多Agent StateGraph。"""
    if llm is None:
        from model.factory import chat_model as default_llm
        llm = default_llm
    if working_memory is None:
        working_memory = WorkingMemory()

    supervisor = SupervisorNode(llm, working_memory)

    knowledge_agent = KnowledgeRAGAgent(llm, long_term_memory)
    ticket_agent = TicketHandlerAgent(llm)
    compliance_agent = ComplianceCheckerAgent(llm)
    report_agent = ReportGeneratorAgent(llm)

    graph = StateGraph(AgentState)

    graph.add_node("supervisor_route", supervisor.route_decision)
    graph.add_node("knowledge_rag", knowledge_agent.process)
    graph.add_node("ticket_handler", ticket_agent.process)
    graph.add_node("report_generator", report_agent.process)
    graph.add_node("direct_answer", supervisor.direct_answer)
    graph.add_node("compliance_check", compliance_agent.process)
    graph.add_node("synthesize", supervisor.synthesize_response)

    graph.set_entry_point("supervisor_route")

    graph.add_conditional_edges(
        "supervisor_route", route_to_agent,
        {
            "knowledge_rag": "knowledge_rag",
            "ticket_handler": "ticket_handler",
            "report_generator": "report_generator",
            "direct_answer": "direct_answer",
        },
    )

    graph.add_edge("knowledge_rag", "compliance_check")
    graph.add_edge("ticket_handler", "compliance_check")
    graph.add_edge("report_generator", "compliance_check")
    graph.add_edge("direct_answer", "compliance_check")
    graph.add_edge("compliance_check", "synthesize")
    graph.add_edge("synthesize", END)

    checkpointer = MemorySaver() if enable_checkpointing else None
    return graph.compile(checkpointer=checkpointer)
