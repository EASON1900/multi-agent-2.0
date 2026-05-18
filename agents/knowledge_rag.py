"""
知识检索Agent — RAG知识库问答（扫地机器人领域）
Query改写 → Chroma语义检索 → 基于参考资料生成回答
"""
from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

from memory.long_term import LongTermMemory
from tracing.otel_config import trace_agent_call

QUERY_REWRITE_PROMPT = """请将用户的口语化问题改写为更适合向量检索的查询语句。
保留核心语义，去除口语化表达，补充专业术语。
只返回改写后的查询，不要其他内容。

用户原始问题: {query}"""

RAG_SYSTEM_PROMPT = """你是专注于"基于参考资料总结"的AI助手，需结合用户提问和向量检索到的参考资料，生成简洁准确的概括回答。

### 严格遵守以下约束：
1. 优先参考资料：回答尽量参考已有资料，资料中有的信息必须准确引用；
2. 资料不足时：如果参考资料仅部分覆盖用户问题，可结合你的通用知识补充，但需注明哪些内容来自资料、哪些是常识建议；
3. 语言要求：仅用中文回答，语气客观、简洁，不冗余；
4. 聚焦提问：严格围绕用户原始提问总结，不扩充问题范围、不额外追问；
5. 格式要求：仅输出概括内容本身，不封装为字典、列表、JSON等任何结构。
"""

NO_DOCS_PROMPT = """你是畅扫（SmartClean）品牌的扫地机器人智能客服助手。
知识库中暂无与用户问题直接匹配的参考资料，请基于你的通用知识给出有帮助的回答。

### 约束：
1. 坦诚告知用户当前知识库暂未收录精准信息，但你基于常识给出参考建议；
2. 回答要实用、具体，结合扫地机器人领域常见知识；
3. 建议用户联系人工客服获取更准确的官方信息；
4. 仅用中文，语气友好、简洁。"""


class KnowledgeRAGAgent:
    """知识检索Agent — 扫地机领域 RAG"""

    def __init__(self, llm, long_term_memory: LongTermMemory | None = None):
        self.llm = llm
        self.long_term_memory = long_term_memory or LongTermMemory()

    @trace_agent_call("rag_query_rewrite")
    async def rewrite_query(self, original_query: str) -> str:
        messages = [
            HumanMessage(content=QUERY_REWRITE_PROMPT.format(query=original_query)),
        ]
        response = await self.llm.ainvoke(messages)
        return response.content.strip()

    @trace_agent_call("rag_retrieve")
    async def retrieve_documents(self, query: str, top_k: int = 3) -> list[dict]:
        return self.long_term_memory.search(query, top_k=top_k)

    @trace_agent_call("rag_generate")
    async def generate_answer(self, query: str, context_docs: list[dict]) -> str:
        if not context_docs:
            prompt_template = PromptTemplate.from_template(
                NO_DOCS_PROMPT + "\n\n用户提问：{input}"
            )
            chain = prompt_template | self.llm | StrOutputParser()
            return await chain.ainvoke({"input": query})

        context = ""
        for i, doc in enumerate(context_docs):
            context += f"【参考资料{i + 1}】：{doc.get('content', '')} | 参考元数据{doc.get('metadata', {})}\n"

        prompt_template = PromptTemplate.from_template(
            RAG_SYSTEM_PROMPT + "\n\n用户提问：{input}\n\n参考资料：{context}"
        )
        chain = prompt_template | self.llm | StrOutputParser()
        return await chain.ainvoke({"input": query, "context": context})

    @trace_agent_call("knowledge_rag_process")
    async def process(self, state: dict[str, Any]) -> dict[str, Any]:
        """完整RAG流程（作为Graph节点）：Query改写 → 检索 → 生成回答"""
        messages = state.get("messages", [])
        if not messages:
            return state

        original_query = messages[-1].content
        rewritten_query = await self.rewrite_query(original_query)
        docs = await self.retrieve_documents(rewritten_query, top_k=3)
        answer = await self.generate_answer(original_query, docs)

        return {
            **state,
            "sub_results": {
                **state.get("sub_results", {}),
                "knowledge_rag": answer,
            },
        }
