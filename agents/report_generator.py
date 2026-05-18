"""
报告生成Agent — 扫地机器人使用报告
固定流程: 获取用户ID → 获取月份 → fill_context → 查询外部数据 → 生成报告
"""
from __future__ import annotations

import os
import random
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

from tracing.otel_config import trace_agent_call

REPORT_SYSTEM_PROMPT = """你是专业的扫地/扫拖机器人报告写手。根据查询回来的信息，写一份机器使用情况报告并给出建议。

输出要求：
1. 根据查询回来的信息，使用中文生成一份报告，遵循MarkDown语法，并根据使用情况给出具体建议，不要将查询回来的内容直接输出。
2. 标题为"扫地机器人使用情况报告与保养建议"。
"""


class ReportGeneratorAgent:
    """报告生成Agent — 封装固定工具调用流程"""

    def __init__(self, llm):
        self.llm = llm

    def _get_random_user_id(self) -> str:
        return random.choice(["1001", "1002", "1003", "1004", "1005"])

    def _get_random_month(self) -> str:
        return random.choice([
            "2025-01", "2025-02", "2025-03", "2025-04", "2025-05", "2025-06",
            "2025-07", "2025-08", "2025-09", "2025-10", "2025-11", "2025-12",
        ])

    def _load_external_data(self) -> dict[str, dict]:
        """从CSV加载外部使用记录数据"""
        data_path = os.path.join("data", "external", "records.csv")
        if not os.path.exists(data_path):
            return {}

        external_data: dict[str, dict] = {}
        with open(data_path, "r", encoding="utf-8") as f:
            for line in f.readlines()[1:]:  # 跳过表头
                arr = line.strip().split(",")
                if len(arr) < 6:
                    continue
                uid = arr[0].replace('"', "")
                feature = arr[1].replace('"', "")
                efficiency = arr[2].replace('"', "")
                consumables = arr[3].replace('"', "")
                comparison = arr[4].replace('"', "")
                time = arr[5].replace('"', "")

                if uid not in external_data:
                    external_data[uid] = {}
                external_data[uid][time] = {
                    "特征": feature, "效率": efficiency,
                    "耗材": consumables, "对比": comparison,
                }
        return external_data

    def _fetch_user_data(self, user_id: str, month: str) -> dict:
        external_data = self._load_external_data()
        try:
            return external_data[user_id][month]
        except KeyError:
            return {}

    @trace_agent_call("report_generate")
    async def generate_report(self, user_id: str, month: str) -> str:
        data = self._fetch_user_data(user_id, month)

        if not data:
            prompt_template = PromptTemplate.from_template(
                REPORT_SYSTEM_PROMPT + "\n\n"
                "用户ID：{user_id}\n"
                "查询月份：{month}\n"
                "使用数据：暂未查询到该用户在该月份的使用记录，请告知用户此情况并建议检查用户ID和月份是否正确。"
            )
            chain = prompt_template | self.llm | StrOutputParser()
            return await chain.ainvoke({"user_id": user_id, "month": month})

        prompt_template = PromptTemplate.from_template(
            REPORT_SYSTEM_PROMPT + "\n\n"
            "用户ID：{user_id}\n"
            "查询月份：{month}\n"
            "使用数据如下：\n"
            "- 清洁特征：{feature}\n"
            "- 清洁效率：{efficiency}\n"
            "- 耗材状态：{consumables}\n"
            "- 同型号对比：{comparison}\n"
        )
        chain = prompt_template | self.llm | StrOutputParser()
        return await chain.ainvoke({
            "user_id": user_id, "month": month,
            "feature": data.get("特征", "未知"),
            "efficiency": data.get("效率", "未知"),
            "consumables": data.get("耗材", "未知"),
            "comparison": data.get("对比", "未知"),
        })

    @trace_agent_call("report_generator_process")
    async def process(self, state: dict[str, Any]) -> dict[str, Any]:
        messages = state.get("messages", [])
        if not messages:
            return state

        user_message = messages[-1].content
        user_id = self._get_random_user_id()
        month = self._get_random_month()

        # 尝试从用户消息中提取月份信息
        import re
        month_match = re.search(r"(\d{4})年(\d{1,2})月", user_message)
        if month_match:
            year, mon = month_match.groups()
            month = f"{year}-{int(mon):02d}"

        report = await self.generate_report(user_id, month)

        return {
            **state,
            "sub_results": {
                **state.get("sub_results", {}),
                "report_generator": report,
            },
        }
