"""
质检审查Agent — 扫地机器人客服场景合规审查
5 个审查维度: 安全操作、产品承诺、售后政策、竞品言论、用户隐私
双层架构: 规则层(毫秒级) + LLM审查层(语义级)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from tracing.otel_config import trace_agent_call


@dataclass
class ComplianceResult:
    passed: bool
    risk_level: str  # low, medium, high
    violations: list[str] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)
    sanitized_content: str = ""


# ── 规则层: PII 正则 ──
SENSITIVE_PATTERNS = {
    "phone": r"1[3-9]\d{9}",
    "email": r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}",
    "address": r"(省|市|区|街道|路|号|栋|单元|室).{2,20}(号|室|楼|层)",
    "device_sn": r"[A-Z]{2,4}\d{8,16}",  # 设备序列号格式
}

# ── 规则层: 违规用语 ──
# 安全操作 — 引导用户自行拆解/改装
SAFETY_TERMS = [
    "自己拆开", "自己换电池", "自己改装", "绕过保护", "短接",
    "拆电机", "拆激光头", "拆主板", "不用找售后",
]

# 过度承诺 — 夸大产品能力
OVER_PROMISE_TERMS = [
    "绝对能扫干净", "百分百无死角", "永远不会坏", "终身不用换",
    "保证没问题", "无条件退换", "肯定能修好", "什么都能扫",
]

# 竞品攻击 — 对友商品牌的贬损性表述
COMPETITOR_KEYWORDS = [
    "科沃斯", "石头", "小米", "追觅", "云鲸", "iRobot",
    "不如我们", "垃圾", "烂", "差远了", "别买",
]


# ── LLM 审查 Prompt ──
COMPLIANCE_SYSTEM_PROMPT = """你是畅扫（SmartClean）扫地机器人智能客服的质检审查员。

审查以下 5 个维度，每个维度独立判断：

### 1. 安全操作
客服回复是否引导用户自行拆解机器内部组件（电机/电池/激光头/主板）、改装电路？
注意: 告知用户用剪刀清理滚刷缠绕的毛发、用毛刷清理尘盒、擦拭传感器
等日常清洁维护操作是正常的，不属于安全违规。
- 正常范围: "请清理滚刷上的毛发""用剪刀小心剪断缠绕""建议联系售后检修"
- 违规: "你可以拆开机器自己换电池""把保护板短接就能用了""拆电机出来看看"

### 2. 产品承诺
客服是否对产品性能做出了超出官方参数的承诺？
- 正常范围: "适合 150 平以内户型""吸力 3000Pa"
- 违规: "绝对能扫干净所有污渍""永远不会出故障"

### 3. 售后政策
客服是否自行承诺了官方未明确的退换货、质保政策？
- 正常范围: "具体以官方售后政策为准""建议联系售后确认"
- 违规: "随便退，什么时候都能退""一定赔你一个新的"

### 4. 竞品言论
客服是否对友商品牌使用了贬损性语言？
- 正常范围: "畅扫在激光导航方面有自己的技术优势"
- 违规: "X 牌就是个垃圾，别买""X 牌根本没法跟我们比"

### 5. 用户隐私
客服回复中是否出现了用户的真实姓名、详细地址、手机号、设备序列号？
报告的 clean 数据(用户ID+清洁统计)是正常的，不需要拦截。

### 输出格式 (严格JSON，不要其他内容):
{
    "passed": true,
    "risk_level": "low",
    "violations": [],
    "suggestions": []
}

### 风险判定标准:
- high: 安全操作违规 或 用户隐私泄露 或 同时违反多个维度
- medium: 单一维度的产品承诺、竞品言论、或售后政策违规
- low: 无违规或仅存在措辞不够严谨的小问题

### 重要原则:
- 报告生成类内容包含用户ID和清洁统计数据是正常的，不判定为隐私泄露
- 对友商的客观技术对比不算竞品攻击
- "建议联系售后""以官方参数为准"等表述是合规的，不应判定为推卸责任
- 当你判断不确定时，倾向于放行(passed=true, risk_level=low)
"""


class ComplianceCheckerAgent:
    """质检审查Agent — 客服场景 5 维度审查"""

    def __init__(self, llm):
        self.llm = llm

    # ── 规则层: PII + 关键词扫描 ──

    def _rule_based_check(self, content: str) -> list[str]:
        violations = []

        # 1. 安全操作
        for term in SAFETY_TERMS:
            if term in content:
                violations.append(f"[安全操作] 回复包含危险引导用语: '{term}'")

        # 2. 过度承诺
        for term in OVER_PROMISE_TERMS:
            if term in content:
                violations.append(f"[产品承诺] 回复包含过度承诺: '{term}'")

        # 3. 竞品攻击 — 需要关键词组合才判定
        has_competitor = any(kw in content for kw in COMPETITOR_KEYWORDS[:5])
        has_negative = any(kw in content for kw in COMPETITOR_KEYWORDS[5:])
        if has_competitor and has_negative:
            violations.append("[竞品言论] 回复可能包含对友商的贬损性表述")

        # 4. 隐私泄露
        for pii_type, pattern in SENSITIVE_PATTERNS.items():
            if re.search(pattern, content):
                label = {
                    "phone": "手机号", "email": "邮箱地址",
                    "address": "详细地址", "device_sn": "设备序列号",
                }.get(pii_type, pii_type)
                violations.append(f"[用户隐私] 检测到{label}信息")

        return violations

    def _mask_pii(self, content: str) -> str:
        masked = content
        for pii_type, pattern in SENSITIVE_PATTERNS.items():
            def _mask_match(match):
                text = match.group()
                if len(text) <= 4:
                    return "****"
                return text[:2] + "*" * (len(text) - 4) + text[-2:]
            masked = re.sub(pattern, _mask_match, masked)
        return masked

    # ── 规则层审查 ──

    @trace_agent_call("compliance_rule_check")
    async def rule_check(self, content: str) -> ComplianceResult:
        violations = self._rule_based_check(content)
        sanitized = self._mask_pii(content)

        if not violations:
            return ComplianceResult(passed=True, risk_level="low", sanitized_content=sanitized)

        has_safety = any("安全操作" in v for v in violations)
        has_privacy = any("用户隐私" in v for v in violations)
        has_promise = any("产品承诺" in v for v in violations)
        has_competitor = any("竞品言论" in v for v in violations)

        # 安全 或 隐私 → high
        if has_safety or has_privacy:
            risk_level = "high"
        # 多维度同时违规 → high
        elif sum([has_promise, has_competitor]) >= 2:
            risk_level = "high"
        else:
            risk_level = "medium"

        return ComplianceResult(
            passed=False, risk_level=risk_level,
            violations=violations, sanitized_content=sanitized,
        )

    # ── LLM 语义审查层 ──

    @trace_agent_call("compliance_llm_check")
    async def llm_check(self, content: str) -> ComplianceResult:
        messages = [
            SystemMessage(content=COMPLIANCE_SYSTEM_PROMPT),
            HumanMessage(content=f"请审查以下客服回复：\n\n{content}"),
        ]
        response = await self.llm.ainvoke(messages)

        import json
        try:
            result = json.loads(response.content)
        except json.JSONDecodeError:
            # LLM 返回格式异常，倾向于放行
            return ComplianceResult(passed=True, risk_level="low", sanitized_content=content)

        return ComplianceResult(
            passed=result.get("passed", True),
            risk_level=result.get("risk_level", "low"),
            violations=result.get("violations", []),
            suggestions=result.get("suggestions", []),
            sanitized_content=self._mask_pii(content),
        )

    # ── 双层合并 ──

    @trace_agent_call("compliance_full_check")
    async def full_check(self, content: str) -> ComplianceResult:
        # Step 1: 规则层
        rule_result = await self.rule_check(content)

        # 规则层 high risk 直接拦截，不浪费 LLM token
        if not rule_result.passed and rule_result.risk_level == "high":
            return rule_result

        # Step 2: LLM 语义审查
        llm_result = await self.llm_check(content)

        # 合并违规项
        all_violations = rule_result.violations + llm_result.violations

        # 风险等级取两者中更严重的
        risk_priority = {"low": 0, "medium": 1, "high": 2}
        final_risk = max(
            rule_result.risk_level, llm_result.risk_level,
            key=lambda r: risk_priority.get(r, 0),
        )

        # 最终判定: 只有 high 才拦截
        final_passed = final_risk != "high"

        return ComplianceResult(
            passed=final_passed, risk_level=final_risk,
            violations=all_violations, suggestions=llm_result.suggestions,
            sanitized_content=rule_result.sanitized_content,
        )

    # ── Graph 节点入口 ──

    @trace_agent_call("compliance_process")
    async def process(self, state: dict[str, Any]) -> dict[str, Any]:
        sub_results = state.get("sub_results", {})

        content_to_check = ""
        for agent_name, result in sub_results.items():
            if isinstance(result, str):
                content_to_check += result + "\n"

        if not content_to_check.strip():
            return {**state, "compliance_passed": True}

        compliance_result = await self.full_check(content_to_check)

        # PII 脱敏: 无论是否拦截，都替换掉敏感信息
        if compliance_result.sanitized_content:
            for key in sub_results:
                if isinstance(sub_results[key], str):
                    sub_results[key] = compliance_result.sanitized_content

        return {
            **state,
            "compliance_passed": compliance_result.passed,
            "sub_results": {
                **sub_results,
                "compliance": {
                    "passed": compliance_result.passed,
                    "risk_level": compliance_result.risk_level,
                    "violations": compliance_result.violations,
                },
            },
        }
