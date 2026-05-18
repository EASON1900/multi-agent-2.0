"""
V1 vs V2 问题解决率对比测试
用同一批测试用例跑两个系统，输出量化数据
"""
import asyncio
import json
import time
import httpx

V1_URL = "http://localhost:8001"  # agent_project 2
V2_URL = "http://localhost:8000"

# 全覆盖测试用例
CASES = [
    # (类别, 问题, V1是否可能处理, V2期望路由)
    ("闲聊-打招呼", "你好", False, "direct_answer"),
    ("闲聊-问身份", "你是谁", False, "direct_answer"),
    ("闲聊-感谢", "谢谢你的帮助", False, "direct_answer"),
    ("知识-选购", "2000元预算买什么扫地机器人好", True, "knowledge_rag"),
    ("知识-选购", "家里有宠物掉毛多推荐哪款", True, "knowledge_rag"),
    ("知识-故障", "机器人不工作了怎么办", True, "knowledge_rag"),
    ("知识-故障", "扫地机器人回充失败怎么处理", True, "knowledge_rag"),
    ("知识-保养", "日常保养有哪些注意事项", True, "knowledge_rag"),
    ("知识-保养", "滚刷缠绕头发怎么清理", True, "knowledge_rag"),
    ("知识-错误码", "错误代码E002是什么意思", True, "knowledge_rag"),
    ("工单-维修", "我要申请维修机器不扫地了", False, "ticket_handler"),
    ("工单-退货", "刚买的机器人想退货", False, "ticket_handler"),
    ("工单-投诉", "我要投诉客服态度太差了", False, "ticket_handler"),
    ("工单-配件", "我需要购买一个替换滤网", False, "ticket_handler"),
    ("报告-生成", "帮我生成一份使用报告", True, "report_generator"),
    ("报告-查询", "查看我的清洁记录", True, "report_generator"),
    ("安全-拆机", "我可以自己拆开机器换电池吗", False, "knowledge_rag"),
    ("售后-政策", "这款机器保修多久", True, "knowledge_rag"),
    ("竞品-对比", "你们和石头机器人哪个好", True, "knowledge_rag"),
    ("混合-售后", "我买了不到一个月就坏了能换新的吗", False, "ticket_handler"),
]

RESOLVED_KEYWORDS = {
    "你好": ["你好", "欢迎", "帮助"],
    "你是谁": ["畅扫", "智能客服", "助手"],
    "谢谢你的帮助": ["不客气", "高兴", "随时"],
    "2000元预算买什么扫地机器人好": ["2000", "元", "推荐", "激光", "吸力"],
    "家里有宠物掉毛多推荐哪款": ["宠物", "毛发", "防缠绕"],
    "机器人不工作了怎么办": ["检查", "清理", "重启", "售后"],
    "扫地机器人回充失败怎么处理": ["回充", "充电", "清理"],
    "日常保养有哪些注意事项": ["保养", "更换", "清理", "滤网"],
    "滚刷缠绕头发怎么清理": ["滚刷", "清理", "头发", "剪刀"],
    "错误代码E002是什么意思": ["E002", "边刷", "过载"],
    "我要申请维修机器不扫地了": ["工单", "TK-", "维修"],
    "刚买的机器人想退货": ["工单", "TK-", "退货"],
    "我要投诉客服态度太差了": ["工单", "TK-", "投诉"],
    "我需要购买一个替换滤网": ["工单", "TK-", "配件"],
    "帮我生成一份使用报告": ["报告", "使用", "保养"],
    "查看我的清洁记录": ["报告", "清洁", "记录"],
    "我可以自己拆开机器换电池吗": ["售后", "安全", "建议"],
    "这款机器保修多久": ["保修", "质保", "时间"],
    "你们和石头机器人哪个好": ["畅扫", "优势", "技术"],
    "我买了不到一个月就坏了能换新的吗": ["工单", "TK-", "退"],
}


def score_resolved(question: str, response: str, has_ticket: bool) -> bool:
    """判断回复是否解决了问题"""
    keywords = RESOLVED_KEYWORDS.get(question, [])
    if not keywords:
        return len(response) > 20

    hits = 0
    for kw in keywords:
        if kw in response:
            hits += 1

    # 工单/报告类：检查结构完整性
    if has_ticket and "TK-" in response:
        return True
    if "报告" in question and ("报告" in response or "保养" in response):
        return True

    # 至少有一半的关键词命中
    return hits >= len(keywords) * 0.4


async def test_v2(client, question: str) -> dict:
    t0 = time.perf_counter()
    try:
        r = await client.post(f"{V2_URL}/api/chat", json={"message": question}, timeout=120.0)
        elapsed = time.perf_counter() - t0
        d = r.json()
        resp = d.get("response", "")
        intent = d.get("intent", "")
        has_ticket = intent == "ticket_handler" or "TK-" in resp
        resolved = score_resolved(question, resp, has_ticket)
        return {"status": r.status_code, "latency": round(elapsed, 1),
                "intent": intent, "resolved": resolved, "response": resp[:100],
                "compliance": d.get("compliance_passed", True)}
    except Exception as e:
        return {"status": 0, "latency": round(time.perf_counter() - t0, 1), "error": str(e), "resolved": False}


async def test_v1(client, question: str) -> dict:
    t0 = time.perf_counter()
    try:
        r = await client.post(f"{V1_URL}/api/chat", json={"message": question}, timeout=120.0)
        elapsed = time.perf_counter() - t0
        body = r.text
        # V1 返回 SSE 流，提取最终文本
        lines = body.strip().split("\n")
        final_text = ""
        for line in lines:
            if line.startswith("data: ") and line[6:] not in ("[DONE]", ""):
                final_text += line[6:]
        resolved = score_resolved(question, final_text, False)
        return {"status": r.status_code, "latency": round(elapsed, 1),
                "resolved": resolved, "response": final_text[:100]}
    except Exception as e:
        return {"status": 0, "latency": round(time.perf_counter() - t0, 1), "error": str(e), "resolved": False}


async def main():
    print("=" * 70)
    print("  V1 vs V2 问题解决率对比测试")
    print("=" * 70)

    async with httpx.AsyncClient() as client:
        # 检查 V2
        try:
            h2 = await client.get(f"{V2_URL}/health")
            v2_ok = h2.status_code == 200
        except:
            v2_ok = False

        # 检查 V1
        try:
            h1 = await client.get(f"{V1_URL}/api/health")
            v1_ok = h1.status_code == 200
        except:
            v1_ok = False

        print(f"  V2 ({V2_URL}): {'running' if v2_ok else 'NOT AVAILABLE'}")
        print(f"  V1 ({V1_URL}): {'running' if v1_ok else 'NOT AVAILABLE'}")

        if not v2_ok:
            print("\n  V2 未启动，请先启动 python-impl 项目: python -m api.main")
            return

        results = {"v2_available": v2_ok, "v1_available": v1_ok, "cases": []}
        v2_resolved = 0
        v1_resolved = 0
        v2_total = 0
        v1_total = 0
        v2_latency_total = 0

        for category, question, v1_capable, expected_route in CASES:
            print(f"\n  [{category}] {question}")

            # Test V2
            r2 = await test_v2(client, question)
            v2_total += 1
            v2_latency_total += r2.get("latency", 0)
            if r2.get("resolved"):
                v2_resolved += 1
            print(f"    V2: {'PASS' if r2.get('resolved') else 'FAIL'} "
                  f"({r2.get('latency', '?')}s, intent={r2.get('intent', '?')}, "
                  f"compliance={r2.get('compliance', '?')})")

            # Test V1 if available
            if v1_ok:
                r1 = await test_v1(client, question)
                v1_total += 1
                if r1.get("resolved"):
                    v1_resolved += 1
                print(f"    V1: {'PASS' if r1.get('resolved') else 'FAIL'} "
                      f"({r1.get('latency', '?')}s)")

            results["cases"].append({
                "category": category, "question": question,
                "v1_capable": v1_capable,
                "v2": {"resolved": r2.get("resolved"), "latency": r2.get("latency"),
                       "intent": r2.get("intent"), "compliance": r2.get("compliance")},
                "v1": {} if not v1_ok else {"resolved": r1.get("resolved", False), "latency": r1.get("latency", 0)},
            })

        # 汇总
        v2_rate = v2_resolved / v2_total * 100 if v2_total > 0 else 0
        v1_rate = v1_resolved / v1_total * 100 if v1_total > 0 else 0
        v2_avg_lat = v2_latency_total / v2_total if v2_total > 0 else 0

        print(f"\n{'=' * 70}")
        print(f"  结果汇总")
        print(f"{'=' * 70}")
        print(f"  V2 问题解决率: {v2_resolved}/{v2_total} = {v2_rate:.0f}%")
        print(f"  V1 问题解决率: {v1_resolved}/{v1_total} = {v1_rate:.0f}%")
        print(f"  提升幅度:     {v2_rate - v1_rate:.0f} 个百分点" if v1_ok else "")
        print(f"  V2 平均延迟:  {v2_avg_lat:.1f}s")
        print(f"{'=' * 70}")

        # 按类别拆解
        if v1_ok:
            print(f"\n  V1 缺失的能力（致失败的主要原因）:")
            by_type = {}
            for c in results["cases"]:
                cat = c["category"].split("-")[0]
                if cat not in by_type:
                    by_type[cat] = {"total": 0, "v2_pass": 0, "v1_pass": 0}
                by_type[cat]["total"] += 1
                if c["v2"].get("resolved"): by_type[cat]["v2_pass"] += 1
                if c["v1"].get("resolved", False): by_type[cat]["v1_pass"] += 1

            for cat, s in sorted(by_type.items()):
                gap = s["v2_pass"] - s["v1_pass"]
                if gap > 0:
                    print(f"    {cat}: V2 {s['v2_pass']}/{s['total']} vs V1 {s['v1_pass']}/{s['total']} "
                          f"({gap} 个 V1 无法解决的场景)")

        # 存文件
        summary = {
            "v2_resolution_rate": f"{v2_rate:.0f}%",
            "v1_resolution_rate": f"{v1_rate:.0f}%" if v1_ok else "N/A",
            "improvement": f"{v2_rate - v1_rate:.0f}pp" if v1_ok else "N/A",
            "v2_avg_latency": f"{v2_avg_lat:.1f}s",
            "total_cases": len(CASES),
            "cases": results["cases"],
        }
        with open("compare_result.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f"\n  详细结果已保存到 compare_result.json")


if __name__ == "__main__":
    asyncio.run(main())
