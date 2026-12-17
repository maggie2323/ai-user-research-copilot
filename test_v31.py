"""V3.1 offline regression tests. No paid API calls; model output is simulated."""

import json
import tempfile
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

import app_v3 as v
from research_v31 import InvalidOutput, validate_report


class FakeAI:
    def chat_json(self, system, user):
        data = json.loads(user)
        if "available_topics" in data:
            q = data["question"]
            if "排行" in q:
                return json.dumps(
                    dict(
                        route="stats",
                        metric="topic_ranking",
                        topics=[],
                        sentiment="positive",
                    )
                )
            if "趋势" in q:
                return json.dumps(
                    dict(
                        route="stats",
                        metric="trend",
                        topics=["退款体验"],
                        sentiment="negative",
                        start="2026-11-01",
                        end="2026-11-10",
                    )
                )
            return json.dumps(
                dict(
                    route="deep",
                    metric="overview",
                    topics=["退款体验"],
                    sentiment="negative",
                )
            )
        rs = [r for r in data["candidates"] if "退款" in r["text"]]
        ids = [r["id"] for r in rs]
        assert len(ids) == 3, ids
        return json.dumps(
            dict(
                has_evidence=True,
                summary="退款体验存在三个不同环节的问题。",
                findings=[
                    dict(
                        title="退款体验问题",
                        observation=r["text"],
                        impact="可能增加用户操作成本，待验证",
                        evidence_ids=[r["id"]],
                    )
                    for r in rs
                ],
                actions=[
                    dict(
                        proposal="研究退款进度提示",
                        rationale="现有反馈表明用户缺少信息",
                        metric="进度咨询率",
                        evidence_ids=[ids[1]],
                    )
                ],
                limitations="模拟数据，不能外推真实用户。",
            ),
            ensure_ascii=False,
        )


def test():
    with tempfile.TemporaryDirectory() as tmp, patch.object(v, "AIService", FakeAI):
        v.DATA = Path(tmp)
        v.DB = v.DATA / "test.sqlite3"
        with TestClient(v.app) as c:

            def run(q, w="demo", filters=None, previous_id=None):
                r = c.post(
                    "/api/research",
                    json=dict(
                        w=w,
                        question=q,
                        mode="auto",
                        filters=filters or {},
                        previous_id=previous_id,
                    ),
                )
                assert r.status_code == 200, r.text
                return r.json()

            a = run("退款问题占全部反馈的百分之多少？")["result"]["analytics"]
            assert (
                a["total"] == 100
                and a["rows"][0]["n"] == 24
                and a["rows"][0]["share_all"] == 24
            )
            a = run("退款问题占负面反馈的比例")["result"]["analytics"]
            assert a["denominator"] == 60 and a["rows"][0]["share_denominator"] == 40
            a = run("正负面反馈各占多少")["result"]["analytics"]
            assert {x["label"]: x["n"] for x in a["rows"]} == {
                "负面": 60,
                "中性": 10,
                "正面": 30,
            }
            a = run("正面反馈排行")["result"]["analytics"]
            assert (
                a["rows"][0]["label"] == "操作便捷"
                and a["rows"][0]["n"] == 12
                and a["denominator"] == 30
            )
            a = run("退款趋势")["result"]["analytics"]
            assert (
                all("2026-11-01" <= r["label"] <= "2026-11-10" for r in a["rows"])
                and a["denominator"] == 10
            )
            a = run("退款问题占全部反馈的百分之多少？", filters={"topic": "退款体验"})[
                "result"
            ]["analytics"]
            assert a["total"] == 24 and a["rows"][0]["share_all"] == 100
            a = run("退款问题占全部反馈的百分之多少？", w="workspace")["result"][
                "analytics"
            ]
            assert a["total"] == 0 and a["rows"][0]["share_all"] is None
            task = run("全面分析退款体验并给出优化建议")
            r = task["result"]
            assert (
                r["status"] == "success"
                and len(r["report"]["findings"]) == 3
                and len(r["evidence_ids"]) == 3
                and "验证指标" in r["answer"]
            )
            assert r["analytics"]["rows"][0]["n"] == 24
            hist = c.get("/api/history?w=demo").json()
            assert any(
                x["id"] == task["id"] and x["result"]["result"]["report"] == r["report"]
                for x in hist
            )
            try:
                validate_report(
                    dict(
                        has_evidence=True,
                        summary="结论",
                        findings=[
                            dict(
                                title="问题",
                                observation="观察",
                                impact="影响",
                                evidence_ids=["fake"],
                            )
                        ],
                        actions=[],
                        limitations="局限",
                    ),
                    r["candidates"],
                )
            except InvalidOutput:
                pass
            else:
                raise AssertionError("invalid citation accepted")
            print(
                "PASS: topic count/share, negative denominator, sentiment, ranking, date trend, scope, empty scope, structured report, history, invalid citation"
            )


if __name__ == "__main__":
    test()
