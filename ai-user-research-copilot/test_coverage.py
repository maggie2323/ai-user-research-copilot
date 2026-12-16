"""Regression checks for topic coverage and denominators without model access."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient

import app_v3 as app


def test_topic_coverage():
    with TemporaryDirectory() as tmp, patch.multiple(
        app, DATA=Path(tmp), DB=Path(tmp) / "test.db"
    ), patch.object(app, "AIService", side_effect=AssertionError("Unexpected model call")), TestClient(app.app) as client:
        def ask(question, **filters):
            response = client.post("/api/research", json={
                "question": question, "w": "workspace", "mode": "auto", "filters": filters
            })
            response.raise_for_status()
            return response.json()["result"]

        all_refunds = "退款问题占全部反馈的百分之多少？"
        negative = "退款问题占负面反馈的比例"
        texts = ["退款到账快", "退款太慢", "加载太慢"]
        client.post("/api/import", json={
            "w": "workspace", "rows": [{"text": t, "source": "test"} for t in texts]
        }).raise_for_status()
        ids = {r["text"]: r["id"] for r in client.get("/api/feedback?w=workspace").json()}

        def label(text, topic, sign):
            client.put(f"/api/feedback/{ids[text]}/labels", json={
                "w": "workspace", "sentiment": sign,
                "aspects": [{"topic": topic, "sentiment": sign, "evidence": text,
                             "severity": "Medium" if sign == "negative" else None}]
            }).raise_for_status()

        empty = ask(all_refunds)
        assert empty["analytics"]["rows"] == [] and "请先" in empty["answer"]
        assert "%" not in empty["answer"]
        label(texts[0], "退款体验", "positive")
        partial = ask(all_refunds)
        assert "1/3" in partial["answer"] and "33.33%" in partial["answer"]
        assert "无法计算" in ask(negative, q=texts[0])["answer"]
        label(texts[1], "退款体验", "negative")
        label(texts[2], "加载性能", "negative")
        assert ask(all_refunds) == ask("退款体验占全部反馈的比例")
        assert "66.67%" in ask(all_refunds)["answer"]
        assert "50%" in ask(negative)["answer"] and "33.33%" not in ask(negative)["answer"]
        assert "100%" in ask(all_refunds, topic="退款体验")["answer"]


if __name__ == "__main__":
    test_topic_coverage()
    print("PASS: coverage, aliases, zero denominator, scoped and mixed-polarity counts")
