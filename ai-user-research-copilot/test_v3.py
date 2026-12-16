"""Offline tests; temporary data only, no model or Chroma calls."""

from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

import app_v3 as v


def test():
    with tempfile.TemporaryDirectory() as tmp:
        v.DATA = Path(tmp)
        v.DB = v.DATA / "test.sqlite3"
        with TestClient(v.app) as c:

            def get(p):
                r = c.get(p)
                assert r.status_code == 200, r.text
                return r.json()

            def post(p, d):
                r = c.post(p, json=d)
                assert r.status_code == 200, r.text
                return r.json()

            d = get("/api/overview")
            assert d["total"] == 100 and d["sentiments"] == {
                "negative": 60,
                "neutral": 10,
                "positive": 30,
            }
            assert (
                d["denominators"]["negative"] == 60
                and next(x for x in d["topics"] if x["topic"] == "退款体验")["n"] == 24
            )
            assert (
                len(get("/api/feedback?topic=退款体验&aspect_sentiment=negative")) == 24
            )
            assert get("/api/overview?w=workspace")["total"] == 0
            post(
                "/api/import",
                {
                    "rows": [
                        {
                            "text": "退款很慢，不过界面好看。",
                            "source": "test",
                            "date": "2026-12-10",
                        }
                    ]
                },
            )
            r = get("/api/feedback?w=workspace")[0]
            i = r["id"]
            assert r["sentiment"] is None
            d = {
                "w": "workspace",
                "sentiment": "mixed",
                "aspects": [
                    {
                        "topic": "退款体验",
                        "sentiment": "negative",
                        "severity": "Medium",
                        "evidence": "退款很慢",
                    },
                    {
                        "topic": "退款体验",
                        "sentiment": "negative",
                        "severity": "Medium",
                        "evidence": "退款很慢",
                    },
                    {
                        "topic": "界面设计",
                        "sentiment": "positive",
                        "severity": None,
                        "evidence": "界面好看",
                    },
                ],
            }
            assert c.put(f"/api/feedback/{i}/labels", json=d).status_code == 200
            s = get("/api/overview?w=workspace")
            assert (
                s["total"] == 1
                and s["sentiments"] == {"mixed": 1}
                and s["denominators"] == {"negative": 1, "positive": 1}
            )
            assert len(s["topics"]) == 2 and all(x["n"] == 1 for x in s["topics"])
            d["aspects"][0]["evidence"] = "虚构证据"
            assert c.put(f"/api/feedback/{i}/labels", json=d).status_code == 422
            assert get("/api/overview?w=workspace&start=2026-12-11")["total"] == 0
            task = post(
                "/api/research",
                {
                    "w": "workspace",
                    "question": "统计反馈",
                    "mode": "stats",
                    "filters": {"topic": "退款体验"},
                },
            )
            assert task["result"]["statistics"]["total"] == 1
            assert len(get("/api/history?w=workspace")) == 1 and not get(
                "/api/history?w=demo"
            )
            insight = post(
                "/api/insights",
                {
                    "w": "workspace",
                    "title": "退款",
                    "body": "调查退款延迟",
                    "evidence": [i],
                },
            )
            assert (
                c.patch(
                    "/api/insights/"
                    + insight["id"]
                    + "?w=workspace&priority=P1&status=研究中"
                ).status_code
                == 200
            )
            assert get("/api/insights?w=workspace")[0]["priority"] == "P1"
            assert (
                c.post(
                    "/api/insights",
                    json={
                        "w": "demo",
                        "title": "错误",
                        "body": "错误",
                        "evidence": [i],
                    },
                ).status_code
                == 400
            )
            upload = c.post(
                "/api/upload?filename=feedback.csv",
                content="text,source,date\n不错,CSV,2026-12-09\n".encode(),
            )
            assert upload.status_code == 200 and upload.json()["count"] == 1
            assert get("/api/overview?w=workspace")["total"] == 2
            assert get("/api/overview")["total"] == 100
            # Verify synthetic seed is idempotent.
            v.init()
            assert get("/api/overview")["total"] == 100
            print(
                "PASS: seed, counts, drilldown, workspace isolation, import, mixed labels, dedup, evidence validation, date filter, SQL research, history, insight, CSV, idempotence"
            )


if __name__ == "__main__":
    test()
