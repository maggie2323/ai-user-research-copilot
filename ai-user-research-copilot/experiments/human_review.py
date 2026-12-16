"""Human-in-the-Loop (HITL) for AI User Research Copilot.

Run from the repository root:
    python3 experiments/human_review.py

AI drafts a feedback analysis. A person must approve before the result
is written to approved_insights.jsonl. Rejected results are not saved.
This demo does not change the Chroma database.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

from intent_router import feedback_analysis_workflow

OUTPUT_FILE = Path("approved_insights.jsonl")
ALLOWED_CATEGORIES = {
    "Navigation",
    "Performance",
    "Information",
    "Functionality",
    "Usability",
    "Other",
}
ALLOWED_SEVERITIES = {"High", "Medium", "Low"}


def show_proposal(feedback, proposal):
    print("\n========== AI 草稿（等待人工审核） ==========")
    print("原始反馈：", feedback)
    print(json.dumps(proposal, ensure_ascii=False, indent=2))
    print("\n请核对：痛点是否准确、证据是否来自原文、严重程度是否合理。")


def ask_optional_choice(field, current, allowed):
    """Enter keeps the old value; otherwise only an allowed value is accepted."""
    while True:
        value = input(f"{field}（当前 {current}；直接回车保持不变）：").strip()
        if not value:
            return current
        if value in allowed:
            return value
        print("无效选项，可选：", ", ".join(sorted(allowed)))


def edit_proposal(proposal):
    """A human can correct an issue, but not silently rewrite source evidence."""
    issues = proposal.get("issues", [])
    if not issues:
        print("当前没有可修改的痛点。请选择拒绝或重新运行。")
        return False

    raw = input(f"修改第几条痛点？（1-{len(issues)}）：").strip()
    if not raw.isdigit() or not 1 <= int(raw) <= len(issues):
        print("编号无效，本次未修改。")
        return False

    issue = issues[int(raw) - 1]
    new_pain_point = input(
        f"痛点描述（当前 {issue.get('pain_point', '')}；回车保持不变）："
    ).strip()
    if new_pain_point:
        issue["pain_point"] = new_pain_point

    issue["category"] = ask_optional_choice(
        "Category", issue.get("category", "Other"), ALLOWED_CATEGORIES
    )
    issue["severity"] = ask_optional_choice(
        "Severity", issue.get("severity", "Medium"), ALLOWED_SEVERITIES
    )
    print("修改已更新到待审核草稿；Evidence 保持不变。")
    return True


def save_approved(feedback, proposal, edited):
    """Only an explicitly approved proposal is written to disk."""
    record = {
        "review_status": "approved",
        "review_action": "edited_then_approved" if edited else "approved_as_is",
        "reviewed_at": datetime.now(timezone.utc).isoformat(),
        "original_feedback": feedback,
        "issues": proposal["issues"],
    }
    with OUTPUT_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"\n[APPROVED] 已保存到 {OUTPUT_FILE}")


def human_review(feedback, proposal):
    edited = False
    while True:
        show_proposal(feedback, proposal)
        choice = input("\n请选择 [a] 批准 / [e] 修改 / [r] 拒绝：").strip().lower()

        if choice == "a":
            save_approved(feedback, proposal, edited)
            return "approved"
        elif choice == "e":
            edited = edit_proposal(proposal) or edited
        elif choice == "r":
            print("\n[REJECTED] 已拒绝；不会写入审核通过文件。")
            return "rejected"
        else:
            print("请输入 a、e 或 r。")


if __name__ == "__main__":
    feedback = input("\n请输入一条用户反馈：").strip()
    if not feedback:
        raise ValueError("反馈不能为空。")

    proposal = feedback_analysis_workflow(feedback)
    human_review(feedback, proposal)
