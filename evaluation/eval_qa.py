"""
Q&A-quality audit: run a labeled question set against stored bill data and
grade answers with an LLM-as-judge (Phoenix traces every judgment call).

Question set layout (evaluation/qa_questions.json):
    [
      {"bill_id": 1, "question": "What is the due date?",
       "expected_answer": "2026-02-15"}
    ]

Usage:
    python -m evaluation.eval_qa
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import qa, store  # noqa: E402
from core.tracing import trace_span  # noqa: E402

QUESTIONS_FILE = Path(__file__).resolve().parent / "qa_questions.json"

JUDGE_PROMPT = """You are grading a question-answering system.
Ground truth answer: {expected}
System answer:       {actual}

Is the system answer factually consistent with the ground truth and does it
contain the key information? Reply with exactly one JSON object:
{"correct": true|false, "reason": "<short reason>"}
"""


def _judge(expected: str, actual: str) -> tuple[bool, str]:
    from langchain_ollama import ChatOllama

    llm = ChatOllama(model="llama3.1:8b", temperature=0.0, format="json")
    resp = llm.invoke([{"role": "user", "content": JUDGE_PROMPT.format(expected=expected, actual=actual)}])
    verdict = json.loads(resp.content)
    return bool(verdict.get("correct")), verdict.get("reason", "")


def main() -> None:
    if not QUESTIONS_FILE.exists():
        print(f"Create {QUESTIONS_FILE} first -- see module docstring for layout.")
        return

    questions = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    history = store.list_bills()

    results, passed = [], 0
    for item in questions:
        bill = store.get_bill(int(item["bill_id"])) or {}
        question = item["question"]
        expected = item["expected_answer"]

        with trace_span("eval.qa", attributes={"eval.question": question}) as span:
            actual = qa.answer_question(question, bill, history)
            correct, reason = _judge(expected, actual)
            results.append({"question": question, "expected": expected,
                            "actual": actual, "correct": correct, "reason": reason})
            passed += correct
            mark = "OK " if correct else "MISS"
            print(f"[{mark}] {question}\n     expected: {expected}\n     actual:   {actual}\n")
            if span:
                span.set_attribute("eval.correct", correct)

    print(f"QA accuracy: {passed}/{len(results)} = {passed / len(results):.1%}" if results else "No questions evaluated.")

    out = Path(__file__).resolve().parent / "last_eval_qa.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Detailed results written to {out}")


if __name__ == "__main__":
    main()
