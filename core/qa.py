"""
Natural-language Q&A over the extracted bill data (grounded answers only).

The LLM receives the current bill's JSON (plus stored history when the
question is comparative) and is instructed to refuse answers that are not
derivable from that data -- this keeps the audit trail honest.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from core.tracing import trace_span, set_io

logger = logging.getLogger(__name__)

_QA_PROMPT = """You are an assistant answering questions about an electricity bill.
Answer ONLY from the bill data provided below. If the answer is not contained in
the data, say "I cannot find that information on the bill."
Be concise and include the exact figures/dates from the data when relevant.

CURRENT BILL DATA (JSON):
{bill}

STORED BILL HISTORY (JSON, may be empty; use it only for comparative questions
such as "which bill was highest" or "how does this compare to last month"):
{history}

Question: {question}
Answer:"""


def _get_llm():
    import os

    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=os.environ.get("OLLAMA_MODEL", "llama3.1:8b"),
        temperature=0.0,
    )


def answer_question(question: str, bill_data: dict[str, Any],
                    history: list[dict[str, Any]] | None = None) -> str:
    """
    Answer a natural-language question using the extracted bill JSON.

    bill_data: current bill record (from BillData.model_dump()).
    history:   list of previous bill records from the store, used only when
               the question needs comparison.
    """
    history = history or []
    prompt = _QA_PROMPT.format(
        bill=_dumps(bill_data),
        history=_dumps(history[:20]),
        question=question.strip(),
    )
    with trace_span("llm.qa", attributes={"qa.question": question}) as span:
        response = _get_llm().invoke([{"role": "user", "content": prompt}])
        answer = response.content.strip()
        set_io(span, input_value=prompt, output_value=answer)
    return answer


def _dumps(data: Any) -> str:
    return json.dumps(data, indent=2, default=str) if not isinstance(data, str) else data
