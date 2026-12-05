# ⚡ BillAIReader — Electricity Bill OCR & Q&A

Upload a photo of an electricity bill → **PaddleOCR** reads it → a **local LLM
(Ollama)** extracts a fixed set of attributes into validated **JSON** → ask
questions in natural language and get grounded answers. Every step is traced to
**Arize Phoenix** for auditing and monitoring model performance — fully
self-hosted, no cloud dependency.

## Architecture

```
Upload image ─► PaddleOCR (text lines) ─► Ollama LLM extraction (JSON mode)
                                            │  validated with Pydantic (BillData)
                                            ▼
                                      SQLite store (history)
                                            │
                              Streamlit chat: question + JSON ─► grounded answer
```

All three pipeline stages (OCR, extraction, Q&A) emit OpenTelemetry spans that
Phoenix renders at http://localhost:6006.

## Prerequisites

1. **Python 3.10+**
2. **Ollama** — install from https://ollama.com, then:
   ```powershell
   ollama pull llama3.1:8b     # ~4.9 GB; needs ~8 GB free RAM
   ollama serve                # if not running as a background service
   ```
3. **Phoenix** (monitoring UI, optional but recommended):
   ```powershell
   phoenix serve               # dashboard at http://localhost:6006
   ```

## Setup

```powershell
cd c:\Irfan\Work\DocumentProcess\BillsOcr
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py        # → http://localhost:8501
```

> If Ollama is down or the model is missing, the UI shows the exact fix
> (start `ollama serve`, `ollama pull llama3.1:8b`).
> Use a different model with: `set OLLAMA_MODEL=mistral:7b` before launching.

## Attributes (the "constants")

Defined once in `config/attributes.py` — the extractor prompt, validation
schema and UI all derive from it:

bill_number, bill_date, due_date, billing_period, consumer_name,
consumer_address, meter_number, previous_reading, current_reading,
units_consumed, tariff_rate, energy_charge, tax_amount, total_amount_due,
payment_status, provider_name.

To add an attribute: add an `Attribute(...)` entry in `config/attributes.py`
and a matching Pydantic field in `schemas/bill.py`. Nothing else changes.

## Auditing & monitoring model performance

| Capability | Where |
|---|---|
| End-to-end traces (OCR → prompt → response, latency) | Phoenix UI (`phoenix serve` → localhost:6006) |
| Extraction accuracy vs. labeled bills | `python -m evaluation.eval_extraction` |
| Q&A correctness (LLM-as-judge) | `python -m evaluation.eval_qa` |
| Bill history for comparative Q&A | SQLite `data/bills.db`, rendered in the sidebar |

**Golden dataset layout** for extraction evals (`evaluation/golden_dataset/`):
- `<case>.txt` — raw OCR text of a bill
- `<case>.labels.json` — ground-truth JSON for the same attributes

Per-field accuracy is reported (exact match for strings, 1 % tolerance for
floats) and each evaluation run is exported as a Phoenix trace.

Generate the bundled sample bill + labels with
`python evaluation/make_sample_bill.py`, and verify the whole plumbing
without Ollama using `python -m evaluation.smoke_test`
(real OCR + mocked LLM).

### Known-good combination

- paddlepaddle 3.3.1 + paddleocr 3.8.0 on Windows: `core/ocr.py` sets
  `PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT=0` automatically — paddle 3.3 crashes in
  its ONEDNN backend otherwise ("ConvertPirAttribute2RuntimeAttribute not
  support"). For better accuracy set `PADDLE_MODEL_SIZE=server` (larger
  download, slower first run).

## Project layout

```
app.py                    Streamlit UI (upload / JSON view / chat)
config/attributes.py      Attribute constants (single source of truth)
schemas/bill.py           Pydantic validation model
core/ocr.py               PaddleOCR wrapper
core/extractor.py         Ollama JSON-mode extraction + retry
core/qa.py                Grounded natural-language Q&A
core/store.py             SQLite persistence
core/tracing.py           OpenTelemetry → Phoenix
evaluation/               Auditing scripts + golden dataset
```
