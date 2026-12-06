# ⚡ BillAIReader — Electricity Bill OCR & Q&A

Upload a photo of an electricity bill → **PaddleOCR** reads it → a **local LLM
(Ollama)** extracts a fixed set of attributes into validated **JSON** → ask
questions in natural language and get grounded answers. Every step is traced to
**Arize Phoenix** for auditing and monitoring model performance — fully
self-hosted, no cloud dependency.

## Architecture

```
Upload image ─► PaddleOCR (text lines) ─► Ollama LLM extraction (JSON mode) / Open AI Api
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
2. We will need paddleocr with Server as it gives better accuracy, mobile version missed a lot of details. we used compatible with the GPU ones to get better speed and accuracy
3. **Ollama** — install from https://ollama.com, then:
   ```powershell
   ollama pull llama3.1:8b     # ~4.9 GB; needs ~8 GB free RAM
   ollama serve                # if not running as a background service
   ```
4. If not Ollama then Open AI ApiKey, we have used gpt-4o-mini 
5. **Phoenix** (monitoring UI, optional but recommended):
   ```powershell
   phoenix serve               # dashboard at http://localhost:6006
   ```

## Setup

```powershell
cd c:\Irfan\Work\DocumentProcess\BillsOcr\source
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env      # then fill in OPENAI_API_KEY
streamlit run app.py        # → http://localhost:8501
```

> If Ollama is down or the model is missing, the UI shows the exact fix
> (start `ollama serve`, `ollama pull llama3.1:8b`).
> Use a different model with: `set OLLAMA_MODEL=mistral:7b` before launching.

### Batch run over all test bills

From `source/`:

```powershell
python -m evaluation.run_challenge               # fill level1 + level2
python -m evaluation.run_challenge --force       # re-extract everything
python -m evaluation.run_challenge --skip-extract  # only level-2 answers
python -m evaluation.run_challenge --bills KESC_0002,KESC_0003 --force --redo-answers
```

Deliverables are written to `<submission>/output/level1.csv` and
`<submission>/output/level2.csv` (one level above `source/`).

## Attributes (the "constants")

Defined once in `config/attributes.py` — the extractor prompt, validation
schema and UI all derive from it. Schema aligned with the AI App Challenge
level-1 JSON, based on real LESCO/IESCO/KESC bills:

- **Header/dates:** bill_month, issue_date, reading_date, due_date
- **Consumer:** reference_no, consumer_id, consumer_name, consumer_address,
  category, tariff_category, tariff, san_load
- **Meter:** meter_no, meter_factor (MF), previous_reading, present_reading,
  units_consumed
- **Charges (Rs.):** total_electricity_charges, subsidies,
  net_electricity_charges, taxes, current_bill, arrears, installment,
  adjustments, we_credit, lock_open_credit, total_fpa, grand_total
- **Payable:** lp_surcharge, payable_within_due_date,
  payable_after_due_date_till_ct, payable_after_due_date_after_ct
- **Connection:** connection_type (NET-METERED / STANDARD)
- **bill_history:** the 12-month table (month, status, units, bill_amount,
  payment_amount) used for trend questions

Trend analytics (average, highest month, YoY, summer vs winter, 3-month
trend, next-month estimate, unpaid months, budgeting, cost per unit) are
**computed in Python** (`core/qa.py::compute_analytics`) and injected into
the Q&A prompt — the LLM only phrases the answer, it never does arithmetic.

To add an attribute: add an `Attribute(...)` entry in `config/attributes.py`
and a matching Pydantic field in `schemas/bill.py`. Nothing else changes.

## Batch CSV / Excel Q&A

Every extraction is also persisted to a CSV file and used to answer a
pre-defined question list automatically:

- `BILL_CSV` (`.env`, default `data/extracted_bills.csv`) — one row per
  extracted bill: `image` filename, every attribute as its own column, the
  `bill_history` array as a JSON string, and an `extracted_at` timestamp.
- `QA_CSV` (`.env`, default `data/questions.csv`) — a CSV **or** Excel file of
  questions. Columns: an image column (`image` / `filename` / ...) plus any
  number of question columns (`question`, `question1`, ...); answers are
  written back into the matching `answer` / `answer1` columns of the row whose
  image column equals the uploaded filename. Example:

  ```
  image,question,answer
  IESCO_0002.jpg,How much do I have to pay and by when?,
  ```

Both steps run automatically after **Extract Attributes** (see
`core/batch.py`), and the answers also appear in the chat pane. The LLM used
is the one chosen by `LLM_PROVIDER` in `.env`.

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
<submission>/
├── output/
│   ├── level1.csv          10 rows: bill_id, json
│   └── level2.csv          120 rows: bill_id, question_id, question, answer
├── source/                 (this folder - all code below)
│   ├── app.py              Streamlit UI (upload / JSON view / chat)
│   ├── README.md           setup, run commands, AI usage
│   ├── .env.example        every environment variable (API keys = placeholders)
│   ├── config/attributes.py  Attribute constants (single source of truth)
│   ├── config/bill_types.py  Per-utility layout detection + prompts
│   ├── config/settings.py    .env loader + typed settings
│   ├── schemas/bill.py       Pydantic validation model
│   ├── core/ocr.py           PaddleOCR wrapper (GPU) + result cache
│   ├── core/extractor.py     LLM JSON-mode extraction + history merge
│   ├── core/qa.py            Grounded Q&A + deterministic analytics
│   ├── core/batch.py         level1/level2 CSV writers + batch Q&A
│   ├── core/store.py         SQLite persistence
│   ├── core/tracing.py       OpenTelemetry → Phoenix
│   ├── evaluation/           Auditing scripts + golden dataset + tests
│   ├── data/                 runtime data (SQLite DB, questions.csv)
│   └── uploads/              uploaded bill images
└── demo/
    └── demo.mp4            up to 3 minutes (optional, encouraged)
```

### AI usage

- **Extraction** runs on `OPENAI_EXTRACT_MODEL` (default `gpt-4o`): OCR text →
  validated JSON, using detection + per-utility prompt blocks
  (`config/bill_types.py`).
- **Q&A (level 2)** runs on `OPENAI_MODEL` (default `gpt-4o-mini`): analytics
  are computed in Python (`core/qa.py::compute_analytics`) so the model never
  does arithmetic; answers are grounded in the bill only, English-only, no
  personal identifiers.
- Switching provider is one variable: `LLM_PROVIDER=openai|ollama` in `.env`
  (local Ollama models: `llama3.1:8b`, `qwen2.5:7b`).
