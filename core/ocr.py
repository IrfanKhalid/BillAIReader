"""
PaddleOCR wrapper: image file -> clean list of text lines.

Supports both the PaddleOCR 3.x API (predict / use_textline_orientation) and
the legacy 2.x API (ocr / use_angle_cls) so the wrapper works either way.
Set PADDLE_MODEL_SIZE=server for higher accuracy models (bigger download);
the default is the lightweight mobile models.
"""

from __future__ import annotations

import inspect
import logging
import os
from pathlib import Path

# Must be set BEFORE paddleocr/paddlex are imported: paddlepaddle 3.3.x on
# Windows crashes in its ONEDNN backend ("ConvertPirAttribute2RuntimeAttribute
# not support"), so force the plain "paddle" run mode on CPU.
os.environ.setdefault("PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT", "0")

from core.tracing import trace_span

logger = logging.getLogger(__name__)

_ocr = None  # lazy singleton; PaddleOCR loads a big model on first use


def _get_ocr():
    global _ocr
    if _ocr is None:
        from paddleocr import PaddleOCR  # heavy import, keep local

        size = os.environ.get("PADDLE_MODEL_SIZE", "mobile")  # or "server"
        init_kwargs = {"lang": "en"}
        params = inspect.signature(PaddleOCR.__init__).parameters
        if "use_textline_orientation" in params:
            # ---- PaddleOCR 3.x API ----
            init_kwargs.update(
                use_textline_orientation=True,
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                text_detection_model_name=f"PP-OCRv5_{size}_det",
                text_recognition_model_name=f"PP-OCRv5_{size}_rec",
            )
            # paddlepaddle 3.x on Windows crashes inside its ONEDNN backend
            # ("ConvertPirAttribute2RuntimeAttribute not support") -> use plain CPU.
            if "enable_mkldnn" in params:
                init_kwargs["enable_mkldnn"] = False
        else:
            # ---- PaddleOCR 2.x API (fallback) ----
            init_kwargs.update(use_angle_cls=True, show_log=False)

        logger.info("Loading PaddleOCR model (%s, first call only)...", size)
        _ocr = PaddleOCR(**init_kwargs)
        logger.info("PaddleOCR model loaded.")
    return _ocr


def run_ocr(image_path: str | Path) -> dict:
    """
    Run OCR on an image file.

    Returns {"lines": [str, ...], "confidences": [float, ...]}.
    Raises FileNotFoundError for missing files, RuntimeError on OCR failure.
    """
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")

    with trace_span("ocr.paddle", attributes={"ocr.image_path": str(path)}) as span:
        try:
            engine = _get_ocr()
            if hasattr(engine, "predict"):          # PaddleOCR 3.x
                raw = engine.predict(str(path))
            else:                                    # PaddleOCR 2.x
                raw = engine.ocr(str(path), cls=True)
        except Exception as exc:  # paddle raises bare Exception subclasses
            raise RuntimeError(f"PaddleOCR failed on {path.name}: {exc}") from exc

    lines, confidences = _flatten(raw)
    if span:
        span.set_attribute("ocr.line_count", len(lines))
        span.set_attribute(
            "ocr.mean_confidence",
            round(sum(confidences) / len(confidences), 4) if confidences else 0.0,
        )
    logger.info("OCR extracted %d text lines from %s", len(lines), path.name)
    return {"lines": lines, "confidences": confidences}


def _flatten(raw_result) -> tuple[list[str], list[float]]:
    """Normalize output across PaddleOCR 2.x and 3.x into (texts, scores)."""
    lines, confidences = [], []

    for page in raw_result or []:
        # ---------- PaddleOCR 3.x: OCRResult objects ----------
        if hasattr(page, "json"):
            payload = page.json.get("res", page.json) if isinstance(page.json, dict) else {}
            for text, score in zip(payload.get("rec_texts") or [],
                                   payload.get("rec_scores") or []):
                if isinstance(text, str) and text.strip():
                    lines.append(text.strip())
                    confidences.append(float(score))
            continue
        # dict-shaped result with direct keys (some 3.x versions)
        if isinstance(page, dict) and page.get("rec_texts"):
            for text, score in zip(page["rec_texts"], page.get("rec_scores") or []):
                if isinstance(text, str) and text.strip():
                    lines.append(text.strip())
                    confidences.append(float(score))
            continue
        # ---------- PaddleOCR 2.x: [[box, (text, score)], ...] ----------
        for item in page or []:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                text_part = item[1]
                if isinstance(text_part, (list, tuple)) and len(text_part) >= 2:
                    text, conf = text_part[0], text_part[1]
                else:
                    text, conf = text_part, 1.0
                if isinstance(text, str) and text.strip():
                    lines.append(text.strip())
                    confidences.append(float(conf))
    return lines, confidences


def full_text(image_path: str | Path) -> str:
    """Convenience: all lines joined with newlines (what the LLM consumes)."""
    return "\n".join(run_ocr(image_path)["lines"])
