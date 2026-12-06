"""
PaddleOCR wrapper: image file -> clean list of text lines.

Supports both the PaddleOCR 3.x API (predict / use_textline_orientation) and
the legacy 2.x API (ocr / use_angle_cls) so the wrapper works either way.
Set PADDLE_MODEL_SIZE=server for higher accuracy models (bigger download);
the default is the lightweight mobile models.
"""

from __future__ import annotations

import hashlib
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

# OCR result cache keyed by file-content hash: re-running the same image
# (e.g. clicking Extract Attributes again) skips the slow CPU inference.
_ocr_cache: dict[str, dict] = {}
_OCR_CACHE_LIMIT = 16


def _get_ocr():
    global _ocr
    if _ocr is None:
        from paddleocr import PaddleOCR  # heavy import, keep local

        size = os.environ.get("PADDLE_MODEL_SIZE", "server")  # "server" = max accuracy (slow on CPU)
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


def _prepare_image(path: Path) -> Path:
    """
    Upscale small scans before OCR: history-table text on bills like
    IESCO_0002 (910x1339) is ~10px tall, far below reliable OCR size.
    Returns the original path or a temp 2x-upscaled PNG.
    """
    from PIL import Image

    threshold = int(os.environ.get("OCR_UPSCALE_THRESHOLD", "2000"))
    with Image.open(path) as im:
        if max(im.size) >= threshold:
            return path
        factor = 2
        upscaled = im.resize((im.width * factor, im.height * factor), Image.LANCZOS)
        out = Path(os.environ.get("TEMP", "/tmp")) / f"ocr_upscaled_{path.stem}.png"
        upscaled.save(out)
        logger.info("Upscaled %s %sx%s -> %sx%s for better OCR", path.name,
                    im.width, im.height, upscaled.width, upscaled.height)
        return out


def run_ocr(image_path: str | Path) -> dict:
    """
    Run OCR on an image file.

    Returns {"lines": [str, ...], "confidences": [float, ...]}.
    Raises FileNotFoundError for missing files, RuntimeError on OCR failure.
    """
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")

    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    cached = _ocr_cache.get(digest)
    if cached is not None:
        logger.info("OCR cache hit for %s", path.name)
        return {"lines": list(cached["lines"]),
                "confidences": list(cached["confidences"])}

    with trace_span("ocr.paddle", attributes={"ocr.image_path": str(path)}) as span:
        try:
            engine = _get_ocr()
            prepared = _prepare_image(path)
            if hasattr(engine, "predict"):          # PaddleOCR 3.x
                raw = engine.predict(str(prepared))
            else:                                    # PaddleOCR 2.x
                raw = engine.ocr(str(prepared), cls=True)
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

    if len(_ocr_cache) >= _OCR_CACHE_LIMIT:      # tiny LRU: drop oldest entry
        _ocr_cache.pop(next(iter(_ocr_cache)))
    _ocr_cache[digest] = {"lines": list(lines), "confidences": list(confidences)}
    return {"lines": lines, "confidences": confidences}


def _flatten(raw_result) -> tuple[list[str], list[float]]:
    """
    Normalize output across PaddleOCR 2.x/3.x into visual reading order.

    Lines are grouped into visual rows by their box y-center and each row is
    sorted left-to-right, joined with ' | '. This reconstructs the two-column
    tables (e.g. BILL HISTORY) so the LLM can pair month -> values correctly,
    which plain OCR reading order scrambles.
    """
    items: list[tuple[float, float, str, float]] = []  # (y_center, x_left, text, conf)

    for page in raw_result or []:
        # ---------- PaddleOCR 3.x: OCRResult objects ----------
        if hasattr(page, "json"):
            payload = page.json.get("res", page.json) if isinstance(page.json, dict) else {}
            boxes = payload.get("rec_boxes") or payload.get("dt_polys") or []
            texts = payload.get("rec_texts") or []
            scores = payload.get("rec_scores") or []
            for i, text in enumerate(texts):
                if not (isinstance(text, str) and text.strip()):
                    continue
                y, x = _box_top_left(boxes, i)
                items.append((y, x, text.strip(), float(scores[i]) if i < len(scores) else 1.0))
            continue
        # dict-shaped result with direct keys (some 3.x versions)
        if isinstance(page, dict) and page.get("rec_texts"):
            boxes = page.get("rec_boxes") or []
            texts = page["rec_texts"]
            scores = page.get("rec_scores") or [1.0] * len(texts)
            for i, text in enumerate(texts):
                if isinstance(text, str) and text.strip():
                    y, x = _box_top_left(boxes, i)
                    items.append((y, x, text.strip(), float(scores[i])))
            continue
        # ---------- PaddleOCR 2.x: [[box, (text, score)], ...] ----------
        for item in page or []:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                box, text_part = item[0], item[1]
                if isinstance(text_part, (list, tuple)) and len(text_part) >= 2:
                    text, conf = text_part[0], text_part[1]
                else:
                    text, conf = text_part, 1.0
                if isinstance(text, str) and text.strip():
                    y, x = _box_top_left(box, 0)
                    items.append((y, x, text.strip(), float(conf)))

    if not items:
        return [], []

    # group into visual rows by y-center (tolerance = 60% of median height)
    items.sort(key=lambda t: t[0])
    ys = [t[0] for t in items]
    tol = max(8.0, 0.6 * (max(ys) - min(ys)) / max(len(items), 1))
    rows: list[list[tuple[float, float, str, float]]] = []
    current: list[tuple[float, float, str, float]] = [items[0]]
    for it in items[1:]:
        if it[0] - current[-1][0] <= tol:
            current.append(it)
        else:
            rows.append(current)
            current = [it]
    rows.append(current)

    lines, confidences = [], []
    for row in rows:
        row.sort(key=lambda t: t[1])
        text = " | ".join(t[2] for t in row)
        if text.strip():
            lines.append(text)
            confidences.append(sum(t[3] for t in row) / len(row))
    return lines, confidences


def _box_top_left(boxes, index: int) -> tuple[float, float]:
    """Return (y_center, x_left) of a box (handles 4-point polys and rects)."""
    try:
        box = boxes[index]
    except (IndexError, TypeError):
        return 0.0, 0.0
    try:
        if hasattr(box, "tolist"):
            box = box.tolist()
        if isinstance(box, (list, tuple)):
            if len(box) == 4 and all(isinstance(v, (int, float)) for v in box):
                x1, y1, x2, y2 = box
                return (float(y1) + float(y2)) / 2.0, float(x1)
            pts = [p for p in box if isinstance(p, (list, tuple)) and len(p) >= 2]
            if pts:
                xs = [float(p[0]) for p in pts]
                ys = [float(p[1]) for p in pts]
                return (min(ys) + max(ys)) / 2.0, min(xs)
    except Exception:
        pass
    return 0.0, 0.0


def full_text(image_path: str | Path) -> str:
    """Convenience: all lines joined with newlines (what the LLM consumes)."""
    return "\n".join(run_ocr(image_path)["lines"])
