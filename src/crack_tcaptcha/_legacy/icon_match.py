"""Legacy icon-click solver — ddddocr-based icon matching (for fg_elem_list captchas)."""

from __future__ import annotations

import io
import logging
import re
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

if TYPE_CHECKING:
    import ddddocr

log = logging.getLogger(__name__)

_det: ddddocr.DdddOcr | None = None
_ocr: ddddocr.DdddOcr | None = None


def _import_ddddocr():
    try:
        import ddddocr
    except ModuleNotFoundError as e:
        raise ModuleNotFoundError(
            "ddddocr is required for word_click / icon_click pipelines. "
            "Install it via:  pip install 'crack-tcaptcha[icon-click]'  "
            "or  pip install 'crack-tcaptcha[all]'"
        ) from e
    return ddddocr


def _get_det() -> ddddocr.DdddOcr:
    global _det
    if _det is None:
        ddddocr = _import_ddddocr()
        _det = ddddocr.DdddOcr(det=True, show_ad=False)
    return _det


def _get_ocr() -> ddddocr.DdddOcr:
    global _ocr
    if _ocr is None:
        ddddocr = _import_ddddocr()
        _ocr = ddddocr.DdddOcr(show_ad=False)
    return _ocr


def detect_icons(bg_bytes: bytes) -> list[tuple[int, int, int, int]]:
    det = _get_det()
    bboxes = det.detection(bg_bytes)
    return [(int(b[0]), int(b[1]), int(b[2]), int(b[3])) for b in bboxes]


def match_words(
    bg_bytes: bytes,
    target_chars: list[str],
) -> list[tuple[int, int]]:
    """Locate each target character on bg via det+ocr.

    Flow: detection → crop each bbox → OCR → map char → bbox center.
    For each target char, prefers exact single-char match; falls back to
    the highest-confidence bbox whose OCR contains the char.

    Returns a list of (cx, cy) in the order of `target_chars`. If a char
    cannot be found, its coord falls back to bg center.
    """
    bboxes = detect_icons(bg_bytes)
    if not bboxes:
        log.warning("word-click: no bboxes detected on bg")
        return [(0, 0)] * len(target_chars)

    bg_img = Image.open(io.BytesIO(bg_bytes)).convert("RGB")
    bg_w, bg_h = bg_img.size
    ocr = _get_ocr()

    # Pad each bbox slightly; ddddocr OCR works better with some margin.
    pad = 2
    results: list[dict] = []  # each: {bbox, center, ocr_text}
    for x1, y1, x2, y2 in bboxes:
        px1 = max(0, x1 - pad)
        py1 = max(0, y1 - pad)
        px2 = min(bg_w, x2 + pad)
        py2 = min(bg_h, y2 + pad)
        crop = bg_img.crop((px1, py1, px2, py2))
        buf = io.BytesIO()
        crop.save(buf, "PNG")
        try:
            text = ocr.classification(buf.getvalue()) or ""
        except Exception as e:  # pragma: no cover - defensive
            log.warning("word-click: ocr failed on bbox %s: %s", (x1, y1, x2, y2), e)
            text = ""
        # Keep only CJK chars from OCR output; ddddocr sometimes returns stray punctuation.
        text = re.sub(r"[^\u4e00-\u9fff]", "", text)
        results.append(
            {
                "bbox": (x1, y1, x2, y2),
                "center": ((x1 + x2) // 2, (y1 + y2) // 2),
                "ocr": text,
            }
        )

    log.info(
        "word-click det+ocr: %d bboxes, ocr=%s",
        len(results),
        [(r["bbox"], r["ocr"]) for r in results],
    )

    used: set[int] = set()
    click_coords: list[tuple[int, int]] = []
    for ch in target_chars:
        pick_idx = -1
        # 1) exact single-char match
        for i, r in enumerate(results):
            if i in used:
                continue
            if r["ocr"] == ch:
                pick_idx = i
                break
        # 2) char appears in multi-char ocr
        if pick_idx < 0:
            for i, r in enumerate(results):
                if i in used:
                    continue
                if ch in r["ocr"]:
                    pick_idx = i
                    break
        # 3) fallback: first unused bbox (better than (0,0); visible click)
        if pick_idx < 0:
            for i in range(len(results)):
                if i not in used:
                    pick_idx = i
                    break
        if pick_idx < 0:
            # All used — reuse any. Shouldn't happen if len(bboxes) >= len(targets).
            pick_idx = 0
        used.add(pick_idx)
        click_coords.append(results[pick_idx]["center"])
        log.info(
            "word-click: target=%r → bbox=%s ocr=%r center=%s",
            ch,
            results[pick_idx]["bbox"],
            results[pick_idx]["ocr"],
            results[pick_idx]["center"],
        )

    return click_coords


def match_icons(
    bg_bytes: bytes,
    hint_images: list[bytes],
) -> list[tuple[int, int]]:
    """Match each hint icon to its best candidate on the bg, returning click coordinates."""
    bboxes = detect_icons(bg_bytes)
    if not bboxes:
        log.warning("No candidates detected on bg")
        return []

    bg_arr = np.array(Image.open(io.BytesIO(bg_bytes)).convert("RGB"))
    results: list[tuple[int, int]] = []

    for hint_bytes in hint_images:
        hint_arr = np.array(Image.open(io.BytesIO(hint_bytes)).convert("RGB"))
        best_score = -1.0
        best_center = (0, 0)

        for x1, y1, x2, y2 in bboxes:
            candidate = bg_arr[y1:y2, x1:x2]
            if candidate.size == 0:
                continue
            hint_resized = np.array(Image.fromarray(hint_arr).resize((x2 - x1, y2 - y1), Image.LANCZOS))
            h = hint_resized.astype(np.float32).ravel()
            c = candidate.astype(np.float32).ravel()
            h_c = h - h.mean()
            c_c = c - c.mean()
            denom = (np.sqrt((h_c**2).sum()) * np.sqrt((c_c**2).sum())) + 1e-8
            score = float((h_c * c_c).sum() / denom)

            if score > best_score:
                best_score = score
                best_center = ((x1 + x2) // 2, (y1 + y2) // 2)

        results.append(best_center)
        log.debug("icon matched at %s with score %.3f", best_center, best_score)

    return results


def split_hint_strip(strip_bytes: bytes, *, threshold: int = 128) -> list[bytes]:
    """Split a horizontal hint strip (e.g. 170x50 with 3 icons) into icon crops.

    Icons are separated by fully-white columns; each contiguous run of dark
    columns becomes one hint image.
    """
    arr = np.array(Image.open(io.BytesIO(strip_bytes)).convert("L"))
    dark = arr < threshold
    cols = dark.any(axis=0)
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for x, is_dark in enumerate(cols):
        if is_dark and start is None:
            start = x
        elif not is_dark and start is not None:
            runs.append((start, x))
            start = None
    if start is not None:
        runs.append((start, len(cols)))

    hints: list[bytes] = []
    for x1, x2 in runs:
        sub = dark[:, x1:x2]
        rows = np.where(sub.any(axis=1))[0]
        if len(rows) == 0:
            continue
        crop = Image.fromarray(arr[rows[0] : rows[-1] + 1, x1:x2])
        buf = io.BytesIO()
        crop.save(buf, "PNG")
        hints.append(buf.getvalue())
    return hints


def _trim_mask(mask: np.ndarray) -> np.ndarray:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return mask
    return mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]


def _rotated_mask(mask: np.ndarray, angle: int) -> np.ndarray:
    im = Image.fromarray((mask * 255).astype(np.uint8))
    if angle:
        im = im.rotate(angle, expand=True, resample=Image.BILINEAR)
    return _trim_mask(np.array(im) > 127)


def match_icons_rotated(
    bg_bytes: bytes,
    hint_images: list[bytes],
    *,
    angle_step: int = 10,
    bg_threshold: int = 55,
) -> list[tuple[int, int]]:
    """Rotation-tolerant icon matching using binary-mask IoU.

    The 2.0 icon-click challenge renders background icons rotated relative to
    the upright hint icons in the sprite strip, which defeats plain NCC.
    This binarizes candidates and tries rotating each hint over 0..350 degrees,
    picking the highest IoU, then assigns hints greedily without reuse.
    """
    bboxes = detect_icons(bg_bytes)
    if not bboxes:
        log.warning("icon-click: no candidates detected on bg")
        return []

    bg_arr = np.array(Image.open(io.BytesIO(bg_bytes)).convert("RGB")).astype(np.float32)
    cand_masks = [_trim_mask(bg_arr[y1:y2, x1:x2].mean(axis=2) < bg_threshold) for x1, y1, x2, y2 in bboxes]
    hint_masks = [
        _trim_mask(np.array(Image.open(io.BytesIO(h)).convert("L")) < 128) for h in hint_images
    ]

    sim: list[list[float]] = [[0.0] * len(bboxes) for _ in hint_masks]
    for hi, hint in enumerate(hint_masks):
        for bi, cand in enumerate(cand_masks):
            if cand.shape[0] == 0 or cand.shape[1] == 0:
                continue
            best = 0.0
            for angle in range(0, 360, angle_step):
                rotated = _rotated_mask(hint, angle)
                resized = (
                    np.array(Image.fromarray((rotated * 255).astype(np.uint8)).resize((cand.shape[1], cand.shape[0]))) > 127
                )
                inter = int((resized & cand).sum())
                union = int((resized | cand).sum()) + 1
                best = max(best, inter / union)
            sim[hi][bi] = best

    used: set[int] = set()
    coords: list[tuple[int, int]] = []
    for hi in range(len(hint_masks)):
        order = sorted(range(len(bboxes)), key=lambda b: -sim[hi][b])
        pick = next((b for b in order if b not in used), order[0])
        used.add(pick)
        x1, y1, x2, y2 = bboxes[pick]
        log.info("icon-click: hint %d -> bbox %d iou=%.3f center=(%d,%d)", hi, pick, sim[hi][pick], (x1 + x2) // 2, (y1 + y2) // 2)
        coords.append(((x1 + x2) // 2, (y1 + y2) // 2))
    return coords
