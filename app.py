import os
import base64
import tempfile
import time
import json
import shutil
import subprocess
import importlib
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, Response, jsonify, request, stream_with_context
from paddleocr import PaddleOCR

try:
    fitz = importlib.import_module("fitz")
except Exception:
    fitz = None


app = Flask(__name__, static_folder="frontend", static_url_path="")

DEFAULT_OCR_DEVICE = (os.getenv("OCR_DEVICE") or "cpu").strip() or "cpu"
FLASK_HOST = (os.getenv("FLASK_HOST") or "127.0.0.1").strip() or "127.0.0.1"
FLASK_PORT = int(os.getenv("FLASK_PORT") or "8000")
FLASK_DEBUG = str(os.getenv("FLASK_DEBUG") or "").strip().lower() in {"1", "true", "yes", "on"}

OCR_CONFIG = {
    "device": DEFAULT_OCR_DEVICE,
    "use_doc_orientation_classify": True,
    "use_doc_unwarping": True,
    "use_textline_orientation": True,
}

OCR_PREDICT_PROFILES = {
    "normal": {
        "text_det_limit_side_len": 960,
        "text_det_limit_type": "min",
        "text_det_thresh": 0.30,
        "text_det_box_thresh": 0.60,
        "text_det_unclip_ratio": 2.0,
        "text_rec_score_thresh": 0.30,
    },
    "fallback": {
        "text_det_limit_side_len": 1216,
        "text_det_limit_type": "min",
        "text_det_thresh": 0.20,
        "text_det_box_thresh": 0.45,
        "text_det_unclip_ratio": 2.5,
        "text_rec_score_thresh": 0.10,
    },
}

PREPROCESS_SCALE = 1.2
PDF_MAX_PAGES = 60
PDF_RENDER_DPI = 200
_ocr_instances = {}

LANGUAGE_MAP = {
    "auto": None,
    "zh-Hant": "chinese_cht",
    "en": "en",
    "zh-Hans": "ch",
}


def _normalize_language(lang_value):
    requested = str(lang_value or "auto").strip()
    if requested not in LANGUAGE_MAP:
        requested = "auto"
    return requested


def get_ocr(language_key="auto"):
    normalized = _normalize_language(language_key)
    if normalized in _ocr_instances:
        return _ocr_instances[normalized], normalized

    kwargs = dict(OCR_CONFIG)
    mapped_lang = LANGUAGE_MAP.get(normalized)
    if mapped_lang:
        kwargs["lang"] = mapped_lang

    try:
        instance = PaddleOCR(**kwargs)
        _ocr_instances[normalized] = instance
        return instance, normalized
    except Exception:
        if normalized != "auto":
            if "auto" in _ocr_instances:
                return _ocr_instances["auto"], "auto"
            instance = PaddleOCR(**OCR_CONFIG)
            _ocr_instances["auto"] = instance
            return instance, "auto"
        raise


def _to_builtin(value):
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return [_to_builtin(item) for item in value]
    if isinstance(value, dict):
        return {key: _to_builtin(val) for key, val in value.items()}
    return value


def _extract_results(raw_result):
    if hasattr(raw_result, "res") and isinstance(raw_result.res, dict):
        data = _to_builtin(raw_result.res)
    elif isinstance(raw_result, dict):
        data = _to_builtin(raw_result)
    else:
        data = {}
        for key in [
            "rec_texts",
            "rec_scores",
            "dt_polys",
            "rec_polys",
            "rec_boxes",
            "input_path",
            "model_settings",
            "text_det_params",
        ]:
            if hasattr(raw_result, key):
                data[key] = _to_builtin(getattr(raw_result, key))

    rec_texts = data.get("rec_texts") or []
    rec_scores = data.get("rec_scores") or []
    dt_polys = data.get("dt_polys") or []
    rec_boxes = data.get("rec_boxes") or []
    rec_polys = data.get("rec_polys") or []

    items = []
    for idx, text in enumerate(rec_texts):
        score = float(rec_scores[idx]) if idx < len(rec_scores) else 0.0
        poly = None
        if idx < len(dt_polys):
            poly = dt_polys[idx]
        elif idx < len(rec_polys):
            poly = rec_polys[idx]
        elif idx < len(rec_boxes):
            poly = rec_boxes[idx]

        items.append(
            {
                "index": idx,
                "text": str(text),
                "score": score,
                "poly": _to_builtin(poly) if poly is not None else None,
                "length": len(str(text).strip()),
            }
        )

    avg_conf = sum(item["score"] for item in items) / len(items) if items else 0.0
    empty_text_count = len([item for item in items if not item["text"].strip()])
    non_empty_text_count = len(items) - empty_text_count

    return {
        "input_path": data.get("input_path", ""),
        "rec_texts": rec_texts,
        "rec_scores": rec_scores,
        "dt_polys": dt_polys,
        "rec_polys": rec_polys,
        "rec_boxes": rec_boxes,
        "model_settings": data.get("model_settings", {}),
        "text_det_params": data.get("text_det_params", {}),
        "items": items,
        "summary": {
            "box_count": len(items),
            "avg_confidence": avg_conf,
            "empty_text_count": empty_text_count,
            "non_empty_text_count": non_empty_text_count,
            "no_text_detected": non_empty_text_count == 0,
        },
    }


def _line_grouped(items, tolerance=18):
    valid_items = [item for item in items if item.get("poly")]
    indexed = []
    for item in valid_items:
        poly = item["poly"]
        try:
            ys = [point[1] for point in poly]
            y_center = sum(ys) / len(ys)
        except Exception:
            y_center = 10_000_000
        indexed.append((item, y_center))
    indexed.sort(key=lambda entry: entry[1])

    lines = []
    for item, y_center in indexed:
        if not lines:
            lines.append({"y": y_center, "items": [item]})
            continue
        if abs(lines[-1]["y"] - y_center) <= tolerance:
            lines[-1]["items"].append(item)
            lines[-1]["y"] = (lines[-1]["y"] + y_center) / 2
        else:
            lines.append({"y": y_center, "items": [item]})

    for line in lines:

        def _min_x(item):
            try:
                return min(point[0] for point in item["poly"])
            except Exception:
                return 10_000_000

        line["items"].sort(key=_min_x)
    return lines


def build_markdown(items, annotated=False, low_conf_threshold=0.85):
    lines = _line_grouped(items)
    rows = []
    if lines:
        for line in lines:
            text = " ".join(part["text"].strip() for part in line["items"] if part["text"].strip())
            if not text:
                continue
            avg_score = sum(part["score"] for part in line["items"]) / len(line["items"])
            if annotated:
                prefix = "> [LOW CONF] " if avg_score < low_conf_threshold else ""
                rows.append(f"{prefix}{text}  <!-- score: {avg_score:.3f} -->")
            else:
                rows.append(text)
    else:
        for item in items:
            text = item["text"].strip()
            if not text:
                continue
            if annotated:
                prefix = "> [LOW CONF] " if item["score"] < low_conf_threshold else ""
                rows.append(f"{prefix}{text}  <!-- score: {item['score']:.3f} -->")
            else:
                rows.append(text)

    if not rows:
        return "> [NO TEXT DETECTED]" if annotated else ""

    return "\n\n".join(rows)


def _image_to_base64(image):
    ok, buf = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("Unable to encode image")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _save_temp_image(image, suffix=".png"):
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp:
        output_path = temp.name
    ok = cv2.imwrite(output_path, image)
    if not ok:
        raise ValueError("Unable to write preprocessed image")
    return output_path


def _order_quad_points(pts):
    pts = np.array(pts, dtype=np.float32)
    sums = pts.sum(axis=1)
    diffs = np.diff(pts, axis=1)

    top_left = pts[np.argmin(sums)]
    bottom_right = pts[np.argmax(sums)]
    top_right = pts[np.argmin(diffs)]
    bottom_left = pts[np.argmax(diffs)]
    return np.array([top_left, top_right, bottom_right, bottom_left], dtype=np.float32)


def _four_point_warp(image, pts):
    rect = _order_quad_points(pts)
    (top_left, top_right, bottom_right, bottom_left) = rect

    width_a = np.linalg.norm(bottom_right - bottom_left)
    width_b = np.linalg.norm(top_right - top_left)
    max_width = max(int(width_a), int(width_b))

    height_a = np.linalg.norm(top_right - bottom_right)
    height_b = np.linalg.norm(top_left - bottom_left)
    max_height = max(int(height_a), int(height_b))

    if max_width < 50 or max_height < 50:
        return image

    dst = np.array(
        [
            [0, 0],
            [max_width - 1, 0],
            [max_width - 1, max_height - 1],
            [0, max_height - 1],
        ],
        dtype=np.float32,
    )

    matrix = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, matrix, (max_width, max_height))
    return warped


def _crop_dark_sidebar(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    col_mean = gray.mean(axis=0).astype(np.float32)
    width = image.shape[1]

    profile = cv2.GaussianBlur(col_mean.reshape(1, -1), (1, 0), sigmaX=3).reshape(-1)
    threshold = max(95.0, float(np.percentile(profile, 35)))
    bright = profile > threshold
    if not np.any(bright):
        return image

    xs = np.where(bright)[0]
    x1, x2 = int(xs[0]), int(xs[-1])

    left_crop = x1
    right_crop = (width - 1) - x2
    if left_crop < int(width * 0.03) and right_crop < int(width * 0.03):
        return image

    max_side_crop = int(width * 0.22)
    if left_crop > max_side_crop or right_crop > max_side_crop:
        return image

    pad = int(width * 0.015)
    nx1 = max(0, x1 - pad)
    nx2 = min(width - 1, x2 + pad)
    if (nx2 - nx1 + 1) < int(width * 0.72):
        return image

    return image[:, nx1:nx2]


def _filter_parsed_by_min_confidence(parsed_result, min_confidence):
    parsed = dict(parsed_result or {})
    items = list(parsed.get("items") or [])

    filtered_items = []
    for item in items:
        score = float(item.get("score", 0.0) or 0.0)
        if score >= min_confidence:
            filtered_items.append(item)

    parsed["items"] = filtered_items
    parsed["rec_texts"] = [str(item.get("text", "")) for item in filtered_items]
    parsed["rec_scores"] = [float(item.get("score", 0.0) or 0.0) for item in filtered_items]

    polys = [item.get("poly") for item in filtered_items if item.get("poly") is not None]
    parsed["dt_polys"] = polys
    parsed["rec_polys"] = polys
    parsed["rec_boxes"] = polys

    empty_text_count = sum(1 for item in filtered_items if not str(item.get("text", "")).strip())
    non_empty_text_count = len(filtered_items) - empty_text_count
    avg_conf = (
        sum(float(item.get("score", 0.0) or 0.0) for item in filtered_items) / len(filtered_items)
        if filtered_items
        else 0.0
    )
    parsed["summary"] = {
        "box_count": len(filtered_items),
        "avg_confidence": avg_conf,
        "empty_text_count": empty_text_count,
        "non_empty_text_count": non_empty_text_count,
        "no_text_detected": non_empty_text_count == 0,
    }
    return parsed


def _detect_page_region(image):
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 170, 255, cv2.THRESH_BINARY)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return image

    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    for contour in contours[:5]:
        area = cv2.contourArea(contour)
        if area < (height * width * 0.15):
            continue

        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * peri, True)

        x, y, contour_w, contour_h = cv2.boundingRect(contour)
        cropped = image[y:y + contour_h, x:x + contour_w]

        if len(approx) == 4:
            return _four_point_warp(image, approx.reshape(4, 2))

        if contour_w > width * 0.35 and contour_h > height * 0.35:
            return cropped

    return image


def _trim_margins(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    inv = 255 - gray
    _, bin_img = cv2.threshold(inv, 20, 255, cv2.THRESH_BINARY)

    coords = cv2.findNonZero(bin_img)
    if coords is None:
        return image

    x, y, width, height = cv2.boundingRect(coords)
    if width < 50 or height < 50:
        return image

    pad = 8
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(image.shape[1], x + width + pad)
    y2 = min(image.shape[0], y + height + pad)
    return image[y1:y2, x1:x2]


def _enhance_gray(gray):
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    enhanced = cv2.fastNlMeansDenoising(enhanced, None, h=10, templateWindowSize=7, searchWindowSize=21)
    return enhanced


def _remove_table_lines(gray):
    bw = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 15
    )

    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 40))

    h_lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, h_kernel, iterations=1)
    v_lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, v_kernel, iterations=1)
    lines = cv2.bitwise_or(h_lines, v_lines)

    cleaned = cv2.inpaint(gray, lines, 3, cv2.INPAINT_TELEA)
    return cleaned


def _build_preprocessed_steps(input_path):
    image = cv2.imread(input_path, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Unable to read image for preprocessing")

    steps = []

    def add_step(name, img):
        steps.append(
            {
                "name": name,
                "image": img.copy(),
                "preview_base64": _image_to_base64(img),
            }
        )

    add_step("original", image)

    base = _crop_dark_sidebar(image)
    add_step("crop_sidebar", base)

    page = _detect_page_region(base)
    add_step("page_crop", page)

    page_trimmed = _trim_margins(page)
    if page_trimmed.shape[0] >= 80 and page_trimmed.shape[1] >= 80:
        page = page_trimmed
    add_step("trim_margins", page)

    gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    gray = _enhance_gray(gray)
    add_step("gray_enhanced", gray)

    var_a = cv2.resize(
        gray, None, fx=PREPROCESS_SCALE, fy=PREPROCESS_SCALE, interpolation=cv2.INTER_CUBIC
    )
    add_step("gray_upscaled", var_a)

    var_b = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 11
    )
    var_b = cv2.resize(
        var_b, None, fx=PREPROCESS_SCALE, fy=PREPROCESS_SCALE, interpolation=cv2.INTER_CUBIC
    )
    add_step("adaptive_threshold", var_b)

    line_clean = _remove_table_lines(gray)
    add_step("line_removed", line_clean)

    var_c = cv2.resize(
        line_clean, None, fx=PREPROCESS_SCALE, fy=PREPROCESS_SCALE, interpolation=cv2.INTER_CUBIC
    )
    add_step("line_removed_upscaled", var_c)

    var_d = cv2.adaptiveThreshold(
        line_clean, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 11
    )
    var_d = cv2.resize(
        var_d, None, fx=PREPROCESS_SCALE, fy=PREPROCESS_SCALE, interpolation=cv2.INTER_CUBIC
    )
    add_step("line_removed_threshold", var_d)

    return steps


def _is_pdf_upload(file):
    suffix = str(Path(file.filename or "").suffix or "").lower()
    mime_type = str(getattr(file, "mimetype", "") or "").lower()
    return suffix == ".pdf" or mime_type == "application/pdf"


def _extract_pdf_page_images(input_path, max_pages=PDF_MAX_PAGES, render_dpi=PDF_RENDER_DPI):
    global fitz
    if fitz is None:
        try:
            fitz = importlib.import_module("fitz")
        except Exception:
            fitz = None

    if fitz is None:
        raise ValueError("PDF support requires PyMuPDF. Install with: pip install pymupdf, then restart backend")

    document = fitz.open(input_path)
    try:
        page_count = int(document.page_count or 0)
        if page_count <= 0:
            raise ValueError("PDF has no pages")
        if page_count > int(max_pages):
            raise ValueError(f"PDF has too many pages ({page_count}). Maximum allowed is {max_pages}")

        scale = max(float(render_dpi), 72.0) / 72.0
        matrix = fitz.Matrix(scale, scale)
        page_images = []
        for page_index in range(page_count):
            page = document.load_page(page_index)
            pix = page.get_pixmap(matrix=matrix, alpha=False)
            image = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)

            if pix.n == 1:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            else:
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

            page_images.append(
                {
                    "page_index": page_index,
                    "page_number": page_index + 1,
                    "image": image,
                }
            )

        return page_images
    finally:
        document.close()


def _summary_from_items(items):
    safe_items = list(items or [])
    scores = []
    empty_count = 0

    for item in safe_items:
        text = str(item.get("text", "") or "")
        if text.strip():
            pass
        else:
            empty_count += 1
        try:
            scores.append(float(item.get("score", 0.0) or 0.0))
        except Exception:
            scores.append(0.0)

    non_empty = len(safe_items) - empty_count
    avg_conf = sum(scores) / len(scores) if scores else 0.0
    return {
        "box_count": len(safe_items),
        "avg_confidence": avg_conf,
        "empty_text_count": empty_count,
        "non_empty_text_count": non_empty,
        "no_text_detected": non_empty == 0,
    }


def _run_image_pipeline(
    ocr,
    input_path,
    temp_paths,
    min_confidence,
    emit_step=None,
):
    retry = {
        "attempted": False,
        "used_preprocessed_result": False,
        "triggered_by": None,
        "error": None,
        "normal_profile": "normal",
        "fallback_profile": "fallback",
        "gate": {},
    }

    pipeline_steps = []
    parsed = {
        "items": [],
        "summary": {
            "box_count": 0,
            "avg_confidence": 0.0,
            "empty_text_count": 0,
            "non_empty_text_count": 0,
            "no_text_detected": True,
        },
    }
    best_index = 0

    image = cv2.imread(input_path, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Unable to read image for OCR")

    original_step = {
        "name": "original",
        "image": image,
        "preview_base64": _image_to_base64(image),
    }
    original_result = _run_ocr_on_step(
        ocr,
        original_step,
        temp_paths,
        min_confidence=min_confidence,
        predict_params=OCR_PREDICT_PROFILES["normal"],
        predict_profile="normal",
    )
    pipeline_steps.append(original_result)
    parsed = original_result["parsed"]

    if callable(emit_step):
        emit_step(
            0,
            original_result,
            best_index,
            False,
            retry,
        )

    retry_gate = _retry_gate(original_result["parsed"])
    retry_needed = _should_retry_with_preprocess(
        original_result["parsed"],
        min_boxes=1,
        min_avg_confidence=0.65,
        min_total_chars=8,
    )
    retry["attempted"] = retry_needed
    retry["triggered_by"] = "no_or_low_quality_text" if retry_needed else None
    retry["gate"] = retry_gate

    if retry_needed:
        if callable(emit_step):
            emit_step(
                None,
                None,
                best_index,
                True,
                retry,
            )

        steps = _build_preprocessed_steps(input_path)
        if not steps:
            raise ValueError("No preprocessing steps generated")

        for step in steps[1:]:
            step_result = _run_ocr_on_step(
                ocr,
                step,
                temp_paths,
                min_confidence=min_confidence,
                predict_params=OCR_PREDICT_PROFILES["fallback"],
                predict_profile="fallback",
            )
            pipeline_steps.append(step_result)

            idx = len(pipeline_steps) - 1
            candidate = step_result["parsed"]
            if _is_retry_result_better(parsed, candidate):
                parsed = candidate
                best_index = idx

            if callable(emit_step):
                emit_step(
                    idx,
                    step_result,
                    best_index,
                    False,
                    retry,
                )

    retry["used_preprocessed_result"] = bool(best_index > 0 and retry_needed)
    return parsed, pipeline_steps, best_index, retry


def _run_ocr_on_step(ocr, step, temp_paths, min_confidence=0.0, predict_params=None, predict_profile="normal"):
    temp_path = _save_temp_image(step["image"])
    temp_paths.append(temp_path)

    step_start = time.perf_counter()
    params = dict(predict_params or {})
    try:
        results = ocr.predict(input=temp_path, **params)
    except TypeError:
        results = ocr.predict(input=temp_path)
    step_elapsed = round(time.perf_counter() - step_start, 3)
    if not results:
        parsed = {
            "items": [],
            "summary": {
                "box_count": 0,
                "avg_confidence": 0.0,
                "empty_text_count": 0,
                "non_empty_text_count": 0,
                "no_text_detected": True,
            },
        }
    else:
        parsed = _extract_results(results[0])

    parsed = _filter_parsed_by_min_confidence(parsed, float(min_confidence or 0.0))

    image_height, image_width = step["image"].shape[:2]

    return {
        "name": step["name"],
        "preview_base64": step["preview_base64"],
        "image_width": int(image_width),
        "image_height": int(image_height),
        "ocr_profile": predict_profile,
        "ocr_params": params,
        "ocr_summary": parsed.get("summary", {}),
        "markdown_clean": build_markdown(parsed.get("items", []), annotated=False),
        "markdown_annotated": build_markdown(parsed.get("items", []), annotated=True),
        "step_elapsed_seconds": step_elapsed,
        "parsed": parsed,
    }


def _result_quality(parsed_result):
    if not isinstance(parsed_result, dict):
        return {"box_count": 0, "avg_confidence": 0.0, "total_chars": 0}

    summary = parsed_result.get("summary", {}) if isinstance(parsed_result, dict) else {}
    items = list(parsed_result.get("items") or [])

    box_count = int(summary.get("box_count", len(items)) or 0)
    avg_conf = float(summary.get("avg_confidence", 0.0) or 0.0)
    total_chars = sum(len(str(item.get("text", "")).strip()) for item in items)

    return {
        "box_count": box_count,
        "avg_confidence": avg_conf,
        "total_chars": total_chars,
    }


def _should_retry_with_preprocess(parsed_result, min_boxes=5, min_avg_confidence=0.65, min_total_chars=8):
    quality = _result_quality(parsed_result)
    if quality["box_count"] < int(min_boxes):
        return True
    if quality["avg_confidence"] < float(min_avg_confidence):
        return True
    if quality["total_chars"] < int(min_total_chars):
        return True
    return False


def _is_retry_result_better(original_parsed, retry_parsed):
    original_quality = _result_quality(original_parsed)
    retry_quality = _result_quality(retry_parsed)

    original_pack = (
        int(original_quality.get("box_count", 0) or 0),
        int(original_quality.get("total_chars", 0) or 0),
        float(original_quality.get("avg_confidence", 0.0) or 0.0),
    )
    retry_pack = (
        int(retry_quality.get("box_count", 0) or 0),
        int(retry_quality.get("total_chars", 0) or 0),
        float(retry_quality.get("avg_confidence", 0.0) or 0.0),
    )
    return retry_pack > original_pack


def _retry_gate(parsed_result):
    summary = parsed_result.get("summary", {}) if isinstance(parsed_result, dict) else {}
    quality = _result_quality(parsed_result)
    return {
        "box_count": quality["box_count"],
        "avg_confidence": quality["avg_confidence"],
        "total_chars": quality["total_chars"],
        "non_empty_text_count": int(summary.get("non_empty_text_count", 0) or 0),
    }


def _sse_event(event_name, payload):
    return f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _query_gpu_status():
    configured_device = str(OCR_CONFIG.get("device", "")).lower()
    if not configured_device.startswith("gpu"):
        return {
            "available": False,
            "reason": "gpu_not_configured",
        }

    if shutil.which("nvidia-smi") is None:
        return {
            "available": False,
            "reason": "nvidia_smi_not_found",
        }

    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=1.5,
            check=False,
        )
        if completed.returncode != 0:
            return {
                "available": False,
                "reason": "nvidia_smi_error",
            }

        lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
        if not lines:
            return {
                "available": False,
                "reason": "nvidia_smi_empty",
            }

        util, mem_used, mem_total = [part.strip() for part in lines[0].split(",")[:3]]
        return {
            "available": True,
            "utilization_percent": float(util),
            "memory_used_mb": float(mem_used),
            "memory_total_mb": float(mem_total),
        }
    except Exception:
        return {
            "available": False,
            "reason": "gpu_probe_failed",
        }


def _build_response_payload(
    source_filename,
    parsed,
    pipeline_steps,
    best_index,
    retry,
    start_time,
    gpu_status,
    input_type="image",
):
    payload = dict(parsed or {})
    payload["source_filename"] = source_filename
    payload["input_type"] = input_type
    payload["elapsed_seconds"] = round(time.perf_counter() - start_time, 3)
    payload["best_step_index"] = best_index if pipeline_steps else None
    payload["best_step_name"] = pipeline_steps[best_index]["name"] if pipeline_steps else None
    payload["retry"] = retry
    payload["gpu_status"] = gpu_status
    payload["markdown_clean"] = build_markdown(payload.get("items", []), annotated=False)
    payload["markdown_annotated"] = build_markdown(payload.get("items", []), annotated=True)
    payload["pipeline_steps"] = [
        {
            "index": idx,
            "name": step["name"],
            "preview_base64": step["preview_base64"],
            "image_width": step.get("image_width"),
            "image_height": step.get("image_height"),
            "ocr_summary": step["ocr_summary"],
            "ocr_profile": step.get("ocr_profile"),
            "ocr_params": step.get("ocr_params", {}),
            "markdown_clean": step["markdown_clean"],
            "markdown_annotated": step["markdown_annotated"],
            "selected": idx == best_index,
        }
        for idx, step in enumerate(pipeline_steps)
    ]
    return payload


@app.get("/")
def index():
    return app.send_static_file("index.html")


@app.post("/api/ocr")
def api_ocr():
    file = request.files.get("file")
    if file is None or file.filename == "":
        return jsonify({"error": "No file uploaded"}), 400

    try:
        min_confidence = float(request.form.get("min_confidence", "0.5"))
    except (TypeError, ValueError):
        min_confidence = 0.5
    min_confidence = max(0.0, min(1.0, min_confidence))

    requested_language = _normalize_language(request.form.get("ocr_lang", "auto"))
    is_pdf = _is_pdf_upload(file)

    suffix = Path(file.filename).suffix or ".png"
    temp_paths = []
    start = time.perf_counter()

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp:
        file.save(temp.name)
        input_path = temp.name
        temp_paths.append(input_path)

    def generate_events():
        try:
            yield _sse_event(
                "start",
                {
                    "filename": file.filename,
                    "input_type": "pdf" if is_pdf else "image",
                    "min_confidence": min_confidence,
                    "ocr_lang": requested_language,
                    "gpu_status": _query_gpu_status(),
                    "elapsed_seconds": 0,
                },
            )

            ocr, used_language = get_ocr(requested_language)
            if is_pdf:
                page_images = _extract_pdf_page_images(input_path)
                page_payloads = []
                all_items = []
                item_index = 0

                for page_data in page_images:
                    page_index = int(page_data["page_index"])
                    page_number = int(page_data["page_number"])
                    page_total = len(page_images)

                    page_temp_path = _save_temp_image(page_data["image"])
                    temp_paths.append(page_temp_path)

                    events_buffer = []

                    def buffered_emit(step_index, step_result, best_idx, is_retry_signal, retry_state):
                        if is_retry_signal:
                            events_buffer.append(
                                _sse_event(
                                    "retry_started",
                                    {
                                        "reason": retry_state.get("triggered_by"),
                                        "gate": retry_state.get("gate", {}),
                                        "fallback_profile": "fallback",
                                        "page_index": page_index,
                                        "page_number": page_number,
                                        "page_total": page_total,
                                    },
                                )
                            )
                            return

                        events_buffer.append(
                            _sse_event(
                                "step_result",
                                {
                                    "step": {
                                        "index": step_index,
                                        "name": step_result["name"],
                                        "preview_base64": step_result["preview_base64"],
                                        "image_width": step_result.get("image_width"),
                                        "image_height": step_result.get("image_height"),
                                        "ocr_summary": step_result["ocr_summary"],
                                        "ocr_profile": step_result.get("ocr_profile"),
                                        "ocr_params": step_result.get("ocr_params", {}),
                                        "markdown_clean": step_result["markdown_clean"],
                                        "markdown_annotated": step_result["markdown_annotated"],
                                        "step_elapsed_seconds": step_result.get("step_elapsed_seconds", 0),
                                        "selected": step_index == best_idx,
                                    },
                                    "best_index": best_idx,
                                    "page_index": page_index,
                                    "page_number": page_number,
                                    "page_total": page_total,
                                    "gpu_status": _query_gpu_status(),
                                    "elapsed_seconds": round(time.perf_counter() - start, 3),
                                },
                            )
                        )

                    parsed, pipeline_steps, best_index, retry = _run_image_pipeline(
                        ocr,
                        page_temp_path,
                        temp_paths,
                        min_confidence=min_confidence,
                        emit_step=buffered_emit,
                    )

                    for event_payload in events_buffer:
                        yield event_payload

                    page_result = _build_response_payload(
                        source_filename=f"{file.filename}#page-{page_number}",
                        parsed=parsed,
                        pipeline_steps=pipeline_steps,
                        best_index=best_index,
                        retry=retry,
                        start_time=start,
                        gpu_status=_query_gpu_status(),
                        input_type="pdf_page",
                    )
                    page_result["page_index"] = page_index
                    page_result["page_number"] = page_number

                    page_items = []
                    for page_item in page_result.get("items", []):
                        merged_item = dict(page_item)
                        merged_item["index"] = item_index
                        merged_item["page_index"] = page_index
                        merged_item["page_number"] = page_number
                        page_items.append(merged_item)
                        all_items.append(merged_item)
                        item_index += 1
                    page_result["items"] = page_items
                    page_payloads.append(page_result)

                full_text = "\n\n".join(
                    (page.get("markdown_clean") or "").strip()
                    for page in page_payloads
                    if (page.get("markdown_clean") or "").strip()
                )
                final_gpu_status = _query_gpu_status()
                response_payload = {
                    "source_filename": file.filename,
                    "input_type": "pdf",
                    "elapsed_seconds": round(time.perf_counter() - start, 3),
                    "page_count": len(page_payloads),
                    "pages": page_payloads,
                    "items": all_items,
                    "summary": _summary_from_items(all_items),
                    "best_step_index": None,
                    "best_step_name": None,
                    "retry": {
                        "attempted": any(bool(page.get("retry", {}).get("attempted")) for page in page_payloads),
                        "used_preprocessed_result": any(
                            bool(page.get("retry", {}).get("used_preprocessed_result")) for page in page_payloads
                        ),
                        "triggered_by": "per_page",
                        "error": None,
                        "normal_profile": "normal",
                        "fallback_profile": "fallback",
                        "gate": {},
                    },
                    "gpu_status": final_gpu_status,
                    "markdown_clean": full_text,
                    "markdown_annotated": full_text,
                    "pipeline_steps": [],
                    "full_text": full_text,
                }
            else:
                def emit_image_step(step_index, step_result, best_idx, is_retry_signal, retry_state):
                    if is_retry_signal:
                        yield_payload = {
                            "reason": retry_state.get("triggered_by"),
                            "gate": retry_state.get("gate", {}),
                            "fallback_profile": "fallback",
                        }
                        return _sse_event("retry_started", yield_payload)

                    return _sse_event(
                        "step_result",
                        {
                            "step": {
                                "index": step_index,
                                "name": step_result["name"],
                                "preview_base64": step_result["preview_base64"],
                                "image_width": step_result.get("image_width"),
                                "image_height": step_result.get("image_height"),
                                "ocr_summary": step_result["ocr_summary"],
                                "ocr_profile": step_result.get("ocr_profile"),
                                "ocr_params": step_result.get("ocr_params", {}),
                                "markdown_clean": step_result["markdown_clean"],
                                "markdown_annotated": step_result["markdown_annotated"],
                                "step_elapsed_seconds": step_result.get("step_elapsed_seconds", 0),
                                "selected": step_index == best_idx,
                            },
                            "best_index": best_idx,
                            "gpu_status": _query_gpu_status(),
                            "elapsed_seconds": round(time.perf_counter() - start, 3),
                        },
                    )

                event_messages = []

                def buffered_emit_image(step_index, step_result, best_idx, is_retry_signal, retry_state):
                    event_messages.append(
                        emit_image_step(step_index, step_result, best_idx, is_retry_signal, retry_state)
                    )

                parsed, pipeline_steps, best_index, retry = _run_image_pipeline(
                    ocr,
                    input_path,
                    temp_paths,
                    min_confidence=min_confidence,
                    emit_step=buffered_emit_image,
                )
                for message in event_messages:
                    if message:
                        yield message

                final_gpu_status = _query_gpu_status()
                response_payload = _build_response_payload(
                    source_filename=file.filename,
                    parsed=parsed,
                    pipeline_steps=pipeline_steps,
                    best_index=best_index,
                    retry=retry,
                    start_time=start,
                    gpu_status=final_gpu_status,
                    input_type="image",
                )

            response_payload["min_confidence"] = min_confidence
            response_payload["requested_ocr_lang"] = requested_language
            response_payload["used_ocr_lang"] = used_language
            yield _sse_event(
                "final",
                {
                    "result": response_payload,
                    "gpu_status": response_payload.get("gpu_status", _query_gpu_status()),
                    "elapsed_seconds": round(time.perf_counter() - start, 3),
                },
            )
        except Exception as exc:
            yield _sse_event("error", {"error": str(exc)})
        finally:
            for temp_path in temp_paths:
                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)

    response = Response(stream_with_context(generate_events()), mimetype="text/event-stream")
    response.headers["Cache-Control"] = "no-cache"
    response.headers["X-Accel-Buffering"] = "no"
    return response


@app.post("/api/markdown")
def api_markdown():
    payload = request.get_json(silent=True) or {}
    items = payload.get("items") or []
    annotated = bool(payload.get("annotated", False))
    threshold = float(payload.get("threshold", 0.85))
    markdown = build_markdown(items, annotated=annotated, low_conf_threshold=threshold)
    return jsonify({"markdown": markdown})


@app.get("/api/gpu-status")
def api_gpu_status():
    return jsonify({"gpu_status": _query_gpu_status()})


if __name__ == "__main__":
    app.run(host=FLASK_HOST, port=FLASK_PORT, debug=FLASK_DEBUG)
