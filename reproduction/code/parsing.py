"""Robust parsing of Qwen3-VL grounding output."""
import json
import math
import re

BOX_PATTERN = re.compile(
    r'"?bbox_2d"?\s*:\s*\[\s*'
    r"(-?\d+(?:\.\d+)?)\s*,\s*"
    r"(-?\d+(?:\.\d+)?)\s*,\s*"
    r"(-?\d+(?:\.\d+)?)\s*,\s*"
    r"(-?\d+(?:\.\d+)?)\s*\]"
)
BARE_BOX_PATTERN = re.compile(
    r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*"
    r"(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]"
)
CANDIDATE_PATTERN = re.compile(r'"?candidate_id"?\s*:\s*(\d+)')
BARE_INT_PATTERN = re.compile(r"\b(\d{1,3})\b")
FENCE_PATTERN = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def _strip(text):
    return FENCE_PATTERN.sub("", (text or "")).strip()


def _first_box_values(text):
    """Extract four coordinates, preferring an explicit ``bbox_2d`` key."""
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        payload = None

    if isinstance(payload, dict):
        for key in ("bbox_2d", "bbox", "box"):
            if key in payload:
                values = payload[key]
                if isinstance(values, list) and len(values) == 1 and isinstance(values[0], list):
                    values = values[0]
                return values
    if isinstance(payload, list) and payload:
        if len(payload) == 4 and all(isinstance(v, (int, float)) for v in payload):
            return payload
        first = payload[0]
        if isinstance(first, dict):
            for key in ("bbox_2d", "bbox", "box"):
                if key in first:
                    return first[key]
        if isinstance(first, list) and len(first) == 4:
            return first

    match = BOX_PATTERN.search(text)
    if match:
        return [float(value) for value in match.groups()]
    match = BARE_BOX_PATTERN.search(text)
    if match:
        return [float(value) for value in match.groups()]
    return None


def parse_bbox_1000(text):
    """Parse a ``[0, 1000]`` integer box into a normalized ``[0, 1]`` box."""
    text = _strip(text)
    if not text:
        return None, "empty_output"
    values = _first_box_values(text)
    if not isinstance(values, (list, tuple)) or len(values) != 4:
        return None, "missing_bbox"
    try:
        values = [float(value) for value in values]
    except (TypeError, ValueError):
        return None, "non_numeric_bbox"
    if not all(math.isfinite(value) for value in values):
        return None, "non_finite_bbox"

    # Some outputs already use the normalized 0-1 range.
    scale = 1.0 if max(values) <= 1.5 and min(values) >= 0 else 1000.0
    values = [max(0.0, min(scale, value)) for value in values]
    x1, y1, x2, y2 = values
    if x1 > x2:
        x1, x2 = x2, x1
    if y1 > y2:
        y1, y2 = y2, y1
    if x1 >= x2 or y1 >= y2:
        return None, "empty_bbox"
    return [x1 / scale, y1 / scale, x2 / scale, y2 / scale], None


def parse_candidate_id(text, maximum):
    """Parse ``{"candidate_id": N}`` with 1-based validation."""
    text = _strip(text)
    if not text:
        return None, "empty_output"
    value = None
    try:
        payload = json.loads(text)
        if isinstance(payload, dict):
            value = payload.get("candidate_id", payload.get("id"))
        elif isinstance(payload, int):
            value = payload
    except json.JSONDecodeError:
        match = CANDIDATE_PATTERN.search(text)
        if match:
            value = match.group(1)
        else:
            match = BARE_INT_PATTERN.search(text)
            if match:
                value = match.group(1)
    try:
        value = int(value)
    except (TypeError, ValueError):
        return None, "missing_candidate_id"
    if value < 1 or value > maximum:
        return None, "candidate_id_out_of_range"
    return value, None


def validate_bbox(box):
    if not isinstance(box, list) or len(box) != 4:
        return False
    if not all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in box):
        return False
    if not all(math.isfinite(value) for value in box):
        return False
    x1, y1, x2, y2 = box
    return 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1


def clamp_bbox(box):
    """Best-effort repair so a nearly-valid box passes ``validate_bbox``."""
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    try:
        values = [float(value) for value in box]
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(value) for value in values):
        return None
    x1, y1, x2, y2 = [max(0.0, min(1.0, value)) for value in values]
    if x1 > x2:
        x1, x2 = x2, x1
    if y1 > y2:
        y1, y2 = y2, y1
    if x2 - x1 < 1e-4:
        center = (x1 + x2) / 2
        x1, x2 = max(0.0, center - 5e-4), min(1.0, center + 5e-4)
    if y2 - y1 < 1e-4:
        center = (y1 + y2) / 2
        y1, y2 = max(0.0, center - 5e-4), min(1.0, center + 5e-4)
    box = [round(x1, 6), round(y1, 6), round(x2, 6), round(y2, 6)]
    return box if validate_bbox(box) else None
