from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray
from ultralytics.engine.results import Results


@dataclass(frozen=True, slots=True)
class DrawStyle:
    """Visual styling configuration for detection boxes and labels."""

    box_color: tuple[int, int, int] = (0, 255, 0)
    alert_box_color: tuple[int, int, int] = (0, 0, 255)
    alert_classes: frozenset[str] = frozenset({"Suspicious", "rob", "shoplifting"})
    text_color: tuple[int, int, int] = (0, 0, 0)
    font: int = cv2.FONT_HERSHEY_SIMPLEX
    font_scale: float = 0.55
    font_thickness: int = 2
    box_thickness: int = 2
    label_pad: int = 4
    inside_offset: int = 3


@dataclass(frozen=True, slots=True)
class DetectedObject:
    """Structured detection extracted from a YOLO Results object."""

    class_id: int
    class_name: str
    confidence: float
    xyxy: tuple[int, int, int, int]
    track_id: int | None = None


def _to_numpy(tensor_or_array: object) -> np.ndarray:
    """Convert a torch Tensor or array-like object to a NumPy array."""
    if hasattr(tensor_or_array, "cpu"):
        return tensor_or_array.cpu().numpy()  # type: ignore[union-attr]
    return np.asarray(tensor_or_array)


def _resolve_class_name(names: object, class_id: int) -> str:
    """Safely look up a class name from a mapping or sequence."""
    if isinstance(names, Mapping):
        value = names.get(class_id)
        return str(value) if value is not None else str(class_id)
    if isinstance(names, Sequence) and not isinstance(names, (str, bytes)):
        if 0 <= class_id < len(names):
            return str(names[class_id])
    return str(class_id)


def extract_detections(
    result: Results,
    *,
    names: Mapping[int, str] | None = None,
) -> list[DetectedObject]:
    """Extract detections sorted by descending confidence using a single CPU transfer."""
    if result is None:
        return []

    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []

    raw_data = getattr(boxes, "data", None)
    if raw_data is not None:
        raw = _to_numpy(raw_data)
        if raw.size == 0:
            return []
        if raw.ndim == 1:
            raw = raw[None, :]
        cols = raw.shape[-1]
        if cols not in (6, 7):
            raise ValueError(f"Expected 6 or 7 box columns, got {cols}")
        xyxy_arr = raw[:, :4].astype(np.int64, copy=False)
        conf_arr = raw[:, -2]
        cls_arr = raw[:, -1].astype(np.int64, copy=False)
        track_arr = raw[:, -3] if cols == 7 else None
    else:
        xyxy_raw = _to_numpy(boxes.xyxy)
        if xyxy_raw.size == 0:
            return []
        xyxy_arr = xyxy_raw.astype(np.int64, copy=False)
        conf_arr = _to_numpy(boxes.conf)
        cls_arr = _to_numpy(boxes.cls).astype(np.int64, copy=False)
        raw_ids = getattr(boxes, "id", None)
        track_arr = _to_numpy(raw_ids) if raw_ids is not None else None

    class_names = names if names is not None else getattr(result, "names", None)
    order = np.argsort(-conf_arr, kind="stable")

    detections: list[DetectedObject] = []
    for idx in order:
        cid = int(cls_arr[idx])
        conf = float(conf_arr[idx])
        x1 = int(xyxy_arr[idx, 0])
        y1 = int(xyxy_arr[idx, 1])
        x2 = int(xyxy_arr[idx, 2])
        y2 = int(xyxy_arr[idx, 3])

        track_id: int | None = None
        if track_arr is not None:
            raw_tid = float(track_arr[idx])
            if not np.isnan(raw_tid):
                track_id = int(raw_tid)

        detections.append(
            DetectedObject(
                class_id=cid,
                class_name=_resolve_class_name(class_names, cid),
                confidence=conf,
                xyxy=(x1, y1, x2, y2),
                track_id=track_id,
            )
        )

    return detections


def _rects_overlap(
    a: tuple[int, int, int, int],
    b: tuple[int, int, int, int],
) -> bool:
    """Return True if two (x1, y1, x2, y2) rectangles overlap."""
    a_x1, a_y1, a_x2, a_y2 = a
    b_x1, b_y1, b_x2, b_y2 = b
    return a_x1 < b_x2 and a_x2 > b_x1 and a_y1 < b_y2 and a_y2 > b_y1


def _find_label_rect(
    xyxy: tuple[int, int, int, int],
    label_w: int,
    label_h: int,
    frame_w: int,
    frame_h: int,
    inside_offset: int,
    placed_rects: Sequence[tuple[int, int, int, int]],
) -> tuple[int, int, int, int] | None:
    """Pick the first non-overlapping clamped label rectangle across candidate positions."""
    x1, y1, _, y2 = xyxy
    max_x = max(0, frame_w - label_w)
    max_y = max(0, frame_h - label_h)
    lx1 = max(0, min(x1, max_x))

    candidates_y = (
        y1 - label_h,
        y1 + inside_offset,
        y2 - label_h - inside_offset,
        y2,
    )

    tried_y: set[int] = set()
    for raw_y in candidates_y:
        ly1 = max(0, min(raw_y, max_y))
        if ly1 in tried_y:
            continue
        tried_y.add(ly1)

        candidate = (lx1, ly1, lx1 + label_w, ly1 + label_h)
        if not any(_rects_overlap(candidate, placed) for placed in placed_rects):
            return candidate

    return None


def _build_label(
    class_name: str,
    confidence: float,
    track_id: int | None,
) -> str:
    """Build display text for a single detected object."""
    label = f"{class_name} {confidence:.2f}"
    if track_id is not None:
        label = f"ID:{track_id} {label}"
    return label


def _draw_label(
    frame: NDArray[np.uint8],
    label: str,
    rect: tuple[int, int, int, int],
    baseline: int,
    bg_color: tuple[int, int, int],
    style: DrawStyle,
) -> None:
    """Draw label background rectangle and text onto the frame."""
    lx1, ly1, lx2, ly2 = rect
    cv2.rectangle(frame, (lx1, ly1), (lx2, ly2), bg_color, -1)

    text_x = lx1 + style.label_pad
    text_y = ly2 - baseline - style.label_pad
    cv2.putText(
        frame,
        label,
        (text_x, text_y),
        style.font,
        style.font_scale,
        style.text_color,
        style.font_thickness,
        cv2.LINE_AA,
    )


def draw_detections_highest_confidence(
    result: Results,
    frame: NDArray[np.uint8],
    *,
    style: DrawStyle = DrawStyle(),
    inplace: bool = True,
    detections: Sequence[DetectedObject] | None = None,
) -> NDArray[np.uint8]:
    """Draw bounding boxes and non-overlapping labels in descending confidence order."""
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0 or frame.ndim < 2:
        return frame

    canvas = frame if inplace else frame.copy()
    if not canvas.flags["C_CONTIGUOUS"]:
        canvas = np.ascontiguousarray(canvas)

    dets = (
        sorted(detections, key=lambda d: d.confidence, reverse=True)
        if detections is not None
        else extract_detections(result)
    )
    if not dets:
        return canvas

    frame_h, frame_w = canvas.shape[:2]

    # Draw lowest-confidence boxes first so higher-confidence/alert borders sit on top.
    for det in reversed(dets):
        color = style.alert_box_color if det.class_name in style.alert_classes else style.box_color
        x1, y1, x2, y2 = det.xyxy
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, style.box_thickness)

    placed_label_rects: list[tuple[int, int, int, int]] = []
    for det in dets:
        label = _build_label(det.class_name, det.confidence, det.track_id)
        (text_w, text_h), baseline = cv2.getTextSize(
            label, style.font, style.font_scale, style.font_thickness
        )
        label_w = text_w + 2 * style.label_pad
        label_h = text_h + baseline + 2 * style.label_pad

        label_rect = _find_label_rect(
            det.xyxy,
            label_w,
            label_h,
            frame_w,
            frame_h,
            style.inside_offset,
            placed_label_rects,
        )
        if label_rect is None:
            continue

        placed_label_rects.append(label_rect)
        color = style.alert_box_color if det.class_name in style.alert_classes else style.box_color
        _draw_label(canvas, label, label_rect, baseline, color, style)

    return canvas
