"""
main.py — Real-time CCTV surveillance pipeline using YOLOv11, ByteTrack, and LINE alerts.

Run with: python main.py
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from datetime import datetime
from typing import Any

import cv2
import numpy as np
import torch
from numpy.typing import NDArray
from ultralytics import YOLO

import config
from draw_detections import (
    DetectedObject,
    DrawStyle,
    draw_detections_highest_confidence,
    extract_detections,
)
from line_notification import LineNotifier, NotificationResult

logger = logging.getLogger(__name__)


def configure_logging(level: int = logging.INFO) -> None:
    """Configure root logging once for CLI execution."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def resolve_device(requested: str | None = None) -> tuple[str, bool]:
    """Resolve inference device and whether FP16 half precision should be enabled."""
    req = (requested if requested is not None else config.DEVICE).strip()
    cuda_available = torch.cuda.is_available()

    if not req or req.lower() == "auto":
        device = "cuda:0" if cuda_available else "cpu"
    else:
        device = req

    use_half = bool(config.HALF_PRECISION) and "cuda" in device.lower() and cuda_available
    return device, use_half


def load_model(
    *,
    device: str | None = None,
    half: bool | None = None,
    imgsz: int | None = None,
    warmup: bool = True,
) -> tuple[YOLO, str, bool]:
    """Validate weights, load YOLOv11, run warmup inference, and return (model, device, half)."""
    logger.info("Checking model weights at: %s", config.MODEL_PATH)
    if not config.MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model file not found at: {config.MODEL_PATH}. "
            "Check MODEL_PATH in .env or config.py."
        )

    resolved_device, resolved_half = resolve_device(device)
    use_half = resolved_half if half is None else (half and "cuda" in resolved_device.lower())
    target_imgsz = imgsz if imgsz is not None else config.IMG_SIZE

    model = YOLO(str(config.MODEL_PATH), task="detect")
    logger.info(
        "Loaded model classes=%s | device=%s | half=%s | imgsz=%d",
        model.names,
        resolved_device,
        use_half,
        target_imgsz,
    )

    if warmup:
        dummy = np.zeros((target_imgsz, target_imgsz, 3), dtype=np.uint8)
        model.predict(
            source=dummy,
            imgsz=target_imgsz,
            device=resolved_device,
            quantize=16 if use_half else 32,
            verbose=False,
        )
        logger.info("Model warmup complete")

    return model, resolved_device, use_half


def connect_camera(rtsp_url: str | None = None) -> cv2.VideoCapture:
    """Open an RTSP capture using FFmpeg with minimal buffering."""
    url = rtsp_url if rtsp_url is not None else config.RTSP_URL
    if not url:
        raise ValueError("RTSP_URL is empty; check CCTV_* settings in .env.")

    logger.info(
        "Connecting to CCTV camera %s:%s (channel=%s)...",
        config.CCTV_IP,
        config.CCTV_PORT,
        config.CCTV_CHANNEL,
    )
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        cap.release()
        raise ConnectionError(
            "Failed to connect to CCTV camera. Check CCTV_IP, CCTV_PORT, "
            "CCTV_USER, CCTV_PASS, CCTV_CHANNEL, and network connectivity."
        )
    return cap


class LatestFrameRTSPReader:
    """Daemon RTSP reader that drains frames continuously and retains only the latest frame."""

    def __init__(
        self,
        rtsp_url: str,
        *,
        skip_frames: int = 1,
        initial_backoff: float = 1.0,
        max_backoff: float = 30.0,
        capture_factory: Callable[[str], cv2.VideoCapture] | None = None,
    ) -> None:
        self._rtsp_url = rtsp_url
        self._skip_frames = max(1, int(skip_frames))
        self._initial_backoff = max(0.1, float(initial_backoff))
        self._max_backoff = max(self._initial_backoff, float(max_backoff))
        self._capture_factory = capture_factory or (lambda url: connect_camera(url))

        self._stop_event = threading.Event()
        self._cond = threading.Condition()
        self._cap: cv2.VideoCapture | None = None
        self._thread: threading.Thread | None = None

        self._latest_frame: NDArray[np.uint8] | None = None
        self._frame_seq = 0
        self._stream_width = 0
        self._stream_height = 0
        self._stream_fps = 20.0

    @property
    def stream_info(self) -> tuple[int, int, float]:
        """Return (width, height, fps) reported by the initial camera connection."""
        return self._stream_width, self._stream_height, self._stream_fps

    def start(self) -> LatestFrameRTSPReader:
        """Open initial capture and start the background reader thread."""
        if self._thread is not None and self._thread.is_alive():
            return self

        self._stop_event.clear()
        cap = self._capture_factory(self._rtsp_url)
        self._cap = cap

        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self._stream_fps = raw_fps if raw_fps > 0.0 else 20.0
        self._stream_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        self._stream_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        self._thread = threading.Thread(
            target=self._reader_loop,
            name="rtsp-frame-reader",
            daemon=True,
        )
        self._thread.start()
        return self

    def _release_capture(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                logger.exception("Error releasing VideoCapture")
            finally:
                self._cap = None

    def _read_one_frame(self, cap: cv2.VideoCapture, raw_index: int) -> tuple[bool, NDArray[np.uint8] | None]:
        """Drain skipped frames with grab() and decode only retained frames."""
        if self._skip_frames <= 1:
            return cap.read()

        if not cap.grab():
            return False, None
        if raw_index % self._skip_frames != 0:
            return True, None
        return cap.retrieve()

    def _reader_loop(self) -> None:
        backoff = self._initial_backoff
        raw_index = 0

        while not self._stop_event.is_set():
            if self._cap is None:
                try:
                    self._cap = self._capture_factory(self._rtsp_url)
                    backoff = self._initial_backoff
                    raw_index = 0
                    logger.info("Reconnected to CCTV RTSP stream")
                except Exception as exc:
                    logger.warning(
                        "RTSP reconnect failed (%s); retrying in %.1fs",
                        exc,
                        backoff,
                    )
                    if self._stop_event.wait(backoff):
                        break
                    backoff = min(backoff * 2.0, self._max_backoff)
                    continue

            raw_index += 1
            ok, frame = self._read_one_frame(self._cap, raw_index)
            if not ok:
                logger.warning("Failed to read RTSP frame; reconnecting in %.1fs", backoff)
                self._release_capture()
                if self._stop_event.wait(backoff):
                    break
                backoff = min(backoff * 2.0, self._max_backoff)
                continue

            backoff = self._initial_backoff
            if frame is None or frame.size == 0:
                continue

            with self._cond:
                self._latest_frame = frame
                self._frame_seq += 1
                self._cond.notify_all()

        self._release_capture()

    def read_latest(
        self,
        last_seq: int = 0,
        *,
        timeout: float = 1.0,
    ) -> tuple[int, NDArray[np.uint8]] | None:
        """Wait up to `timeout` seconds for a frame newer than `last_seq`."""
        deadline = time.monotonic() + max(0.0, timeout)
        with self._cond:
            while self._frame_seq <= last_seq and not self._stop_event.is_set():
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return None
                self._cond.wait(timeout=remaining)

            if self._frame_seq <= last_seq or self._latest_frame is None:
                return None
            return self._frame_seq, self._latest_frame

    def stop(self, timeout: float = 3.0) -> None:
        """Signal shutdown, wake waiters, join reader thread, and release capture."""
        self._stop_event.set()
        with self._cond:
            self._cond.notify_all()

        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None

        self._release_capture()

    def __enter__(self) -> LatestFrameRTSPReader:
        return self.start()

    def __exit__(self, *_: Any) -> None:
        self.stop()


class AlertTracker:
    """Thread-safe coordinator for alert cooldowns, in-flight deduplication, and failure backoff."""

    def __init__(
        self,
        *,
        alert_interval: float = 120.0,
        failure_backoff: float = 10.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._alert_interval = max(0.0, float(alert_interval))
        self._failure_backoff = max(0.0, float(failure_backoff))
        self._clock = clock
        self._lock = threading.Lock()
        self._in_flight: set[str] = set()
        self._last_success: dict[str, float] = {}
        self._last_failure: dict[str, float] = {}

    @property
    def in_flight_alerts(self) -> frozenset[str]:
        with self._lock:
            return frozenset(self._in_flight)

    @property
    def last_alert_time(self) -> dict[str, float]:
        with self._lock:
            return dict(self._last_success)

    def try_acquire(self, class_name: str) -> bool:
        """Reserve an alert slot for `class_name` if not in-flight, cooled down, or backed off."""
        now = self._clock()
        with self._lock:
            if class_name in self._in_flight:
                return False
            last_ok = self._last_success.get(class_name)
            if last_ok is not None and (now - last_ok) < self._alert_interval:
                return False
            last_fail = self._last_failure.get(class_name)
            if last_fail is not None and (now - last_fail) < self._failure_backoff:
                return False
            self._in_flight.add(class_name)
            return True

    def cancel_acquire(self, class_name: str) -> None:
        """Release an acquired alert slot if enqueuing failed synchronously."""
        with self._lock:
            self._in_flight.discard(class_name)
            self._last_failure[class_name] = self._clock()

    def on_result(self, tag: str, result: NotificationResult) -> None:
        """Callback invoked by LineNotifier when an enqueued alert finishes sending."""
        now = self._clock()
        with self._lock:
            self._in_flight.discard(tag)
            if result.ok:
                self._last_success[tag] = now
                self._last_failure.pop(tag, None)
            else:
                self._last_failure[tag] = now

        if result.ok:
            logger.info("LINE alert delivered (tag=%s, image_url=%s)", tag, result.image_url)
        else:
            logger.warning(
                "LINE alert failed (tag=%s, status=%s, error=%s)",
                tag,
                result.status_code,
                result.error,
            )


def select_alert_detections(
    detections: list[DetectedObject],
    alert_classes: frozenset[str],
) -> list[DetectedObject]:
    """Return the highest-confidence detection per matching alert class."""
    selected: dict[str, DetectedObject] = {}
    for det in detections:
        if det.class_name not in alert_classes:
            continue
        existing = selected.get(det.class_name)
        if existing is None or det.confidence > existing.confidence:
            selected[det.class_name] = det
    return list(selected.values())


def format_alert_message(det: DetectedObject, timestamp: datetime | None = None) -> str:
    """Format the Thai LINE alert message for a suspicious detection."""
    ts = (timestamp or datetime.now()).strftime("%d/%m/%Y %H:%M:%S")
    return (
        f"ระบบตรวจพบพฤติกรรมต้องสงสัย: {det.class_name}\n"
        f"ความมั่นใจ: {det.confidence:.2f}\n"
        f"เวลา: {ts}"
    )


def _create_video_writer(fps: float) -> cv2.VideoWriter | None:
    if not config.SAVE_OUTPUT:
        return None
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    output_fps = max(1.0, fps / max(1, config.SKIP_FRAMES))
    writer = cv2.VideoWriter(
        str(config.OUTPUT_VIDEO_PATH),
        fourcc,
        output_fps,
        (config.RESIZE_WIDTH, config.RESIZE_HEIGHT),
    )
    if not writer.isOpened():
        writer.release()
        logger.warning("Unable to open VideoWriter at %s", config.OUTPUT_VIDEO_PATH)
        return None
    logger.info(
        "Recording annotated output to %s at %.2f FPS",
        config.OUTPUT_VIDEO_PATH,
        output_fps,
    )
    return writer


def main() -> None:
    configure_logging()
    config.validate_config(
        require_camera=True,
        require_line=True,
        require_cloudinary=True,
    )

    model, device, use_half = load_model()

    alert_tracker = AlertTracker(
        alert_interval=config.ALERT_INTERVAL,
        failure_backoff=config.ALERT_FAILURE_BACKOFF,
    )
    notifier = LineNotifier(
        channel_access_token=config.CHANNEL_ACCESS_TOKEN,
        user_id=config.USER_ID,
        api_url=config.LINE_API_URL,
        cloud_name=config.CLOUDINARY_CLOUD_NAME,
        api_key=config.CLOUDINARY_API_KEY,
        api_secret=config.CLOUDINARY_API_SECRET,
        on_result=alert_tracker.on_result,
    )
    reader = LatestFrameRTSPReader(
        config.RTSP_URL,
        skip_frames=config.SKIP_FRAMES,
    )

    writer: cv2.VideoWriter | None = None
    draw_style = DrawStyle(alert_classes=config.ALERT_CLASSES)

    try:
        reader.start()
        width, height, fps = reader.stream_info
        logger.info(
            "Stream connected: %dx%d @ %.1f FPS | target=%dx%d | conf=%.2f | skip=%d",
            width,
            height,
            fps,
            config.RESIZE_WIDTH,
            config.RESIZE_HEIGHT,
            config.CONF_THRESHOLD,
            config.SKIP_FRAMES,
        )

        if config.SEND_STARTUP_TEST:
            notifier.enqueue(
                "ทดสอบการเชื่อมต่อ LINE จากระบบ AI Surveillance",
                tag="startup",
            )

        writer = _create_video_writer(fps)
        if config.SHOW_WINDOW:
            logger.info("Press 'q' in the display window or Ctrl+C to stop.")

        last_seq = 0
        prev_time = time.monotonic()

        while True:
            item = reader.read_latest(last_seq=last_seq, timeout=1.0)
            if item is None:
                if config.SHOW_WINDOW and (cv2.waitKey(1) & 0xFF == ord("q")):
                    logger.info("Stop requested by user ('q')")
                    break
                continue

            last_seq, frame = item
            if frame.shape[1] != config.RESIZE_WIDTH or frame.shape[0] != config.RESIZE_HEIGHT:
                frame = cv2.resize(
                    frame,
                    (config.RESIZE_WIDTH, config.RESIZE_HEIGHT),
                    interpolation=cv2.INTER_LINEAR,
                )

            results = model.track(
                source=frame,
                tracker=config.TRACKER_CONFIG,
                persist=True,
                conf=config.CONF_THRESHOLD,
                imgsz=config.IMG_SIZE,
                device=device,
                quantize=16 if use_half else 32,
                verbose=False,
            )
            result = results[0]

            detections = extract_detections(result)
            annotated = draw_detections_highest_confidence(
                result,
                frame,
                style=draw_style,
                inplace=True,
                detections=detections,
            )

            for det in select_alert_detections(detections, config.ALERT_CLASSES):
                if not alert_tracker.try_acquire(det.class_name):
                    continue
                message = format_alert_message(det)
                if not notifier.enqueue(message, frame=annotated, tag=det.class_name):
                    alert_tracker.cancel_acquire(det.class_name)
                    logger.warning(
                        "Alert queue full; skipped notification for %s",
                        det.class_name,
                    )

            now = time.monotonic()
            elapsed = now - prev_time
            actual_fps = (1.0 / elapsed) if elapsed > 0.0 else 0.0
            prev_time = now
            cv2.putText(
                annotated,
                f"FPS: {actual_fps:.1f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2,
            )

            if writer is not None:
                writer.write(annotated)

            if config.SHOW_WINDOW:
                cv2.imshow(config.WINDOW_NAME, annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    logger.info("Stop requested by user ('q')")
                    break

    except KeyboardInterrupt:
        logger.info("Stopped by KeyboardInterrupt (Ctrl+C)")
    finally:
        reader.stop()
        if writer is not None:
            writer.release()
            logger.info("Saved video output to: %s", config.OUTPUT_VIDEO_PATH)
        notifier.close(wait=True, timeout=5.0)
        if config.SHOW_WINDOW:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
