from __future__ import annotations

import atexit
from datetime import datetime
import importlib
import os
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch
import uuid

import cv2
import numpy as np
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure Ultralytics writes settings inside a disposable workspace temp dir when
# running inside restricted environments where %APPDATA% is not writable.
_CREATED_YOLO_DIR: Path | None = None
if "YOLO_CONFIG_DIR" not in os.environ:
    _CREATED_YOLO_DIR = Path(tempfile.mkdtemp(prefix=".yolo_cfg_", dir=Path(__file__).resolve().parent))
    os.environ["YOLO_CONFIG_DIR"] = str(_CREATED_YOLO_DIR)


def _cleanup_yolo_dir() -> None:
    if _CREATED_YOLO_DIR is not None and _CREATED_YOLO_DIR.exists():
        shutil.rmtree(_CREATED_YOLO_DIR, ignore_errors=True)


atexit.register(_cleanup_yolo_dir)

import config  # noqa: E402
import draw_detections  # noqa: E402
from draw_detections import (  # noqa: E402
    DetectedObject,
    DrawStyle,
    _find_label_rect,
    draw_detections_highest_confidence,
    extract_detections,
)
import line_notification  # noqa: E402
from line_notification import LineNotifier, NotificationResult  # noqa: E402
import main as pipeline_main  # noqa: E402
from main import (  # noqa: E402
    AlertTracker,
    LatestFrameRTSPReader,
    format_alert_message,
    resolve_device,
    select_alert_detections,
)


def _make_mock_results(
    rows: list[list[float]],
    names: dict[int, str] | list[str] | None = None,
    *,
    use_data: bool = True,
) -> SimpleNamespace:
    arr = np.asarray(rows, dtype=np.float32) if rows else np.empty((0, 6), dtype=np.float32)
    if use_data:
        boxes = SimpleNamespace(data=arr, __len__=lambda self: len(arr))

        class _Boxes:
            def __init__(self, data: np.ndarray) -> None:
                self.data = data

            def __len__(self) -> int:
                return int(self.data.shape[0])

        boxes = _Boxes(arr)
    else:
        class _FallbackBoxes:
            def __init__(self, data: np.ndarray) -> None:
                self.data = None
                self.xyxy = data[:, :4] if data.size else np.empty((0, 4), dtype=np.float32)
                self.conf = data[:, -2] if data.size else np.empty((0,), dtype=np.float32)
                self.cls = data[:, -1] if data.size else np.empty((0,), dtype=np.float32)
                self.id = data[:, -3] if (data.size and data.shape[1] == 7) else None

            def __len__(self) -> int:
                return int(self.xyxy.shape[0])

        boxes = _FallbackBoxes(arr)

    return SimpleNamespace(boxes=boxes, names=names)


class TestConfig(unittest.TestCase):
    def test_no_hardcoded_secrets_in_config_or_env_example(self) -> None:
        config_src = (PROJECT_ROOT / "config.py").read_text(encoding="utf-8")
        env_example = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")

        self.assertNotIn("cloudinary.config(", config_src)
        self.assertNotIn("rtsp://admin:", config_src)
        self.assertIn("your_cctv_password_here", env_example)
        self.assertIn("your_line_channel_access_token_here", env_example)
        self.assertIn("your_cloudinary_api_secret", env_example)

    def test_stdlib_env_loader_parses_quotes_comments_and_bom(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp_dir:
            env_file = Path(tmp_dir) / ".env"
            env_file.write_text(
                "\ufeff# comment\n"
                "export TEST_A='hello world'\n"
                'TEST_B="line1\\nline2" # inline comment\n'
                'TEST_D="quoted_with_comma",\n'
                "TEST_E='single_with_comma', # trailing comment\n"
                "TEST_C=plain_val   # trailing comment\n"
                "INVALID_LINE_NO_EQUALS\n",
                encoding="utf-8",
            )
            keys = ("TEST_A", "TEST_B", "TEST_C", "TEST_D", "TEST_E")
            saved = {k: os.environ.pop(k, None) for k in keys}
            try:
                loaded = config.load_env_file(env_file, override=True, use_python_dotenv=False)
                self.assertTrue(loaded)
                self.assertEqual(os.environ["TEST_A"], "hello world")
                self.assertEqual(os.environ["TEST_B"], "line1\nline2")
                self.assertEqual(os.environ["TEST_C"], "plain_val")
                self.assertEqual(os.environ["TEST_D"], "quoted_with_comma")
                self.assertEqual(os.environ["TEST_E"], "single_with_comma")

                # Verify hybrid python-dotenv + stdlib fallback when python-dotenv skips trailing commas
                for k in keys:
                    os.environ.pop(k, None)
                loaded_hybrid = config.load_env_file(env_file, override=True, use_python_dotenv=True)
                self.assertTrue(loaded_hybrid)
                self.assertEqual(os.environ["TEST_D"], "quoted_with_comma")
                self.assertEqual(os.environ["TEST_E"], "single_with_comma")
            finally:
                for k, prev in saved.items():
                    os.environ.pop(k, None)
                    if prev is not None:
                        os.environ[k] = prev

    def test_build_rtsp_url_percent_encodes_special_chars(self) -> None:
        url = config.build_rtsp_url("10.0.0.5", 554, "user@1", "p@ss:w/o#rd", "101")
        self.assertEqual(
            url,
            "rtsp://user%401:p%40ss%3Aw%2Fo%23rd@10.0.0.5:554/Streaming/Channels/101",
        )
        self.assertEqual(config.build_rtsp_url("", 554, "u", "p", "101"), "")

    def test_validate_config_with_real_dotenv(self) -> None:
        # Validates .env key completeness and bounds without logging/printing secret values.
        config.validate_config(
            require_camera=True,
            require_line=True,
            require_cloudinary=True,
        )
        self.assertIsInstance(config.MODEL_PATH, Path)
        self.assertGreaterEqual(config.SKIP_FRAMES, 1)
        self.assertGreater(config.CONF_THRESHOLD, 0.0)
        self.assertLessEqual(config.CONF_THRESHOLD, 1.0)

    def test_validate_config_reports_missing_keys_and_bad_bounds(self) -> None:
        with (
            patch.object(config, "CCTV_PASS", ""),
            patch.object(config, "CHANNEL_ACCESS_TOKEN", ""),
            patch.object(config, "CLOUDINARY_API_SECRET", ""),
        ):
            with self.assertRaises(ValueError) as ctx:
                config.validate_config()
            msg = str(ctx.exception)
            self.assertIn("CCTV_PASS", msg)
            self.assertIn("CHANNEL_ACCESS_TOKEN", msg)
            self.assertIn("api_secret", msg)

        with patch.object(config, "CONF_THRESHOLD", 1.5):
            with self.assertRaises(ValueError):
                config.validate_config(
                    require_camera=False,
                    require_line=False,
                    require_cloudinary=False,
                )

        with patch.object(config, "CCTV_PORT", 70000):
            with self.assertRaises(ValueError):
                config.validate_config(
                    require_camera=False,
                    require_line=False,
                    require_cloudinary=False,
                )

    def test_isolated_reload_without_dotenv_has_no_secret_defaults(self) -> None:
        orig_is_file = Path.is_file

        def fake_is_file(path_obj: Path) -> bool:
            if path_obj.name == ".env":
                return False
            return orig_is_file(path_obj)

        with patch.dict(os.environ, {}, clear=True):
            with patch.object(Path, "is_file", fake_is_file):
                reloaded = importlib.reload(config)
                try:
                    self.assertEqual(reloaded.CCTV_PASS, "")
                    self.assertEqual(reloaded.CHANNEL_ACCESS_TOKEN, "")
                    self.assertEqual(reloaded.USER_ID, "")
                    self.assertEqual(reloaded.CLOUDINARY_API_SECRET, "")
                    self.assertEqual(reloaded.RTSP_URL, "")
                finally:
                    pass
        importlib.reload(config)


class TestDrawDetections(unittest.TestCase):
    def test_extract_detections_6_and_7_cols_sorted_descending(self) -> None:
        names = {0: "person", 1: "Suspicious"}
        res7 = _make_mock_results(
            [
                [10, 20, 100, 200, 7.0, 0.72, 0],
                [50, 60, 180, 260, float("nan"), 0.94, 1],
                [15, 25, 90, 150, 3.0, 0.85, 99],  # unknown class id -> "99"
            ],
            names=names,
            use_data=True,
        )
        dets = extract_detections(res7)
        self.assertEqual(len(dets), 3)
        self.assertEqual(dets[0].class_name, "Suspicious")
        self.assertIsNone(dets[0].track_id)
        self.assertAlmostEqual(dets[0].confidence, 0.94, places=5)
        self.assertEqual(dets[1].class_name, "99")
        self.assertEqual(dets[1].track_id, 3)
        self.assertEqual(dets[2].class_name, "person")
        self.assertEqual(dets[2].track_id, 7)

        res6 = _make_mock_results([[1, 2, 30, 40, 0.88, 0]], names=["person"], use_data=False)
        dets6 = extract_detections(res6)
        self.assertEqual(len(dets6), 1)
        self.assertEqual(dets6[0].class_name, "person")
        self.assertIsNone(dets6[0].track_id)

        self.assertEqual(extract_detections(None), [])
        self.assertEqual(extract_detections(_make_mock_results([], names=names)), [])

        bad_res = _make_mock_results([[1, 2, 3, 4, 5]], names=names)
        with self.assertRaises(ValueError):
            extract_detections(bad_res)

    def test_offscreen_label_clamping_and_empty_frame_guards(self) -> None:
        self.assertIsNone(draw_detections_highest_confidence(None, None))
        empty = np.empty((0, 0, 3), dtype=np.uint8)
        self.assertIs(draw_detections_highest_confidence(None, empty), empty)

        rect = _find_label_rect(
            (-50, -30, 40, 20),
            label_w=120,
            label_h=24,
            frame_w=640,
            frame_h=480,
            inside_offset=3,
            placed_rects=[],
        )
        self.assertIsNotNone(rect)
        lx1, ly1, lx2, ly2 = rect
        self.assertGreaterEqual(lx1, 0)
        self.assertGreaterEqual(ly1, 0)
        self.assertLessEqual(lx2, 640)
        self.assertLessEqual(ly2, 480)

        rect_br = _find_label_rect(
            (610, 465, 700, 520),
            label_w=120,
            label_h=24,
            frame_w=640,
            frame_h=480,
            inside_offset=3,
            placed_rects=[],
        )
        self.assertIsNotNone(rect_br)
        self.assertLessEqual(rect_br[2], 640)
        self.assertLessEqual(rect_br[3], 480)

    def test_overlap_multi_candidate_placement_and_alert_colors(self) -> None:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        dets = [
            DetectedObject(0, "person", 0.95, (100, 100, 300, 300), track_id=1),
            DetectedObject(1, "Suspicious", 0.85, (100, 100, 300, 300), track_id=2),
        ]
        style = DrawStyle(
            box_color=(0, 255, 0),
            alert_box_color=(0, 0, 255),
            alert_classes=frozenset({"Suspicious"}),
        )
        out = draw_detections_highest_confidence(None, frame, style=style, inplace=False, detections=dets)
        self.assertFalse(np.any(frame))  # inplace=False did not mutate input

        # Verify both green (person label) and red (Suspicious box/label) pixels exist
        green_mask = (out[:, :, 1] > 200) & (out[:, :, 2] < 50)
        red_mask = (out[:, :, 2] > 200) & (out[:, :, 1] < 50)
        self.assertTrue(np.any(green_mask))
        self.assertTrue(np.any(red_mask))

        # Verify candidate fallback places the second label inside/below instead of dropping it
        first_rect = _find_label_rect((100, 100, 300, 300), 140, 24, 640, 480, 3, [])
        second_rect = _find_label_rect((100, 100, 300, 300), 140, 24, 640, 480, 3, [first_rect])
        self.assertIsNotNone(first_rect)
        self.assertIsNotNone(second_rect)
        self.assertNotEqual(first_rect, second_rect)

    def test_non_contiguous_frame_handled(self) -> None:
        full = np.zeros((480, 640, 3), dtype=np.uint8)
        non_contig = full[:, ::2, :]
        self.assertFalse(non_contig.flags["C_CONTIGUOUS"])
        dets = [DetectedObject(1, "rob", 0.9, (10, 50, 120, 200), track_id=5)]
        out = draw_detections_highest_confidence(None, non_contig, inplace=True, detections=dets)
        self.assertTrue(out.flags["C_CONTIGUOUS"])
        self.assertTrue(np.any(out))

    def test_draw_and_extract_microbenchmark(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        rows = [
            [40 + i * 95, 80 + (i % 3) * 140, 130 + i * 95, 250 + (i % 3) * 140, float(i + 1), 0.95 - i * 0.02, i % 3]
            for i in range(10)
        ]
        res = _make_mock_results(rows, names={0: "person", 1: "Suspicious", 2: "rob"}, use_data=True)
        iterations = 100
        start = time.perf_counter()
        for _ in range(iterations):
            dets = extract_detections(res)
            draw_detections_highest_confidence(res, frame, inplace=True, detections=dets)
        elapsed_ms = ((time.perf_counter() - start) / iterations) * 1000.0
        self.assertLess(elapsed_ms, 50.0)
        print(f"\n[BENCH] extract+draw (1280x720, 10 boxes): {elapsed_ms:.3f} ms/frame")


class TestLineNotifier(unittest.TestCase):
    def test_constructor_validation(self) -> None:
        with self.assertRaises(ValueError):
            LineNotifier("", "user")
        with self.assertRaises(ValueError):
            LineNotifier("token", "")
        with self.assertRaises(ValueError):
            LineNotifier("token", "user", connect_timeout=0)
        with self.assertRaises(ValueError):
            LineNotifier("token", "user", max_queue_size=0)

    def test_send_success_with_cloudinary_and_retry_key(self) -> None:
        mock_response = MagicMock(status_code=200, text="{}")
        mock_upload = MagicMock(
            return_value={
                "secure_url": "https://res.cloudinary.com/demo/image/upload/v123/ai-alert/img.jpg"
            }
        )

        with patch.object(line_notification.cloudinary.uploader, "upload", mock_upload):
            notifier = LineNotifier(
                channel_access_token="tok",
                user_id="usr",
                cloud_name="demo",
                api_key="key",
                api_secret="sec",
                cloudinary_folder="ai-alert",
            )
            try:
                notifier._session.post = MagicMock(return_value=mock_response)
                frame = np.full((120, 160, 3), 128, dtype=np.uint8)
                res = notifier.send("alert text", frame=frame)
            finally:
                notifier.close(wait=True)

        self.assertTrue(res.ok)
        self.assertEqual(res.status_code, 200)
        self.assertEqual(
            res.image_url,
            "https://res.cloudinary.com/demo/image/upload/v123/ai-alert/img.jpg",
        )

        mock_upload.assert_called_once()
        upload_kwargs = mock_upload.call_args.kwargs
        self.assertEqual(upload_kwargs["cloud_name"], "demo")
        self.assertEqual(upload_kwargs["resource_type"], "image")
        self.assertEqual(upload_kwargs["folder"], "ai-alert")
        self.assertIn("timeout", upload_kwargs)

        post_kwargs = notifier._session.post.call_args.kwargs
        retry_key = post_kwargs["headers"]["X-Line-Retry-Key"]
        parsed_uuid = uuid.UUID(retry_key)
        self.assertEqual(parsed_uuid.version, 4)

        messages = post_kwargs["json"]["messages"]
        self.assertEqual(len(messages), 2)
        self.assertEqual(messages[1]["type"], "image")
        self.assertIn("/image/upload/w_480,c_limit,q_auto/", messages[1]["previewImageUrl"])

    def test_cloudinary_failure_falls_back_to_text_only(self) -> None:
        mock_response = MagicMock(status_code=200, text="{}")
        with patch.object(
            line_notification.cloudinary.uploader,
            "upload",
            side_effect=RuntimeError("cloudinary timeout"),
        ):
            notifier = LineNotifier("tok", "usr", cloud_name="c", api_key="k", api_secret="s")
            try:
                notifier._session.post = MagicMock(return_value=mock_response)
                res = notifier.send("text only fallback", image_bytes=b"fakejpeg")
            finally:
                notifier.close(wait=True)

        self.assertTrue(res.ok)
        self.assertIsNone(res.image_url)
        messages = notifier._session.post.call_args.kwargs["json"]["messages"]
        self.assertEqual(messages, [{"type": "text", "text": "text only fallback"}])

    def test_invalid_secure_url_falls_back_to_text_only(self) -> None:
        mock_response = MagicMock(status_code=200, text="{}")
        with patch.object(
            line_notification.cloudinary.uploader,
            "upload",
            return_value={"secure_url": "http://insecure.example/a.jpg"},
        ):
            notifier = LineNotifier("tok", "usr", cloud_name="c", api_key="k", api_secret="s")
            try:
                notifier._session.post = MagicMock(return_value=mock_response)
                res = notifier.send("fallback", image_bytes=b"fakejpeg")
            finally:
                notifier.close(wait=True)

        self.assertTrue(res.ok)
        self.assertIsNone(res.image_url)
        messages = notifier._session.post.call_args.kwargs["json"]["messages"]
        self.assertEqual(len(messages), 1)

    def test_http_error_and_request_exception_return_failure(self) -> None:
        notifier = LineNotifier("tok", "usr")
        try:
            notifier._session.post = MagicMock(return_value=MagicMock(status_code=400, text="Bad Request"))
            res_400 = notifier.send("msg")
            self.assertFalse(res_400.ok)
            self.assertEqual(res_400.status_code, 400)
            self.assertIn("400", res_400.error or "")

            notifier._session.post = MagicMock(side_effect=requests.Timeout("timed out"))
            res_exc = notifier.send("msg")
            self.assertFalse(res_exc.ok)
            self.assertIsNone(res_exc.status_code)
            self.assertIn("timed out", res_exc.error or "")
        finally:
            notifier.close(wait=True)

    def test_non_blocking_enqueue_frame_copy_and_shutdown(self) -> None:
        results: list[tuple[str, NotificationResult]] = []
        done_event = threading.Event()
        seen_pixels: list[int] = []

        def on_res(tag: str, res: NotificationResult) -> None:
            results.append((tag, res))
            done_event.set()

        def fake_upload(buf, **kwargs):
            decoded = cv2.imdecode(np.frombuffer(buf.getvalue(), dtype=np.uint8), cv2.IMREAD_COLOR)
            seen_pixels.append(int(decoded[10, 10, 0]))
            return {"secure_url": "https://res.cloudinary.com/demo/image/upload/test.jpg"}

        with patch.object(line_notification.cloudinary.uploader, "upload", side_effect=fake_upload):
            notifier = LineNotifier(
                "tok",
                "usr",
                cloud_name="c",
                api_key="k",
                api_secret="s",
                max_queue_size=2,
                on_result=on_res,
            )
            notifier._session.post = MagicMock(return_value=MagicMock(status_code=200, text="{}"))

            frame = np.full((64, 64, 3), 200, dtype=np.uint8)
            t0 = time.perf_counter()
            ok = notifier.enqueue("alert", frame=frame, tag="Suspicious")
            enqueue_ms = (time.perf_counter() - t0) * 1000.0
            frame.fill(0)  # Mutate caller buffer immediately after enqueue

            self.assertTrue(ok)
            self.assertTrue(done_event.wait(timeout=3.0))
            notifier.close(wait=True, timeout=3.0)

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0][0], "Suspicious")
        self.assertTrue(results[0][1].ok)
        self.assertGreater(seen_pixels[0], 180)
        self.assertFalse(notifier.enqueue("after close"))
        print(f"\n[BENCH] LineNotifier.enqueue latency: {enqueue_ms:.3f} ms")

    def test_queue_full_and_close_no_wait(self) -> None:
        started = threading.Event()
        release = threading.Event()

        def slow_post(*args, **kwargs):
            started.set()
            release.wait(timeout=2.0)
            return MagicMock(status_code=200, text="{}")

        notifier = LineNotifier("tok", "usr", max_queue_size=1)
        notifier._session.post = slow_post
        try:
            self.assertTrue(notifier.enqueue("first", tag="t1"))
            self.assertTrue(started.wait(timeout=2.0))
            # Queue capacity is 1; worker popped first so second fits, third overflows
            self.assertTrue(notifier.enqueue("second", tag="t2"))
            self.assertFalse(notifier.enqueue("third", tag="t3"))
        finally:
            release.set()
            notifier.close(wait=False, timeout=2.0)

    def test_jpeg_encode_720p_microbenchmark(self) -> None:
        frame = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)
        iterations = 30
        start = time.perf_counter()
        for _ in range(iterations):
            encoded = LineNotifier._encode_jpeg(frame, 85)
            self.assertIsNotNone(encoded)
        elapsed_ms = ((time.perf_counter() - start) / iterations) * 1000.0
        print(f"\n[BENCH] JPEG encode (1280x720, q=85): {elapsed_ms:.3f} ms/frame")


class TestMainPipeline(unittest.TestCase):
    def test_alert_tracker_cooldown_inflight_and_failure_backoff(self) -> None:
        now = [100.0]
        tracker = AlertTracker(
            alert_interval=120.0,
            failure_backoff=10.0,
            clock=lambda: now[0],
        )

        # Acquire once, blocked while in-flight
        self.assertTrue(tracker.try_acquire("rob"))
        self.assertIn("rob", tracker.in_flight_alerts)
        self.assertFalse(tracker.try_acquire("rob"))

        # Failure applies short backoff (10s), NOT 120s cooldown
        tracker.on_result("rob", NotificationResult(ok=False, status_code=500, error="err"))
        self.assertNotIn("rob", tracker.in_flight_alerts)
        self.assertEqual(tracker.last_alert_time, {})
        now[0] = 105.0
        self.assertFalse(tracker.try_acquire("rob"))
        now[0] = 111.0
        self.assertTrue(tracker.try_acquire("rob"))

        # Success locks cooldown for full 120s
        tracker.on_result("rob", NotificationResult(ok=True, status_code=200))
        now[0] = 200.0
        self.assertFalse(tracker.try_acquire("rob"))
        now[0] = 232.0
        self.assertTrue(tracker.try_acquire("rob"))

        # cancel_acquire releases slot and sets failure backoff
        tracker.cancel_acquire("rob")
        self.assertNotIn("rob", tracker.in_flight_alerts)
        now[0] = 235.0
        self.assertFalse(tracker.try_acquire("rob"))

    def test_select_alert_detections_and_format_message(self) -> None:
        dets = [
            DetectedObject(0, "person", 0.99, (0, 0, 10, 10)),
            DetectedObject(1, "Suspicious", 0.75, (0, 0, 10, 10)),
            DetectedObject(1, "Suspicious", 0.92, (20, 20, 50, 50)),
            DetectedObject(2, "rob", 0.81, (30, 30, 60, 60)),
        ]
        selected = select_alert_detections(dets, frozenset({"Suspicious", "rob", "shoplifting"}))
        by_cls = {d.class_name: d for d in selected}
        self.assertEqual(set(by_cls.keys()), {"Suspicious", "rob"})
        self.assertAlmostEqual(by_cls["Suspicious"].confidence, 0.92, places=5)

        msg = format_alert_message(by_cls["rob"], datetime(2026, 12, 8, 9, 30, 0))
        self.assertIn("rob", msg)
        self.assertIn("0.81", msg)
        self.assertIn("08/12/2026 09:30:00", msg)

    def test_rtsp_reader_skip_frames_latest_only_and_reconnect(self) -> None:
        class FakeCapture:
            def __init__(self, frames: list[tuple[bool, np.ndarray | None]]) -> None:
                self._frames = list(frames)
                self.released = False
                self.grab_calls = 0
                self.retrieve_calls = 0
                self._last: np.ndarray | None = None

            def get(self, prop: int) -> float:
                if prop == cv2.CAP_PROP_FPS:
                    return 25.0
                if prop == cv2.CAP_PROP_FRAME_WIDTH:
                    return 1280.0
                if prop == cv2.CAP_PROP_FRAME_HEIGHT:
                    return 720.0
                return 0.0

            def grab(self) -> bool:
                self.grab_calls += 1
                if not self._frames:
                    return False
                ok, frame = self._frames.pop(0)
                self._last = frame
                return ok

            def retrieve(self) -> tuple[bool, np.ndarray | None]:
                self.retrieve_calls += 1
                return (self._last is not None), self._last

            def read(self) -> tuple[bool, np.ndarray | None]:
                if not self.grab():
                    return False, None
                return self.retrieve()

            def release(self) -> None:
                self.released = True

        f1 = np.full((16, 16, 3), 10, dtype=np.uint8)
        f2 = np.full((16, 16, 3), 20, dtype=np.uint8)
        f3 = np.full((16, 16, 3), 30, dtype=np.uint8)
        f4 = np.full((16, 16, 3), 40, dtype=np.uint8)

        # First capture disconnects after 4 grabs; reconnects to second capture
        cap1 = FakeCapture([(True, f1), (True, f2), (True, f3), (True, f4)])
        cap2 = FakeCapture([(True, f4), (True, f4)] * 5)
        caps = [cap1, cap2]
        factory_calls = 0

        def factory(_url: str) -> FakeCapture:
            nonlocal factory_calls
            idx = min(factory_calls, len(caps) - 1)
            factory_calls += 1
            return caps[idx]

        reader = LatestFrameRTSPReader(
            "rtsp://mock",
            skip_frames=2,
            initial_backoff=0.1,
            max_backoff=0.2,
            capture_factory=factory,
        )
        with reader:
            self.assertEqual(reader.stream_info, (1280, 720, 25.0))
            deadline = time.monotonic() + 2.0
            latest_val = 0
            last_seq = 0
            while time.monotonic() < deadline and factory_calls < 2:
                item = reader.read_latest(last_seq=last_seq, timeout=0.2)
                if item is not None:
                    last_seq, frame = item
                    latest_val = int(frame[0, 0, 0])
            self.assertGreaterEqual(factory_calls, 2)
            self.assertTrue(cap1.released)
            self.assertGreater(cap1.grab_calls, cap1.retrieve_calls)
            self.assertEqual(latest_val, 40)
        self.assertTrue(cap2.released)

    def test_resolve_device_cpu_override(self) -> None:
        dev, half = resolve_device("cpu")
        self.assertEqual(dev, "cpu")
        self.assertFalse(half)

    def test_best_pt_model_smoke_test(self) -> None:
        if not config.MODEL_PATH.is_file():
            self.skipTest(f"Model file not present: {config.MODEL_PATH}")

        t0 = time.perf_counter()
        model, device, use_half = pipeline_main.load_model(warmup=True)
        load_ms = (time.perf_counter() - t0) * 1000.0

        dummy = np.zeros((720, 1280, 3), dtype=np.uint8)
        t1 = time.perf_counter()
        results = model.track(
            source=dummy,
            tracker=config.TRACKER_CONFIG,
            persist=True,
            conf=config.CONF_THRESHOLD,
            imgsz=config.IMG_SIZE,
            device=device,
            half=use_half,
            verbose=False,
        )
        track_ms = (time.perf_counter() - t1) * 1000.0

        dets = extract_detections(results[0])
        annotated = draw_detections_highest_confidence(
            results[0],
            dummy,
            style=DrawStyle(alert_classes=config.ALERT_CLASSES),
            inplace=True,
            detections=dets,
        )
        self.assertEqual(annotated.shape, (720, 1280, 3))
        print(
            f"\n[SMOKE] best.pt load+warmup={load_ms:.1f} ms | "
            f"track(device={device}, half={use_half})={track_ms:.1f} ms"
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
