from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import io
import logging
from pathlib import Path
import queue
import textwrap
import threading
from types import TracebackType
from typing import Self
import uuid

import cloudinary.uploader
import cv2
import numpy as np
from numpy.typing import NDArray
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

logger = logging.getLogger(__name__)

DEFAULT_LINE_API_URL = "https://api.line.me/v2/bot/message/push"
_PREVIEW_TRANSFORMATION = "w_480,c_limit,q_auto"


@dataclass(frozen=True, slots=True)
class NotificationResult:
    """Outcome of a single LINE alert delivery attempt."""

    ok: bool
    status_code: int | None = None
    image_url: str | None = None
    error: str | None = None


@dataclass(frozen=True, slots=True)
class _QueuedAlert:
    message: str
    frame: NDArray[np.uint8] | None
    jpeg_quality: int
    tag: str


class LineNotifier:
    """Non-blocking LINE Messaging API notifier with Cloudinary image upload."""

    def __init__(
        self,
        channel_access_token: str,
        user_id: str,
        api_url: str = DEFAULT_LINE_API_URL,
        cloud_name: str = "",
        api_key: str = "",
        api_secret: str = "",
        *,
        connect_timeout: float = 3.0,
        read_timeout: float = 10.0,
        max_queue_size: int = 16,
        cloudinary_folder: str | None = "ai-alert",
        on_result: Callable[[str, NotificationResult], None] | None = None,
    ) -> None:
        if not channel_access_token or not channel_access_token.strip():
            raise ValueError("channel_access_token must not be empty")
        if not user_id or not user_id.strip():
            raise ValueError("user_id must not be empty")
        if not api_url or not api_url.strip():
            raise ValueError("api_url must not be empty")
        if connect_timeout <= 0 or read_timeout <= 0:
            raise ValueError("timeouts must be positive")
        if max_queue_size < 1:
            raise ValueError("max_queue_size must be at least 1")

        self._channel_access_token = channel_access_token.strip()
        self._user_id = user_id.strip()
        self._api_url = api_url.strip()
        self._cloud_name = cloud_name.strip()
        self._api_key = api_key.strip()
        self._api_secret = api_secret.strip()
        self._connect_timeout = float(connect_timeout)
        self._read_timeout = float(read_timeout)
        self._cloudinary_folder = cloudinary_folder.strip() if cloudinary_folder else None
        self._on_result = on_result

        self._session = self._build_session()
        self._queue: queue.Queue[_QueuedAlert | None] = queue.Queue(maxsize=max_queue_size)
        self._lock = threading.Lock()
        self._closed = False
        self._worker = threading.Thread(
            target=self._worker_loop,
            name="line-notifier-worker",
            daemon=True,
        )
        self._worker.start()

    @staticmethod
    def _build_session() -> requests.Session:
        session = requests.Session()
        retry = Retry(
            total=3,
            connect=3,
            read=2,
            status=3,
            backoff_factor=0.5,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=frozenset({"POST"}),
            respect_retry_after_header=True,
            raise_on_status=False,
        )
        adapter = HTTPAdapter(max_retries=retry)
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        return session

    @staticmethod
    def _encode_jpeg(frame: NDArray[np.uint8], jpeg_quality: int) -> bytes | None:
        if frame is None or frame.size == 0:
            return None
        quality = max(1, min(100, int(jpeg_quality)))
        ok, encoded = cv2.imencode(
            ".jpg",
            frame,
            [int(cv2.IMWRITE_JPEG_QUALITY), quality],
        )
        if not ok:
            logger.error("Failed to encode frame as JPEG")
            return None
        return encoded.tobytes()

    @staticmethod
    def _build_preview_url(secure_url: str) -> str:
        """Build a resized Cloudinary preview URL (<= 1 MB for LINE previewImageUrl)."""
        if "/image/upload/" in secure_url:
            return secure_url.replace(
                "/image/upload/",
                f"/image/upload/{_PREVIEW_TRANSFORMATION}/",
                1,
            )
        if "/upload/" in secure_url:
            return secure_url.replace(
                "/upload/",
                f"/upload/{_PREVIEW_TRANSFORMATION}/",
                1,
            )
        return secure_url

    def _upload_image(self, image_bytes: bytes) -> str | None:
        if not (self._cloud_name and self._api_key and self._api_secret):
            logger.warning("Cloudinary credentials missing; sending text-only LINE alert")
            return None

        upload_options: dict[str, object] = {
            "cloud_name": self._cloud_name,
            "api_key": self._api_key,
            "api_secret": self._api_secret,
            "resource_type": "image",
            "timeout": self._read_timeout,
        }
        if self._cloudinary_folder:
            upload_options["folder"] = self._cloudinary_folder

        try:
            upload_result = cloudinary.uploader.upload(
                io.BytesIO(image_bytes),
                **upload_options,
            )
        except Exception as exc:
            logger.warning(
                "Cloudinary upload failed; falling back to text-only LINE alert: %s",
                exc,
            )
            return None

        secure_url = (
            upload_result.get("secure_url")
            if isinstance(upload_result, Mapping)
            else None
        )
        if not isinstance(secure_url, str) or not secure_url.startswith("https://"):
            logger.warning(
                "Cloudinary returned invalid secure_url=%r; falling back to text-only alert",
                secure_url,
            )
            return None

        return secure_url

    def send(
        self,
        message: str,
        image_bytes: bytes | None = None,
        *,
        frame: NDArray[np.uint8] | None = None,
        jpeg_quality: int = 85,
    ) -> NotificationResult:
        """Synchronously upload optional image and push a LINE message."""
        if image_bytes is None and frame is not None and frame.size > 0:
            image_bytes = self._encode_jpeg(frame, jpeg_quality)

        messages: list[dict[str, str]] = [{"type": "text", "text": message}]
        uploaded_url: str | None = None

        if image_bytes:
            uploaded_url = self._upload_image(image_bytes)
            if uploaded_url is not None:
                messages.append(
                    {
                        "type": "image",
                        "originalContentUrl": uploaded_url,
                        "previewImageUrl": self._build_preview_url(uploaded_url),
                    }
                )

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._channel_access_token}",
            "X-Line-Retry-Key": str(uuid.uuid4()),
        }
        payload = {
            "to": self._user_id,
            "messages": messages,
        }

        try:
            response = self._session.post(
                self._api_url,
                headers=headers,
                json=payload,
                timeout=(self._connect_timeout, self._read_timeout),
            )
        except requests.RequestException as exc:
            logger.error("LINE API request failed: %s", exc)
            return NotificationResult(
                ok=False,
                status_code=None,
                image_url=uploaded_url,
                error=str(exc),
            )

        if 200 <= response.status_code < 300:
            logger.info(
                "LINE notification sent (status=%d, has_image=%s)",
                response.status_code,
                uploaded_url is not None,
            )
            return NotificationResult(
                ok=True,
                status_code=response.status_code,
                image_url=uploaded_url,
                error=None,
            )

        logger.error(
            "LINE notification rejected (status=%d): %s",
            response.status_code,
            response.text,
        )
        return NotificationResult(
            ok=False,
            status_code=response.status_code,
            image_url=uploaded_url,
            error=f"HTTP {response.status_code}: {response.text}",
        )

    def enqueue(
        self,
        message: str,
        frame: NDArray[np.uint8] | None = None,
        *,
        jpeg_quality: int = 85,
        tag: str = "",
    ) -> bool:
        """Queue an alert for background delivery without blocking the caller."""
        frame_copy = frame.copy() if (frame is not None and frame.size > 0) else None
        item = _QueuedAlert(
            message=message,
            frame=frame_copy,
            jpeg_quality=jpeg_quality,
            tag=tag,
        )
        with self._lock:
            if self._closed:
                logger.warning("Attempted to enqueue alert on closed LineNotifier")
                return False
            try:
                self._queue.put_nowait(item)
                return True
            except queue.Full:
                logger.warning(
                    "Alert queue full (maxsize=%d); dropping alert tag=%r",
                    self._queue.maxsize,
                    tag,
                )
                return False

    def _worker_loop(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    break

                image_bytes = (
                    self._encode_jpeg(item.frame, item.jpeg_quality)
                    if item.frame is not None
                    else None
                )
                result = self.send(
                    item.message,
                    image_bytes=image_bytes,
                    jpeg_quality=item.jpeg_quality,
                )
                if self._on_result is not None:
                    try:
                        self._on_result(item.tag, result)
                    except Exception:
                        logger.exception("on_result callback failed for tag=%r", item.tag)
            except Exception:
                logger.exception("Unhandled error in LINE notification worker")
            finally:
                self._queue.task_done()

    def close(self, wait: bool = True, timeout: float = 5.0) -> None:
        """Stop the background worker and close the HTTP session."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if not wait:
                while True:
                    try:
                        drained = self._queue.get_nowait()
                    except queue.Empty:
                        break
                    else:
                        self._queue.task_done()
                        if drained is None:
                            break
                try:
                    self._queue.put_nowait(None)
                except queue.Full:
                    pass

        if wait:
            try:
                self._queue.put(None, timeout=timeout)
            except queue.Full:
                logger.warning("Timed out queuing shutdown sentinel after %.1fs", timeout)

        if self._worker.is_alive():
            self._worker.join(timeout=timeout)
            if self._worker.is_alive():
                logger.warning("LINE worker thread did not exit within %.1fs", timeout)

        self._session.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()


def send_line_message(
    message: str,
    image_path: str | None = None,
) -> NotificationResult:
    """Convenience helper that sends a single LINE alert using config settings."""
    import config

    image_bytes: bytes | None = None
    if image_path:
        path = Path(image_path)
        if path.is_file():
            image_bytes = path.read_bytes()
        else:
            logger.warning("Image path does not exist: %s", image_path)

    with LineNotifier(
        channel_access_token=getattr(config, "CHANNEL_ACCESS_TOKEN", ""),
        user_id=getattr(config, "USER_ID", ""),
        api_url=getattr(config, "LINE_API_URL", DEFAULT_LINE_API_URL),
        cloud_name=getattr(config, "CLOUDINARY_CLOUD_NAME", getattr(config, "cloud_name", "")),
        api_key=getattr(config, "CLOUDINARY_API_KEY", getattr(config, "api_key", "")),
        api_secret=getattr(config, "CLOUDINARY_API_SECRET", getattr(config, "api_secret", "")),
    ) as notifier:
        return notifier.send(message, image_bytes=image_bytes)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    test_message = textwrap.dedent(
        """\
        AI SURVEILLANCE SYSTEM

        ระบบแจ้งเตือนพฤติกรรมต้องสงสัย

        สถานะ: ทดสอบระบบ
        ผลการทดสอบ: เชื่อมต่อ LINE สำเร็จ

        กรุณาตรวจสอบระบบ"""
    )
    send_line_message(test_message)
