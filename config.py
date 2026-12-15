"""
config.py — Configuration loader and validator for CCTV + YOLOv11 + LINE Alert.

Loads environment variables from `.env` (via `python-dotenv` when available,
with a stdlib parser fallback) without hardcoding secrets or triggering
import-time side effects such as global Cloudinary configuration.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from urllib.parse import quote

try:
    from dotenv import load_dotenv as _dotenv_load  # type: ignore
except ImportError:  # pragma: no cover - covered via fallback tests
    _dotenv_load = None

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_ENV_PATH = BASE_DIR / ".env"
DEFAULT_LINE_API_URL = "https://api.line.me/v2/bot/message/push"
DEFAULT_ALERT_CLASSES = ("Suspicious", "Robbery", "Shoplifting")

_TRUTHY = frozenset({"1", "true", "yes", "on"})
_FALSY = frozenset({"0", "false", "no", "off"})


_DOUBLE_QUOTE_ESCAPES = {
    "n": "\n",
    "r": "\r",
    "t": "\t",
    '"': '"',
    "\\": "\\",
}


def _parse_quoted_env_value(val: str) -> str | None:
    """Parse a single- or double-quoted .env value with optional trailing `# comment`."""
    quote_char = val[0]
    if quote_char == "'":
        end_idx = val.find("'", 1)
        if end_idx == -1:
            return None
        trailing = val[end_idx + 1:].strip()
        if trailing.startswith(","):
            trailing = trailing[1:].strip()
        if trailing and not trailing.startswith("#"):
            return None
        return val[1:end_idx]

    chars: list[str] = []
    escaped = False
    for idx in range(1, len(val)):
        ch = val[idx]
        if escaped:
            chars.append(_DOUBLE_QUOTE_ESCAPES.get(ch, "\\" + ch))
            escaped = False
        elif ch == "\\":
            escaped = True
        elif ch == '"':
            trailing = val[idx + 1:].strip()
            if trailing.startswith(","):
                trailing = trailing[1:].strip()
            if trailing and not trailing.startswith("#"):
                return None
            return "".join(chars)
        else:
            chars.append(ch)
    return None


def _parse_env_line(raw_line: str) -> tuple[str, str] | None:
    """Parse one line from a .env file into (key, value), or None if ignored."""
    line = raw_line.strip()
    if not line or line.startswith("#"):
        return None
    if line.startswith("export "):
        line = line[len("export "):].lstrip()
    if "=" not in line:
        return None

    key, raw_val = line.split("=", 1)
    key = key.strip()
    if not key:
        return None

    val = raw_val.strip()
    if len(val) >= 2 and val[0] in ("'", '"'):
        parsed_quoted = _parse_quoted_env_value(val)
        if parsed_quoted is not None:
            return key, parsed_quoted

    for idx, ch in enumerate(val):
        if ch == "#" and idx > 0 and val[idx - 1].isspace():
            val = val[:idx].rstrip()
            break

    return key, val


def _load_dotenv_stdlib(env_path: Path, *, override: bool = False) -> bool:
    """Minimal stdlib .env loader used when python-dotenv is not installed."""
    if not env_path.is_file():
        return False

    for raw_line in env_path.read_text(encoding="utf-8-sig").splitlines():
        parsed = _parse_env_line(raw_line)
        if parsed is None:
            continue
        key, value = parsed
        if override:
            os.environ[key] = value
        else:
            os.environ.setdefault(key, value)
    return True


def load_env_file(
    env_path: Path | None = None,
    *,
    override: bool = False,
    use_python_dotenv: bool = True,
) -> bool:
    """Load environment variables from `.env` using python-dotenv or stdlib fallback."""
    target = Path(env_path) if env_path is not None else DEFAULT_ENV_PATH
    if not target.is_file():
        return False
    if use_python_dotenv and _dotenv_load is not None:
        loaded = bool(_dotenv_load(dotenv_path=target, override=override))
        # Fill in any entries skipped by python-dotenv (e.g. trailing commas copied from Python dicts)
        stdlib_loaded = _load_dotenv_stdlib(target, override=False)
        return loaded or stdlib_loaded
    return _load_dotenv_stdlib(target, override=override)


def _get_str(name: str, default: str = "", *, aliases: tuple[str, ...] = ()) -> str:
    for key in (name, *aliases):
        val = os.getenv(key)
        if val is not None and val.strip() != "":
            return val.strip()
    return default


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}") from exc


def _get_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a number, got {raw!r}") from exc


def _get_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    normalized = raw.strip().lower()
    if normalized in _TRUTHY:
        return True
    if normalized in _FALSY:
        return False
    raise ValueError(f"Environment variable {name} must be a boolean, got {raw!r}")


def _get_path(name: str, default: Path) -> Path:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    candidate = Path(raw.strip())
    return candidate if candidate.is_absolute() else BASE_DIR / candidate


def _get_csv_frozenset(name: str, default: tuple[str, ...]) -> frozenset[str]:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return frozenset(default)
    items = [item.strip() for item in raw.split(",") if item.strip()]
    return frozenset(items)


def build_rtsp_url(
    ip: str,
    port: int,
    user: str,
    password: str,
    channel: str,
) -> str:
    """Construct an RTSP URL with percent-encoded credentials."""
    if not (ip and user and password and channel):
        return ""
    encoded_user = quote(user, safe="")
    encoded_password = quote(password, safe="")
    return f"rtsp://{encoded_user}:{encoded_password}@{ip}:{port}/Streaming/Channels/{channel}"


# Load .env once at import time (does not overwrite already-exported env vars)
load_env_file()

# ==============================
# CCTV / RTSP Configuration
# ==============================
CCTV_IP: str = _get_str("CCTV_IP")
CCTV_PORT: int = _get_int("CCTV_PORT", 554)
CCTV_USER: str = _get_str("CCTV_USER")
CCTV_PASS: str = _get_str("CCTV_PASS")
CCTV_CHANNEL: str = _get_str("CCTV_CHANNEL", "101")

RTSP_URL: str = build_rtsp_url(
    CCTV_IP,
    CCTV_PORT,
    CCTV_USER,
    CCTV_PASS,
    CCTV_CHANNEL,
)

# ==============================
# YOLOv11 & Tracking Configuration
# ==============================
MODEL_PATH: Path = Path(r"D:\MC Special Project\Results\exp1_yolo11s_results\weights\best.pt")
DEVICE: str = _get_str("DEVICE", "auto")
HALF_PRECISION: bool = _get_bool("HALF_PRECISION", True)
IMG_SIZE: int = _get_int("IMG_SIZE", 640)
CONF_THRESHOLD: float = _get_float("CONF_THRESHOLD", 0.70)
SKIP_FRAMES: int = max(1, _get_int("SKIP_FRAMES", 2))
TRACKER_CONFIG: str = _get_str("TRACKER_CONFIG", "bytetrack.yaml")

# ==============================
# Alerting Configuration
# ==============================
ALERT_CLASSES: frozenset[str] = _get_csv_frozenset("ALERT_CLASSES", DEFAULT_ALERT_CLASSES)
ALERT_INTERVAL: float = _get_float("ALERT_INTERVAL", 120.0)
ALERT_FAILURE_BACKOFF: float = _get_float("ALERT_FAILURE_BACKOFF", 10.0)
SEND_STARTUP_TEST: bool = _get_bool("SEND_STARTUP_TEST", True)

# ==============================
# Display & Recording Configuration
# ==============================
RESIZE_WIDTH: int = _get_int("RESIZE_WIDTH", 1280)
RESIZE_HEIGHT: int = _get_int("RESIZE_HEIGHT", 720)
SHOW_WINDOW: bool = _get_bool("SHOW_WINDOW", True)
SAVE_OUTPUT: bool = _get_bool("SAVE_OUTPUT", False)
OUTPUT_VIDEO_PATH: Path = _get_path("OUTPUT_VIDEO_PATH", BASE_DIR / "cctv_output.mp4")
WINDOW_NAME: str = _get_str("WINDOW_NAME", "CCTV - YOLOv11 + ByteTrack")

# ==============================
# LINE Messaging API Configuration
# ==============================
CHANNEL_ACCESS_TOKEN: str = _get_str("CHANNEL_ACCESS_TOKEN")
USER_ID: str = _get_str("USER_ID")
LINE_API_URL: str = _get_str("LINE_API_URL", DEFAULT_LINE_API_URL)

# ==============================
# Cloudinary Configuration
# ==============================
CLOUDINARY_CLOUD_NAME: str = _get_str("cloud_name", aliases=("CLOUDINARY_CLOUD_NAME",))
CLOUDINARY_API_KEY: str = _get_str("api_key", aliases=("CLOUDINARY_API_KEY",))
CLOUDINARY_API_SECRET: str = _get_str("api_secret", aliases=("CLOUDINARY_API_SECRET",))


def validate_config(
    *,
    require_camera: bool = True,
    require_line: bool = True,
    require_cloudinary: bool = True,
) -> None:
    """Validate required settings and numeric bounds without exposing secret values."""
    missing: list[str] = []

    if require_camera:
        for name, val in (
            ("CCTV_IP", CCTV_IP),
            ("CCTV_USER", CCTV_USER),
            ("CCTV_PASS", CCTV_PASS),
            ("CCTV_CHANNEL", CCTV_CHANNEL),
        ):
            if not val:
                missing.append(name)

    if require_line:
        for name, val in (
            ("CHANNEL_ACCESS_TOKEN", CHANNEL_ACCESS_TOKEN),
            ("USER_ID", USER_ID),
            ("LINE_API_URL", LINE_API_URL),
        ):
            if not val:
                missing.append(name)

    if require_cloudinary:
        for name, val in (
            ("cloud_name", CLOUDINARY_CLOUD_NAME),
            ("api_key", CLOUDINARY_API_KEY),
            ("api_secret", CLOUDINARY_API_SECRET),
        ):
            if not val:
                missing.append(name)

    if missing:
        raise ValueError(
            "Missing required configuration values (check .env or environment): "
            + ", ".join(missing)
        )

    if not (1 <= CCTV_PORT <= 65535):
        raise ValueError(f"CCTV_PORT must be between 1 and 65535, got {CCTV_PORT}")
    if not (0.0 < CONF_THRESHOLD <= 1.0):
        raise ValueError(f"CONF_THRESHOLD must be in (0, 1], got {CONF_THRESHOLD}")
    if IMG_SIZE <= 0:
        raise ValueError(f"IMG_SIZE must be positive, got {IMG_SIZE}")
    if SKIP_FRAMES < 1:
        raise ValueError(f"SKIP_FRAMES must be >= 1, got {SKIP_FRAMES}")
    if ALERT_INTERVAL < 0:
        raise ValueError(f"ALERT_INTERVAL must be >= 0, got {ALERT_INTERVAL}")
    if ALERT_FAILURE_BACKOFF < 0:
        raise ValueError(
            f"ALERT_FAILURE_BACKOFF must be >= 0, got {ALERT_FAILURE_BACKOFF}"
        )
    if RESIZE_WIDTH <= 0 or RESIZE_HEIGHT <= 0:
        raise ValueError(
            f"RESIZE_WIDTH and RESIZE_HEIGHT must be positive, got {RESIZE_WIDTH}x{RESIZE_HEIGHT}"
        )
