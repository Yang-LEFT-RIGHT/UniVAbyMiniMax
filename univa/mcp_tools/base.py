import os
import re
import logging
from pathlib import Path
from pydantic import BaseModel
from typing import Optional, List, Any


class ToolResponse(BaseModel):
    success: bool
    message: Optional[str] = None
    content: Optional[Any] = None
    output_path: Optional[str|List[str]] = None

    class Config:
        extra = "allow"


_ILLEGAL_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f\[\]#]')


def safe_filename(text: str, max_length: int = 60, default: str = "output") -> str:
    """Turn a prompt-derived string into a safe file name.

    Prompts routinely contain characters that are illegal in Windows paths
    (``:`` from "[CONSISTENCY: ...]", ``?``, ``"``, ``[``/``]`` ...). Writing to
    such a path silently produces a truncated 0-byte file, so every
    prompt-derived name must go through here.
    """
    cleaned = _ILLEGAL_FILENAME_CHARS.sub("_", str(text or ""))
    cleaned = re.sub(r"\s+", "_", cleaned.strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("._ ")
    if not cleaned:
        return default
    cleaned = cleaned[:max_length].strip("._ ")
    return cleaned or default


# Track which loggers have already been configured (per-process cache)
_logger_cache: dict = {}


def setup_logger(name: str, log_dir: str, log_file: str) -> logging.Logger:
    """Create or retrieve a logger that writes to both file and stderr.

    Unlike ``logging.basicConfig`` (which only works once per process), this
    function sets up *per-logger* handlers so every MCP tool module gets its
    own log file even when loaded inside the same subprocess.

    Additionally, if a :class:`~univa.utils.session_logger.SessionLogger` is
    active (set via ``set_current_logger``), a bridging handler is added that
    forwards ``INFO`` and above messages to the unified session log.
    """
    if name in _logger_cache:
        return _logger_cache[name]

    os.makedirs(log_dir, exist_ok=True)
    log_file_path = os.path.join(log_dir, log_file)

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    # Avoid duplicate handlers if called again in the same process
    if not logger.handlers:
        fh = logging.FileHandler(log_file_path, encoding="utf-8")
        fh.setLevel(logging.INFO)
        fh.setFormatter(logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        ))
        logger.addHandler(fh)

        sh = logging.StreamHandler()
        sh.setLevel(logging.INFO)
        sh.setFormatter(logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        ))
        logger.addHandler(sh)

        # ── SessionLogger bridge ──
        try:
            from univa.utils.session_logger import get_current_logger

            class _SessionLogBridge(logging.Handler):
                """Forward log records to the active SessionLogger."""
                def emit(self, record: logging.LogRecord) -> None:
                    sess = get_current_logger()
                    if sess is None:
                        return
                    try:
                        msg = self.format(record)
                        # Prefix with the short logger name for context
                        short = record.name.split(".")[-1] if record.name else "mcp"
                        sess._write(f"[{short}] {record.levelname}: {msg}")
                    except Exception:
                        pass

            bridge = _SessionLogBridge()
            bridge.setLevel(logging.INFO)
            bridge.setFormatter(logging.Formatter(
                "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
            ))
            logger.addHandler(bridge)
        except Exception:
            pass  # SessionLogger not available — silent fallback

    _logger_cache[name] = logger
    return logger


def load_env_overrides(config_section: dict, section_name: str) -> dict:
    """Load .env file and override config values with environment variables.

    Call this after loading config.yaml so that .env values take precedence.
    The .env file is located at UniVA/.env (two levels up from mcp_tools/).
    """
    try:
        # .env is at UniVA/.env (2 dirs up from mcp_tools/base.py)
        env_path = Path(__file__).resolve().parents[2] / ".env"
        if not env_path.exists():
            return config_section

        env_vars = {}
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if "=" in line:
                    k, v = line.split("=", 1)
                    env_vars[k.strip()] = v.strip().strip('"').strip("'")

        # Override API keys
        ark_key = env_vars.get("ARK_API_KEY", "")
        if ark_key:
            config_section["ark_api"] = ark_key

        h3_key = env_vars.get("H3_API_KEY", "") or env_vars.get("MINIMAX_API_KEY", "")
        if h3_key:
            config_section["h3_api"] = h3_key

        # AutoDL relay token. One token drives both the doubao image backend and
        # (when VIDEO_PROVIDER=autodl) the H3 video calls, since they share a
        # single gateway. image_gen uses its own key field so it never picks up
        # the MiniMax platform key by accident.
        autodl_key = env_vars.get("AUTODL_API_KEY", "") or env_vars.get("IMAGE_API_KEY", "")
        if autodl_key:
            config_section["image_api"] = autodl_key
            if section_name in ("video_gen", "video_editing", "audio_gen"):
                config_section["h3_api"] = autodl_key

        for env_key, cfg_key in (
            ("IMAGE_PROVIDER", "provider"),
            ("AUTODL_IMAGE_BASE", "autodl_image_base"),
            ("DOUBAO_IMAGE_MODEL", "doubao_model"),
        ):
            value = env_vars.get(env_key, "")
            if value:
                config_section[cfg_key] = value

        llm_key = (
            env_vars.get("MINIMAX_API_KEY", "")
            or env_vars.get("H3_API_KEY", "")
            or env_vars.get("LLM_OPENAI_API_KEY", "")
        )
        if llm_key:
            config_section["minimax_api_key"] = llm_key

        # Override model paths
        if section_name == "video_editing":
            p = env_vars.get("VIDEO_EDIT_MODEL_PATH", "")
            if p: config_section["model_path"] = p

        if section_name == "video_understanding":
            p = env_vars.get("VIDEO_UNDERSTAND_MODEL_PATH", "")
            if p: config_section["model_path"] = p
            p = env_vars.get("VIDEO_RETRIEVER_MODEL_PATH", "")
            if p: config_section["retriever_model_path"] = p

        if section_name == "video_tracking":
            p = env_vars.get("VIDEO_TRACK_SA2VA_PATH", "")
            if p: config_section["sa2va_model_path"] = p
            p = env_vars.get("VIDEO_TRACK_SAM_PATH", "")
            if p: config_section["sam_model_path"] = p

    except Exception:
        pass

    return config_section


_SECRET_HINTS = ("api_key", "api", "token", "secret", "password")


def redact_config(config):
    """Return a copy of *config* with credentials masked, safe to write to logs.

    Tool modules log their resolved configuration at startup, which previously
    printed raw API keys into stdout and ``logs/mcp_tools/*.log``.
    """
    if not isinstance(config, dict):
        return config
    redacted = {}
    for key, value in config.items():
        if isinstance(value, dict):
            redacted[key] = redact_config(value)
        elif isinstance(value, str) and value and any(
            hint in str(key).lower() for hint in _SECRET_HINTS
        ):
            redacted[key] = f"***redacted(len={len(value)})***"
        else:
            redacted[key] = value
    return redacted


# ── unified output directory ──────────────────────────────────────────
_UNIVA_DIR = Path(__file__).resolve().parents[1]


def get_output_dir(*subdirs: str) -> str:
    """Return an absolute path under ``univa/results/{session_id}/``.

    * Session id is read from the environment variable ``UNIVA_SESSION_ID``
      (falls back to ``"default"`` when not set).
    * Any extra *subdirs* are joined under the session directory.
    * The directory tree is created automatically.
    """
    session_id = os.environ.get("UNIVA_SESSION_ID", "default")
    target = _UNIVA_DIR / "results" / session_id
    for s in subdirs:
        target = target / s
    os.makedirs(str(target), exist_ok=True)
    return str(target)


def _sanitize_name(name: str) -> str:
    """Sanitize a character/element name for use as a directory name."""
    return re.sub(r'[<>:"/\\|?*\s]', '_', str(name)).strip('_').lower()


def get_image_dir() -> str:
    """Return ``results/{session}/{task}/image/``."""
    return get_output_dir("image")


def get_character_dir(character_name: str) -> str:
    """Return ``results/{session}/{task}/image/char_{name}/``."""
    return get_output_dir("image", f"char_{_sanitize_name(character_name)}")


def get_element_dir(element_name: str) -> str:
    """Return ``results/{session}/{task}/image/elem_{name}/``."""
    return get_output_dir("image", f"elem_{_sanitize_name(element_name)}")


def get_story_dir() -> str:
    """Return ``results/{session}/{task}/story/``."""
    return get_output_dir("story")


def get_shot_dir(shot_id: int) -> str:
    """Return ``results/{session}/{task}/story/shot_{id:02d}/``."""
    return get_output_dir("story", f"shot_{shot_id:02d}")


def get_final_dir() -> str:
    """Return ``results/{session}/{task}/final_video/``."""
    return get_output_dir("final_video")


def file_exists_and_valid(path: str, min_bytes: int = 1) -> bool:
    """Return True if *path* exists on disk and its size >= *min_bytes*."""
    return bool(path) and os.path.isfile(path) and os.path.getsize(path) >= min_bytes