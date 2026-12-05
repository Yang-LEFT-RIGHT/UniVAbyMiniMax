"""
MiniMax (H3 + image-01) generation API wrapper.

Video generation, image generation (image-01), and TTS-related tasks are all
routed through MiniMax where possible.  Image generation previously lived on
Volcano Engine (Seedream 5.0); it now runs on MiniMax ``image-01`` so a single
MiniMax API key drives the whole pipeline.

MiniMax endpoints (base URL: https://api.minimaxi.com)
  POST /v1/image_generation                   image-01 (text-to-image / image-to-image)
  POST /v2/video_generation                   create video generation task
  GET  /v2/query/video_generation/{task_id}   query task status / result
  GET  /v2/query/video_generation             query task list (unused here)
  POST /v2/h3_context_ir                      enhance prompt (Full 2K workflow)
  POST /v2/video_regeneration                 768P -> 2K regeneration
  POST /v1/t2a_async_v2                       create async TTS (text-to-audio) task
  GET  /v1/query/t2a_async_query_v2           query TTS task status / file_id
  POST /v1/get_voice                          query available voice IDs
  POST /v1/files/upload                       upload a file (e.g. long-text input)
  GET  /v1/files/list                         list files by purpose
  GET  /v1/files/retrieve                     retrieve file metadata / download_url
  GET  /v1/files/retrieve_content             download a generated file (binary)
  POST /v1/files/delete                       delete a file

Auth: MiniMax uses ``Authorization: Bearer <API key>`` (账户管理 > 接口密钥).
H3 video and TTS endpoints are asynchronous: they return a ``task_id``; poll
the query endpoint until ``status`` becomes ``succeeded`` / ``failed`` (video)
or ``success`` / ``failed`` (TTS).
The image_generation endpoint is synchronous.
"""

import time
import logging
import os
import base64
import threading
from datetime import datetime
from typing import Any, Dict, List, Optional, Union
from urllib.parse import urlsplit

import requests

try:  # imported as ``utils.H3_api`` (the prevailing convention)
    from utils.env_utils import env_flag, env_or_dotenv
except ImportError:  # pragma: no cover - package-style import
    from .env_utils import env_flag, env_or_dotenv

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Base URL for the video endpoints (create task + query task).
#   official MiniMax : https://api.minimaxi.com
#   AutoDL relay     : https://www.autodl.art/api/v1/minimax   (VIDEO_PROVIDER=autodl)
# The relay forwards MiniMax's path structure verbatim, so only the base
# changes: POST /v2/video_generation and GET /v2/query/video_generation/{id}
# keep working as-is (verified live against the relay).
BASE_URL = env_or_dotenv("VIDEO_BASE_URL", "https://api.minimaxi.com").rstrip("/")

# Official platform base, pinned. Used by the image/TTS/file endpoints so that
# pointing the video base at AutoDL never redirects them by accident.
MM_OFFICIAL_BASE = "https://api.minimaxi.com"

# H3 currently ships a single open model.
H3_MODEL = "MiniMax-H3"

# Default polling interval (seconds) between task status queries.
POLL_INTERVAL = 5


# ============================================================
#  Low-level helpers
# ============================================================
def _auth_value(api_key: str, base: Optional[str] = None) -> str:
    """Build an ``Authorization`` value for a given host.

    MiniMax's own platform expects ``Bearer <key>``; the AutoDL relay expects the
    bare token. ``AUTODL_AUTH_STYLE=bearer`` is honoured as an escape hatch.
    """
    target = base or BASE_URL
    if "autodl.art" in target:
        style = env_or_dotenv("AUTODL_AUTH_STYLE", "raw").strip().lower()
        return api_key if style != "bearer" else f"Bearer {api_key}"
    return f"Bearer {api_key}"


def _headers(api_key: str, base: Optional[str] = None) -> Dict[str, str]:
    return {
        "Authorization": _auth_value(api_key, base),
        "Content-Type": "application/json",
    }


def _safe_json(resp: requests.Response) -> Any:
    """Return the parsed JSON body, or a synthetic error dict on parse failure."""
    try:
        return resp.json()
    except ValueError:
        return {"error": {"message": resp.text or f"HTTP {resp.status_code}"}}


_AUTH_HINT = (
    "AutoDL 令牌鉴权失败（401/1004）：令牌无效、已过期或被吊销。"
    "请到 https://autodl.art/large-model/tokens 重新创建（分组选「大模型」），"
    "更新 UniVA/.env 的 AUTODL_API_KEY 后重启。"
)


def _format_error(data: Any) -> str:
    """Extract a human-readable message from an OpenAI-style error body."""
    text = ""
    if isinstance(data, dict):
        err = data.get("error")
        if isinstance(err, dict):
            text = err.get("message") or str(err)
        elif data.get("type") == "error":
            text = str(data)
    if not text:
        text = str(data)
    lowered = text.lower()
    if "invalid authentication" in lowered or "(1004)" in text or "1004" in text[:120]:
        return _AUTH_HINT + f"（原始错误：{text}）"
    return text


def _submit_task(api_key: str, payload: Dict[str, Any],
                 path: str = "/v2/video_generation") -> (Optional[str], Optional[str]):
    """POST a create task request; return (task_id, error)."""
    url = f"{BASE_URL}{path}"
    try:
        resp = requests.post(url, json=payload, headers=_headers(api_key), timeout=60)
    except requests.RequestException as e:
        return None, f"Request failed: {e}"

    data = _safe_json(resp)
    if resp.status_code != 200:
        return None, _format_error(data)
    task_id = data.get("task_id")
    if not task_id:
        # The relay occasionally returns HTTP 200 with an error body and no
        # task_id. Previously the caller then polled task_id=None and reported
        # the useless "video task not found", hiding the real reason.
        return None, f"create task returned no task_id: {_format_error(data)}"
    return task_id, None


def _query_task(api_key: str, task_id: str) -> (Optional[Dict[str, Any]], Optional[str]):
    """GET a single task; return (task object, error)."""
    url = f"{BASE_URL}/v2/query/video_generation/{task_id}"
    try:
        resp = requests.get(url, headers=_headers(api_key), timeout=60)
    except requests.RequestException as e:
        return None, f"Request failed: {e}"

    data = _safe_json(resp)
    if resp.status_code != 200:
        return None, _format_error(data)
    return data.get("task"), None


def _default_resolution() -> str:
    """Default H3 output resolution, from ``VIDEO_RESOLUTION`` in ``.env``.

    H3 only offers 768P and 2K. 2K is billed at 0.72/s vs 0.45/s (+60%), so the
    default is 768P and callers opt in to 2K explicitly.
    """
    raw = env_or_dotenv("VIDEO_RESOLUTION", "768p").strip().lower()
    return "2K" if raw in ("2k", "1440p", "2160p", "4k") else "768P"


def _map_resolution(resolution: Optional[str]) -> str:
    """Map Seedance-style resolution labels onto H3 (768P / 2K).

    An empty/None value falls back to ``VIDEO_RESOLUTION`` (default 768P).
    """
    r = (resolution or _default_resolution()).lower()
    if r in ("4k", "2k", "2160p", "1440p"):
        return "2K"
    # 1080p / 768p / 720p / 480p / unknown -> 768P (H3 has no 1080p step)
    return "768P"


def _log_file_op(op: str, src: str = "", dst: str = "", note: str = "") -> None:
    """Record a local file write in the session log (never raises)."""
    try:
        try:
            from univa.utils.session_logger import get_current_logger
        except ImportError:
            from utils.session_logger import get_current_logger
        sess_log = get_current_logger()
        if sess_log:
            size = os.path.getsize(dst) if dst and os.path.exists(dst) else 0
            sess_log.log_file_op(op, src=src, dst=dst or "", size=size, note=note)
    except Exception:
        pass


def _download_video(video_url: str, save_path: Optional[str] = None,
                    default_dir: Optional[str] = None) -> str:
    """Download a video URL to disk; auto-name when ``save_path`` is empty."""
    if not save_path:
        time_ft = datetime.now().strftime("%m%d%H%M%S")
        url_name = video_url.split("/")[-1].split("?")[0] or "output.mp4"
        save_path = f"{time_ft}_{url_name}"
        if default_dir:
            save_path = os.path.join(default_dir, save_path)

    out_dir = os.path.dirname(save_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    resp = requests.get(video_url, stream=True, timeout=120)
    resp.raise_for_status()
    with open(save_path, "wb") as f:
        for chunk in resp.iter_content(8192):
            f.write(chunk)
    _log_file_op("video_downloaded", src=video_url, dst=save_path)
    return save_path


def _generate_video(api_key: str,
                    payload: Dict[str, Any],
                    save_path: Optional[str] = None,
                    path: str = "/v2/video_generation",
                    default_dir: Optional[str] = None,
                    return_last_frame: bool = False,
                    poll_interval: int = POLL_INTERVAL,
                    timeout: int = 3600) -> Dict[str, Any]:
    """Submit an async H3 create task, poll until done, download the result.

    Returns the same dict shape as the Seedance wrappers:
        {'success': True, 'output_path': ..., 'message': ...}
        {'success': False, 'error': ...}
    """
    task_id, err = _submit_task(api_key, payload, path=path)
    if err:
        logger.error(f"Task creation failed: {err}")
        return {"success": False, "error": err}
    logger.info(f"Task submitted successfully. Request ID: {task_id}")

    begin = time.time()
    while True:
        if time.time() - begin > timeout:
            return {"success": False, "error": f"Polling timed out after {timeout}s (task_id={task_id})"}

        task, err = _query_task(api_key, task_id)
        if err:
            return {"success": False, "error": err}

        status = (task or {}).get("status")
        if status == "succeeded":
            end = time.time()
            logger.info(f"Task completed in {end - begin:.2f} seconds.")

            content = task.get("content") or {}
            video_url = content.get("url")
            if not video_url:
                return {"success": False, "error": "No video URL found in result."}

            try:
                out_path = _download_video(video_url, save_path, default_dir)
            except Exception as e:
                return {"success": False, "error": f"Failed to download video: {e}"}

            result = {
                "success": True,
                "output_path": out_path,
                "message": "Video generated successfully.",
            }
            # H3 does not expose a last-frame URL in the query response.
            if return_last_frame:
                logger.warning("H3 API does not return a last-frame URL; return_last_frame ignored.")
            return result

        elif status == "failed":
            e = task.get("error") or {}
            msg = e.get("message") if isinstance(e, dict) else str(e)
            logger.error(f"Task failed: {msg}")
            return {"success": False, "error": f"Task failed: {msg or 'Unknown failure'}"}

        else:
            logger.info(f"Task still processing. Status: {status}")
            time.sleep(poll_interval)


# ============================================================
#  Model selection
# ============================================================
def get_seedance_model(quality_preset: str = "balanced") -> str:
    """Map a quality preset to the H3 model ID.

    H3 ships a single model (``MiniMax-H3``), so every preset resolves to the
    same ID.  Kept for drop-in compatibility with ``Seedance_api.py``.

    Args:
        quality_preset: 'draft' / 'balanced' / 'cinematic' (ignored).

    Returns:
        ``MiniMax-H3``.
    """
    return H3_MODEL


# ============================================================
#  Media preparation helpers
# ============================================================
def _relay_is_local() -> bool:
    """True when VIDEO_BASE_URL points at a relay running on this machine."""
    try:
        host = urlsplit(BASE_URL).hostname or ""
        return host in ("127.0.0.1", "localhost", "::1", "0.0.0.0")
    except Exception:
        return False


def _prepare_video_for_api(video_src: str) -> str:
    """Prepare a video source (local file / URL / mm_file) for H3 consumption.

    A local relay accepts an existing filesystem path directly (its ``load_media``
    checks ``os.path.exists``). Sending a 3–5 MB clip as base64 turns into a 4–7 MB
    JSON body, so prefer the path whenever the relay is on this machine; remote
    relays still get a data URI.
    """
    if video_src.startswith(("http://", "https://", "mm_file://", "asset://")):
        return video_src

    if os.path.exists(video_src):
        if _relay_is_local():
            return os.path.abspath(video_src)
        with open(video_src, "rb") as f:
            video_bytes = f.read()
        ext = os.path.splitext(video_src)[1].lower().lstrip(".")
        if ext not in ("mp4", "mov"):
            ext = "mp4"
        b64 = base64.b64encode(video_bytes).decode("utf-8")
        return f"data:video/{ext};base64,{b64}"

    raise FileNotFoundError(f"Video source not found or not a valid URL: {video_src}")


def _prepare_audio_for_api(audio_src: str) -> str:
    """Prepare an audio source (local file / URL / mm_file) for H3 consumption."""
    if audio_src.startswith(("http://", "https://", "mm_file://", "asset://")):
        return audio_src

    if os.path.exists(audio_src):
        with open(audio_src, "rb") as f:
            audio_bytes = f.read()
        ext = os.path.splitext(audio_src)[1].lower().lstrip(".")
        if ext not in ("mp3", "wav", "m4a", "aac", "ogg", "flac"):
            ext = "mp3"
        b64 = base64.b64encode(audio_bytes).decode("utf-8")
        return f"data:audio/{ext};base64,{b64}"

    raise FileNotFoundError(f"Audio source not found or not a valid URL: {audio_src}")


_TARGET_16_9 = (1920, 1080)


def _normalize_image_to_16_9(img_src: str) -> str:
    """Return a 16:9 JPEG data URI for a local image (blur-pad letterbox).

    H3's i2va mode forces ``ratio=adaptive`` — the output aspect ratio is
    derived from the input image — so to keep videos 16:9 by default the input
    first/last frame must itself be 16:9.  The source image is centered over a
    blurred, stretched copy of itself, so no content is cropped and no hard
    letterbox bars are introduced.
    """
    from io import BytesIO
    from PIL import Image, ImageFilter

    ext = os.path.splitext(img_src)[1].lower().lstrip(".")
    if ext in ("jpg", "jpeg"):
        mime_ext = "jpeg"
    elif ext not in ("png", "webp", "bmp", "tiff", "gif", "heic", "heif"):
        mime_ext = "png"
    else:
        mime_ext = ext

    def _raw_uri() -> str:
        with open(img_src, "rb") as f:
            raw = f.read()
        return f"data:image/{mime_ext};base64,{base64.b64encode(raw).decode('utf-8')}"

    try:
        with Image.open(img_src) as src:
            im = src.convert("RGB")
            w, h = im.size
            if w <= 0 or h <= 0:
                return _raw_uri()
            # Already (near) 16:9 — pass through unchanged (preserve format/alpha).
            if abs(w / h - 16 / 9) <= 0.01:
                return _raw_uri()

            canvas_w, canvas_h = _TARGET_16_9
            # Background: a blurred, stretched copy of the image.
            bg = im.copy().resize((canvas_w, canvas_h)).filter(ImageFilter.GaussianBlur(28))
            # Foreground: the original image contain-fit into the canvas, centered.
            scale = min(canvas_w / w, canvas_h / h)
            fw, fh = max(1, int(w * scale)), max(1, int(h * scale))
            fg = im.resize((fw, fh), Image.LANCZOS)
            bg.paste(fg, ((canvas_w - fw) // 2, (canvas_h - fh) // 2))
            buf = BytesIO()
            bg.save(buf, format="JPEG", quality=95)
            return f"data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode('utf-8')}"
    except Exception as e:
        logger.warning(f"16:9 image normalization failed for {img_src}; sending original: {e}")
        return _raw_uri()


def _prepare_image_for_api(image_src: str, normalize: bool = True) -> str:
    """Prepare an image source (local file / URL / mm_file) for H3 consumption.

    Local files are normalized to a 16:9 canvas (see
    ``_normalize_image_to_16_9``) so that H3 i2va output keeps the default
    16:9 ratio.  Remote URLs / mm_file / data URIs are passed through as-is.

    Set ``normalize=False`` when the image is a *continuity anchor* (the previous
    shot's last frame): letterboxing would shift the subject between shots and
    break the join.
    """
    if image_src.startswith(("http://", "https://", "mm_file://", "asset://")):
        return image_src

    if os.path.exists(image_src):
        if normalize:
            return _normalize_image_to_16_9(image_src)
        with open(image_src, "rb") as f:
            raw = f.read()
        ext = os.path.splitext(image_src)[1].lower().lstrip(".")
        if ext in ("jpg", "jpeg"):
            ext = "jpeg"
        elif ext not in ("png", "webp", "bmp", "tiff", "gif"):
            ext = "png"
        return f"data:image/{ext};base64,{base64.b64encode(raw).decode('utf-8')}"

    raise FileNotFoundError(f"Image source not found or not a valid URL: {image_src}")


# ============================================================
#  Video generation
# ============================================================
def text_to_video_generate(api_key: str,
                           prompt: str,
                           save_path: str,
                           model: str = H3_MODEL,
                           ratio: str = "16:9",
                           duration: int = 5,
                           generate_audio: bool = True,
                           watermark: bool = False,
                           resolution: Optional[str] = None,
                           return_last_frame: bool = False,
                           ) -> Dict[str, Any]:
    """Text-to-video via H3 (t2va).

    H3 generates audio natively, so ``generate_audio`` has no off switch here.
    """
    ratio = ratio or "16:9"
    if ratio == "adaptive":
        # t2va requires a concrete ratio (H3 rejects 'adaptive' for text-only).
        ratio = "16:9"

    content = [{"type": "text", "text": prompt}]
    payload = {
        "model": model,
        "content": content,
        "resolution": _map_resolution(resolution),
        "duration": duration,
        "ratio": ratio,
        "aigc_watermark": watermark,
    }
    return _generate_video(api_key, payload, save_path=save_path,
                           return_last_frame=return_last_frame)


def image_to_video_generate(api_key: str,
                            prompt: str,
                            image,
                            model: str = H3_MODEL,
                            ratio: str = "16:9",
                            duration: int = 5,
                            generate_audio: bool = False,
                            watermark: bool = False,
                            resolution: Optional[str] = None,
                            return_last_frame: bool = False,
                            save_path: Optional[str] = None,
                            normalize_ratio: bool = True) -> Dict[str, Any]:
    """Image-to-video via H3.

    A single image is sent as ``first_frame`` (图生视频首帧, animate from this
    frame); a list of images is sent as ``reference_image`` (多模态参考生视频).

    ``normalize_ratio=False`` sends the image untouched — used when chaining shots
    so the previous clip's last frame is used verbatim as the next first frame.
    """
    if image is None:
        image_list: List[Any] = []
    elif isinstance(image, (list, tuple)):
        image_list = [i for i in image if i]
    else:
        image_list = [image]

    content = [{"type": "text", "text": prompt}]
    role = "first_frame" if len(image_list) == 1 else "reference_image"
    for img in image_list:
        try:
            url = _prepare_image_for_api(img, normalize=normalize_ratio)
        except Exception as e:
            logger.warning(f"Skipping invalid image {img}: {e}")
            continue
        content.append({"type": "image_url", "image_url": {"url": url}, "role": role})

    payload = {
        "model": model,
        "content": content,
        "resolution": _map_resolution(resolution),
        "duration": duration,
        "ratio": ratio,
        "aigc_watermark": watermark,
    }
    return _generate_video(api_key, payload, save_path=save_path,
                           return_last_frame=return_last_frame)


def multimodal_reference_video_generate(api_key: str,
                                        prompt: str,
                                        reference_images: Optional[List[str]] = None,
                                        reference_videos: Optional[List[str]] = None,
                                        reference_audios: Optional[List[str]] = None,
                                        save_path: Optional[str] = None,
                                        model: str = H3_MODEL,
                                        ratio: str = "16:9",
                                        duration: int = 5,
                                        generate_audio: bool = False,
                                        watermark: bool = False,
                                        resolution: Optional[str] = None,
                                        return_last_frame: bool = False,
                                        first_frame_reference: Optional[str] = None,
                                        ) -> Dict[str, Any]:
    """Multimodal reference video generation via H3 (全能参考入口).

    Combines text + ``reference_image`` + ``reference_video`` +
    ``reference_audio`` roles in a single r2va call, so the video model can
    anchor on character reference sheets, the previous clip's motion/last frame,
    and an optional reference audio track simultaneously.

    ``first_frame_reference`` is sent as reference image #1 (before every other
    image) and without 16:9 letterboxing, so a prompt can designate it as the
    opening frame: H3 honours "Image 1 is the final frame of the previous shot —
    start exactly on it", which lets one call carry both character sheets and
    shot-to-shot continuity.

    Args:
        prompt: Text describing the desired shot, including the image legend.
        reference_images: Optional list of image paths/URLs → ``reference_image``.
        reference_videos: Optional list of video paths/URLs → ``reference_video``.
        reference_audios: Optional list of audio paths/URLs → ``reference_audio``.
        first_frame_reference: Optional image used as reference image #1.
    """
    content: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]

    # Continuity anchor goes FIRST so the prompt legend can call it "Image 1".
    # Sent verbatim (no 16:9 letterboxing): padding would shift the subject and
    # break the join with the previous clip.
    if first_frame_reference:
        try:
            ref_url = _prepare_image_for_api(first_frame_reference, normalize=False)
            content.append({"type": "image_url", "image_url": {"url": ref_url},
                            "role": "reference_image"})
        except Exception as e:
            logger.warning(f"Skipping continuity frame {first_frame_reference}: {e}")

    for v in (reference_videos or []):
        if not v:
            continue
        try:
            ref = _prepare_video_for_api(v)
        except Exception as e:
            logger.warning(f"Skipping invalid reference video {v}: {e}")
            continue
        content.append({"type": "video_url", "video_url": {"url": ref}, "role": "reference_video"})

    for img in (reference_images or []):
        if not img:
            continue
        try:
            url = _prepare_image_for_api(img)
        except Exception as e:
            logger.warning(f"Skipping invalid reference image {img}: {e}")
            continue
        content.append({"type": "image_url", "image_url": {"url": url}, "role": "reference_image"})

    for a in (reference_audios or []):
        if not a:
            continue
        try:
            ref = _prepare_audio_for_api(a)
        except Exception as e:
            logger.warning(f"Skipping invalid reference audio {a}: {e}")
            continue
        content.append({"type": "audio_url", "audio_url": {"url": ref}, "role": "reference_audio"})

    payload = {
        "model": model,
        "content": content,
        "resolution": _map_resolution(resolution),
        "duration": duration,
        "ratio": ratio,
        "aigc_watermark": watermark,
    }
    return _generate_video(api_key, payload, save_path=save_path,
                           return_last_frame=return_last_frame)


def frame_to_frame_video_seedance(api_key: str,
                                  prompt: str,
                                  images: List[str],
                                  save_path: Optional[str] = None,
                                  model: str = H3_MODEL,
                                  duration: int = 5,
                                  ratio: str = "16:9",
                                  generate_audio: bool = False,
                                  watermark: bool = False,
                                  return_last_frame: bool = False,
                                  reference_images: Optional[List[str]] = None,
                                  resolution: Optional[str] = None,
                                  ) -> Dict[str, Any]:
    """Frame-to-frame video via H3 (图生视频首尾帧).

    ``images[0]`` -> ``first_frame``, ``images[-1]`` -> ``last_frame``.

    Note: H3 forbids mixing ``first_frame``/``last_frame`` with ``reference_*``
    roles, so ``reference_images`` cannot be included here and is ignored.
    """
    if not images:
        return {"success": False, "error": "frame_to_frame requires at least one image."}

    content = [{"type": "text", "text": prompt}]

    try:
        content.append({
            "type": "image_url",
            "image_url": {"url": _prepare_image_for_api(images[0])},
            "role": "first_frame",
        })
        if len(images) >= 2 and images[-1] != images[0]:
            content.append({
                "type": "image_url",
                "image_url": {"url": _prepare_image_for_api(images[-1])},
                "role": "last_frame",
            })
    except Exception as e:
        return {"success": False, "error": str(e)}

    if reference_images:
        logger.warning("H3 cannot combine first/last frame with reference images; "
                       "reference_images ignored.")

    payload = {
        "model": model,
        "content": content,
        # i2va: H3 forces ratio to adaptive (determined by the input images).
        "resolution": _map_resolution(resolution),
        "duration": duration,
        "ratio": "adaptive",
        "aigc_watermark": watermark,
    }
    return _generate_video(api_key, payload, save_path=save_path,
                           return_last_frame=return_last_frame)


def seedance_video_extension(api_key: str,
                             prompt: str,
                             video_urls: List[str],
                             save_path: Optional[str] = None,
                             model: str = H3_MODEL,
                             ratio: str = "16:9",
                             duration: int = 15,
                             generate_audio: bool = False,
                             watermark: bool = False,
                             return_last_frame: bool = False,
                             resolution: Optional[str] = None,
                             ) -> Dict[str, Any]:
    """Chain 2-3 videos via H3 multimodal reference (r2va).

    H3 has no native "video extension"; the closest equivalent is passing the
    input videos as ``reference_video`` (<=3) to regenerate a continuous clip.
    """
    if len(video_urls) < 2 or len(video_urls) > 3:
        return {
            "success": False,
            "error": f"seedance_video_extension requires 2-3 videos, got {len(video_urls)}",
        }

    content = [{"type": "text", "text": prompt}]
    for v in video_urls:
        try:
            ref = _prepare_video_for_api(v)
        except Exception as e:
            logger.warning(f"Skipping invalid video {v}: {e}")
            continue
        content.append({"type": "video_url", "video_url": {"url": ref}, "role": "reference_video"})

    payload = {
        "model": model,
        "content": content,
        "resolution": _map_resolution(resolution),
        "duration": duration,
        "ratio": ratio,
        "aigc_watermark": watermark,
    }
    return _generate_video(api_key, payload, save_path=save_path,
                           return_last_frame=return_last_frame)


def seedance_video_editing(api_key: str,
                           prompt: str,
                           video_url: str,
                           aspect_ratio: str = "16:9",
                           save_path: Optional[str] = None,
                           model: str = H3_MODEL,
                           duration: int = 5,
                           generate_audio: bool = False,
                           watermark: bool = False,
                           reference_images: Optional[List[str]] = None,
                           resolution: Optional[str] = None,
                           **kwargs,
                           ) -> Dict[str, Any]:
    """Video editing via H3 multimodal reference (r2va).

    ``video_url`` -> ``reference_video``; optional ``reference_images`` ->
    ``reference_image``.
    """
    try:
        video_ref = _prepare_video_for_api(video_url)
    except FileNotFoundError as e:
        return {"success": False, "error": str(e)}

    content = [
        {"type": "text", "text": prompt},
        {"type": "video_url", "video_url": {"url": video_ref}, "role": "reference_video"},
    ]

    if reference_images:
        for img in reference_images:
            if not img:
                continue
            try:
                url = _prepare_image_for_api(img)
            except Exception as e:
                logger.warning(f"Ignoring invalid reference image {img}: {e}")
                continue
            content.append({"type": "image_url", "image_url": {"url": url}, "role": "reference_image"})

    payload = {
        "model": model,
        "content": content,
        "resolution": _map_resolution(resolution),
        "duration": duration,
        "ratio": aspect_ratio,
        "aigc_watermark": watermark,
    }
    return _generate_video(api_key, payload, save_path=save_path,
                           default_dir="results")


# ============================================================
#  Audio generation for existing videos
#  H3 has no standalone mmaudio-v2 equivalent; regenerate the video
#  with audio via reference_video (r2va generates audio natively).
# ============================================================
def generate_audio_for_video(api_key: str,
                             prompt: str,
                             video_path: str,
                             save_path: Optional[str] = None,
                             ) -> Dict[str, Any]:
    """Generate audio for an existing video.

    H3 provides no standalone video-to-audio API.  Falls back to
    ``seedance_video_editing``, which passes the video as ``reference_video``
    and regenerates it with matching audio.
    """
    logger.warning(
        "generate_audio_for_video: H3 has no direct mmaudio-v2 equivalent. "
        "Falling back to seedance_video_editing (reference_video) to regenerate "
        "the video with audio."
    )
    return seedance_video_editing(
        api_key=api_key,
        prompt=prompt,
        video_url=video_path,
        save_path=save_path,
    )


# ============================================================
#  MiniMax — image generation (image-01)
#  Image generation now runs on MiniMax image-01 (synchronous REST),
#  replacing the previous Volcano Seedream path.
# ============================================================
MM_IMAGE_URL = "https://api.minimaxi.com/v1/image_generation"
MM_IMAGE_MODEL = "image-01"

# MiniMax reports failures in ``base_resp`` with its own numeric codes. These
# are the ones seen in practice; anything else falls through to the raw
# ``status_msg``, which is always included so nothing is ever hidden.
MM_STATUS_HINTS = {
    1002: "rate limit reached - slow down or upgrade the plan",
    1004: "authentication failed - the MiniMax API key is invalid or revoked",
    1008: "account balance is insufficient - top up at https://platform.minimaxi.com",
    2013: "request rejected as invalid - usually the prompt exceeds image-01's ~1500 char limit",
}

# The public wrappers below keep their historical "return None on failure"
# contract, because callers branch on a falsy URL to skip work. That means the
# *reason* would otherwise be lost, leaving callers to guess. Stash it
# thread-locally so a caller that wants to explain the failure can ask.
try:  # shared with the AutoDL backend so callers see one error channel
    from utils.image_errors import get_last_image_error, set_last_image_error
except ImportError:  # pragma: no cover - package-style import
    from .image_errors import get_last_image_error, set_last_image_error

# Kept for backwards compatibility with the existing call sites in this module.
_set_last_image_error = set_last_image_error


def _image_provider() -> str:
    """Active image backend: ``doubao`` (AutoDL relay) or ``minimax``."""
    return env_or_dotenv("IMAGE_PROVIDER", "minimax").strip().lower()


def _uses_autodl_image() -> bool:
    return _image_provider() in ("doubao", "autodl", "seedream")


def _resolve_image_model(model: Optional[str]) -> str:
    """Map a configured model name onto the active backend's model id.

    The YAML/env still carry image-01-era names, so anything that looks like a
    MiniMax image model is swapped for the doubao default when the backend is
    the AutoDL relay.
    """
    from utils import autodl_image_api  # local import: avoids a cycle at load
    if not model or model.lower().startswith("image-01"):
        return autodl_image_api.default_model()
    return model


def _describe_minimax_error(base_resp: Dict[str, Any]) -> str:
    """Turn a MiniMax ``base_resp`` into a message that says what to do."""
    code = base_resp.get("status_code")
    status_msg = base_resp.get("status_msg") or "unknown error"
    text = f"MiniMax image-01 error {code}: {status_msg}"
    hint = MM_STATUS_HINTS.get(code)
    return f"{text} ({hint})" if hint else text

# MiniMax image-01 aspect_ratio choices (nearest-match targets for legacy sizes).
MM_ASPECT_RATIOS = {
    "1:1": 1.0,
    "16:9": 16 / 9,
    "4:3": 4 / 3,
    "3:2": 3 / 2,
    "2:3": 2 / 3,
    "3:4": 3 / 4,
    "9:16": 9 / 16,
    "21:9": 21 / 9,
}


def _map_size_to_aspect_ratio(size: Optional[str]) -> str:
    """Translate a legacy Seedream ``size`` string into a MiniMax ``aspect_ratio``.

    Seedream accepted pixel presets (``"2K"``) or explicit ``WxH`` (e.g.
    ``"2048x1152"``, ``"2304x1728"``, ``"1024*1024"``).  MiniMax image-01 uses
    ``aspect_ratio`` (``"16:9"``, ``"4:3"`` …) instead.  We map to the nearest
    supported ratio — the most robust choice, since some legacy sizes (e.g.
    2304px) exceed MiniMax's 2048px pixel cap and non-8-divisible values are
    rejected by the API.
    """
    if not size:
        return "1:1"
    s = str(size).strip().lower().replace("*", "x")
    if s in ("1k", "2k", "4k", "1024x1024", "2048x2048"):
        return "1:1"
    if "x" not in s:
        return "1:1"
    try:
        w_s, h_s = s.split("x", 1)
        w, h = int(w_s), int(h_s)
        if w <= 0 or h <= 0:
            return "1:1"
    except (ValueError, TypeError):
        return "1:1"

    ratio = w / h
    return min(MM_ASPECT_RATIOS, key=lambda k: abs(MM_ASPECT_RATIOS[k] - ratio))


def _image_to_minimax_reference(image) -> Optional[Dict[str, str]]:
    """Convert a local path or URL into a MiniMax ``subject_reference`` item.

    MiniMax image-01 accepts ``image_file`` as a public URL or a
    ``data:image/...;base64,...`` data URI for local files.
    """
    if not isinstance(image, str):
        logger.warning(f"Invalid reference image (not a path/URL), skipping: {image}")
        return None
    if image.startswith(("http://", "https://")):
        return {"type": "character", "image_file": image}
    if os.path.exists(image):
        with open(image, "rb") as f:
            raw = f.read()
        ext = os.path.splitext(image)[1].lower().lstrip(".")
        if ext in ("jpg", "jpeg"):
            ext = "jpeg"
        elif ext not in ("png", "webp", "bmp"):
            ext = "png"
        b64 = base64.b64encode(raw).decode("utf-8")
        return {"type": "character", "image_file": f"data:image/{ext};base64,{b64}"}
    logger.warning(f"Invalid image path or URL, skipping: {image}")
    return None


def _minimax_image_generate(api_key: str,
                            prompt: str,
                            aspect_ratio: str = "1:1",
                            n: int = 1,
                            response_format: str = "url",
                            subject_reference: Optional[List[Dict[str, str]]] = None,
                            prompt_optimizer: bool = False,
                            seed: Optional[int] = None,
                            ) -> Optional[Dict[str, Any]]:
    """POST MiniMax ``/v1/image_generation`` and return the parsed body, or None.

    The endpoint is synchronous: it returns image URLs/base64 directly.
    ``base_resp.status_code == 0`` means success.
    """
    # No silent truncation: image-01 rejects prompts over ~1500 chars. The
    # prompt templates are responsible for keeping the LLM's output within
    # that budget, so we only surface an explicit warning when it's exceeded.
    if len(prompt) > 1500:
        logger.warning("Image prompt is %d chars (over image-01's ~1500 limit); "
                       "no truncation applied — the prompt templates should keep "
                       "the LLM within this budget.", len(prompt))
    payload: Dict[str, Any] = {
        "model": MM_IMAGE_MODEL,
        "prompt": prompt,
        "aspect_ratio": aspect_ratio,
        "n": n,
        "response_format": response_format,
        "prompt_optimizer": prompt_optimizer,
    }
    if seed is not None:
        payload["seed"] = seed
    if subject_reference:
        payload["subject_reference"] = subject_reference

    # Clear any error left by a previous call on this thread so a stale reason
    # is never reported against a later, unrelated failure.
    _set_last_image_error(None)

    try:
        resp = requests.post(MM_IMAGE_URL, json=payload, headers=_headers(api_key), timeout=120)
    except requests.RequestException as e:
        logger.error(f"MiniMax image generation request failed: {e}")
        _set_last_image_error(f"Could not reach the MiniMax image API ({MM_IMAGE_URL}): {e}")
        return None

    if resp.status_code != 200:
        detail = _format_error(_safe_json(resp))
        logger.error(f"MiniMax image generation HTTP {resp.status_code}: {detail}")
        _set_last_image_error(
            f"MiniMax image API returned HTTP {resp.status_code}: {detail}"
        )
        return None

    data = _safe_json(resp)
    base_resp = data.get("base_resp") or {}
    if base_resp.get("status_code", 0) != 0:
        logger.error(f"MiniMax image generation returned error: {base_resp}")
        _set_last_image_error(_describe_minimax_error(base_resp))
        return None
    return data


def text_to_image_generate(api_key: str,
                           prompt: str,
                           model: str = MM_IMAGE_MODEL,
                           size: str = "2K",
                           output_format: str = "jpeg",
                           watermark: bool = False,
                           **kwargs) -> Optional[str]:
    """Text-to-image. Returns the image URL (or None).

    The backend is chosen by ``IMAGE_PROVIDER``: ``doubao`` routes through the
    AutoDL relay (doubao-seedream-5-0-flash), anything else keeps MiniMax
    image-01 on the official platform.
    """
    if _uses_autodl_image():
        from utils import autodl_image_api
        return autodl_image_api.generate(
            api_key,
            prompt,
            size=size,
            model=_resolve_image_model(model),
            n=1,
            watermark=watermark,
        )

    data = _minimax_image_generate(
        api_key,
        prompt,
        aspect_ratio=_map_size_to_aspect_ratio(size),
        n=1,
        response_format="url",
        prompt_optimizer=kwargs.get("prompt_optimizer", False),
    )
    if not data:
        return None
    urls = (data.get("data") or {}).get("image_urls") or []
    if urls:
        logger.info(f"Generated image URL: {urls[0]}")
        return urls[0]
    _set_last_image_error(
        "MiniMax image API returned HTTP 200 but no image_urls "
        "(the prompt may have been filtered)."
    )
    return None


def image_to_image_generate(api_key: str,
                            prompt: str,
                            image,
                            model: str = MM_IMAGE_MODEL,
                            size: str = "2K",
                            output_format: str = "jpeg",
                            watermark: bool = False,
                            sequential_image_generation: Optional[str] = None,
                            **kwargs) -> Optional[str]:
    """Image-to-image. Returns the image URL (or None).

    On the doubao/AutoDL backend every supplied reference is forwarded (the
    relay accepts a list under ``image``). On MiniMax image-01 only ONE
    ``subject_reference`` per request is allowed, so only the first valid
    reference is used there.
    """
    if _uses_autodl_image():
        from utils import autodl_image_api
        return autodl_image_api.generate(
            api_key,
            prompt,
            size=size,
            model=_resolve_image_model(model),
            image=image,
            n=1,
            watermark=watermark,
        )

    sources = image if isinstance(image, list) else [image]
    refs = []
    for src in sources:
        ref = _image_to_minimax_reference(src)
        if ref:
            refs.append(ref)
    if len(refs) > 1:
        logger.warning("MiniMax image-01 supports only ONE subject reference; "
                       "using the first of %d", len(refs))

    data = _minimax_image_generate(
        api_key,
        prompt,
        aspect_ratio=_map_size_to_aspect_ratio(size),
        n=1,
        response_format="url",
        subject_reference=refs[:1] or None,
    )
    if not data:
        return None
    urls = (data.get("data") or {}).get("image_urls") or []
    if urls:
        logger.info(f"Generated image URL: {urls[0]}")
        return urls[0]
    _set_last_image_error(
        "MiniMax image API returned HTTP 200 but no image_urls "
        "(the prompt may have been filtered)."
    )
    return None


def seedream5_sequential_edit(api_key: str,
                              prompt: str,
                              images: List[str],
                              max_images: int,
                              size: str = "2K",
                              output_format: str = "jpeg",
                              watermark: bool = False,
                              response_format: str = "url",
                              model: str = MM_IMAGE_MODEL,
                              sequential_image_generation: str = "auto",
                              ) -> Dict[str, Any]:
    """Generate multiple images with a consistent subject.

    On the doubao/AutoDL backend the references and ``n`` are forwarded directly.
    MiniMax image-01 has no native "sequential" mode: the closest equivalent is
    ``n`` images from a single subject reference, and only the first reference is
    used (image-01 accepts one ``subject_reference``).
    """
    if _uses_autodl_image():
        from utils import autodl_image_api
        wanted = max(1, int(max_images or 1))
        urls = autodl_image_api.generate_urls(
            api_key,
            prompt,
            size=size,
            model=_resolve_image_model(model),
            image=images,
            n=wanted,
            watermark=watermark,
        )
        # doubao-seedream ignores ``n`` (a request for 2 still returns 1), so top
        # up with further calls until the requested count is met. Without this the
        # tool silently returns fewer images than the caller asked for.
        attempts = 0
        while urls and len(urls) < wanted and attempts < wanted - 1:
            attempts += 1
            extra = autodl_image_api.generate_urls(
                api_key,
                prompt,
                size=size,
                model=_resolve_image_model(model),
                image=images,
                n=1,
                watermark=watermark,
            )
            if not extra:
                break
            urls.extend(extra)

        if not urls:
            return {"success": False,
                    "error": get_last_image_error() or "AutoDL image generation failed."}
        if len(urls) < wanted:
            logger.warning("Requested %d images but only %d were generated.",
                           wanted, len(urls))
        logger.info(f"Generated {len(urls)} images.")
        return {
            "success": True,
            "output_urls": urls,
            "message": f"Generated {len(urls)} images successfully.",
        }

    refs = []
    for img in images or []:
        ref = _image_to_minimax_reference(img)
        if ref:
            refs.append(ref)
    if len(refs) > 1:
        logger.warning("MiniMax image-01 supports only ONE subject reference; "
                       "using the first of %d", len(refs))

    data = _minimax_image_generate(
        api_key,
        prompt,
        aspect_ratio=_map_size_to_aspect_ratio(size),
        n=max(1, max_images),
        response_format="url",
        subject_reference=refs[:1] or None,
    )
    if not data:
        return {"success": False,
                "error": get_last_image_error() or "MiniMax image generation failed."}

    urls = (data.get("data") or {}).get("image_urls") or []
    if not urls:
        return {"success": False, "error": "No image URLs returned."}

    logger.info(f"Generated {len(urls)} images.")
    return {
        "success": True,
        "output_urls": urls,
        "message": f"Generated {len(urls)} images successfully.",
    }


def seedream5_edit(api_key: str,
                   prompt: str,
                   images: Union[str, List[str]],
                   size: str = "1024*1024",
                   enable_base64_output: bool = False,
                   enable_sync_mode: bool = False,
                   save_path: Optional[str] = None,
                   ) -> Dict[str, Any]:
    """Single-image edit. Backend selected by ``IMAGE_PROVIDER``."""
    if _uses_autodl_image():
        from utils import autodl_image_api
        url = autodl_image_api.generate(
            api_key,
            prompt,
            size=size,
            model=_resolve_image_model(None),
            image=images,
            n=1,
            watermark=watermark,
        )
        if not url:
            return {"success": False,
                    "error": get_last_image_error() or "AutoDL image editing failed."}
        return {
            "success": True,
            "output_path": url,
            "message": "Image editing completed successfully.",
        }

    sources = [images] if isinstance(images, str) else list(images)
    refs = []
    for img in sources:
        ref = _image_to_minimax_reference(img)
        if ref:
            refs.append(ref)
    if len(refs) > 1:
        logger.warning("MiniMax image-01 supports only ONE subject reference; "
                       "using the first of %d", len(refs))

    data = _minimax_image_generate(
        api_key,
        prompt,
        aspect_ratio=_map_size_to_aspect_ratio(size),
        n=1,
        response_format="url",
        subject_reference=refs[:1] or None,
    )
    if not data:
        return {"success": False,
                "error": get_last_image_error() or "MiniMax image editing failed."}

    urls = (data.get("data") or {}).get("image_urls") or []
    if not urls:
        return {"success": False, "error": "No image URL returned."}

    return {
        "success": True,
        "output_path": urls[0],
        "message": "Image editing completed successfully.",
    }


# ============================================================
#  MiniMax — Text-to-Audio (asynchronous TTS)
#  Replaces the previous Volcano Engine (Ark) TTS path.  Create a TTS
#  task, poll the query endpoint, then download the file via retrieve_content.
# ============================================================
# Pinned to the official platform: the AutoDL relay only forwards the video
# endpoints, so TTS/files must never inherit an AutoDL base URL.
MM_T2A_URL = f"{MM_OFFICIAL_BASE}/v1/t2a_async_v2"
MM_T2A_QUERY_URL = f"{MM_OFFICIAL_BASE}/v1/query/t2a_async_query_v2"
MM_GET_VOICE_URL = f"{MM_OFFICIAL_BASE}/v1/get_voice"
MM_FILE_UPLOAD_URL = f"{MM_OFFICIAL_BASE}/v1/files/upload"
MM_FILE_LIST_URL = f"{MM_OFFICIAL_BASE}/v1/files/list"
MM_FILE_RETRIEVE_URL = f"{MM_OFFICIAL_BASE}/v1/files/retrieve"
MM_FILE_RETRIEVE_CONTENT_URL = f"{MM_OFFICIAL_BASE}/v1/files/retrieve_content"
MM_FILE_DELETE_URL = f"{MM_OFFICIAL_BASE}/v1/files/delete"

# Default TTS model / system voice.  The voice replaces the legacy Volcano
# ``zh_female_qingxin``; query the real list with ``minimax_get_voices``.
MM_T2A_MODEL = "speech-2.8-hd"
MM_T2A_VOICE = "Chinese (Mandarin)_Lyrical_Voice"


def _download_file_content(api_key: str,
                           file_id: Union[int, str],
                           save_path: str) -> Optional[str]:
    """Download a generated file via GET /v1/files/retrieve_content.

    Streams the binary response straight to ``save_path``.  Returns an error
    message on failure, or ``None`` on success.  Unlike the ``download_url``
    returned by ``/v1/files/retrieve`` (valid 9h), this endpoint is
    authenticated directly and does not expire.
    """
    url = f"{MM_FILE_RETRIEVE_CONTENT_URL}?file_id={file_id}"
    try:
        resp = requests.get(url, headers=_headers(api_key), stream=True, timeout=120)
    except requests.RequestException as e:
        return f"Request failed: {e}"

    if resp.status_code != 200:
        return _format_error(_safe_json(resp))

    out_dir = os.path.dirname(save_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    try:
        with open(save_path, "wb") as f:
            for chunk in resp.iter_content(8192):
                f.write(chunk)
    except Exception as e:
        return f"Failed to write file to {save_path}: {e}"
    _log_file_op("file_downloaded", src=f"file_id={file_id}", dst=save_path)
    return None


def minimax_tts_generate(api_key: str,
                         text: Optional[str] = None,
                         text_file_id: Optional[Union[int, str]] = None,
                         model: str = MM_T2A_MODEL,
                         voice: str = MM_T2A_VOICE,
                         speed: float = 1.0,
                         volume: float = 1.0,
                         pitch: int = 0,
                         emotion: Optional[str] = None,
                         save_path: Optional[str] = None,
                         response_format: str = "mp3",
                         audio_sample_rate: int = 32000,
                         bitrate: int = 128000,
                         channel: int = 2,
                         language_boost: Optional[str] = None,
                         poll_interval: int = POLL_INTERVAL,
                         timeout: int = 3600,
                         ) -> Dict[str, Any]:
    """Generate speech from text using MiniMax asynchronous TTS.

    ``text`` (<=50k chars) and ``text_file_id`` (uploaded txt/zip, <=1M chars)
    are mutually exclusive — pass exactly one.

    POST /v1/t2a_async_v2 -> ``task_id``; poll GET /v1/query/t2a_async_query_v2
    until ``status == success``; download via GET /v1/files/retrieve_content.

    Returns the same dict shape as the legacy Volcano wrapper:
        {'success': True, 'output_path': ..., 'message': ...}
        {'success': False, 'error': ...}
    """
    if not env_flag("TTS_ENABLED", True):
        return {
            "success": False,
            "error": (
                "TTS is disabled (TTS_ENABLED=false in UniVA/.env). The AutoDL "
                "relay does not forward MiniMax speech endpoints, so standalone "
                "voice-over is unavailable. H3's built-in audio track is not "
                "affected."
            ),
        }
    if "autodl.art" in BASE_URL:
        return {
            "success": False,
            "error": (
                "TTS cannot run through the AutoDL relay (it only forwards "
                "/v2/video_generation). Point VIDEO_BASE_URL back at "
                "https://api.minimaxi.com to use voice-over."
            ),
        }

    voice_setting: Dict[str, Any] = {
        "voice_id": voice,
        "speed": speed,
        "vol": volume,
        "pitch": pitch,
    }
    if emotion:
        voice_setting["emotion"] = emotion

    payload: Dict[str, Any] = {
        "model": model,
        "voice_setting": voice_setting,
        "audio_setting": {
            "audio_sample_rate": audio_sample_rate,
            "bitrate": bitrate,
            "format": response_format,
            "channel": channel,
        },
    }
    if text_file_id is not None:
        payload["text_file_id"] = text_file_id
    else:
        payload["text"] = text or ""
    if language_boost:
        payload["language_boost"] = language_boost

    # 1. Submit the async TTS task.
    try:
        resp = requests.post(MM_T2A_URL, json=payload, headers=_headers(api_key), timeout=60)
    except requests.RequestException as e:
        return {"success": False, "error": f"Request failed: {e}"}

    data = _safe_json(resp)
    if resp.status_code != 200:
        return {"success": False, "error": _format_error(data)}

    base_resp = data.get("base_resp") or {}
    if base_resp.get("status_code", 0) != 0:
        return {"success": False, "error": f"TTS task creation failed: {base_resp}"}

    task_id = data.get("task_id")
    file_id = data.get("file_id")
    if not task_id:
        return {"success": False, "error": "No task_id returned from TTS task creation."}
    logger.info(f"TTS task submitted. task_id: {task_id}")

    # 2. Poll the query endpoint until the task finishes.
    begin = time.time()
    while True:
        if time.time() - begin > timeout:
            return {"success": False,
                    "error": f"Polling timed out after {timeout}s (task_id={task_id})"}

        query_url = f"{MM_T2A_QUERY_URL}?task_id={task_id}"
        try:
            resp = requests.get(query_url, headers=_headers(api_key), timeout=60)
        except requests.RequestException as e:
            return {"success": False, "error": f"Request failed: {e}"}

        data = _safe_json(resp)
        if resp.status_code != 200:
            return {"success": False, "error": _format_error(data)}

        base_resp = data.get("base_resp") or {}
        if base_resp.get("status_code", 0) != 0:
            return {"success": False, "error": f"TTS query failed: {base_resp}"}

        # The API documents status as Success/Failed/Expired/Processing but the
        # enum is lowercase — normalize before comparing.
        status = (data.get("status") or "").lower()
        file_id = data.get("file_id") or file_id

        if status == "success":
            if not file_id:
                return {"success": False, "error": "TTS task succeeded but no file_id returned."}

            if not save_path:
                time_ft = datetime.now().strftime("%m%d%H%M%S")
                save_path = f"{time_ft}_tts_output.{response_format}"

            err = _download_file_content(api_key, file_id, save_path)
            if err:
                return {"success": False, "error": f"Failed to download TTS audio: {err}"}

            logger.info(f"TTS audio saved to {save_path}")
            return {
                "success": True,
                "output_path": save_path,
                "message": f"TTS generated successfully, saved to {save_path}",
            }

        elif status in ("failed", "expired"):
            return {"success": False, "error": f"TTS task {status}: {base_resp}"}

        else:
            logger.info(f"TTS task still processing. Status: {status}")
            time.sleep(poll_interval)


def minimax_get_voices(api_key: str,
                       voice_type: str = "all") -> Dict[str, Any]:
    """Query available voice IDs via POST /v1/get_voice.

    ``voice_type`` is one of ``system`` / ``voice_cloning`` /
    ``voice_generation`` / ``all``.  Returns a flattened list of
    ``{voice_id, voice_name, type, description, created_time}`` for the agent
    to select a voice from.
    """
    if not env_flag("TTS_ENABLED", True):
        return {"success": False,
                "error": "TTS is disabled (TTS_ENABLED=false in UniVA/.env)."}
    if "autodl.art" in BASE_URL:
        return {"success": False,
                "error": "Voice lookup is unavailable through the AutoDL relay "
                         "(it only forwards video generation)."}

    payload = {"voice_type": voice_type}
    try:
        resp = requests.post(MM_GET_VOICE_URL, json=payload, headers=_headers(api_key), timeout=60)
    except requests.RequestException as e:
        return {"success": False, "error": f"Request failed: {e}"}

    data = _safe_json(resp)
    if resp.status_code != 200:
        return {"success": False, "error": _format_error(data)}

    base_resp = data.get("base_resp") or {}
    if base_resp.get("status_code", 0) != 0:
        return {"success": False, "error": f"get_voice failed: {base_resp}"}

    voices: List[Dict[str, Any]] = []
    for kind, field in (("system", "system_voice"),
                        ("voice_cloning", "voice_cloning"),
                        ("voice_generation", "voice_generation")):
        for v in data.get(field) or []:
            voices.append({
                "voice_id": v.get("voice_id"),
                "voice_name": v.get("voice_name"),
                "type": kind,
                "description": v.get("description") or [],
                "created_time": v.get("created_time"),
            })

    return {
        "success": True,
        "voices": voices,
        "message": f"Retrieved {len(voices)} voice(s).",
    }


def minimax_upload_file(api_key: str,
                        file_path: str,
                        purpose: str = "t2a_async_input") -> Dict[str, Any]:
    """Upload a local file via POST /v1/files/upload (multipart/form-data).

    ``purpose``: one of ``voice_clone`` / ``prompt_audio`` / ``t2a_async_input``
    / ``video_understanding`` / ``video_generation_input``.  Returns the
    ``file_id`` for later use (e.g. ``text_file_id`` for long-text TTS).
    """
    if not os.path.exists(file_path):
        return {"success": False, "error": f"File not found: {file_path}"}

    # multipart/form-data — let requests set the boundary, so do NOT send a
    # Content-Type header here.
    headers = {"Authorization": f"Bearer {api_key}"}
    try:
        with open(file_path, "rb") as f:
            resp = requests.post(
                MM_FILE_UPLOAD_URL,
                headers=headers,
                data={"purpose": purpose},
                files={"file": (os.path.basename(file_path), f)},
                timeout=120,
            )
    except requests.RequestException as e:
        return {"success": False, "error": f"Upload request failed: {e}"}

    data = _safe_json(resp)
    if resp.status_code != 200:
        return {"success": False, "error": _format_error(data)}

    base_resp = data.get("base_resp") or {}
    if base_resp.get("status_code", 0) != 0:
        return {"success": False, "error": f"File upload failed: {base_resp}"}

    file_obj = data.get("file") or {}
    file_id = file_obj.get("file_id")
    if not file_id:
        return {"success": False, "error": "No file_id returned from upload."}
    return {
        "success": True,
        "file_id": file_id,
        "file": file_obj,
        "message": f"File uploaded successfully (file_id={file_id}).",
    }


def minimax_list_files(api_key: str,
                       purpose: str = "t2a_async_input") -> Dict[str, Any]:
    """List files of a given purpose via GET /v1/files/list."""
    url = f"{MM_FILE_LIST_URL}?purpose={purpose}"
    try:
        resp = requests.get(url, headers=_headers(api_key), timeout=60)
    except requests.RequestException as e:
        return {"success": False, "error": f"Request failed: {e}"}

    data = _safe_json(resp)
    if resp.status_code != 200:
        return {"success": False, "error": _format_error(data)}

    base_resp = data.get("base_resp") or {}
    if base_resp.get("status_code", 0) != 0:
        return {"success": False, "error": f"File list failed: {base_resp}"}

    files = data.get("files") or []
    return {
        "success": True,
        "files": files,
        "message": f"Listed {len(files)} file(s).",
    }


def minimax_retrieve_file(api_key: str,
                          file_id: Union[int, str]) -> Dict[str, Any]:
    """Retrieve file metadata (incl. download_url) via GET /v1/files/retrieve."""
    url = f"{MM_FILE_RETRIEVE_URL}?file_id={file_id}"
    try:
        resp = requests.get(url, headers=_headers(api_key), timeout=60)
    except requests.RequestException as e:
        return {"success": False, "error": f"Request failed: {e}"}

    data = _safe_json(resp)
    if resp.status_code != 200:
        return {"success": False, "error": _format_error(data)}

    base_resp = data.get("base_resp") or {}
    if base_resp.get("status_code", 0) != 0:
        return {"success": False, "error": f"File retrieve failed: {base_resp}"}

    return {
        "success": True,
        "file": data.get("file") or {},
        "message": "File metadata retrieved successfully.",
    }


def minimax_delete_file(api_key: str,
                        file_id: Union[int, str],
                        purpose: str = "t2a_async_input") -> Dict[str, Any]:
    """Delete a file via POST /v1/files/delete.

    ``purpose`` for generated TTS audio is ``t2a_async`` (input text files use
    ``t2a_async_input``).
    """
    payload = {"file_id": file_id, "purpose": purpose}
    try:
        resp = requests.post(MM_FILE_DELETE_URL, json=payload, headers=_headers(api_key), timeout=60)
    except requests.RequestException as e:
        return {"success": False, "error": f"Request failed: {e}"}

    data = _safe_json(resp)
    if resp.status_code != 200:
        return {"success": False, "error": _format_error(data)}

    base_resp = data.get("base_resp") or {}
    if base_resp.get("status_code", 0) != 0:
        return {"success": False, "error": f"File delete failed: {base_resp}"}

    return {
        "success": True,
        "file_id": data.get("file_id"),
        "message": "File deleted successfully.",
    }


# ============================================================
#  H3-native capabilities (not present in Seedance_api.py)
# ============================================================
def h3_context_ir(api_key: str,
                  prompt: str,
                  content: Optional[List[Dict[str, Any]]] = None,
                  duration: int = 5,
                  ratio: str = "adaptive",
                  model: str = H3_MODEL,
                  callback_url: Optional[str] = None,
                  timeout: int = 3600) -> Dict[str, Any]:
    """Create an H3-Context-IR task and return the enhanced structured prompt.

    POST /v2/h3_context_ir.  This returns ONLY an enhanced prompt (modality
    ``text``) — it does not create a video generation task.  Use the returned
    ``prompt`` as the ``text`` input to :func:`text_to_video_generate` for the
    official "Full 2K-Workflow".
    """
    if content is None:
        content = [{"type": "text", "text": prompt}]

    payload = {
        "model": model,
        "content": content,
        "duration": duration,
        "ratio": ratio,
    }
    if callback_url:
        payload["callback_url"] = callback_url

    task_id, err = _submit_task(api_key, payload, path="/v2/h3_context_ir")
    if err:
        return {"success": False, "error": err}
    logger.info(f"H3-Context-IR task submitted. ID: {task_id}")

    begin = time.time()
    while True:
        if time.time() - begin > timeout:
            return {"success": False, "error": f"Polling timed out after {timeout}s (task_id={task_id})"}

        task, err = _query_task(api_key, task_id)
        if err:
            return {"success": False, "error": err}

        status = (task or {}).get("status")
        if status == "succeeded":
            content = task.get("content") or {}
            prompt_text = content.get("prompt")
            return {
                "success": True,
                "task_id": task_id,
                "prompt": prompt_text,
                "message": "Enhanced prompt generated successfully.",
            }
        elif status == "failed":
            e = task.get("error") or {}
            msg = e.get("message") if isinstance(e, dict) else str(e)
            return {"success": False, "error": f"Task failed: {msg or 'Unknown failure'}"}
        else:
            logger.info(f"Task still processing. Status: {status}")
            time.sleep(POLL_INTERVAL)


def h3_video_regenerate(api_key: str,
                        source_task_id: str,
                        resolution: str = "2K",
                        model: str = H3_MODEL,
                        save_path: Optional[str] = None,
                        callback_url: Optional[str] = None,
                        watermark: bool = False,
                        ) -> Dict[str, Any]:
    """Regenerate an existing 768P H3 video at 2K (source_task_id mode).

    POST /v2/video_regeneration.  ``source_task_id`` must be a succeeded
    ``/v2/video_generation`` task created within 7 days (and whitelisted).
    """
    payload = {
        "model": model,
        "source_task_id": source_task_id,
        "resolution": resolution,
        "aigc_watermark": watermark,
    }
    if callback_url:
        payload["callback_url"] = callback_url

    return _generate_video(api_key, payload, save_path=save_path,
                           path="/v2/video_regeneration")
