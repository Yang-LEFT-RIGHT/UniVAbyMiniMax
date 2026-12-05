"""Doubao Seedream image backend, served through the AutoDL relay.

Endpoint shape verified live against
``https://www.autodl.art/api/v1/images/generations`` (2026-10-22):

* text-to-image  ``POST {"model", "prompt", "size", "n"}``
  -> ``{"model": "Doubao-Seedream-5.0-Flash", "data": [{"url": "..."}]}``
* image-to-image ``POST`` the same payload plus ``"image": ["<url>"]``
  (a bare string is also accepted; both were confirmed working)
* auth: the ``Authorization`` header carries the **raw token**, with no
  ``Bearer`` prefix (AutoDL's documented style). ``AUTODL_AUTH_STYLE=bearer``
  is honoured as an escape hatch.

The relay normalises errors into an OpenAI-style envelope
(``{"error": {"message": ...}}``) rather than MiniMax's ``base_resp``, so the
message is pulled from either shape.
"""

import base64
import logging
import os
from typing import Any, Dict, List, Optional

import requests

try:  # imported as ``utils.autodl_image_api`` (the prevailing convention)
    from utils.env_utils import env_or_dotenv
    from utils.image_errors import set_last_image_error
except ImportError:  # pragma: no cover - package-style import
    from .env_utils import env_or_dotenv
    from .image_errors import set_last_image_error

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "doubao-seedream-5-0-flash"

# Fallback used when the requested size is rejected (doubao measures size in
# pixels or in 1K/2K/4K presets, not in the aspect ratios image-01 wanted).
_FALLBACK_SIZE = "2K"


def base_url() -> str:
    return env_or_dotenv(
        "AUTODL_IMAGE_BASE", "https://www.autodl.art/api/v1"
    ).rstrip("/")


def default_model() -> str:
    return env_or_dotenv("DOUBAO_IMAGE_MODEL", DEFAULT_MODEL)


def _headers(api_key: str) -> Dict[str, str]:
    style = env_or_dotenv("AUTODL_AUTH_STYLE", "raw").strip().lower()
    token = f"Bearer {api_key}" if style == "bearer" else api_key
    return {"Authorization": token, "Content-Type": "application/json"}


_AUTH_HINT = (
    "AutoDL 拒绝了鉴权（HTTP {code}）：令牌无效、已过期或被吊销。\n"
    "  → 到 https://autodl.art/large-model/tokens 重新创建（分组选「大模型」），\n"
    "    把新令牌写入 UniVA/.env 的 AUTODL_API_KEY，然后重启程序。"
)


def _error_message(status_code: int, data: Any) -> str:
    """Extract a human-actionable reason from whichever error shape came back."""
    if status_code in (401, 403):
        return _AUTH_HINT.format(code=status_code)
    if isinstance(data, dict):
        err = data.get("error")
        if isinstance(err, dict):
            msg = err.get("message") or err.get("code") or str(err)
            return f"AutoDL image API HTTP {status_code}: {msg}"
        if isinstance(err, str):
            return f"AutoDL image API HTTP {status_code}: {err}"
        # MiniMax-style envelope, in case the relay ever forwards one verbatim.
        base_resp = data.get("base_resp")
        if isinstance(base_resp, dict) and base_resp:
            return f"AutoDL image API HTTP {status_code}: {base_resp}"
    return f"AutoDL image API HTTP {status_code}: {data!r}"


def _to_reference(item: Any) -> Optional[str]:
    """Normalise a local path / URL into something the endpoint accepts."""
    if not isinstance(item, str) or not item:
        return None
    if item.startswith(("http://", "https://", "data:")):
        return item
    if not os.path.exists(item):
        logger.warning("Reference image not found, skipping: %s", item)
        return None

    with open(item, "rb") as f:
        raw = f.read()
    ext = os.path.splitext(item)[1].lower().lstrip(".")
    if ext in ("jpg", "jpeg"):
        ext = "jpeg"
    elif ext not in ("png", "webp", "bmp", "tiff", "gif"):
        ext = "png"
    b64 = base64.b64encode(raw).decode("utf-8")
    return f"data:image/{ext};base64,{b64}"


def _normalise_refs(image: Any) -> List[str]:
    if image is None:
        return []
    items = image if isinstance(image, (list, tuple)) else [image]
    refs = []
    for item in items:
        ref = _to_reference(item)
        if ref:
            refs.append(ref)
    return refs


def _post(api_key: str, payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    url = f"{base_url()}/images/generations"
    try:
        resp = requests.post(url, json=payload, headers=_headers(api_key), timeout=300)
    except requests.RequestException as e:
        logger.error("AutoDL image request failed: %s", e)
        set_last_image_error(f"Could not reach the AutoDL image API ({url}): {e}")
        return None

    data = None
    try:
        data = resp.json()
    except ValueError:
        data = {"error": {"message": resp.text or f"HTTP {resp.status_code}"}}

    if resp.status_code != 200:
        msg = _error_message(resp.status_code, data)
        logger.error(msg)
        set_last_image_error(msg)
        return None
    return data if isinstance(data, dict) else None


def generate_urls(api_key: str,
                  prompt: str,
                  size: Optional[str] = None,
                  model: Optional[str] = None,
                  image: Any = None,
                  n: int = 1,
                  watermark: bool = False) -> List[str]:
    """Generate image(s); return every URL produced (possibly empty on failure)."""
    if not api_key:
        set_last_image_error(
            "AutoDL image token is missing - set AUTODL_API_KEY in UniVA/.env"
        )
        return []

    set_last_image_error(None)

    refs = _normalise_refs(image)
    payload: Dict[str, Any] = {
        "model": model or default_model(),
        "prompt": prompt,
        "n": max(1, int(n or 1)),
        # ARK stamps an "AI生成" watermark by default; the project's contract is
        # watermark=False, so always send the flag explicitly.
        "watermark": bool(watermark),
    }
    if size:
        payload["size"] = str(size)
    if refs:
        payload["image"] = refs

    data = _post(api_key, payload)

    # A rejected `size` is the single most likely 4xx here (callers pass legacy
    # Seedream pixel presets such as "2048x2048"). Retry once on the safe preset
    # rather than failing an entire storyboard step.
    if data is None and payload.get("size") and payload["size"] != _FALLBACK_SIZE:
        from utils.image_errors import get_last_image_error
        previous = get_last_image_error() or ""
        if "size" in previous.lower() or "HTTP 400" in previous:
            logger.warning("Retrying image request with size=%s (previous: %s)",
                           _FALLBACK_SIZE, previous)
            payload["size"] = _FALLBACK_SIZE
            data = _post(api_key, payload)

    if data is None:
        return []

    items = data.get("data") or []
    if isinstance(items, dict):
        items = [items]

    urls: List[str] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        url = item.get("url")
        if url:
            urls.append(url)
            continue
        b64_json = item.get("b64_json")
        if b64_json:
            # Callers expect a URL they can download; hand back a data URI so
            # the existing download path keeps working unchanged.
            urls.append(f"data:image/png;base64,{b64_json}")

    if not urls:
        set_last_image_error(
            "AutoDL image API returned HTTP 200 but no image URL "
            "(the prompt may have been filtered)."
        )
    return urls


def generate(api_key: str,
             prompt: str,
             size: Optional[str] = None,
             model: Optional[str] = None,
             image: Any = None,
             n: int = 1,
             watermark: bool = False) -> Optional[str]:
    """Single-image convenience wrapper; ``None`` on failure (reason via get_last_image_error)."""
    urls = generate_urls(api_key, prompt, size=size, model=model, image=image, n=n,
                         watermark=watermark)
    return urls[0] if urls else None
