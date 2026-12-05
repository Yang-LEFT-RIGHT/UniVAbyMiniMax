"""Cheap pre-flight checks before a drama run spends money.

A dead/expired AutoDL token used to surface only after the planner had already
run, as a bare "HTTP 401" in the middle of episode 1. Checking once up front
turns that into a single actionable message and leaves the project untouched.
"""

from __future__ import annotations

from typing import Optional

import requests

from .assets import _image_key

try:
    from univa.utils.env_utils import env_or_dotenv
except ImportError:  # pragma: no cover
    from utils.env_utils import env_or_dotenv

_TOKEN_PAGE = "https://autodl.art/large-model/tokens"


def _uses_autodl() -> bool:
    provider = env_or_dotenv("IMAGE_PROVIDER", "doubao").strip().lower()
    video_base = env_or_dotenv("VIDEO_BASE_URL", "https://api.minimaxi.com")
    return provider in ("doubao", "autodl", "seedream") or "autodl" in video_base


def check_autodl_token(timeout: int = 20) -> Optional[str]:
    """Return an actionable problem string, or ``None`` when everything is fine."""
    if not _uses_autodl():
        return None
    # Dry runs generate placeholders locally; a network probe would only make
    # offline tests fail for reasons unrelated to the code.
    try:
        if env_or_dotenv("DRAMA_DRY_RUN", "0").strip().lower() in ("1", "true", "yes", "on"):
            return None
    except Exception:
        pass

    key = _image_key()
    if not key:
        return (
            "未配置图像/视频令牌。请在 UniVA/.env 中设置 AUTODL_API_KEY\n"
            f"   → 令牌获取：{_TOKEN_PAGE}（分组选「大模型」）"
        )

    base = env_or_dotenv(
        "AUTODL_IMAGE_BASE", "https://www.autodl.art/api/v1"
    ).rstrip("/")

    try:
        resp = requests.get(f"{base}/models", headers={"Authorization": key},
                            timeout=timeout)
    except requests.RequestException as e:
        return f"无法连接 AutoDL 预检端点：{e}\n   → 检查网络/代理后重试"

    if resp.status_code in (401, 403):
        return (
            f"AutoDL 令牌鉴权失败（HTTP {resp.status_code}）：令牌无效、已过期或被吊销。\n"
            f"   → 打开 {_TOKEN_PAGE} 重新创建（分组选「大模型」）\n"
            f"   → 把新令牌写入 UniVA/.env 的 AUTODL_API_KEY\n"
            f"   → 重启程序后重试"
        )
    if resp.status_code >= 500:
        return f"AutoDL 预检端点异常（HTTP {resp.status_code}），稍后重试"
    if resp.status_code == 404:
        return (f"AutoDL 预检端点不存在（HTTP 404）：检查 AUTODL_IMAGE_BASE={base} 是否正确")

    return None
