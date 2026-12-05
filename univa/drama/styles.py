"""Visual style presets for the drama mode.

A preset is the single source of truth for how a project should look: it feeds
the planning prompts (visual bible), the character/scene/prop reference sheets,
and every shot prompt. Adding a new style is one entry here plus one menu line.

``style_preset`` is stored in ``info/bible.json`` so a project keeps its look
across runs; projects created before this existed default to ``live_action``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

LIVE_ACTION = "live_action"
ANIME = "anime"

DEFAULT_STYLE = LIVE_ACTION

STYLES: Dict[str, Dict[str, Any]] = {
    LIVE_ACTION: {
        "label": "写实短剧（真人质感）",
        "short": "写实",
        "visual_style": "写实电影质感，真人摄影，自然皮肤与真实材质，浅景深，电影级调色",
        "lighting": "自然光与实景光源，方向明确",
        "negative": "字幕、水印、logo 文字、卡通化、塑料感、面部畸变、多余手指",
        "scene_medium": "写实摄影",
        "body_proportion": "7.5–8 头身",
        "character_suffix": "照片级写实，真实布料与皮肤质感",
        "shot_suffix": "写实电影画面，真人质感",
    },
    ANIME: {
        "label": "漫剧（现代日漫风）",
        "short": "日漫",
        "visual_style": "现代日本动画风格，赛璐璐上色 + 柔和渐变，清晰描线，电影感构图，"
                        "背景为精细动画美术（anime background art），色彩干净通透",
        "lighting": "动画式打光，明确的高光与边缘光，氛围光",
        "negative": "字幕、水印、logo 文字、写实摄影、3D 渲染、欧美卡通、"
                    "线条脏乱、面部崩坏、多余手指",
        "scene_medium": "日本动画背景美术（anime background art），无人物",
        "body_proportion": "7–7.5 头身",
        "character_suffix": "现代日漫角色设定图，赛璐璐上色，干净描线，平涂阴影",
        "shot_suffix": "现代日漫动画画面，赛璐璐上色，动画演出感",
    },
}


def get_style(name: Optional[str]) -> Dict[str, Any]:
    """Return the preset for *name* (falls back to live action)."""
    key = str(name or "").strip().lower()
    return STYLES.get(key, STYLES[DEFAULT_STYLE])


def style_key(name: Optional[str]) -> str:
    key = str(name or "").strip().lower()
    return key if key in STYLES else DEFAULT_STYLE


def apply_style_to_bible(bible: Dict[str, Any], name: Optional[str]) -> Dict[str, Any]:
    """Stamp the preset onto a bible dict (visual style wins over LLM output)."""
    key = style_key(name or (bible or {}).get("style_preset"))
    preset = STYLES[key]
    bible = dict(bible or {})
    bible["style_preset"] = key
    bible["visual_style"] = preset["visual_style"]
    bible["lighting"] = bible.get("lighting") or preset["lighting"]
    existing_negative = str(bible.get("negative") or "").strip()
    bible["negative"] = (preset["negative"] if not existing_negative
                         else f"{existing_negative}、{preset['negative']}")
    bible["body_proportion"] = bible.get("body_proportion") or preset["body_proportion"]
    return bible


def menu_entries() -> List[tuple]:
    """(key, label) pairs for the CLI menu."""
    return [(key, preset["label"]) for key, preset in STYLES.items()]
