"""Shared asset library: characters (per-look/state), props and multi-angle scenes.

Layout
------
::

    characters/<char_id>/
        base.jpg   base.txt                    默认造型的三视图
        look_x.jpg look_x.txt                  某套服装的三视图
        look_x__state_y.jpg / .txt             服装 + 状态（受伤/湿身…）组合
        state.txt                              人物状态时间线（滚动更新）

    props/<prop_id>.jpg|.txt                   白底双视角道具参考

    scenes/<scene_id>__<variant>.jpg|.txt      同一地点的不同机位/区域
    scenes/<scene_id>.txt                      场景索引：变体清单 + 使用剧集

Reference images follow ONE format — white background, multi-view sheet, no
scene/props/text — because that is what keeps identity stable downstream. A
casual portrait prompt (what this module used to send) loses the three-view
layout, and the character then drifts between shots.
"""

from __future__ import annotations

import base64
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from .project import (
    DramaProject, now_stamp, read_json, read_text, write_text,
)

try:
    from univa.utils.H3_api import text_to_image_generate, get_last_image_error
    from univa.utils.image_process import download_image
    from univa.config.config import config
    from univa.utils.env_utils import env_flag
except ImportError:  # pragma: no cover - flat sys.path layout
    from utils.H3_api import text_to_image_generate, get_last_image_error
    from utils.image_process import download_image
    from config.config import config
    from utils.env_utils import env_flag

SHEET_SIZE = "2048x1152"      # wide sheet: three views side by side
SCENE_SIZE = "2048x1152"      # 16:9 environments


# ── infrastructure ──────────────────────────────────────────────────────────


def _image_key() -> str:
    cfg = (config.get("mcp_config") or {}).get("image_gen") or {}
    return cfg.get("image_api") or cfg.get("h3_api") or ""


def _dry_run() -> bool:
    return env_flag("DRAMA_DRY_RUN", False)


def _save_image(url: str, path: Path) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        if url.startswith("data:image"):
            _header, _, payload = url.partition(",")
            with open(path, "wb") as f:
                f.write(base64.b64decode(payload))
            return path.stat().st_size > 0
        download_image(url, save_path=str(path))
        return path.exists() and path.stat().st_size > 0
    except Exception:
        return False


def _placeholder(path: Path, label: str, size=(1024, 576)) -> None:
    from PIL import Image, ImageDraw
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, (255, 255, 255))     # white, like the real sheet
    draw = ImageDraw.Draw(img)
    draw.rectangle([6, 6, size[0] - 6, size[1] - 6], outline=(210, 210, 210), width=2)
    draw.text((22, 22), f"[PLACEHOLDER SHEET]\n{label}", fill=(50, 50, 50))
    img.save(path, quality=90)


def _style_prefix(bible: Dict[str, Any]) -> str:
    bits = [
        bible.get("visual_style", ""),
        f"主色调：{bible['color_palette']}" if bible.get("color_palette") else "",
        f"光线：{bible['lighting']}" if bible.get("lighting") else "",
    ]
    return "；".join(b for b in bits if b)


def _log_asset(op: str, path: Path, note: str = "") -> None:
    """Record an asset write in the unified session log (never raises)."""
    try:
        try:
            from univa.utils.session_logger import get_current_logger
        except ImportError:
            from utils.session_logger import get_current_logger
        sess = get_current_logger()
        if sess:
            size = path.stat().st_size if path.exists() else 0
            sess.log_file_op(op, src=note or path.stem, dst=str(path), size=size)
    except Exception:
        pass


def _generate(prompt: str, path: Path, size: str, label: str) -> bool:
    if _dry_run():
        _placeholder(path, label)
        _log_asset("asset_placeholder", path, note=label)
        return True
    key = _image_key()
    if not key:
        raise RuntimeError("图像 API Key 未配置（image_gen.image_api / h3_api）")
    url = text_to_image_generate(key, prompt, size=size)
    if not url:
        raise RuntimeError(f"图像生成失败：{get_last_image_error() or '未知原因'}")
    if not _save_image(url, path):
        raise RuntimeError(f"图像下载失败：{url[:120]}")
    _log_asset("asset_generated", path, note=label)
    return True


def _append_episode(text: str, episode_id: str) -> str:
    """Return *text* with *episode_id* added to its 使用剧集 line."""
    if not episode_id:
        return text
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.startswith("使用剧集："):
            used = [e.strip() for e in line.split("：", 1)[1].split(",") if e.strip()]
            if episode_id not in used:
                used.append(episode_id)
            lines[i] = "使用剧集：" + ", ".join(used)
            return "\n".join(lines) + "\n"
    return ("\n".join(lines + ["", f"使用剧集：{episode_id}", ""])).lstrip("\n")


# ── prompts (the format matters as much as the model) ───────────────────────

_BEAUTY_HIGH = (
    "外形标准：**高颜值**——五官精致立体、左右对称、皮肤干净有质感、眼神有神；"
    "妆发整洁且符合人物身份，整体有镜头感；不要路人感、不要土气、不要面部畸变。"
)
_BEAUTY_PLAIN = (
    "外形标准：**普通 / 其貌不扬**（按人设，禁止美化）——五官普通、气质朴素、不抢眼；"
    "但结构必须正确、比例协调，不要夸张到失真。"
)
_BEAUTY_UGLY = (
    "外形标准：**刻意丑化 / 怪相**（按人设）——按要求做丑、做怪；"
    "但骨骼与比例仍须正确，不要畸变、不要多指少指。"
)
_PROPORTION_RULE = (
    "人体比例：约 {ratio}，肩宽约 2 个头高，腿长明显长于上半身，手臂自然下垂至大腿中部，"
    "手掌与头部大小正常；**禁止**大头、短腿、五短身材、婴儿比例、颈肩比例失调。"
)


def _env_default(key: str, fallback: str) -> str:
    try:
        try:
            from univa.utils.env_utils import env_or_dotenv
        except ImportError:
            from utils.env_utils import env_or_dotenv
        return str(env_or_dotenv(key, fallback)).strip() or fallback
    except Exception:
        return fallback


def _beauty_block(character: Dict[str, Any], bible: Dict[str, Any]) -> List[str]:
    """Appearance standard + head-to-body ratio.

    Precedence: character -> bible -> global env -> hard-coded default, so a
    project that predates this feature still gets the same standard.
    """
    level = str(character.get("beauty")
                or bible.get("beauty_level")
                or _env_default("DRAMA_BEAUTY_LEVEL", "high")).strip().lower()
    ratio = str(bible.get("body_proportion")
                or _env_default("DRAMA_BODY_PROPORTION", "7.5–8 头身"))
    if level in ("plain", "normal", "普通", "average"):
        looks = _BEAUTY_PLAIN
    elif level in ("ugly", "丑", "grotesque"):
        looks = _BEAUTY_UGLY
    else:
        looks = _BEAUTY_HIGH
    return [looks, _PROPORTION_RULE.format(ratio=ratio)]


def _turnaround_prompt(character: Dict[str, Any], variant_ids: Sequence[str],
                       bible: Dict[str, Any]) -> str:
    looks = {o.get("id"): o for o in character.get("outfits", [])}
    states = {s.get("id"): s for s in character.get("states", [])}

    outfit_desc = "默认造型"
    state_desc = ""
    chosen_looks = [looks[i] for i in variant_ids if i in looks]
    chosen_states = [states[i] for i in variant_ids if i in states]
    if chosen_looks:
        outfit_desc = "；".join(
            f"{o.get('name', o.get('id'))}：{o.get('description', '')}".strip("：")
            for o in chosen_looks)
    elif character.get("outfit"):
        # legacy projects planned before outfits[] existed
        outfit_desc = str(character["outfit"])
    if chosen_states:
        state_desc = "；".join(
            f"{s.get('name', s.get('id'))}：{s.get('description', '')}".strip("：")
            for s in chosen_states)

    body = [
        "角色三视图参考表（character turnaround sheet），不是海报、不是剧照。",
        "画面内容：同一角色的**正面、侧面、背面**三个全身视角，从左到右等距横向排列，"
        "三个视角站在同一条水平地面上、身高一致；中性站姿，双臂自然下垂，表情平静。",
        "背景：**纯白背景（#FFFFFF）**，无场景、无家具、无道具、无文字、无水印、无边框、无投影。",
        "光影：均匀柔和的影棚布光，正面补光，不产生强烈阴影，不改变服装颜色。",
        "一致性：三个视角的发型、脸型、体型、服装版型与颜色必须完全一致。",
        "",
        f"角色：{character.get('name', character.get('id'))}"
        f"（{character.get('age', '')} {character.get('gender', '')}）".replace("（）", "）").replace("（ ", "（"),
        f"外观：{character.get('appearance', '')}",
        f"当前造型：{outfit_desc}",
    ]
    body.extend(_beauty_block(character, bible))
    if state_desc:
        body.append(f"当前状态：{state_desc}")
    style = _style_prefix(bible)
    if style:
        body.append(f"整体风格：{style}（但背景仍必须是纯白，不要加环境）")
    try:
        from .styles import get_style
        preset = get_style(bible.get("style_preset"))
        body.append(f"绘画风格：{preset['character_suffix']}")
    except Exception:
        pass
    return "\n".join(body)


def _prop_prompt(prop: Dict[str, Any], bible: Dict[str, Any]) -> str:
    body = [
        "道具参考图（prop reference sheet），不是海报、不是场景照。",
        "画面内容：同一件物品的**正面视角**与 **45 度侧视角**并排，尺寸一致、居中摆放。",
        "背景：**纯白背景（#FFFFFF）**，无场景、无人物、无文字排版、无水印、无边框。",
        "光影：均匀柔光，材质、反光与细节清晰，颜色准确。",
        "",
        f"物品：{prop.get('name', prop.get('id'))}",
        f"外观：{prop.get('description', '')}",
    ]
    style = _style_prefix(bible)
    if style:
        body.append(f"整体风格：{style}（背景仍必须是纯白）")
    return "\n".join(body)


def _scene_prompt(scene: Dict[str, Any], variant: Dict[str, Any],
                  bible: Dict[str, Any]) -> str:
    from .styles import get_style
    preset = get_style(bible.get("style_preset"))
    body = [
        "场景参考图（空镜 establishing shot），无人物、无文字、无水印。",
        f"画幅：16:9 广角，{preset['scene_medium']}，细节丰富，景深自然。",
        f"场景：{scene.get('name', scene.get('id'))}",
        f"本机位：{variant.get('name', variant.get('id'))} — {variant.get('description', '')}",
        f"环境定调（同一场景所有机位共享）：{scene.get('description', '')}",
    ]
    style = _style_prefix(bible)
    if style:
        body.append(f"整体风格：{style}")
    return "\n".join(body)


# ── characters ──────────────────────────────────────────────────────────────


def character_dir(project: DramaProject, char_id: str) -> Path:
    return project.characters_dir / char_id


def variant_key(variant_ids: Optional[Sequence[str]]) -> str:
    """Stable file stem for a look/state combination (order-insensitive)."""
    ids = sorted({str(i).strip() for i in (variant_ids or []) if str(i).strip()})
    return "__".join(ids) if ids else "base"


def character_image(project: DramaProject, char_id: str,
                    variant_ids: Optional[Sequence[str]] = None) -> Optional[Path]:
    path = character_dir(project, char_id) / f"{variant_key(variant_ids)}.jpg"
    return path if path.exists() and path.stat().st_size > 0 else None


def _write_state_note(project: DramaProject, character: Dict[str, Any],
                      episode_id: str, variant_ids: Sequence[str]) -> None:
    """Maintain ``characters/<id>/state.txt`` — the living appearance timeline."""
    note_path = character_dir(project, character["id"]) / "state.txt"
    existing = read_text(note_path)
    timeline: List[str] = [ln.strip() for ln in existing.splitlines()
                           if ln.strip().startswith("- ")]

    looks = {o.get("id"): o for o in character.get("outfits", [])}
    states = {s.get("id"): s for s in character.get("states", [])}
    parts = []
    for vid in variant_ids:
        if vid in looks:
            parts.append(f"造型 {looks[vid].get('name', vid)}")
        if vid in states:
            parts.append(f"状态 {states[vid].get('name', vid)}：{states[vid].get('description', '')}")
    desc = "；".join(parts) if parts else "默认形象"

    entry = f"- {episode_id}: {desc}（{variant_key(variant_ids)}.jpg）"
    if entry not in timeline:
        timeline.append(entry)

    body = [
        f"角色：{character.get('name', character.get('id'))}（{character['id']}）",
        f"外观基准：{character.get('appearance', '')}",
        "",
        "造型清单：",
    ]
    for o in character.get("outfits", []):
        body.append(f"  - {o.get('id')}: {o.get('name', '')} — {o.get('description', '')}")
    body += ["", "状态清单："]
    for s in character.get("states", []):
        body.append(f"  - {s.get('id')}: {s.get('name', '')} — {s.get('description', '')}")
    body += [
        "",
        "状态时间线（按剧集推进，供后续镜头选图）：",
        *sorted(set(timeline)),
        "",
        f"最后更新：{now_stamp()}",
        "",
    ]
    write_text(note_path, "\n".join(body))


def ensure_character_variant(
    project: DramaProject,
    character: Dict[str, Any],
    variant_ids: Optional[Sequence[str]],
    bible: Dict[str, Any],
    episode_id: str,
    *,
    log=print,
) -> Optional[Path]:
    """Return the turnaround sheet for a look/state combination, generating it once."""
    char_id = character["id"]
    folder = character_dir(project, char_id)
    folder.mkdir(parents=True, exist_ok=True)
    key = variant_key(variant_ids)
    image_path = folder / f"{key}.jpg"
    note_path = folder / f"{key}.txt"

    looks = {o.get("id") for o in character.get("outfits", [])}
    states = {s.get("id") for s in character.get("states", [])}
    valid_ids = [v for v in (variant_ids or []) if v in looks or v in states]

    if image_path.exists() and image_path.stat().st_size > 0:
        write_text(note_path, _append_episode(read_text(note_path), episode_id))
        _write_state_note(project, character, episode_id, valid_ids)
        log(f"    ↺ 复用人物 {char_id}/{key}")
        return image_path

    _generate(_turnaround_prompt(character, valid_ids, bible),
              image_path, SHEET_SIZE, f"{char_id} {key}")
    write_text(note_path, _append_episode(
        f"人物：{character.get('name', char_id)}（{char_id}）\n"
        f"变体：{key}\n"
        f"外观：{character.get('appearance', '')}\n"
        f"造型/状态：{', '.join(valid_ids) or '默认'}\n", episode_id))
    base_note = folder / "base.txt"
    if not base_note.exists():
        write_text(base_note,
                   f"人物：{character.get('name', char_id)}（{char_id}）\n"
                   f"外观基准：{character.get('appearance', '')}\n"
                   f"说明：本文件描述外观基准；各造型/状态见同目录其它 .txt 与 state.txt。\n")
    _write_state_note(project, character, episode_id, valid_ids)
    project.log(f"生成人物变体 {char_id}/{key}")
    log(f"    + 新建人物三视图 {char_id}/{key}")
    return image_path if image_path.exists() else None


# ── props ───────────────────────────────────────────────────────────────────


def ensure_prop(project: DramaProject, prop: Dict[str, Any],
                bible: Dict[str, Any], episode_id: str, *, log=print) -> Optional[Path]:
    prop_id = prop["id"]
    image_path = project.props_dir / f"{prop_id}.jpg"
    note_path = project.props_dir / f"{prop_id}.txt"

    description = "\n".join(filter(None, [
        f"物品：{prop.get('name', prop_id)}",
        f"外观：{prop.get('description', '')}",
        f"叙事作用：{prop.get('significance', '')}",
    ]))

    if image_path.exists() and image_path.stat().st_size > 0:
        write_text(note_path, _append_episode(read_text(note_path), episode_id))
        log(f"    ↺ 复用物品 {prop_id}")
        return image_path

    _generate(_prop_prompt(prop, bible), image_path, SHEET_SIZE,
              f"{prop_id} {prop.get('name', '')}")
    write_text(note_path, _append_episode(
        f"道具参考：{prop.get('name', prop_id)}\n\n{description}\n", episode_id))
    project.log(f"生成物品 {prop_id}")
    log(f"    + 新建物品 {prop_id}")
    return image_path if image_path.exists() else None


# ── scenes (one image per camera variant) ───────────────────────────────────


def scene_image(project: DramaProject, scene_id: str,
                variant_id: Optional[str] = None) -> Optional[Path]:
    vid = variant_id or "v1"
    path = project.scenes_dir / f"{scene_id}__{vid}.jpg"
    if path.exists() and path.stat().st_size > 0:
        return path
    legacy = project.scenes_dir / f"{scene_id}.jpg"   # pre-variant projects
    return legacy if legacy.exists() and legacy.stat().st_size > 0 else None


def _write_scene_index(project: DramaProject, scene: Dict[str, Any],
                       episode_id: str, used_variants: Iterable[str]) -> None:
    note_path = project.scenes_dir / f"{scene['id']}.txt"
    existing = read_text(note_path)
    used = set()
    for line in existing.splitlines():
        if line.startswith("使用剧集："):
            used = {e.strip() for e in line.split("：", 1)[1].split(",") if e.strip()}
    if episode_id:
        used.add(episode_id)

    lines = [
        f"场景：{scene.get('name', scene['id'])}（{scene['id']}）",
        "",
        f"环境定调：{scene.get('description', '')}",
        "",
        "机位变体：",
    ]
    for v in scene.get("variants", []):
        lines.append(f"  - {scene['id']}__{v.get('id')}.jpg  {v.get('name', '')}"
                     f" — {v.get('description', '')}")
    lines += [
        "",
        f"使用剧集：{', '.join(sorted(used)) if used else '（待记录）'}",
        f"更新时间：{now_stamp()}",
        "",
    ]
    write_text(note_path, "\n".join(lines))


def ensure_scene_variant(project: DramaProject, scene: Dict[str, Any],
                         variant: Dict[str, Any], bible: Dict[str, Any],
                         episode_id: str, *, log=print) -> Optional[Path]:
    scene_id = scene["id"]
    vid = variant.get("id") or "v1"
    image_path = project.scenes_dir / f"{scene_id}__{vid}.jpg"
    note_path = project.scenes_dir / f"{scene_id}__{vid}.txt"

    if image_path.exists() and image_path.stat().st_size > 0:
        write_text(note_path, _append_episode(read_text(note_path), episode_id))
        _write_scene_index(project, scene, episode_id, [vid])
        log(f"    ↺ 复用场景 {scene_id}__{vid}")
        return image_path

    _generate(_scene_prompt(scene, variant, bible), image_path, SCENE_SIZE,
              f"{scene_id}__{vid} {variant.get('name', '')}")
    write_text(note_path, _append_episode(
        f"场景：{scene.get('name', scene_id)}\n"
        f"机位：{variant.get('name', vid)}（{scene_id}__{vid}）\n"
        f"描述：{variant.get('description', '')}\n"
        f"环境定调：{scene.get('description', '')}\n", episode_id))
    _write_scene_index(project, scene, episode_id, [vid])
    project.log(f"生成场景变体 {scene_id}__{vid}")
    log(f"    + 新建场景机位 {scene_id}__{vid}")
    return image_path if image_path.exists() else None


# ── per-episode resolution ──────────────────────────────────────────────────


def resolve_episode_assets(project: DramaProject, episode: Dict[str, Any],
                           shots: List[Dict[str, Any]], *, log=print) -> Dict[str, Any]:
    """Resolve exactly the assets this episode's shots reference.

    Characters are keyed by variant (``cid`` → ``{key: path}``), scenes by
    ``scene__variant``, so a shot can ask for the injured look or the third-corner
    camera without regenerating anything shared.
    """
    bible = read_json(project.bible_path, {}) or {}
    characters_all = {c["id"]: c for c in read_json(project.characters_path, []) or []}
    props_all = {p["id"]: p for p in read_json(project.props_path, []) or []}
    scenes_all = {
        s["id"]: s
        for s in (read_json(project.episodes_path, {}) or {}).get("scenes", [])
    }

    ep_id = episode.get("id", "")

    # ── characters: one sheet per distinct outfit/state combination ──
    combos: Dict[str, set] = {cid: {frozenset()} for cid in episode.get("characters", [])
                              if cid in characters_all}

    def _add_combo(cid: str, ids: Any) -> None:
        if cid not in characters_all:
            return
        if isinstance(ids, str):
            ids = [ids]
        key = frozenset(str(i) for i in (ids or []) if i)
        combos.setdefault(cid, {frozenset()}).add(key)

    for cid, ids in (episode.get("character_states") or {}).items():
        _add_combo(cid, ids)
    for shot in shots:
        for cid, ids in (shot.get("character_states") or {}).items():
            _add_combo(cid, ids)

    characters: Dict[str, Dict[str, str]] = {}
    for cid, combo_set in combos.items():
        character = characters_all[cid]
        entries: Dict[str, str] = {}
        for combo in sorted(combo_set, key=lambda c: (len(c), sorted(c))):
            ids = sorted(combo)
            path = ensure_character_variant(project, character, ids, bible, ep_id, log=log)
            if path:
                entries[variant_key(ids)] = str(path)
        characters[cid] = entries

    # ── props ──
    props: Dict[str, str] = {}
    for pid in dict.fromkeys(list(episode.get("props", [])) +
                             [p for s in shots for p in (s.get("props") or [])]):
        prop = props_all.get(pid)
        if not prop:
            continue
        path = ensure_prop(project, prop, bible, ep_id, log=log)
        if path:
            props[pid] = str(path)

    # ── scenes: only the camera variants actually used ──
    scenes: Dict[str, str] = {}
    scene_notes: Dict[str, str] = {}
    wanted: List[tuple] = []
    for shot in shots:
        sid = shot.get("scene")
        if not sid:
            continue
        for vid in (shot.get("scene_path") or [shot.get("scene_variant") or "v1"]):
            if (sid, vid) not in wanted:
                wanted.append((sid, vid))

    for sid, vid in wanted:
        scene = scenes_all.get(sid)
        if not scene:
            continue
        variants = {v.get("id"): v for v in scene.get("variants", [])}
        variant = variants.get(vid) or next(
            iter(variants.values()),
            {"id": vid, "name": vid, "description": scene.get("description", "")},
        )
        path = ensure_scene_variant(project, scene, variant, bible, ep_id, log=log)
        if path:
            key = f"{sid}__{variant.get('id')}"
            scenes[key] = str(path)
            scene_notes[key] = scene.get("description", "")

    return {
        "characters": characters,
        "props": props,
        "scenes": scenes,
        "scene_notes": scene_notes,
    }
