"""LLM planning for the drama mode: script → bible/characters/props → episodes → shots.

Every function returns plain dicts and persists them next to the project, so a
later stage (or a later session) can re-read the state from disk.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from .project import DramaProject, now_stamp, write_json

try:  # running inside the agent process
    from univa.utils.query_llm import query_llm_chat
    from univa.config.config import config
except ImportError:  # pragma: no cover - flat sys.path layout
    from utils.query_llm import query_llm_chat
    from config.config import config

# Guards against a runaway script blowing the prompt budget (~4 chars/token).
MAX_SCRIPT_CHARS = 48000


def _llm_cfg() -> dict:
    try:
        return (config.get("mcp_config") or {}).get("llm") or {}
    except Exception:
        return {}


def _extract_json(text: str) -> Optional[dict]:
    """Pull a JSON object out of an LLM reply, tolerating fences and chatter."""
    if not text:
        return None
    cleaned = text.strip()

    fence = re.search(r"```(?:json)?\s*(.*?)```", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1).strip()

    try:
        return json.loads(cleaned)
    except Exception:
        pass

    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start >= 0 and end > start:
        candidate = cleaned[start:end + 1]
        try:
            return json.loads(candidate)
        except Exception:
            # Trailing commas are the usual offender.
            candidate = re.sub(r",\s*([}\]])", r"\1", candidate)
            try:
                return json.loads(candidate)
            except Exception:
                return None
    return None


def _looks_truncated(text: str) -> bool:
    """Heuristic: JSON cut off mid-object (unbalanced braces/brackets)."""
    if not text:
        return False
    stripped = text.strip()
    if not (stripped.startswith("{") or stripped.startswith("[")):
        return False
    if stripped.rstrip().endswith(("}", "]")) and stripped.count("{") == stripped.count("}"):
        return False
    return stripped.count("{") > stripped.count("}") or stripped.count("[") > stripped.count("]")


def _chat_json(system: str, user: str, *, max_tokens: int = 8192,
               temperature: float = 0.4, retries: int = 2) -> dict:
    """Ask the LLM for JSON, retrying on truncation or invalid output.

    On truncation the token budget is doubled (up to 16384) and the model is asked
    to be more compact — that is what actually failed on a 36k-character script:
    the episode plan was cut at 8192 tokens and parsing died mid-key.
    """
    messages = [{"role": "user", "content": user}]
    last_error = ""
    budget = max_tokens
    truncated = False
    used_budget = max_tokens

    for attempt in range(retries + 1):
        if attempt:
            hint = ("上一次的输出被截断了（超出 max_tokens）。请压缩内容："
                    "减少节拍描述、标题从简，务必输出**完整闭合**的 JSON。"
                    if truncated else
                    f"上一次的输出不是合法 JSON：{last_error}。")
            messages = [
                {"role": "user", "content": user},
                {"role": "assistant", "content": "（上一次输出无法解析）"},
                {"role": "user", "content": (
                    f"{hint}"
                    "请只输出一个 JSON 对象，不要任何解释、不要 Markdown 代码块。"
                )},
            ]
        used_budget = budget
        try:
            resp = query_llm_chat(
                messages=messages,
                max_completion_tokens=budget,
                temperature=temperature,
                llm_cfg=_llm_cfg(),
            )
        except Exception as e:  # network/provider failure — retry
            last_error = f"调用失败: {e}"
            continue

        content = (resp or {}).get("content") or ""
        data = _extract_json(content)
        if isinstance(data, dict) and data:
            return data

        truncated = _looks_truncated(content)
        if truncated:
            budget = min(max(budget * 2, 8192), 16384)
            last_error = f"输出被截断（{len(content)} 字符，max_tokens={used_budget}）"
        else:
            last_error = f"无法解析（{len(content)} 字符）"

    raise RuntimeError(
        f"LLM 未返回可用 JSON：{last_error}。"
        + ("（已自动加倍 token 上限仍不足，请缩短剧本或减少一次规划的内容）"
           if last_error.startswith("输出被截断") else "")
    )


# ── prompt fragments ────────────────────────────────────────────────────────

_SYSTEM = (
    "你是短剧制作的总策划，负责把一个剧本拆成可被视频模型执行的结构化数据。"
    "你的输出必须是严格合法的 JSON，键名与要求的完全一致，不要输出任何解释性文字。"
)


def _script_excerpt(project: DramaProject) -> str:
    script = project.script_text()
    if len(script) > MAX_SCRIPT_CHARS:
        return script[:MAX_SCRIPT_CHARS] + "\n\n（剧本过长，以上为前半部分）"
    return script


def _normalise_id(raw: str, prefix: str, index: int) -> str:
    slug = re.sub(r"[^0-9A-Za-z_\u4e00-\u9fff]+", "_", str(raw or "")).strip("_")
    if not slug:
        slug = f"{index:02d}"
    if slug.startswith(prefix):
        return slug
    return f"{prefix}{slug}"


# ── stage 1: bible + characters + props ─────────────────────────────────────


# ── schema marker: tells the wizard whether a project needs upgrading ──────

SCHEMA_VERSION = 2   # 2 = characters have outfits/states, scenes have variants


# ── global appearance defaults (env-overridable, not per project) ───────────

DEFAULT_BEAUTY_LEVEL = "high"
DEFAULT_BODY_PROPORTION = "7.5–8 头身"


def _env_default_beauty() -> str:
    """Global default appearance standard: ``DRAMA_BEAUTY_LEVEL``."""
    try:
        try:
            from univa.utils.env_utils import env_or_dotenv
        except ImportError:
            from utils.env_utils import env_or_dotenv
        value = str(env_or_dotenv("DRAMA_BEAUTY_LEVEL", DEFAULT_BEAUTY_LEVEL)).strip().lower()
    except Exception:
        value = DEFAULT_BEAUTY_LEVEL
    return value if value in ("high", "plain", "ugly") else DEFAULT_BEAUTY_LEVEL


def _env_default_proportion() -> str:
    """Global default head-to-body ratio: ``DRAMA_BODY_PROPORTION``."""
    try:
        try:
            from univa.utils.env_utils import env_or_dotenv
        except ImportError:
            from utils.env_utils import env_or_dotenv
        return str(env_or_dotenv("DRAMA_BODY_PROPORTION",
                                 DEFAULT_BODY_PROPORTION)).strip() \
            or DEFAULT_BODY_PROPORTION
    except Exception:
        return DEFAULT_BODY_PROPORTION


def analyze_script(project: DramaProject, style: Optional[str] = None, *,
                   log=print) -> Dict[str, Any]:
    """Derive the global consistency bible, character sheets and prop sheets."""
    script = _script_excerpt(project)

    # Style preset decides the look; it overrides whatever the model suggests.
    from .styles import DEFAULT_STYLE, STYLES, apply_style_to_bible, style_key
    existing = _read(project.bible_path, {}) or {}
    preset_key = style_key(style or existing.get("style_preset") or DEFAULT_STYLE)
    preset = STYLES[preset_key]

    user = f"""请阅读下面的短剧剧本，提炼「全局统一性要求」。这些内容会作为后续每一集、每一个镜头的固定约束。

**目标风格（必须贯彻，不要改成别的风格）**：{preset['label']}
- visual_style 用：{preset['visual_style']}
- 负面词（不要出现）：{preset['negative']}

剧本：
\"\"\"
{script}
\"\"\"

要求：
1. bible：整部剧统一的视觉与叙事设定。
   - title / logline / genre / tone
   - visual_style：**必须使用上面给定的目标风格原句**（可补充细节，但不得改成写实/3D/欧美卡通）
   - color_palette：主色 + 辅助色，给出具体颜色词
   - lighting：光线基调
   - camera_language：运镜偏好
   - aspect_ratio：默认 "16:9"
   - negative：包含上面给定的负面词
2. characters：剧本里的**主要人物**（通常 2-6 人），每人必须给出足以稳定复现的形象描述：
   - id（英文小写下划线，如 char_lin）、name、aliases（剧本中的其他称呼）
   - age、gender、appearance（脸型/发型/体型/显著特征，越具体越好）
   - outfit（**默认服装**，含颜色与材质）、personality、role（主角/配角/反派）
   - **outfits**：剧中会出现的**所有造型**（赛车服/便装/正装/颁奖礼服…），每项
     `{{id, name, description}}`；description 要写清颜色、材质、版型、配件（头盔/护具/背包等）。
     默认服装也要作为其中一项列出，id 用 `default`。
   - **穿戴在身上的装备必须单独成为一套造型**：头盔、头套、面罩、护目镜、赛车服、雨衣、
     手套、护具、绷带等，只要剧中有人穿/戴过，就要单独列一项（如 `look_helmet`：
     「黑色全盔，深色镜片遮住整张脸，只在下颌处露出一小截皮肤」）。
     **头盔/面罩这类遮脸装备尤其重要**：不单独出图，视频模型就会每镜自己想象，形象必然飘。
     同一造型在不同集重复出现时不要重复列。
   - **states**：**外观状态变化**（受伤、湿身、换发型、摘头盔后压扁的头发、熬夜胡茬…），
     每项 `{{id, name, description}}`；description 必须写清**位置与程度**
     （如「左前臂缠白色绷带，右眉骨有 3cm 结痂伤口，指节有擦伤」）。
     状态一旦出现，后续集数要一直保持——剧本里明确恢复的才不延续。
   - **beauty**：外形水准，三选一：
     - `high`（**默认**）：高颜值、五官精致、有镜头感；
     - `plain`：普通、路人感、其貌不扬（剧本明确写了长相普通/沧桑/邋遢时才用）；
     - `ugly`：刻意丑化、怪相（丑角/反派怪相才用）。
     除剧本明确要求"丑/普通"的人物外，一律用 `high`。
3. props：**贯穿多集的重要物品**（0-5 件），例如关键信物、品牌产品、赛车。没有就给空数组。
   - id（prop_xxx）、name、description（形状/材质/颜色/文字/磨损等可辨识细节）、significance
4. bible 里额外给出：
   - `beauty_level`：全剧默认外形水准（high/plain/ugly，通常 high）
   - `body_proportion`：全剧人物头身比，默认 "7.5–8 头身"（写实向；不要日漫 6 头身）

只输出如下 JSON：
{{
  "bible": {{"title": "", "logline": "", "genre": "", "tone": "", "visual_style": "", "color_palette": "", "lighting": "", "camera_language": "", "aspect_ratio": "16:9", "negative": "", "beauty_level": "high", "body_proportion": "7.5–8 头身"}},
  "characters": [{{"id": "", "name": "", "aliases": [], "age": "", "gender": "", "appearance": "", "outfit": "", "personality": "", "role": "", "beauty": "high",
                  "outfits": [{{"id": "default", "name": "", "description": ""}}],
                  "states": [{{"id": "", "name": "", "description": ""}}]}}],
  "props": [{{"id": "", "name": "", "description": "", "significance": ""}}]
}}"""
    data = _chat_json(_SYSTEM, user, max_tokens=8192, temperature=0.3)

    bible = data.get("bible") or {}
    characters = data.get("characters") or []
    props = data.get("props") or []

    for i, c in enumerate(characters, 1):
        c["id"] = _normalise_id(c.get("id") or c.get("name"), "char_", i)
        c.setdefault("aliases", [])

        # Outfits: guarantee a `default` entry that mirrors the legacy `outfit`.
        outfits = [o for o in (c.get("outfits") or []) if isinstance(o, dict)]
        for j, o in enumerate(outfits, 1):
            o["id"] = _normalise_id(o.get("id") or o.get("name"), "", j) or f"look_{j}"
            if o["id"] == "default" or o["id"].startswith("char_"):
                o["id"] = "default" if o["id"] in ("default",) else o["id"]
        if not any(o.get("id") == "default" for o in outfits):
            outfits.insert(0, {
                "id": "default",
                "name": "默认造型",
                "description": c.get("outfit") or c.get("appearance") or "",
            })
        c["outfits"] = outfits

        states = [s for s in (c.get("states") or []) if isinstance(s, dict)]
        for j, s in enumerate(states, 1):
            s["id"] = _normalise_id(s.get("id") or s.get("name"), "state_", j)
        c["states"] = states

        beauty = str(c.get("beauty") or "").strip().lower()
        c["beauty"] = beauty if beauty in ("high", "plain", "ugly") \
            else _env_default_beauty()
        c["beauty_source"] = "llm"

    for i, p in enumerate(props, 1):
        p["id"] = _normalise_id(p.get("id") or p.get("name"), "prop_", i)

    bible.setdefault("aspect_ratio", "16:9")
    bible = apply_style_to_bible(bible, preset_key)
    bible.setdefault("beauty_level", _env_default_beauty())
    bible.setdefault("body_proportion", preset["body_proportion"])
    write_json(project.bible_path, bible)
    write_json(project.characters_path, characters)
    write_json(project.props_path, props)
    project.log(f"剧本解析完成：{len(characters)} 人物 / {len(props)} 重要物品"
                f"（风格：{preset['short']}）")
    log(f"  人物 {len(characters)} 个、重要物品 {len(props)} 个，风格 {preset['label']}")
    return {"bible": bible, "characters": characters, "props": props}


# ── library upgrade for projects planned before looks/states/variants ──────

_PLAIN_HINTS = ("秃", "肥", "胖", "臃肿", "其貌不扬", "普通", "平平", "路人",
                "沧桑", "苍老", "猥琐", "憔悴")


def _infer_beauty(character: Dict[str, Any]) -> str:
    """Guess a character's appearance standard from the *looks*, not personality.

    "生活中随意邋遢" is a personality trait, not an appearance call — scanning it
    wrongly demoted the male lead to plain. Only ``appearance`` is trusted.
    """
    appearance = str(character.get("appearance") or "")
    if any(k in appearance for k in ("丑", "怪相", "畸形", "麻子")):
        return "ugly"
    if any(hint in appearance for hint in _PLAIN_HINTS):
        return "plain"
    return "high"


def upgrade_library(project: DramaProject, *, log=print) -> Dict[str, int]:
    """Backfill outfits/states and scene camera variants on an existing project.

    Projects planned before this schema existed have a single flat character image
    and one reference per location — which is exactly why outfits changed between
    shots and every racing scene looked identical. This upgrades the library in
    place (2 small LLM calls) instead of forcing a full re-plan.
    """
    characters = _read(project.characters_path, []) or []
    data = _read(project.episodes_path, {}) or {}
    scenes = data.get("scenes", []) or []
    stats = {"characters": 0, "scenes": 0}

    # Appearance standard + head-to-body ratio (defaults for older projects).
    bible = _read(project.bible_path, {}) or {}
    bible_changed = False
    if not bible.get("beauty_level"):
        bible["beauty_level"] = _env_default_beauty()
        bible_changed = True
    if not bible.get("body_proportion"):
        bible["body_proportion"] = _env_default_proportion()
        bible_changed = True
    if not bible.get("style_preset"):
        bible["style_preset"] = "live_action"
        bible_changed = True
    if bible_changed:
        write_json(project.bible_path, bible)
        project.log("库升级：补充外形水准与头身比默认值")

    beauty_added = 0
    for c in characters:
        # values coming from the planner are authoritative; everything else is
        # (re)derived so a heuristic fix actually takes effect on re-upgrade
        if c.get("beauty_source") != "llm":
            guessed = _infer_beauty(c)
            if c.get("beauty") != guessed:
                beauty_added += 1
            c["beauty"] = guessed
            c["beauty_auto"] = True
            c["beauty_source"] = "auto"
    if beauty_added:
        write_json(project.characters_path, characters)
        project.log(f"库升级：{beauty_added} 个人物补充外形水准")
        log(f"  外形水准已补充：{beauty_added} 人")

    missing_looks = [c for c in characters if not c.get("outfits")]
    if missing_looks:
        script = _script_excerpt(project)
        payload = [
            {"id": c["id"], "name": c.get("name", ""), "role": c.get("role", ""),
             "appearance": c.get("appearance", ""), "outfit": c.get("outfit", "")}
            for c in missing_looks
        ]
        user = f"""下面是一部短剧的人物表。请为每个人物补齐**造型**与**外观状态**，用于生成参考图。

剧本摘录：
\"\"\"
{script[:6000]}
\"\"\"

人物：
{json.dumps(payload, ensure_ascii=False, indent=2)}

要求：
1. outfits：该人物在剧中会出现的所有造型（至少把给定的 outfit 作为 default 一项）。
   每项 {{"id": "default" 或英文小写下划线, "name": "中文名",
           "description": "颜色+材质+版型+配件（头盔/护具/背包等），可直接用于绘图"}}
2. states：外观状态变化（受伤/湿身/换发型/摘头盔后压扁的头发…），
   每项 {{"id": "state_xxx", "name": "", "description": "位置与程度，越具体越好"}}；
   没有就给空数组。
3. 不要编造剧本里没有的剧情；拿不准的造型宁可不加。

只输出：{{"characters": [{{"id": "", "outfits": [], "states": []}}]}}"""
        result = _chat_json(_SYSTEM, user, max_tokens=8192, temperature=0.3)
        by_id = {c.get("id"): c for c in (result.get("characters") or [])}
        for c in characters:
            update = by_id.get(c["id"]) or {}
            outfits = [o for o in (update.get("outfits") or []) if isinstance(o, dict)]
            for j, o in enumerate(outfits, 1):
                o["id"] = _normalise_id(o.get("id") or o.get("name") or f"look_{j}", "", j)
            if not any(o.get("id") == "default" for o in outfits):
                outfits.insert(0, {"id": "default", "name": "默认造型",
                                   "description": c.get("outfit") or c.get("appearance", "")})
            c["outfits"] = outfits
            c["states"] = [s for s in (update.get("states") or []) if isinstance(s, dict)]
            for j, s in enumerate(c["states"], 1):
                s["id"] = _normalise_id(s.get("id") or s.get("name"), "state_", j)
            stats["characters"] += 1
        write_json(project.characters_path, characters)
        project.log(f"库升级：{len(missing_looks)} 个人物补齐造型/状态")
        log(f"  人物造型/状态已补齐：{len(missing_looks)} 人")

    # Only scenes that predate the variants schema are expanded. A new project may
    # legitimately have a single-camera scene; expanding it would waste API calls.
    thin = [s for s in scenes if "variants" not in s or not s.get("variants")]
    for start in range(0, len(thin), 6):
        batch = thin[start:start + 6]
        payload = [
            {"id": s["id"], "name": s.get("name", ""), "description": s.get("description", "")}
            for s in batch
        ]
        user = f"""下面是一部短剧的共用场景。请为每个场景拆分 **2-4 个机位/区域变体**。

场景：
{json.dumps(payload, ensure_ascii=False, indent=2)}

要求：
1. 变体是同一地点下**不同的空间位置或摄像机朝向**（例如赛道：发车直道 / 三号弯 / 维修区 / 终点线），
   不是景别切换，也不要新增地点。
2. 每个变体：{{"id": "v1", "name": "中文短名", "description": "摄像机在哪、朝哪、画面里的主要参照物与光线方向"}}。
3. 同一场景所有变体必须共享材质、色调、时间、天气与建筑结构。

只输出：{{"scenes": [{{"id": "", "variants": [{{"id": "", "name": "", "description": ""}}]}}]}}"""
        result = _chat_json(_SYSTEM, user, max_tokens=8192, temperature=0.3)
        by_id = {s.get("id"): s for s in (result.get("scenes") or [])}
        for scene in batch:
            update = by_id.get(scene["id"]) or {}
            variants = [v for v in (update.get("variants") or []) if isinstance(v, dict)]
            if variants:
                scene["variants"] = _normalise_variants({"variants": variants,
                                                         "description": scene.get("description", ""),
                                                         "name": scene.get("name", "")})
                stats["scenes"] += 1
        log(f"  场景机位已补齐：{min(start + 6, len(thin))}/{len(thin)}")

    if data.get("schema_version") != SCHEMA_VERSION:
        data["schema_version"] = SCHEMA_VERSION
        write_json(project.episodes_path, data)

    if stats["scenes"]:
        write_json(project.episodes_path, data)
        project.log(f"库升级：{stats['scenes']} 个场景补充机位变体")

    if stats["characters"] or stats["scenes"]:
        log(f"  库升级完成：人物 {stats['characters']} 个、场景 {stats['scenes']} 个")
    return stats


# ── worn-gear audit (helmet, mask, goggles …) ───────────────────────────────

_WORN_GEAR = [
    ("helmet", "头盔", ["头盔", "全盔", "安全帽"]),
    ("mask", "面罩", ["面罩", "护面", "头套"]),
    ("goggles", "护目镜", ["护目镜", "风镜"]),
    ("gloves", "手套", ["手套"]),
    ("armor", "护具", ["护具", "护甲", "护膝", "防摔服"]),
    ("raincoat", "雨衣", ["雨衣", "雨披"]),
]


_WEAR_VERBS = ("戴", "套", "扣", "穿", "披", "顶", "罩", "系", "裹")


def _gear_justified(script: str, names: List[str], keys: List[str]) -> bool:
    """True only for an explicit "<name> 戴上<gear>" style moment.

    The first version used a ±240 char window and matched almost every driver —
    it added helmets to the lawyer and the witness. A wearing verb inside a tight
    window around the gear is a much better signal.
    """
    for key in keys:
        for m in re.finditer(re.escape(key), script):
            window = script[max(0, m.start() - 60): m.end() + 20]
            if not any(n and n in window for n in names):
                continue
            if any(v in window for v in _WEAR_VERBS):
                return True
    return False


def audit_worn_equipment(project: DramaProject, *, log=print) -> int:
    """Add (or retract) a look for gear the script explicitly has someone wear.

    Worn equipment changes the silhouette completely (a helmet hides the whole
    face). Without its own reference sheet the video model invents a new helmet in
    every shot — the inconsistency reported on the racing drama. Deterministic
    keyword audit, no LLM call, and it retracts its own earlier guesses.
    """
    script = _script_excerpt(project)
    characters = _read(project.characters_path, []) or []
    added = 0
    removed = 0
    changed = False

    for character in characters:
        looks = character.setdefault("outfits", [])
        names = [character.get("name", "")] + list(character.get("aliases") or [])
        known_text = " ".join(
            [character.get("outfit", ""), character.get("appearance", "")]
            + [str(o.get("description", "")) + str(o.get("name", "")) for o in looks]
        )

        justified = {
            gid for gid, _gname, keys in _WORN_GEAR
            if _gear_justified(script, names, keys)
        }

        # retract auto-added looks that the stricter rule no longer supports
        kept = []
        for look in looks:
            lid = str(look.get("id", ""))
            if look.get("auto_added") and lid.startswith("look_") and lid[5:] not in justified:
                removed += 1
                changed = True
                continue
            kept.append(look)
        character["outfits"] = kept
        looks = kept

        for gear_id, gear_name, keys in _WORN_GEAR:
            if gear_id not in justified:
                continue
            look_id = f"look_{gear_id}"
            if any(str(o.get("id")) == look_id for o in looks):
                continue
            if any(k in known_text for k in keys):
                continue          # the default/racing look already describes it
            base = character.get("outfit") or character.get("appearance") or ""
            looks.append({
                "id": look_id,
                "name": f"{gear_name}造型",
                "description": f"{base}，佩戴{gear_name}"
                               f"（遮住头部与面部，样式、颜色必须与其它镜头完全一致）",
                "auto_added": True,
            })
            added += 1
            changed = True
            log(f"  + 补齐人物造型 {character['id']}/{look_id}（剧本明确写到{gear_name}）")

    if changed:
        write_json(project.characters_path, characters)
        project.log(f"穿戴装备审计：新增 {added} 套、撤销 {removed} 套造型")
    if removed:
        log(f"  - 撤销 {removed} 套缺乏剧本依据的装备造型")
    return added


# ── stage 2: episode plan ───────────────────────────────────────────────────


_LANGUAGE_RULES = """【短剧语言密度规则（必须遵守）】
1. 短剧不是电视剧：**不允许**用大段无语言的空镜头交代剧情，语言才是主要叙事手段。
2. 每段内容都要有"话"，四种手段混用：
   - dialogue 对白（角色之间的对话）
   - voiceover 内心独白 / 画外音叙述
   - crowd 群声反应（观众惊呼、记者追问、队友喊话、围观议论）
   - insert 插入音（无线电、电视解说、广播、电话、语音消息）
3. 允许把小说改编成适合口播的台本：压缩环境描写、合并次要场景、改写对白、
   把心理描写转成内心独白；但不得改变人物关系与关键事件。
4. 语言量参考：中文口播约 4 字/秒。台词 + 独白总字数应不低于 成片时长(秒) × 2.5。
5. 允许少量纯动作镜头（撞车、特写），但**连续两个镜头都不能没有任何语言**，
   除非该镜头是动作高潮并在 action 中写明理由。"""


def _normalise_variants(scene: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Guarantee a scene has at least one camera/area variant with a clean id."""
    variants = [v for v in (scene.get("variants") or []) if isinstance(v, dict)]
    cleaned: List[Dict[str, Any]] = []
    seen = set()
    for i, v in enumerate(variants, 1):
        vid = re.sub(r"[^0-9A-Za-z_]+", "_", str(v.get("id") or f"v{i}")).strip("_")
        vid = vid or f"v{i}"
        while vid in seen:
            vid = f"{vid}_{i}"
        seen.add(vid)
        cleaned.append({
            "id": vid,
            "name": v.get("name") or f"机位{i}",
            "description": v.get("description") or scene.get("description", ""),
        })
    if not cleaned:
        cleaned = [{
            "id": "v1",
            "name": scene.get("name") or "主视角",
            "description": scene.get("description", ""),
        }]
    return cleaned


def _split_script(script: str, size: int = 12000) -> List[str]:
    """Split a long script into paragraph-aligned chunks for batched planning.

    A 36k-character script used to blow past the 8k output budget, so the episode
    JSON was cut mid-key ("charact"). Planning in chunks keeps every response
    complete; ids are renumbered afterwards.
    """
    raw_parts: List[str] = []
    buf = ""
    for para in (script or "").split("\n\n"):
        if buf and len(buf) + len(para) > size:
            raw_parts.append(buf)
            buf = ""
        buf += para + "\n\n"
    if buf.strip():
        raw_parts.append(buf)

    # a script may be one huge paragraph: hard-split it at sentence boundaries
    parts: List[str] = []
    for part in raw_parts:
        while len(part) > size * 1.5:
            cut = part.rfind("。", 0, size)
            if cut < size // 2:
                cut = size
            parts.append(part[:cut + 1])
            part = part[cut + 1:]
        if part.strip():
            parts.append(part)
    return parts or [script or ""]


def plan_episodes(project: DramaProject, *, log=print) -> Dict[str, Any]:
    """Split the script into 1-2 minute episodes and define the shared scenes."""
    bible = _read(project.bible_path)
    characters = _read(project.characters_path, [])
    props = _read(project.props_path, [])
    # planning must see the WHOLE script (chunks handle the size); the excerpt
    # helper caps at 48k and was silently dropping the second half of long scripts
    script = project.script_text()

    cast_lines = "\n".join(
        f"- {c['id']} / {c.get('name', '')}（{c.get('role', '')}）" for c in characters
    ) or "（无）"
    prop_lines = "\n".join(
        f"- {p['id']} / {p.get('name', '')}" for p in props
    ) or "（无）"

    chunks = _split_script(script) if len(script) > 14000 else [script]
    episodes: List[Dict[str, Any]] = []
    scenes: List[Dict[str, Any]] = []
    for ci, chunk in enumerate(chunks, 1):
        part_note = ""
        if len(chunks) > 1:
            part_note = (f"\n**本次只处理第 {ci}/{len(chunks)} 段剧本**："
                         "只输出这一段内的剧集与其中新出现的场景，不要重复其它段落。\n")
        user = f"""请把下面的短剧剧本拆成剧集，并定义全剧共用的场景库。
{part_note}
剧本（第 {ci}/{len(chunks)} 段）：
\"\"\"
{chunk}
\"\"\"

已确定的人物（引用时必须使用这些 id）：
{cast_lines}

已确定的重要物品（引用时必须使用这些 id）：
{prop_lines}

要求：
1. 每集时长 60-120 秒，按剧情自然断点切分；集数自定（通常 4-12 集）。
2. 每集给出：title、summary（2-3 句，含起承转合）、characters/props/scenes（引用 id）、key_beats（3-6 个节拍）。
   另外给出 `character_states`：本集中人物的**非默认外观状态**，形如 `{{"char_lin": "state_injured"}}`，
   只在某人在本集穿着非默认服装、或带伤/湿身等状态下才写（id 见下）。
3. scenes 是**全剧共用的场景库**：同一个地点只定义一次，即使跨多集使用。
   每个场景要给出可直接用于生成场景参考图的整体描述：时间、天气、空间结构、材质、
   主要参照物、光线方向、色调；不要写人物动作。
   **每个场景必须给出 2-4 个机位/区域变体（variants）**：
   - 同一地点在不同镜头会换位置/换朝向（例如赛道：发车直道、三号弯、维修区、终点线），
     每个变体一张参考图，否则多个镜头会全部在同一个背景前拍摄，画面重复、没有移动感。
   - 每个变体：`{{"id": "v1", "name": "", "description": ""}}`；description 写清该机位的
     空间位置、摄像机朝向、画面中的主要参照物与光线方向。
   - **同一场景的所有变体必须共享材质/色调/时间/天气/建筑结构**，只是机位与区域不同。
   - 只有在剧情里确实只出现一次、且只有一个镜头的场景，才允许只给 1 个变体。
4. 所有 id 用英文小写下划线：ep01、char_xxx、prop_xxx、scene_xxx、v1/v2…
5. {_LANGUAGE_RULES}
   在拆集时就要为每集留足"说话的空间"：宁可合并次要情节，也不要拆出没有台词的集。

只输出如下 JSON：
{{
  "episodes": [{{"id": "ep01", "title": "", "summary": "", "characters": [], "props": [], "scenes": [], "target_seconds": 90, "key_beats": [], "character_states": {{}}}}],
  "scenes": [{{"id": "scene_xxx", "name": "", "description": "",
              "variants": [{{"id": "v1", "name": "", "description": ""}}]}}]
}}"""
        data = _chat_json(_SYSTEM, user, max_tokens=8192, temperature=0.4)
        batch_eps = data.get("episodes") or []
        batch_scenes = data.get("scenes") or []
        episodes.extend(batch_eps)
        scenes.extend(batch_scenes)
        if len(chunks) > 1:
            log(f"  第 {ci}/{len(chunks)} 段：+{len(batch_eps)} 集 / +{len(batch_scenes)} 场景")

    if len(chunks) > 1:
        for i, ep in enumerate(episodes, 1):
            ep["id"] = f"ep{i:02d}"

    seen_ids = set()
    unique_scenes: List[Dict[str, Any]] = []
    for sc in scenes:
        sid = sc.get("id") or sc.get("name")
        if sid in seen_ids:
            continue
        seen_ids.add(sid)
        unique_scenes.append(sc)
    scenes = unique_scenes

    for i, ep in enumerate(episodes, 1):
        ep["id"] = _normalise_id(ep.get("id") or f"ep{i:02d}", "ep", i)
        if not re.match(r"^ep\d+$", ep["id"]):
            ep["id"] = f"ep{i:02d}"
        ep.setdefault("characters", [])
        ep.setdefault("props", [])
        ep.setdefault("scenes", [])
        ep.setdefault("key_beats", [])
        ep.setdefault("character_states", {})
        ep["target_seconds"] = max(30, min(180, int(ep.get("target_seconds") or 90)))

    for i, sc in enumerate(scenes, 1):
        sc["id"] = _normalise_id(sc.get("id") or sc.get("name"), "scene_", i)
        sc["variants"] = _normalise_variants(sc)

    # Keep only scenes referenced by some episode, in first-use order.
    used: List[str] = []
    for ep in episodes:
        for sid in ep.get("scenes", []):
            if sid not in used:
                used.append(sid)
    by_id = {s["id"]: s for s in scenes}
    ordered_scenes = [by_id[s] for s in used if s in by_id]
    for sid in used:
        if sid not in by_id:
            ordered_scenes.append({
                "id": sid, "name": sid, "description": sid,
                "variants": [{"id": "v1", "name": sid, "description": sid}],
            })

    write_json(project.episodes_path, {
        "schema_version": SCHEMA_VERSION,
        "episodes_total": len(episodes),
        "episodes": episodes,
        "scenes": ordered_scenes,
    })
    project.log(f"剧集规划完成：{len(episodes)} 集 / {len(ordered_scenes)} 个共用场景")
    log(f"  共 {len(episodes)} 集、{len(ordered_scenes)} 个共用场景")
    return {"episodes": episodes, "scenes": ordered_scenes}


# ── stage 3: detailed plot for one episode ──────────────────────────────────


def plan_episode_detail(project: DramaProject, episode: Dict[str, Any], *,
                        log=print) -> Dict[str, Any]:
    """Expand an episode summary into a beat-by-beat detailed plot.

    Kept separate from the shot planner on purpose: first decide *what happens*
    (which is where story logic lives), then decide *how it is filmed*. The
    detail is persisted so later stages and the user can audit it.
    """
    bible = _read(project.bible_path, {})
    characters = {c["id"]: c for c in _read(project.characters_path, [])}
    props = {p["id"]: p for p in _read(project.props_path, [])}
    scenes = {
        s["id"]: s for s in (_read(project.episodes_path, {}) or {}).get("scenes", [])
    }

    cast = "\n".join(
        f"- {cid}: {characters.get(cid, {}).get('name', cid)}，"
        f"{characters.get(cid, {}).get('personality', '')}"
        for cid in episode.get("characters", [])
    ) or "（无）"
    scene_lines = "\n".join(
        f"- {sid}: {scenes.get(sid, {}).get('description', '')}"
        for sid in episode.get("scenes", [])
    ) or "（无）"
    prop_lines = "\n".join(
        f"- {pid}: {props.get(pid, {}).get('name', pid)}"
        for pid in episode.get("props", [])
    ) or "（无）"

    user = f"""请把下面这一集的梗概扩写成可以直接开拍的详细剧情。

剧集：{episode.get('id')} / {episode.get('title', '')}
梗概：{episode.get('summary', '')}
关键节拍：{json.dumps(episode.get('key_beats', []), ensure_ascii=False)}
目标时长：{episode.get('target_seconds', 90)} 秒
整体基调：{bible.get('genre', '')} / {bible.get('tone', '')}

人物：
{cast}

可用场景（只能在这些场景里发生）：
{scene_lines}

重要物品：
{prop_lines}

要求：
1. 按时间顺序写成 4-8 个节拍（beat），每个节拍一句话，说明「谁在什么场景做了什么、结果如何」。
2. 只使用上面列出的场景、人物、物品。
3. 情绪要有推进（起 → 承 → 转折 → 落点），最后落在一个明确的钩子上。
4. 不要写镜头语言，不要写 BGM。
5. **每个节拍必须带台词**（lines），这是短剧的核心。允许改编原著：
   压缩描写、合并次要场景、把心理描写转成独白、补写合理的对白。
   - 四种类型混用：dialogue（对白）/ voiceover（内心独白、画外音）/ crowd（群声反应）/ insert（无线电、电视解说、电话、广播）
   - 每条 `{{"type": "dialogue", "speaker": "角色id或'旁白'", "text": "台词内容"}}`
   - 台词要口语化、有信息量、有冲突，不要写成书面叙述。
6. 本集台词总字数不少于 目标时长(秒) × 2.5。
7. {_LANGUAGE_RULES}

只输出如下 JSON：
{{"detail": "整集剧情的连贯叙述（150-300字）",
  "beats": [{{"id": 1, "summary": "一句话节拍", "location": "scene_xxx", "characters": [],
              "lines": [{{"type": "dialogue", "speaker": "char_xxx", "text": ""}}]}}]}}"""
    data = _chat_json(_SYSTEM, user, max_tokens=4096, temperature=0.6)

    detail = {
        "episode": episode.get("id"),
        "detail": data.get("detail", ""),
        "beats": data.get("beats") or [],
    }
    write_json(project.episode_dir(episode["id"]) / "plot.json", detail)
    project.log(f"{episode.get('id')} 详细剧情完成（{len(detail['beats'])} 个节拍）")
    log(f"  详细剧情：{len(detail['beats'])} 个节拍")
    return detail


# ── stage 4: shots for one episode ──────────────────────────────────────────


def _clean_shots(raw: List[Any], characters: Dict[str, Any], props: Dict[str, Any],
                 episode: Dict[str, Any],
                 scenes: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """Normalise the model's shot objects: ids, durations, refs, camera variants."""
    scenes = scenes or {}
    cleaned: List[Dict[str, Any]] = []
    for i, shot in enumerate(raw, 1):
        if not isinstance(shot, dict):
            continue
        try:
            duration = int(shot.get("duration") or 6)
        except (TypeError, ValueError):
            duration = 6
        shot["id"] = i
        shot["duration"] = max(H3_MIN_SHOT, min(H3_MAX_SHOT, duration))
        scene_id = shot.get("scene") or (episode.get("scenes") or [None])[0]
        shot["scene"] = scene_id
        valid_variants = [v.get("id") for v in
                          (scenes.get(scene_id, {}).get("variants") or [])]
        variant = shot.get("scene_variant")
        if variant not in valid_variants:
            variant = valid_variants[0] if valid_variants else (variant or "v1")
        shot["scene_variant"] = variant
        shot["characters"] = [c for c in (shot.get("characters") or []) if c in characters]
        shot["props"] = [p for p in (shot.get("props") or []) if p in props]
        shot["character_states"] = _clean_states(
            shot.get("character_states"), shot["characters"], characters)
        shot.setdefault("dialogue", "")
        shot.setdefault("voiceover", "")
        shot.setdefault("crowd", "")
        shot.setdefault("insert", "")
        shot.setdefault("sfx", "")
        shot.setdefault("transition", "cut")
        # a moving shot may traverse several camera positions of the same scene
        path = [v for v in (shot.get("scene_path") or []) if v in valid_variants]
        if variant not in path:
            path.insert(0, variant)
        shot["scene_path"] = path or [variant]
        cleaned.append(shot)
    return cleaned


def spoken_text(shot: Dict[str, Any]) -> str:
    """All spoken lines of one shot (dialogue + voiceover + crowd + insert)."""
    return " ".join(str(shot.get(k) or "").strip()
                    for k in ("dialogue", "voiceover", "crowd", "insert")).strip()


def language_stats(shots: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Character counts and silent-run detection for the density requirement."""
    total_chars = 0
    silent = 0
    longest_silent_run = 0
    run = 0
    for shot in shots:
        text = spoken_text(shot)
        total_chars += len(re.sub(r"\s+", "", text))
        if text:
            run = 0
        else:
            silent += 1
            run += 1
            longest_silent_run = max(longest_silent_run, run)
    return {
        "chars": total_chars,
        "silent_shots": silent,
        "longest_silent_run": longest_silent_run,
        "shots": len(shots),
    }


def _clean_states(raw: Any, onstage: List[str],
                  characters: Dict[str, Any]) -> Dict[str, List[str]]:
    """Keep only look/state ids that really exist on the characters in this shot."""
    if not isinstance(raw, dict):
        return {}
    cleaned: Dict[str, List[str]] = {}
    for cid, ids in raw.items():
        char = characters.get(cid)
        if not char or (onstage and cid not in onstage):
            continue
        valid = {o.get("id") for o in char.get("outfits", [])}
        valid |= {s.get("id") for s in char.get("states", [])}
        wanted = ids if isinstance(ids, (list, tuple)) else [ids]
        keep = [str(i) for i in wanted if str(i) in valid]
        if keep:
            cleaned[cid] = keep
    return cleaned


# ── script stage: the whole episode's dialogue, written before cutting ──────

SPEECH_CPS = 4.2            # natural Chinese delivery ~4.2 chars/sec
MAX_LINES_PER_SHOT = 3      # a single clip cannot deliver more turns cleanly
MAX_SPEECH_SECONDS = 12.0   # leaves room for action inside a 15s clip


def _speech_seconds(text: str) -> float:
    n = len(re.sub(r"\s+", "", str(text or "")))
    return n / SPEECH_CPS if n else 0.0


def _prepare_lines(raw_lines: Any) -> List[Dict[str, Any]]:
    """Normalise script lines: sequential ids, speech seconds, clean text."""
    lines: List[Dict[str, Any]] = []
    for item in raw_lines or []:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or "").strip()
        if not text:
            continue
        lines.append({
            "id": len(lines) + 1,
            "type": str(item.get("type") or "dialogue"),
            "speaker": str(item.get("speaker") or ""),
            "text": text,
            "beat": item.get("beat"),
            "seconds": round(_speech_seconds(text), 2),
        })
    return lines


def _lines_from_beats(detail: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Fallback when no script stage ran: flatten each beat's line list."""
    raw: List[Dict[str, Any]] = []
    for beat in (detail or {}).get("beats", []):
        for line in (beat.get("lines") or []):
            if isinstance(line, dict):
                raw.append(line)
    return _prepare_lines(raw)


def plan_episode_script(project: DramaProject, episode: Dict[str, Any],
                        detail: Optional[Dict[str, Any]] = None, *,
                        log=print) -> Dict[str, Any]:
    """Write the episode's complete continuous script, before any cutting.

    Dialogue used to be written per beat and then re-distributed by the shot
    planner; that produced 10-second shots carrying six exchanges. Writing the
    whole script first — with a speaking-rate budget per line — lets the cut
    stage keep lines intact and keep question/answer pairs adjacent.
    """
    if detail is None:
        detail = _read(project.episode_dir(episode["id"]) / "plot.json", {}) or {}
    bible = _read(project.bible_path, {}) or {}
    characters = {c["id"]: c for c in _read(project.characters_path, []) or []}
    target = int(episode.get("target_seconds") or 90)
    lo, hi = int(target * 2.4), int(target * 3.2)

    beats = detail.get("beats") or []
    beat_block = "\n".join(
        f"{i}. [{b.get('location', '')}] {b.get('summary', '')}"
        for i, b in enumerate(beats, 1)
    ) or "（无）"

    cast = "\n".join(
        f"- {cid}: {characters.get(cid, {}).get('name', cid)}"
        f"（{characters.get(cid, {}).get('personality', '')}）"
        for cid in episode.get("characters", [])
    ) or "（无）"

    prompt = f"""请为这一集写一份**完整、连续、可以只听台词就听懂故事**的台本。

剧集：{episode.get('id')} / {episode.get('title', '')}
概要：{episode.get('summary', '')}
详细剧情：{detail.get('detail', '')}
节拍（按顺序覆盖）：
{beat_block}
目标时长：{target} 秒
基调：{bible.get('genre', '')} / {bible.get('tone', '')}

人物（说话人请用**姓名**）：
{cast}

要求：
1. 按时间顺序写出整集所有"说出来的话"，一条一行，前后连贯、有来有回。
2. **只写台词**，不要写动作、场景、镜头、括号说明或字幕。
3. `type` 只能是 dialogue（对白）/ voiceover（内心独白、画外音）/ crowd（群声反应）/
   insert（无线电、电视解说、电话、广播）。
4. `speaker` 写**人物姓名**（不要写 char_xxx 这种 id）；旁白写"旁白"，群声写"观众""记者"等。
5. **单条不超过 26 字**（约 6 秒）。太长就拆成两条，不要写长段独白。
6. 全集合计 **{lo}-{hi} 字**。对白要口语化、有信息量、有冲突。
7. 问答必须相邻：问句之后紧跟答句，中间不要插入无关发言。
8. 不要用"他/她"导致指代不清；关键信息要被人名或明确措辞说清。
9. 每行标注它属于第几个节拍（beat，从 1 开始）。

只输出如下 JSON：
{{"lines": [{{"type": "dialogue", "speaker": "林焰", "text": "", "beat": 1}}]}}"""

    data = _chat_json(_SYSTEM, prompt, max_tokens=8192, temperature=0.6)
    lines = _prepare_lines(data.get("lines"))
    if not lines:
        fallback = _lines_from_beats(detail)
        if not fallback:
            raise RuntimeError("台本生成失败：模型没有返回任何台词")
        lines = fallback

    total_chars = sum(len(re.sub(r"\s+", "", ln["text"])) for ln in lines)
    script = {
        "episode": episode.get("id"),
        "target_seconds": target,
        "chars": total_chars,
        "speech_seconds": round(sum(ln["seconds"] for ln in lines), 1),
        "lines": lines,
    }
    write_json(project.episode_dir(episode["id"]) / "script.json", script)
    project.log(f"{episode.get('id')} 台本完成：{len(lines)} 条 / {total_chars} 字")
    log(f"  台本：{len(lines)} 条台词，{total_chars} 字，"
        f"朗读约 {script['speech_seconds']}s")
    if total_chars < lo:
        log(f"    ⚠️ 台词量偏少（目标 ≥{lo} 字）")
    return script


# ── shot stage: cut the script, never rewrite it ────────────────────────────


def _speaker_name(speaker: str, characters: Dict[str, Any]) -> str:
    char = characters.get(speaker)
    return char.get("name", speaker) if char else (speaker or "旁白")


def _lines_to_fields(line_ids: List[int], by_id: Dict[int, Dict[str, Any]],
                     characters: Dict[str, Any]) -> Dict[str, str]:
    """Render one shot's lines into the four spoken fields, using real names."""
    buckets: Dict[str, List[str]] = {"dialogue": [], "voiceover": [], "crowd": [], "insert": []}
    for lid in line_ids:
        line = by_id.get(lid)
        if not line:
            continue
        kind = line["type"] if line["type"] in buckets else "dialogue"
        buckets[kind].append(f"{_speaker_name(line['speaker'], characters)}：{line['text']}")
    return {k: "\n".join(v) for k, v in buckets.items()}


def _split_by_budget(raw: Dict[str, Any], ids: List[int],
                     by_id: Dict[int, Dict[str, Any]]) -> List[tuple]:
    """Split an over-loaded shot into chunks that one clip can actually deliver."""
    if not ids:
        return [(raw, [])]
    chunks: List[List[int]] = []
    current: List[int] = []
    seconds = 0.0
    for lid in ids:
        add = by_id.get(lid, {}).get("seconds", 0.0)
        if current and (len(current) >= MAX_LINES_PER_SHOT
                        or seconds + add > MAX_SPEECH_SECONDS):
            chunks.append(current)
            current, seconds = [], 0.0
        current.append(lid)
        seconds += add
    if current:
        chunks.append(current)

    out = []
    for i, chunk in enumerate(chunks):
        shot = dict(raw)
        if i:
            shot["action"] = (str(raw.get("action") or "") + "（接续）").strip()
        out.append((shot, chunk))
    return out


def _thin_descriptions(shots: List[Dict[str, Any]]) -> List[int]:
    """Shots whose visual description is too short to control generation."""
    thin: List[int] = []
    for shot in shots:
        action = str(shot.get("action") or "")
        setting = str(shot.get("setting") or "")
        camera = str(shot.get("camera") or "")
        if len(action) < 40 or len(setting) < 15 or len(camera) < 12:
            thin.append(shot.get("id"))
    return thin


def _coverage_ok(shots: List[Dict[str, Any]], total: int) -> bool:
    seen = [lid for s in shots for lid in (s.get("line_ids") or [])]
    return seen == list(range(1, total + 1))


def _plan_shots_from_script(parsed: List[Any], lines: List[Dict[str, Any]],
                            characters: Dict[str, Any], props: Dict[str, Any],
                            episode: Dict[str, Any], scenes: Dict[str, Any],
                            target: int, log=print) -> Optional[List[Dict[str, Any]]]:
    """Build shots from ``line_range`` cut points, repairing gaps deterministically."""
    by_id = {ln["id"]: ln for ln in lines}
    total = len(lines)

    entries = []
    for order, raw in enumerate(parsed):
        if not isinstance(raw, dict):
            continue
        rng = raw.get("line_range")
        start = end = 0
        if isinstance(rng, (list, tuple)) and len(rng) == 2:
            try:
                start, end = int(rng[0]), int(rng[1])
            except (TypeError, ValueError):
                start = end = 0
        entries.append((start or 10 ** 6, order, raw, start, end))
    entries.sort(key=lambda x: (x[0], x[1]))

    # walk in order, filling gaps so every line is covered exactly once
    expected = 1
    assigned: List[tuple] = []
    for _key, _order, raw, start, end in entries:
        if not start or not end:
            assigned.append((raw, []))
            continue
        start = max(1, min(start, total))
        end = max(start, min(end, total))
        if start > expected:                 # model skipped lines: pull them in
            start = expected
        elif start < expected:               # overlap: never repeat a covered line
            start = min(expected, total)
        if end < start:
            end = start
        assigned.append((raw, list(range(start, end + 1))))
        expected = end + 1

    missing = [i for i in range(1, total + 1)
               if i not in {lid for _r, ids in assigned for lid in ids}]
    if missing:
        if assigned and assigned[-1][1]:
            raw, ids = assigned[-1]
            assigned[-1] = (raw, ids + [i for i in missing if i > max(ids)])
        else:
            raw = assigned[-1][0] if assigned else {}
            assigned.append((raw, missing))

    built: List[Dict[str, Any]] = []
    for raw, ids in assigned:
        for shot_raw, chunk in _split_by_budget(raw, ids, by_id):
            speech = sum(by_id[i]["seconds"] for i in chunk)
            planned = int(shot_raw.get("duration") or 0)
            if chunk:
                # prefer fewer, longer shots: 8-12s is the sweet spot
                duration = max(6, min(H3_MAX_SHOT, round(speech + 3.0)))
            else:
                duration = max(6, min(H3_MAX_SHOT, planned or 6))
            fields = _lines_to_fields(chunk, by_id, characters)
            speakers = [ln["speaker"] for ln in
                        (by_id[i] for i in chunk) if ln.get("speaker") in characters]
            onstage = [c for c in dict.fromkeys(
                list(shot_raw.get("characters") or []) + speakers) if c in characters]
            built.append({
                "duration": duration,
                "line_ids": chunk,
                "scene": shot_raw.get("scene"),
                "scene_variant": shot_raw.get("scene_variant"),
                "scene_path": shot_raw.get("scene_path"),
                "characters": onstage,
                "character_states": shot_raw.get("character_states") or {},
                "props": shot_raw.get("props") or [],
                "setting": shot_raw.get("setting", ""),
                "action": shot_raw.get("action", ""),
                "camera": shot_raw.get("camera", ""),
                "sfx": shot_raw.get("sfx", ""),
                "transition": "cut",
                **fields,
            })

    cleaned = _clean_shots(built, characters, props, episode, scenes)
    if not cleaned:
        return None
    if not _coverage_ok(cleaned, total):
        return None
    return cleaned


def plan_shots(project: DramaProject, episode: Dict[str, Any], *,
               detail: Optional[Dict[str, Any]] = None,
               script: Optional[Dict[str, Any]] = None,
               log=print) -> List[Dict[str, Any]]:
    """Cut one episode's script into shots.

    The script is authoritative. The planner only chooses ``line_range`` cut
    points, so dialogue can never be rewritten, reordered, duplicated or dropped,
    and a line is never split across two shots.
    """
    bible = _read(project.bible_path, {}) or {}
    characters = {c["id"]: c for c in _read(project.characters_path, []) or []}
    props = {p["id"]: p for p in _read(project.props_path, []) or []}
    scenes = {s["id"]: s for s in (_read(project.episodes_path, {}) or {}).get("scenes", [])}

    if detail is None:
        detail = _read(project.episode_dir(episode["id"]) / "plot.json", {}) or {}
    if script is None:
        script = _read(project.episode_dir(episode["id"]) / "script.json", {}) or {}

    lines = _prepare_lines(script.get("lines")) if script else []
    if not lines:
        lines = _lines_from_beats(detail)

    beat_block = "\n".join(
        f"{i}. [{b.get('location', '')}] {b.get('summary', '')}"
        for i, b in enumerate(detail.get("beats") or [], 1)
    ) or "（无）"

    cast = "\n".join(
        f"- {cid}: {characters.get(cid, {}).get('name', cid)}\n"
        f"    造型（outfit id）: " + "、".join(
            f"{o.get('id')}={o.get('name', '')}" for o in characters.get(cid, {}).get("outfits", [])
        ) + "\n"
        f"    状态（state id）: " + ("、".join(
            f"{s.get('id')}={s.get('name', '')}" for s in characters.get(cid, {}).get("states", [])
        ) or "（无）")
        for cid in episode.get("characters", [])
    ) or "（本集无固定人物）"
    prop_lines = "\n".join(
        f"- {pid}: {props.get(pid, {}).get('description', '')}"
        for pid in episode.get("props", [])
    ) or "（无）"
    scene_lines = "\n".join(
        f"- {sid}: {scenes.get(sid, {}).get('name', '')} — {scenes.get(sid, {}).get('description', '')}\n"
        f"    可用机位（scene_variant）: " + "；".join(
            f"{v.get('id')}={v.get('name', '')}（{str(v.get('description', ''))[:60]}）"
            for v in scenes.get(sid, {}).get("variants", [])
        )
        for sid in episode.get("scenes", [])
    ) or "（无）"

    line_block = "\n".join(
        f'{ln["id"]}. [{ln["type"]}] {_speaker_name(ln["speaker"], characters)}'
        f'（约 {ln["seconds"]}s）{ln["text"]}'
        for ln in lines
    ) or "（无台词，纯动作集）"

    target = int(episode.get("target_seconds") or 90)
    lo, hi = int(target * 0.85), int(target * 1.15)

    prompt = f"""请把本集**已经定稿的台本**切成镜头。台词不可改写，你只需要决定切点。

剧集信息：
- id: {episode.get('id')}
- 标题: {episode.get('title', '')}
- 概要: {episode.get('summary', '')}
- 目标成片时长: {target} 秒
- 剧情节拍：
{beat_block}

台本（每条已编号，`约 x s` 是朗读时长，总计 {sum(int(ln['seconds']) for ln in lines)}s）：
{line_block}

全局视觉设定：
- visual_style: {bible.get('visual_style', '')}
- color_palette: {bible.get('color_palette', '')}
- lighting: {bible.get('lighting', '')}
- camera_language: {bible.get('camera_language', '')}
- negative: {bible.get('negative', '')}

本集人物（含造型/状态 id）：
{cast}

本集重要物品：
{prop_lines}

本集可用场景（scene 只能填这些 id）：
{scene_lines}

要求：
1. 用 `line_range: [起, 止]` 指认每个镜头覆盖的台词行号（**含首尾**）。
   - 必须是**连续区间**，不能跳行；
   - 整集所有行必须**恰好被覆盖一次**，顺序不变；
   - **一句台词绝不能拆到两个镜头里**。
2. 单个镜头最多 **{MAX_LINES_PER_SHOT} 行**台词，且台词朗读总时长 ≤ **{MAX_SPEECH_SECONDS} 秒**
   （要给画面动作留时间，否则配音会赶、会重叠）。
   **尽量少切**：除非叙事确实需要，一镜不要低于 6 秒（优先 8–12 秒）；
   宁可用一个长镜头把一段戏演完，也不要把一场戏拆成很多碎镜头。
3. 允许最多 1 个纯动作镜头（`line_range: []`），但不得连续两个；动作镜头要在 action 写明理由。
4. **每个镜头只是一次连续拍摄**：action 只描述**一段连续的动作过程**，
   不要在一镜里写多段动作、多次转身、多次场景变化，也不要写"镜头切到…"，
   否则模型会在片段内部自己快切。
4b. 每个镜头必须指定 `scene_variant`（只能填该 scene 下的机位 id），
   同一场景的连续镜头尽量换机位以体现空间移动。
5. 每个镜头必须指定 `character_states`：本镜人物的非默认造型/状态
   （形如 `{{"char_lin": ["outfit_race_suit", "state_injured"]}}`）；
   戴头盔/面罩的镜头必须指定对应造型 id，否则头盔样式会每镜乱变。
6. **画面描述必须细到能直接拍**（这是控制力的关键，不能只写一句话）：
   - `setting`（≥15 字）：时间、地点、天气、光线方向、环境里的具体参照物；
   - `action`（≥40 字）：**起—中—收**三段——开始时的姿态/位置、过程中的具体动作与表情、
     结束时的动作落点；要写清谁对谁做、手/身体怎么动、和道具/环境的接触；
   - `camera`（≥12 字）：景别 + 机位高度/角度 + 一次运镜（推/拉/摇/移/跟，只选一个）；
   - `sfx`：环境音与动作音，不要写音乐。不要写台词文本。
7. 若本镜在同一场景内发生空间移动，用 `scene_path` 按顺序列出经过的机位。
8. 不要写 BGM，不要写任何字幕/文字。
9. transition 固定 "cut"。

只输出如下 JSON：
{{"shots": [{{"line_range": [1, 2], "scene": "scene_xxx", "scene_variant": "v1",
             "scene_path": ["v1"], "characters": [], "character_states": {{}}, "props": [],
             "setting": "", "action": "", "camera": "", "sfx": "", "transition": "cut"}}]}}"""

    data = _chat_json(_SYSTEM, prompt, max_tokens=8192, temperature=0.4)
    parsed = data.get("shots") or []

    cleaned: List[Dict[str, Any]] = []
    if lines and any(isinstance(s, dict) and "line_range" in s for s in parsed):
        cleaned = _plan_shots_from_script(parsed, lines, characters, props,
                                          episode, scenes, target, log=log) or []
        if not cleaned:
            log("    ⚠️ 切点无效（漏行/跳行），重切一次…")
            retry_prompt = prompt + (
                "\n\n【修正】上一次的 line_range 没有完整覆盖台本：必须从 1 到 "
                f"{len(lines)} 连续覆盖、每条恰好一次。请重新给出切点。")
            try:
                retry = _chat_json(_SYSTEM, retry_prompt, max_tokens=8192, temperature=0.3)
                cleaned = _plan_shots_from_script(
                    retry.get("shots") or [], lines, characters, props,
                    episode, scenes, target, log=log) or []
            except Exception:
                cleaned = []
        if cleaned:
            thin = _thin_descriptions(cleaned)
            if thin and len(thin) * 3 > len(cleaned):
                log(f"    ⚠️ {len(thin)} 个镜头画面描述过简（{thin}），补写一次…")
                retry_prompt = prompt + (
                    "\n\n【修正】上一次这些镜头的 setting/action/camera 太简略："
                    f"{thin}。请按第 6 条重写：action 必须写清「起—中—收」三段、"
                    "≥40 字，setting ≥15 字，camera ≥12 字；台词范围、镜头数量、"
                    "场景机位保持不变。")
                try:
                    retry = _chat_json(_SYSTEM, retry_prompt, max_tokens=8192,
                                       temperature=0.35)
                    better = _plan_shots_from_script(
                        retry.get("shots") or [], lines, characters, props,
                        episode, scenes, target, log=log) or []
                    if better and len(_thin_descriptions(better)) < len(thin):
                        cleaned = better
                except Exception:
                    pass

        if cleaned:
            total_speech = sum(ln["seconds"] for ln in lines)
            log(f"  切分完成：{len(lines)} 条台词 → {len(cleaned)} 个镜头，"
                f"朗读 {total_speech:.1f}s / 成片 {total_of(cleaned)}s")
            cleaned, total = _rebalance_shots(cleaned, target)
            log(f"  成片约 {total}s（目标 {target}s）")
            return cleaned

    # ── legacy path: model returned full shots with dialogue text ──
    cleaned = _clean_shots(parsed, characters, props, episode, scenes)
    if not cleaned:
        raise RuntimeError("分镜规划返回空列表")

    attempt = 1
    while attempt < 3:
        total = total_of(cleaned)
        if lo <= total <= hi:
            break
        attempt += 1
        correction = (
            f"\n\n【修正】上一次给了 {len(cleaned)} 个镜头、合计 {total} 秒，"
            f"不在 {lo}-{hi} 秒区间内。请重新拆分，让总时长落在 {lo}-{hi} 秒。"
        )
        log(f"    总时长 {total}s 不在 {lo}-{hi}s 内，第 {attempt} 次尝试…")
        try:
            retry = _chat_json(_SYSTEM, prompt + correction, max_tokens=8192, temperature=0.5)
        except Exception:
            break
        candidate = _clean_shots(retry.get("shots") or [], characters, props, episode, scenes)
        if candidate:
            cleaned = candidate

    stats = language_stats(cleaned)
    budget = int(target * 2.5)
    if stats["chars"] < budget * 0.6:
        log(f"    台词量偏少（{stats['chars']} 字 / 目标 ≥{budget} 字），请求补写…")
        correction = (
            f"\n\n【修正】本集台词只有 {stats['chars']} 字，远低于要求（≥{budget} 字），"
            "空镜头太多。请保持镜头数量与总时长基本不变，大幅补写台词。"
        )
        try:
            retry = _chat_json(_SYSTEM, prompt + correction, max_tokens=8192, temperature=0.6)
            candidate = _clean_shots(retry.get("shots") or [], characters, props,
                                     episode, scenes)
            if candidate and language_stats(candidate)["chars"] > stats["chars"]:
                cleaned = candidate
                stats = language_stats(cleaned)
        except Exception:
            pass

    log(f"  台词统计：{stats['chars']} 字（目标 ≥{budget}），"
        f"无语言镜头 {stats['silent_shots']}/{stats['shots']}")
    cleaned, total = _rebalance_shots(cleaned, target)
    log(f"  本集 {len(cleaned)} 个镜头，成片约 {total}s（目标 {target}s）")
    if total < target * 0.85:
        log(f"    ⚠️ 镜头数不足：{len(cleaned)} 个镜头最多只能凑 "
            f"{len(cleaned) * H3_MAX_SHOT}s，成片会短于目标 {target}s")
    return cleaned

H3_MAX_SHOT = 15
H3_MIN_SHOT = 4


def total_of(shots: List[Dict[str, Any]]) -> int:
    return sum(int(s.get("duration") or 0) for s in shots)


def _rebalance_shots(shots: List[Dict[str, Any]], target: int) -> tuple:
    """Last-resort backstop: rescale durations so the runtime lands near *target*.

    The model decides the split; this only runs when its plan misses the target by
    more than 15%. Scaling is **proportional**, so the relative pacing it chose
    ("2s insert vs 9s master") is preserved, and the shot count is never changed.
    """
    if not shots:
        return shots, 0

    lo, hi = int(target * 0.85), int(target * 1.15)
    total = total_of(shots)
    if total <= 0:
        return shots, 0
    if lo <= total <= hi:
        return shots, total

    factor = target / total
    for s in shots:
        s["duration"] = max(H3_MIN_SHOT, min(H3_MAX_SHOT, round(s["duration"] * factor)))
    total = total_of(shots)

    # Integer rounding + clamping can leave the total a second or two outside the
    # window; nudge the shortest/longest shots until it is inside. Never add shots.
    guard = 0
    while total < lo and guard < 500:
        guard += 1
        candidate = next((s for s in shots if s["duration"] < H3_MAX_SHOT), None)
        if candidate is None:
            break
        candidate["duration"] += 1
        total += 1

    guard = 0
    while total > hi and guard < 500:
        guard += 1
        candidate = next((s for s in shots if s["duration"] > H3_MIN_SHOT), None)
        if candidate is None:
            break
        candidate["duration"] -= 1
        total -= 1

    return shots, total


# ── tiny helper ─────────────────────────────────────────────────────────────


def _read(path, default=None):
    from .project import read_json
    return read_json(path, default)
