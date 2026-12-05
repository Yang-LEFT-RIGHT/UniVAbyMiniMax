"""Generate one episode: assets → shots → per-shot clips → merged episode."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from .assets import resolve_episode_assets, variant_key
from .flowchart import compose_flow_chart
from .planning import plan_episode_detail, plan_episode_script, plan_shots
from .project import DramaProject, read_json, write_text

try:
    from univa.utils.H3_api import multimodal_reference_video_generate, get_last_image_error
    from univa.utils.video_process import smart_merge_videos, get_video_duration_seconds
    from univa.config.config import config
    from univa.utils.env_utils import env_flag
except ImportError:  # pragma: no cover
    from utils.H3_api import multimodal_reference_video_generate, get_last_image_error
    from utils.video_process import smart_merge_videos, get_video_duration_seconds
    from config.config import config
    from utils.env_utils import env_flag

MAX_REFS = 9  # H3 hard limit


def _ids_of(value: Any) -> List[str]:
    """Normalise a ``character_states`` entry (str or list) to a list of ids."""
    if not value:
        return []
    if isinstance(value, str):
        return [value]
    return [str(v) for v in value if v]


def _scene_key(shot: Dict[str, Any]) -> str:
    """``(scene, camera variant)`` key used by the asset map."""
    scene = shot.get("scene") or ""
    if not scene:
        return ""
    return f"{scene}__{shot.get('scene_variant') or 'v1'}"


def _look_note(shot: Dict[str, Any], chars_by_id: Dict[str, Any]) -> str:
    """Human-readable look/state line for the shot prompt."""
    parts: List[str] = []
    for cid, ids in (shot.get("character_states") or {}).items():
        char = chars_by_id.get(cid) or {}
        looks = {o.get("id"): o for o in char.get("outfits", [])}
        states = {s.get("id"): s for s in char.get("states", [])}
        name = char.get("name", cid)
        bits = []
        for i in _ids_of(ids):
            if i in looks:
                bits.append(f"造型：{looks[i].get('name', i)}"
                            f"（{looks[i].get('description', '')}）")
            if i in states:
                bits.append(f"状态：{states[i].get('name', i)}"
                            f"（{states[i].get('description', '')}）")
        if bits:
            parts.append(f"{name} — " + "；".join(bits))
    return " / ".join(parts)


def _flow_label(project: DramaProject, key: str) -> str:
    """Readable 'scene · camera' label for a ``scene__variant`` key."""
    sid, _, vid = key.partition("__")
    scenes = {
        s["id"]: s
        for s in (read_json(project.episodes_path, {}) or {}).get("scenes", [])
    }
    scene = scenes.get(sid) or {}
    variant = next((v for v in scene.get("variants", []) if v.get("id") == vid), {})
    return f"{scene.get('name') or sid} · {variant.get('name') or vid}"


def _flow_labels(project: DramaProject, order: List[str], *, log=print) -> Dict[str, str]:
    """Readable names for the flow chart (scene name · camera name)."""
    scenes = {
        s["id"]: s
        for s in (read_json(project.episodes_path, {}) or {}).get("scenes", [])
    }
    labels: Dict[str, str] = {}
    for key in order:
        sid, _, vid = key.partition("__")
        scene = scenes.get(sid) or {}
        variant = next(
            (v for v in scene.get("variants", []) if v.get("id") == vid), {}
        )
        scene_name = scene.get("name") or sid
        variant_name = variant.get("name") or vid
        labels[key] = f"{scene_name} · {variant_name}"
    return labels


def _video_key() -> str:
    cfg = (config.get("mcp_config") or {}).get("video_gen") or {}
    return cfg.get("h3_api") or ""


def _dry_run() -> bool:
    return env_flag("DRAMA_DRY_RUN", False)


def _placeholder_clip(path: Path, seconds: int) -> bool:
    from univa.utils.video_process import _get_ffmpeg_exe  # noqa: WPS437 (internal helper)
    ff = _get_ffmpeg_exe()
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ff, "-f", "lavfi", "-i", f"color=c=0xDDDDDD:s=1344x768:d={seconds}:r=24",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-y", str(path),
    ]
    subprocess.run(cmd, capture_output=True)
    return path.exists() and path.stat().st_size > 0


def _legend(entries: List[Dict[str, str]]) -> str:
    if not entries:
        return ""
    lines = ["REFERENCE IMAGES (in the order supplied):"]
    for i, entry in enumerate(entries, 1):
        lines.append(f"- Image {i} is {entry['desc']}.")
    return "\n".join(lines) + "\n\n"


def _shot_prompt(shot: Dict[str, Any], bible: Dict[str, Any], ep: Dict[str, Any],
                 look_note: str = "") -> str:
    style = [
        bible.get("visual_style", ""),
        f"主色调：{bible['color_palette']}" if bible.get("color_palette") else "",
        f"光线：{bible['lighting']}" if bible.get("lighting") else "",
        f"运镜：{bible['camera_language']}" if bible.get("camera_language") else "",
        f"避免：{bible['negative']}" if bible.get("negative") else "",
    ]
    body = [
        f"《{ep.get('title', ep.get('id', ''))}》第 {shot.get('id')} 个镜头。",
        f"场景：{shot.get('setting', '')}",
        f"动作：{shot.get('action', '')}",
        f"镜头设计：{shot.get('camera', '')}",
    ]
    if look_note:
        body.append(f"人物造型/状态（必须与对应参考图一致）：{look_note}")
    ratio = bible.get("body_proportion")
    if not ratio:
        try:
            from univa.utils.env_utils import env_or_dotenv
        except ImportError:
            from utils.env_utils import env_or_dotenv
        ratio = env_or_dotenv("DRAMA_BODY_PROPORTION", "7.5–8 头身")
    body.append(
        f"人物外形：与参考图完全一致；头身比约 {ratio}，肩宽约 2 头，腿长明显长于上半身；"
        "**禁止**大头、短腿、五短身材、身材走形。高颜值人物保持精致五官与干净妆发，"
        "普通/丑化人物按设定处理、不要美化。"
    )
    if shot.get("dialogue"):
        body.append(f"台词（角色在画面里说）：{shot['dialogue']}")
    if shot.get("voiceover"):
        body.append(f"内心独白/画外音（不出现在画面里）：{shot['voiceover']}")
    if shot.get("crowd"):
        body.append(f"群声反应：{shot['crowd']}")
    if shot.get("insert"):
        body.append(f"插入音（无线电/电视/电话）：{shot['insert']}")
    if shot.get("sfx"):
        body.append(f"环境音/音效：{shot['sfx']}")
    try:
        from .styles import get_style
        preset = get_style(bible.get("style_preset"))
        body.append(f"画面风格：{'；'.join(s for s in style if s)}；{preset['shot_suffix']}")
    except Exception:
        body.append("画面风格：" + "；".join(s for s in style if s))
    return (
        "EDIT: this clip is ONE continuous take — a single camera move, no cuts, no "
        "montage, no scene change inside the clip. Do not continue any previous shot's "
        "framing; compose this shot on its own.\n"
        "AUDIO: on-screen dialogue, voice-over and natural diegetic sound only. Do NOT "
        "generate background music, a score, or any non-diegetic music.\n"
        "TEXT: absolutely NO on-screen text of any kind — no subtitles, no captions, no "
        "titles, no lower-thirds, no watermarks, no readable phone/scoreboard/banner text. "
        "Subtitles are added later in post; anything burned into this clip is a defect.\n\n"
        + "\n".join(body)
    )


def _copy_to_refs(path: Path, refs_dir: Path) -> Optional[str]:
    if not path or not Path(path).exists():
        return None
    refs_dir.mkdir(parents=True, exist_ok=True)
    target = refs_dir / Path(path).name
    try:
        if not target.exists() or target.stat().st_size != Path(path).stat().st_size:
            shutil.copyfile(path, target)
        return str(target)
    except Exception:
        return str(path)


def _session_logger():
    """Unified session logger (may be None when drama runs headless)."""
    try:
        try:
            from univa.utils.session_logger import get_current_logger
        except ImportError:
            from utils.session_logger import get_current_logger
        return get_current_logger()
    except Exception:
        return None


def _clip_ok(path: Path, planned_seconds: int) -> bool:
    """Is an existing clip usable for resume? (exists, non-empty, right length)"""
    try:
        if not path.exists() or path.stat().st_size <= 0:
            return False
        try:
            from univa.utils.video_process import get_video_duration_seconds
        except ImportError:
            from utils.video_process import get_video_duration_seconds
        actual = float(get_video_duration_seconds(str(path)) or 0.0)
        return actual <= 0 or abs(actual - float(planned_seconds)) <= 1.0
    except Exception:
        return path.exists() and path.stat().st_size > 0


def _write_trace(ep_dir: Path, ep_id: str, shots: List[Dict[str, Any]],
                 trace_shots: List[Dict[str, Any]], started_at: float, *,
                 result: Dict[str, Any], resumed: bool, sess,
                 status: str = "complete") -> None:
    """Persist a machine-readable trace of this episode run.

    Written **incrementally** (after every shot) so a run that is interrupted,
    still in progress, or partially failed always leaves a current ``trace.json``
    behind — not a stale copy from the previous run.

    Everything human-readable (full prompts, LLM I/O) already lives in the single
    session log under the project; this file is the structured index of it.
    """
    try:
        project_root = ep_dir.parents[1]     # <project>/episodes/epNN -> <project>
        done = len(trace_shots)
        trace = {
            "episode": ep_id,
            "status": status,                 # running | complete | interrupted | failed
            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "started_at": datetime.fromtimestamp(started_at).strftime("%Y-%m-%d %H:%M:%S"),
            "finished_at": (datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                            if status in ("complete", "interrupted", "failed") else ""),
            "elapsed_s": round(time.time() - started_at, 1),
            "resumed": bool(resumed),
            "progress": f"{done}/{len(shots)}",
            "planned_shots": len(shots),
            "planned_seconds": sum(int(s.get("duration") or 0) for s in shots),
            "result": result,
            "shots": trace_shots,
            "logs": {
                "episode": str(ep_dir / "log.txt"),
                "project": str(project_root / "project_log.txt"),
                "everything": str(project_root / "logs" / f"drama_{project_root.name}.log"),
            },
        }
        write_text(ep_dir / "trace.json",
                   json.dumps(trace, ensure_ascii=False, indent=2))
    except Exception:
        pass


def _ensure_last_frame(clip: Path, folder: Path) -> Optional[Path]:
    """Extract (and cache) the final frame of *clip* as ``lastframe.jpg``."""
    if not clip or not clip.exists():
        return None
    out = folder / "lastframe.jpg"
    try:
        if out.exists() and out.stat().st_size > 0 and \
                out.stat().st_mtime >= clip.stat().st_mtime:
            return out
    except OSError:
        pass

    try:
        try:
            from univa.utils.video_process import save_last_frame_decord
        except ImportError:
            from utils.video_process import save_last_frame_decord
        save_last_frame_decord(str(clip), output_path=str(out))
    except Exception:
        try:
            try:
                from univa.utils.video_process import _get_ffmpeg_exe
            except ImportError:
                from utils.video_process import _get_ffmpeg_exe
            subprocess.run(
                [_get_ffmpeg_exe(), "-sseof", "-0.5", "-i", str(clip),
                 "-frames:v", "1", "-q:v", "2", "-y", str(out)],
                capture_output=True,
            )
        except Exception:
            return None
    if not out.exists() or out.stat().st_size == 0:
        return None
    # keep the reference small enough to upload as a data URI
    try:
        from PIL import Image
        with Image.open(out) as img:
            img = img.convert("RGB")
            if img.width > 1280:
                img = img.resize((1280, round(img.height * 1280 / img.width)))
            img.save(out, "JPEG", quality=88)
    except Exception:
        pass
    return out


def _stage(sess, text: str) -> None:
    print(text)
    if sess:
        sess.log_note(text.strip(), tag="stage")


def generate_episode(
    project: DramaProject,
    episode: Dict[str, Any],
    *,
    resolution: str = "768P",
    resume: bool = False,
    log=print,
) -> Dict[str, Any]:
    """Run the pipeline for one episode and return a summary dict.

    With ``resume=True`` the previous shot plan is reloaded and every clip that
    already exists on disk is reused, so an interrupted run only pays for the
    shots that are actually missing.
    """
    ep_id = episode.get("id", "ep01")
    ep_dir = project.episode_dir(ep_id)
    refs_dir = project.episode_refs_dir(ep_id)
    shots_dir = project.episode_shots_dir(ep_id)
    final_dir = project.episode_final_dir(ep_id)
    for d in (ep_dir, refs_dir, shots_dir, final_dir):
        d.mkdir(parents=True, exist_ok=True)

    bible = read_json(project.bible_path, {}) or {}
    sess = _session_logger()
    project.log_episode(ep_id, f"开始生成：{episode.get('title', '')}")

    # ── 1. detailed plot + shot plan (reused on resume) ──────────────────
    plan_path = project.episode_shot_plan_path(ep_id)
    shots = project.episode_shot_plan(ep_id) if resume else []
    if resume and shots:
        _stage(sess, f"  [1/7] 载入上次分镜（{len(shots)} 个镜头，不重新规划）…")
        project.log_episode(ep_id, f"断点续跑：复用分镜 {len(shots)} 个镜头")
        detail = read_json(project.episode_plot_path(ep_id), {}) or {}
    else:
        _stage(sess, "  [1/7] 生成详细剧情…")
        detail = plan_episode_detail(project, episode, log=log)
        _stage(sess, "  [2/7] 生成完整台本（先写台词，再切镜头）…")
        script = plan_episode_script(project, episode, detail=detail, log=log)
        _stage(sess, "  [3/7] 按台词边界切分镜…")
        shots = plan_shots(project, episode, detail=detail, script=script, log=log)
        write_text(plan_path, json.dumps(shots, ensure_ascii=False, indent=2))
        project.log_episode(ep_id, f"分镜已保存：{len(shots)} 个镜头")
        if resume:
            # legacy project without shots.json: still try to reuse existing clips
            project.log_episode(ep_id, "无历史分镜记录，已重新规划；同编号镜头仍可复用")

    # ── 4. resolve shared assets, exactly what those shots asked for ─────
    # Assets come *after* the shot list now: a shot may need the injured look or
    # a specific corner of the track, and generating every variant up front would
    # waste calls on images nobody references.
    _stage(sess, "  [4/7] 解析共用资源（人物造型 / 物品 / 场景机位）…")
    assets = resolve_episode_assets(project, episode, shots, log=log)
    char_variants = assets["characters"]          # cid -> {variant_key: path}
    prop_paths = {k: Path(v) for k, v in assets["props"].items()}
    scene_paths = {k: Path(v) for k, v in assets["scenes"].items()}
    for entries in char_variants.values():
        for p in entries.values():
            _copy_to_refs(Path(p), refs_dir)
    for p in list(prop_paths.values()) + list(scene_paths.values()):
        _copy_to_refs(p, refs_dir)

    chars_by_id = {c["id"]: c for c in (read_json(project.characters_path, []) or [])}

    # ── 4. per-shot camera-path diagrams ────────────────────────────────
    # The old episode-wide chart told the model nothing useful about an
    # individual shot, and shots that stay in one place never needed it. Now a
    # diagram is built only for shots that physically move through several camera
    # positions; single-position shots just get their scene image.
    _stage(sess, "  [5/7] 合成每个镜头的机位流程图…")

    # ── 5. per-shot video ────────────────────────────────────────────────
    _stage(sess, f"  [6/7] 生成 {len(shots)} 个镜头…")
    segments: List[str] = []
    failures: List[int] = []
    reused_shots: List[int] = []
    api_key = _video_key()
    shot_flows = 0

    trace_started = time.time()
    trace_shots: List[Dict[str, Any]] = []

    # Continuity anchor. `first_video` (default) gives every shot after the first
    # the FIRST clip as reference video plus its final frame; `prev_frame` keeps
    # the older per-shot chaining; `off` disables both.
    try:
        from univa.utils.env_utils import env_or_dotenv
    except ImportError:
        from utils.env_utils import env_or_dotenv
    reference_mode = env_or_dotenv("DRAMA_REFERENCE_MODE", "first_video").strip().lower()
    if reference_mode not in ("first_video", "prev_frame", "off"):
        reference_mode = "first_video"
    try:
        shot_retries = max(0, min(4, int(env_or_dotenv("DRAMA_SHOT_RETRIES", "2"))))
    except (TypeError, ValueError):
        shot_retries = 2
    prev_clip: Optional[Path] = None
    first_clip: Optional[Path] = None

    def _flush(status: str = "running", result=None) -> None:
        _write_trace(
            ep_dir, ep_id, shots, trace_shots, trace_started,
            result=result or {"duration": None, "complete": False,
                              "failures": failures, "segments": len(segments)},
            resumed=resume, sess=sess, status=status,
        )

    try:
        for shot in shots:
            shot_id = shot["id"]
            shot_dir = shots_dir / f"shot_{shot_id:02d}"
            shot_dir.mkdir(parents=True, exist_ok=True)
            out_path = shot_dir / "001_shot.mp4"

            # ── resume: keep every clip that is already on disk ──
            if resume:
                existing = project.episode_clip(ep_id, shot_id)
                if existing and _clip_ok(existing, shot["duration"]):
                    segments.append(str(existing))
                    reused_shots.append(shot_id)
                    log(f"    ↺ 复用镜头 {shot_id}（{shot['duration']}s）")
                    project.log_episode(ep_id, f"镜头 {shot_id} 复用上次结果")
                    if sess:
                        sess.log_note(f"复用镜头 {shot_id} → {existing}", tag="episode")
                        sess.log_file_op("shot_reused", src=f"shot {shot_id}",
                                         dst=str(existing), size=existing.stat().st_size,
                                         note=f"{ep_id} 断点续跑")
                    trace_shots.append({
                        "id": shot_id, "duration": shot["duration"],
                        "status": "reused", "success": True, "elapsed_s": 0.0,
                        "output": str(existing), "error": "",
                        "references": [], "prompt": "",
                    })
                    if shot_id == 1 or first_clip is None:
                        first_clip = existing
                    prev_clip = existing
                    _flush()          # keep trace.json current while running
                    continue

            # ── reference material for this shot ──
            # Mode `first_video`: every shot after the first is anchored to the
            # FIRST clip (its video and its final frame). `prev_frame` keeps the
            # older per-shot chaining; `off` disables both.
            reference_videos: List[str] = []
            prev_frame: Optional[Path] = None
            if shot_id != 1 and first_clip is not None:
                if reference_mode == "first_video":
                    reference_videos = [str(first_clip)]
                    frame = _ensure_last_frame(first_clip, first_clip.parent)
                    if frame:
                        prev_frame = frame
                        if sess:
                            sess.log_file_op("ref_video", src=str(first_clip),
                                             dst=str(frame), size=frame.stat().st_size,
                                             note=f"首镜视频+尾帧 → 镜头 {shot_id}")
                elif reference_mode == "prev_frame" and prev_clip is not None:
                    prev_frame = _ensure_last_frame(prev_clip, prev_clip.parent)
                    if prev_frame and sess:
                        sess.log_file_op("last_frame", src=str(prev_clip),
                                         dst=str(prev_frame),
                                         size=prev_frame.stat().st_size,
                                         note=f"镜头 {shot_id - 1} 尾帧 → 镜头 {shot_id}")

            refs: List[Dict[str, str]] = []
            # per-shot camera path diagram (only when the shot actually moves)
            sid = shot.get("scene")
            path_keys = [f"{sid}__{v}" for v in (shot.get("scene_path") or [])]
            entries = [(str(scene_paths[k]), _flow_label(project, k))
                       for k in path_keys if k in scene_paths]
            if len(entries) >= 2:
                chart_path = refs_dir / f"shot_{shot_id:02d}_flow.jpg"
                ok_chart = compose_flow_chart(
                    entries, chart_path,
                    title=f"{ep_id} 镜头 {shot_id} 机位顺序",
                )
                if ok_chart:
                    shot_flows += 1
                    refs.append({
                        "path": str(chart_path),
                        "desc": "the numbered camera path of THIS shot "
                                "(1, 2, 3 … = the order this shot moves through them)",
                    })
            # continuity anchor: first shot's final frame (or previous, in that mode)
            if prev_frame:
                if reference_mode == "first_video":
                    desc = ("the final frame of the FIRST shot of this episode — the cast, "
                            "wardrobe, hair, injuries, props, lighting and environment must "
                            "match it exactly; this clip is a new camera angle, not a "
                            "continuation of that framing")
                else:
                    desc = (f"the LAST FRAME of the previous shot (shot {shot_id - 1}) — "
                            "the exact image the previous clip ended on. Wardrobe, helmet, "
                            "injuries, props, positions, lighting and damage must match this "
                            "frame; the camera angle may change, the world state may not")
                refs.append({"path": str(prev_frame), "desc": desc})
            # character sheets: pick the exact look/state this shot asks for
            state_map = shot.get("character_states") or {}
            for cid in (shot.get("characters") or []):
                entries = char_variants.get(cid) or {}
                key = variant_key(_ids_of(state_map.get(cid)))
                path = entries.get(key) or entries.get("base")
                if not path:
                    continue
                suffix = "" if key == "base" else f" (this shot's look/state: {key})"
                refs.append({"path": str(path),
                             "desc": f"the identity reference for character {cid}{suffix}"})
            for pid, p in prop_paths.items():
                if pid in (shot.get("props") or []):
                    refs.append({"path": str(p),
                                 "desc": f"the identity reference for prop {pid}"})
            key = _scene_key(shot)
            if key in scene_paths:
                refs.append({"path": str(scene_paths[key]),
                             "desc": "the environment reference for this shot's exact "
                                     f"camera position ({key.replace('__', ' / ')})"})

            if len(refs) > MAX_REFS:
                refs = refs[:MAX_REFS]

            legend = _legend(refs)
            if reference_videos:
                legend = (
                    "REFERENCE VIDEO (supplied as input video):\n"
                    "- The video is the FIRST shot of this episode. Same characters, "
                    "wardrobe, hair, injuries, environment and lighting; match identity "
                    "and world state exactly. This clip is a NEW camera angle, not a "
                    "continuation of that framing.\n\n"
                ) + legend
            prompt = legend + _shot_prompt(shot, bible, episode,
                                           look_note=_look_note(shot, chars_by_id))

            shot_started = time.time()
            strategy = f"r2va · {_scene_key(shot) or 'scene'} · {len(refs)} refs"

            if _dry_run():
                ok = _placeholder_clip(out_path, shot["duration"])
                if ok:
                    segments.append(str(out_path))
                else:
                    failures.append(shot_id)
                if sess:
                    sess.log_shot(
                        step_num=0, shot_id=shot_id, duration=shot["duration"],
                        strategy=f"{strategy} (DRY RUN)", prompt=prompt,
                        references=[f"{r['desc']} :: {r['path']}" for r in refs],
                        output_path=str(out_path) if ok else "",
                        elapsed_s=time.time() - shot_started, success=ok,
                        error="" if ok else "placeholder clip failed",
                    )
                trace_shots.append({
                    "id": shot_id, "duration": shot["duration"],
                    "status": "generated" if ok else "failed",
                    "strategy": f"{strategy} (DRY RUN)", "success": ok,
                    "elapsed_s": round(time.time() - shot_started, 2),
                    "output": str(out_path) if ok else "",
                    "error": "" if ok else "placeholder clip failed",
                    "references": [f"{r['desc']} :: {r['path']}" for r in refs],
                    "prompt": prompt,
                    "last_frame_used": str(prev_frame) if prev_frame else "",
                    "reference_videos": reference_videos,
                })
                if ok:
                    prev_clip = out_path
                    if first_clip is None:
                        first_clip = out_path
                _flush()
                continue

            result: Dict[str, Any] = {}
            ok = False
            reason = ""
            for attempt in range(shot_retries + 1):
                if attempt:
                    log(f"    ↻ 镜头 {shot_id} 第 {attempt}/{shot_retries} 次重试…")
                    project.log_episode(ep_id, f"镜头 {shot_id} 重试 {attempt}/{shot_retries}")
                    time.sleep(min(5 * attempt, 15))
                try:
                    result = multimodal_reference_video_generate(
                        api_key=api_key,
                        prompt=prompt,
                        reference_images=[r["path"] for r in refs] or None,
                        reference_videos=reference_videos or None,
                        save_path=str(out_path),
                        duration=shot["duration"],
                        resolution=resolution,
                        generate_audio=False,
                    )
                except Exception as e:                    # network / provider hiccup
                    result = {"success": False, "error": f"{type(e).__name__}: {e}"}
                ok = bool(result.get("success")) and out_path.exists() \
                    and out_path.stat().st_size > 0
                if ok:
                    break
                reason = result.get("error") or get_last_image_error() or "未知原因"
                if attempt < shot_retries:
                    continue

            if ok:
                segments.append(str(out_path))
                log(f"    ✓ 镜头 {shot_id}（{shot['duration']}s）")
            else:
                failures.append(shot_id)
                log(f"    ✗ 镜头 {shot_id} 失败（已重试 {shot_retries} 次）：{reason}")
                project.log_episode(ep_id, f"镜头 {shot_id} 失败：{reason}")

            if sess:
                sess.log_shot(
                    step_num=0, shot_id=shot_id, duration=shot["duration"],
                    strategy=strategy, prompt=prompt,
                    references=[f"{r['desc']} :: {r['path']}" for r in refs],
                    output_path=str(out_path) if ok else "",
                    elapsed_s=time.time() - shot_started, success=ok, error=reason,
                )
                if ok:
                    sess.log_file_op("shot_saved", src=f"shot {shot_id}",
                                     dst=str(out_path), size=out_path.stat().st_size,
                                     note=f"{ep_id} {shot['duration']}s")

            trace_shots.append({
                "id": shot_id, "duration": shot["duration"],
                "status": "generated" if ok else "failed",
                "strategy": strategy, "success": ok,
                "elapsed_s": round(time.time() - shot_started, 2),
                "output": str(out_path) if ok else "",
                "error": reason,
                "references": [f"{r['desc']} :: {r['path']}" for r in refs],
                "prompt": prompt,
                "last_frame_used": str(prev_frame) if prev_frame else "",
                "reference_videos": reference_videos,
            })
            if ok:
                prev_clip = out_path
                if first_clip is None:
                    first_clip = out_path
            _flush()

    except KeyboardInterrupt:
        _flush("interrupted")
        raise
    except Exception:
        _flush("failed")
        raise
    if not segments:
        project.log_episode(ep_id, "所有镜头均失败，跳过合并")
        _write_trace(ep_dir, ep_id, shots, trace_shots, trace_started,
                     result={"duration": 0, "complete": False, "failures": failures},
                     resumed=resume, sess=sess, status="failed")
        return {"success": False, "episode": ep_id, "error": "所有镜头均失败",
                "shots": len(shots), "failures": failures}

    # ── 5. merge (hard cuts) ─────────────────────────────────────────────
    _stage(sess, "  [7/7] 合并成片（硬切）…")
    final_path = final_dir / f"{ep_id}_final.mp4"
    try:
        smart_merge_videos(
            video_segments=segments,
            output_file=str(final_path),
            crossfade_duration=0.0,
            transitions=[0.0] * max(0, len(segments) - 1),
            target_fps=24,
            color_correct=True,
        )
    except Exception as e:
        project.log_episode(ep_id, f"合并失败：{e}")
        _write_trace(ep_dir, ep_id, shots, trace_shots, trace_started,
                     result={"duration": 0, "complete": False, "failures": failures,
                             "error": f"合并失败：{e}"},
                     resumed=resume, sess=sess, status="failed")
        return {"success": False, "episode": ep_id, "error": f"合并失败：{e}",
                "shots": len(shots), "failures": failures}

    if not final_path.exists() or final_path.stat().st_size == 0:
        project.log_episode(ep_id, "合并产物缺失")
        _write_trace(ep_dir, ep_id, shots, trace_shots, trace_started,
                     result={"duration": 0, "complete": False, "failures": failures,
                             "error": "合并产物缺失"},
                     resumed=resume, sess=sess, status="failed")
        return {"success": False, "episode": ep_id, "error": "合并产物缺失",
                "shots": len(shots), "failures": failures}

    try:
        duration = get_video_duration_seconds(str(final_path))
    except Exception:
        duration = 0.0

    _write_trace(
        ep_dir, ep_id, shots, trace_shots, trace_started,
        result={"duration": round(duration, 2),
                "complete": (not failures) and len(segments) == len(shots),
                "failures": failures, "segments": len(segments)},
        resumed=resume, sess=sess,
    )

    if sess:
        sess.log_file_op("merged", src=f"{len(segments)} 个镜头",
                         dst=str(final_path), size=final_path.stat().st_size,
                         note=f"{ep_id} 成片 {duration:.1f}s")
        sess.log_note(f"剧集完成：{ep_id} {duration:.1f}s，"
                      f"{len(segments)}/{len(shots)} 镜头，失败 {failures or '无'}",
                      tag="episode")

    summary = {
        "success": not failures,
        "episode": ep_id,
        "title": episode.get("title", ""),
        "video": str(final_path),
        "duration": round(duration, 2),
        "shots": len(shots),
        "resumed": resume,
        "reused_shots": reused_shots,
        "generated_shots": len(segments) - len(reused_shots),
        "complete": (not failures) and len(segments) == len(shots),
        "reused_assets": {
            "characters": sum(len(v) for v in char_variants.values()),
            "props": len(prop_paths),
            "scenes": len(scene_paths),
        },
        "failures": failures,
        "flow_charts": shot_flows,
    }

    write_text(ep_dir / "summary.json", json.dumps(summary, ensure_ascii=False, indent=2))
    project.log_episode(
        ep_id,
        f"完成：{len(segments)}/{len(shots)} 镜头"
        f"（复用 {len(reused_shots)}），{duration:.1f}s，输出 {final_path.name}",
    )
    log(f"  ✅ {ep_id} 完成：{duration:.1f}s，{len(segments)}/{len(shots)} 镜头"
        f"（复用 {len(reused_shots)}）")
    return summary
