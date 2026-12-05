"""Interactive wizard for the short-drama mode (CLI).

Flow mirrors the product spec:

    [短剧模式]
      1) 新建短剧 → 命名 → 放一个剧本 txt → 回车 → 解析 → 剧集规划 → 选集数 → 生成
      2) 继续已有项目 → 选项目 → 显示进度 → 选集数 → 生成
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .episode import generate_episode
from .planning import analyze_script, plan_episodes
from .project import (
    DramaProject, drama_root, read_json, read_text, slugify_name,
)


# ── unified session logging ─────────────────────────────────────────────────


def _attach_logger(project: DramaProject):
    """Open (or reuse) the unified session logger for this drama project.

    Drama mode never went through the agent, so nothing was ever written to
    ``logs/sessions/`` — the only records were the sparse project/episode txt
    files. Attaching here means every planning LLM call, tool call, shot and file
    operation lands in one rich log with full artifacts.
    """
    try:
        try:
            from univa.utils.session_logger import (
                SessionLogger, get_current_logger, set_current_logger,
            )
        except ImportError:
            from utils.session_logger import (
                SessionLogger, get_current_logger, set_current_logger,
            )
    except Exception:
        return None

    session_id = f"drama_{project.name}"
    os.environ["UNIVA_SESSION_ID"] = session_id
    current = get_current_logger()
    if current is not None and getattr(current, "session_id", "") == session_id:
        return current

    logger = SessionLogger(session_id, log_dir=str(project.root / "logs"))
    set_current_logger(logger)
    logger.log_note(
        f"短剧项目：{project.name}\n"
        f"  目录：{project.root}\n"
        f"  剧本：{project.script_path.name if project.script_path.exists() else '（无）'}\n"
        f"  本文件即完整日志：LLM 输入输出、镜头提示词、文件操作全部内联",
        tag="drama",
    )
    # Mirror everything the wizard prints (progress, warnings, tracebacks).
    try:
        try:
            from univa.utils.console_tee import install as _install_tee
        except ImportError:
            from utils.console_tee import install as _install_tee
        _install_tee(logger)
    except Exception:
        pass
    return logger


# ── input helpers ───────────────────────────────────────────────────────────


def _ask(prompt: str, default: str = "") -> str:
    try:
        value = input(prompt).strip()
    except (EOFError, KeyboardInterrupt):
        raise SystemExit("\n已取消。")
    return value or default


def _ask_yes_no(prompt: str, default: bool = False) -> bool:
    hint = "Y/n" if default else "y/N"
    value = _ask(f"{prompt} [{hint}]: ").lower()
    if not value:
        return default
    return value in ("y", "yes", "是", "1")


def _hr(char: str = "─", width: int = 64) -> None:
    print(char * width)


def _banner(text: str) -> None:
    _hr("═")
    print(f"  {text}")
    _hr("═")


# ── script import ───────────────────────────────────────────────────────────


def _import_script_interactive(project: DramaProject) -> bool:
    """Ask the user to drop exactly one .txt into the project folder."""
    root = project.root
    print(f"\n📁 项目文件夹已创建：\n   {root}\n")
    print("请把**一个**剧本 txt 文件放入上面的文件夹（只放一个，不要放多个）。")
    print("放好后按回车确认。")

    while True:
        _ask("按回车确认已放入剧本…")
        # Files the pipeline itself writes must never be mistaken for the script.
        reserved = {"script.txt", "project_log.txt"}
        candidates = [
            p for p in sorted(root.glob("*.txt"))
            if p.name.lower() not in reserved
            and not p.name.startswith("_")
            and p.stat().st_size > 0
        ]
        if not candidates:
            print("  ⚠️ 没有找到 txt 文件（或文件为空）。请放入后重试。")
            if _ask_yes_no("要取消吗？", default=False):
                return False
            continue
        if len(candidates) > 1:
            print("  ⚠️ 检测到多个 txt，请只保留一个：")
            for p in candidates:
                print(f"     - {p.name}")
            continue

        source = candidates[0]
        target = project.script_path
        try:
            if target.exists():
                target.unlink()
            shutil.move(str(source), str(target))
        except Exception as e:
            print(f"  ⚠️ 导入失败：{e}")
            return False

        chars = len(project.script_text())
        print(f"  ✅ 已导入剧本：{target.name}（{chars} 字）")
        project.import_script(target)
        return True


# ── episode range ───────────────────────────────────────────────────────────


def _episode_number(ep_id: str) -> Optional[int]:
    digits = "".join(ch for ch in str(ep_id) if ch.isdigit())
    return int(digits) if digits else None


def _parse_range(text: str, episode_ids: Sequence[str]) -> List[str]:
    """Parse "all" / "3" / "2-5" / "ep2" into a list of episode ids."""
    text = (text or "").strip().lower()
    if not text or text in ("all", "全部", "a", "*"):
        return list(episode_ids)

    if "-" in text:
        a, _, b = text.partition("-")
        a, b = a.strip().lstrip("ep"), b.strip().lstrip("ep")
        try:
            start, end = int(a), int(b)
        except ValueError:
            return []
        chosen = []
        for eid in episode_ids:
            num = _episode_number(eid)
            if num is not None and start <= num <= end:
                chosen.append(eid)
        return chosen

    # single episode: accept "2", "02", "ep2", "ep02"
    target = text.lstrip("ep").strip()
    if target.isdigit():
        want = int(target)
        for eid in episode_ids:
            if _episode_number(eid) == want:
                return [eid]
        return []
    for eid in episode_ids:
        if text == eid.lower():
            return [eid]
    return []


def _episode_brief(project: DramaProject, ep_id: str) -> str:
    """One-line status used in the episode picker."""
    state = project.episode_state(ep_id)
    if not state["has_any"]:
        return "未开始"
    if state["complete"]:
        return f"已完成 {state['final_seconds']}s"
    if state["has_plan"]:
        done = len(state["clips"])
        total = state["planned"] or done
        tail = ""
        if state["final"]:
            tail = f"，成片仅 {state['final_seconds']}s"
        return f"未完成 {done}/{total} 镜{tail}"
    return "有残留文件"


def _show_episode_log(project: DramaProject, ep_id: str, lines: int = 80) -> None:
    """Print the tail of this episode's log (full log on request)."""
    path = project.episode_log_path(ep_id)
    print(f"\n── {ep_id} 日志：{path}")
    text = read_text(path) if path.exists() else ""
    if not text.strip():
        print("  （本集还没有日志）")
    else:
        rows = text.rstrip().splitlines()
        body = rows[-lines:]
        if len(rows) > lines:
            print(f"  …（共 {len(rows)} 行，仅显示最后 {lines} 行）")
        for row in body:
            print(f"  {row}")
    sess = _current_session_log()
    if sess:
        print(f"\n  完整日志（含 LLM 输入输出）：{sess.log_path}")


def _current_session_log():
    try:
        try:
            from univa.utils.session_logger import get_current_logger
        except ImportError:
            from utils.session_logger import get_current_logger
        return get_current_logger()
    except Exception:
        return None


def _episode_action(project: DramaProject, episode: Dict[str, Any]) -> str:
    """Ask what to do with an episode that already has artifacts.

    Returns ``"resume"`` / ``"restart"`` / ``"skip"``.
    """
    ep_id = episode.get("id", "")
    state = project.episode_state(ep_id)
    if not state["has_any"]:
        return "restart"

    _hr()
    print(f"  剧集 {ep_id} {episode.get('title', '')} — 已有部分结果")
    _hr()
    if state["has_plan"]:
        print(f"  分镜：{state['planned']} 个镜头，计划 {state['planned_seconds']}s")
        print(f"  已完成镜头：{state['clips'] or '（无）'}")
        if state["missing"]:
            print(f"  缺失镜头：{state['missing']}")
    else:
        print("  分镜记录：无（旧版本项目）")
    if state["final"]:
        print(f"  成片：{state['final_seconds']}s"
              f"{'（完整）' if state['complete'] else '（不完整，可能只包含已完成镜头）'}")
    else:
        print("  成片：尚未生成")
    print()
    _show_episode_log(project, ep_id, lines=15)

    default = "1" if not state["complete"] else "4"
    while True:
        print("\n  1) 从失败处继续（只补缺失镜头，已生成的直接复用）")
        print("  2) 整集重做（丢弃现有镜头与成片）")
        print("  3) 查看完整日志")
        print("  4) 跳过本集")
        raw = _ask(f"请选择 [{default}]: ") or default
        if raw == "1":
            return "resume"
        if raw == "2":
            if _ask_yes_no("确认整集重做？现有镜头会被覆盖", default=False):
                return "restart"
            continue
        if raw == "3":
            _show_episode_log(project, ep_id, lines=400)
            continue
        if raw == "4":
            return "skip"
        print("  ⚠️ 请输入 1-4。")


def _choose_episodes(project: DramaProject, plan: Dict[str, Any]) -> List[str]:
    episodes = plan.get("episodes") or []
    if not episodes:
        return []
    ids = [e["id"] for e in episodes]

    done = [eid for eid in ids if project.episode_is_done(eid)]
    partial = [eid for eid in ids
               if eid not in done and project.episode_state(eid)["has_any"]]
    if done:
        print(f"📌 已生成：{', '.join(done)}")
    if partial:
        print(f"⏸  未完成：{', '.join(partial)}（可断点续跑）")
    pending = [eid for eid in ids if eid not in done and eid not in partial]
    if pending:
        print(f"📝 待生成：{', '.join(pending)}")
    elif not partial:
        print("📌 全部剧集都已生成。")

    print(f"\n可用剧集：{', '.join(ids)}")
    for ep in episodes:
        print(f"  {ep['id']} {ep.get('title', '')}  [{_episode_brief(project, ep['id'])}]")
    hint = f"（直接回车 = {'全部' if not done and not partial else '只补未完成/未生成的'}）"
    while True:
        raw = _ask(f"请输入要生成的剧集范围，如 1-3 / 5 / all {hint}: ")
        if not raw:
            return pending + partial if (pending or partial) else list(ids)
        chosen = _parse_range(raw, ids)
        if chosen:
            return chosen
        print("  ⚠️ 范围无法识别，请重试。")


# ── menus ───────────────────────────────────────────────────────────────────


def _print_plan(plan: Dict[str, Any]) -> None:
    episodes = plan.get("episodes") or []
    scenes = plan.get("scenes") or []
    _hr()
    print(f"  剧集安排：共 {len(episodes)} 集 / {len(scenes)} 个共用场景")
    _hr()
    for ep in episodes:
        dur = ep.get("target_seconds", "")
        print(f"  {ep['id']}  {ep.get('title', '')}  ~{dur}s")
        summary = ep.get("summary", "")
        if summary:
            print(f"        概要：{summary}")
        print(f"        人物：{', '.join(ep.get('characters', [])) or '-'}"
              f" | 物品：{', '.join(ep.get('props', [])) or '-'}"
              f" | 场景：{', '.join(ep.get('scenes', [])) or '-'}")
    if scenes:
        print("\n  共用场景库：")
        for sc in scenes:
            print(f"   - {sc['id']}: {sc.get('name', '')} — {str(sc.get('description', ''))[:60]}")
    _hr()


def _choose_style() -> str:
    """Ask which visual style this project uses (extensible preset list)."""
    from .styles import DEFAULT_STYLE, menu_entries
    print("\n  请选择画面风格：")
    entries = menu_entries()
    for i, (_key, label) in enumerate(entries, 1):
        print(f"  {i}) {label}")
    while True:
        raw = _ask(f"请选择 [1-{len(entries)}，默认 1]: ") or "1"
        try:
            idx = int(raw) - 1
            if 0 <= idx < len(entries):
                return entries[idx][0]
        except ValueError:
            pass
        print("  ⚠️ 请输入有效编号。")
    return DEFAULT_STYLE


def _new_project() -> Optional[DramaProject]:
    _banner("新建短剧")
    existing = {p.name for p in DramaProject.list_projects()}

    name = ""
    while True:
        name = _ask("请输入项目名称（英文/中文均可，作文件夹名）：")
        if not name:
            print("  ⚠️ 名称不能为空。")
            continue
        slug = slugify_name(name)
        root = drama_root() / slug
        if root.exists() and any(root.iterdir()):
            print(f"  ⚠️ 已存在同名项目：{slug}，请换一个名称。")
            continue
        break

    style = _choose_style()

    project = DramaProject.create(name)
    print(f"  ✅ 项目已创建：{project.root}")
    _attach_logger(project)

    if not _import_script_interactive(project):
        return None

    print("\n🧠 正在解析剧本、提炼全局一致性要求（人物 / 物品 / 视觉基调）…")
    info = analyze_script(project, style=style)
    from .planning import audit_worn_equipment
    audit_worn_equipment(project, log=print)
    print(f"  ✅ 全局设定已生成：{project.info_dir}")

    print("\n🎬 正在规划剧集与共用场景库…")
    plan = plan_episodes(project)
    _print_plan(plan)
    return project


def _open_project() -> Optional[DramaProject]:
    _banner("从原有项目开始")
    projects = DramaProject.list_projects()
    if not projects:
        print("  ⚠️ 还没有任何短剧项目，请先新建。")
        return None

    for i, p in enumerate(projects, 1):
        plan = read_json(p.episodes_path, {}) or {}
        episodes = plan.get("episodes") or []
        done = [e["id"] for e in episodes if p.episode_is_done(e.get("id", ""))]
        state = f"{len(episodes)} 集" if episodes else "尚未规划"
        if done:
            state += f"，已生成 {len(done)} 集（最新 {done[-1]}）"
        print(f"  {i}. {p.name}   [{state}]")

    while True:
        raw = _ask("请选择项目编号：")
        try:
            idx = int(raw) - 1
            if 0 <= idx < len(projects):
                project = projects[idx]
                break
        except ValueError:
            pass
        print("  ⚠️ 编号无效。")

    plan = read_json(project.episodes_path, {}) or {}
    if not plan.get("episodes"):
        print("\n  ⚠️ 该项目还没有剧集规划。")
        _attach_logger(project)
        if not project.script_path.exists():
            print("  ⚠️ 也找不到 script.txt，无法继续。")
            return None
        if _ask_yes_no("要现在补做剧本解析与剧集规划吗？", default=True):
            analyze_script(project)
            plan = plan_episodes(project)
            _print_plan(plan)
        else:
            return None

    # Older projects have one flat image per character/scene. Backfill looks,
    # states and camera variants so the fixes apply without a full re-plan.
    from .planning import audit_worn_equipment
    audit_worn_equipment(project, log=print)

    characters = read_json(project.characters_path, []) or []
    scene_list = (read_json(project.episodes_path, {}) or {}).get("scenes", []) or []

    # A project is "old" only when its *schema* is old. Some scenes legitimately
    # have a single camera position, so counting variants < 2 produced false
    # positives on brand-new projects.
    from .planning import SCHEMA_VERSION
    schema = int(plan.get("schema_version") or 0)
    if schema >= SCHEMA_VERSION:
        needs_upgrade, reasons = False, []
    else:
        missing_looks = [c["id"] for c in characters if not c.get("outfits")]
        missing_variants = [s["id"] for s in scene_list if "variants" not in s]
        thin = [s["id"] for s in scene_list if len(s.get("variants") or []) < 2]
        mostly_thin = bool(scene_list) and len(thin) > len(scene_list) / 2
        needs_upgrade = bool(missing_looks or missing_variants or mostly_thin)
        reasons = []
        if missing_looks:
            reasons.append(f"{len(missing_looks)} 个人物没有造型")
        if missing_variants:
            reasons.append(f"{len(missing_variants)} 个场景没有机位字段")
        if mostly_thin:
            reasons.append(f"{len(thin)}/{len(scene_list)} 个场景只有 1 个机位")

    if needs_upgrade:
        print(f"\n  ℹ️ 该项目使用旧版资源结构：{'、'.join(reasons)}。")
        if _ask_yes_no("要现在升级共用资源库吗？（最多 2 次 LLM 调用，不改动剧集规划）",
                       default=True):
            from .planning import upgrade_library
            upgrade_library(project, log=print)

    _attach_logger(project)
    return project


# ── main entry ──────────────────────────────────────────────────────────────


def run_drama_mode() -> None:
    """Top-level entry used by the CLI's mode menu.

    Wraps the body so the console mirror is always removed, even on Ctrl-C or an
    exception, otherwise later runs in the same process would keep writing to a
    stale log file.
    """
    try:
        _run_drama_mode()
    finally:
        try:
            try:
                from univa.utils.console_tee import uninstall as _uninstall_tee
            except ImportError:
                from utils.console_tee import uninstall as _uninstall_tee
            _uninstall_tee()
        except Exception:
            pass


def _run_drama_mode() -> None:
    """Body of the drama wizard."""
    _banner("短剧生成模式")

    # Fail before touching anything if the generation token is unusable.
    from .preflight import check_autodl_token
    problem = check_autodl_token()
    if problem:
        print("\n❌ 预检未通过：")
        for line in problem.splitlines():
            print("   " + line)
        print("\n本次未创建/修改任何项目文件。修复后重新进入短剧模式即可。")
        return

    print("  1) 新建短剧（输入名称 → 放入剧本 → 自动规划 → 选段生成）")
    print("  2) 从原有项目开始（继续生成指定集数）")

    while True:
        choice = _ask("\n请选择 [1/2]: ")
        if choice in ("1", "2"):
            break
        print("  ⚠️ 请输入 1 或 2。")

    project = _new_project() if choice == "1" else _open_project()
    if not project:
        return

    plan = read_json(project.episodes_path, {}) or {}
    by_id = {ep["id"]: ep for ep in (plan.get("episodes") or [])}
    selected = _choose_episodes(project, plan)
    if not selected:
        print("  ⚠️ 没有选中任何剧集。")
        return

    print(f"\n🚀 开始生成：{', '.join(selected)}")
    resolution = os.environ.get("VIDEO_RESOLUTION", "768p")
    resolution = "2K" if resolution.strip().lower() in ("2k", "1440p", "2160p", "4k") else "768P"

    from univa.utils.session_logger import get_current_logger
    sess_log = get_current_logger()
    if sess_log:
        sess_log.log_note(
            f"开始生成：{', '.join(selected)}｜分辨率 {resolution}"
            f"｜DRAMA_DRY_RUN={os.environ.get('DRAMA_DRY_RUN', '0')}",
            tag="drama",
        )

    results = []
    for ep_id in selected:
        episode = by_id.get(ep_id)
        if not episode:
            print(f"  ⚠️ 找不到剧集 {ep_id}，跳过。")
            continue
        print(f"\n=== {ep_id} {episode.get('title', '')} ===")
        action = _episode_action(project, episode)
        if action == "skip":
            print("  ⏭  已跳过本集。")
            continue
        if action == "resume":
            print("  ⏯  断点续跑：已生成的镜头会直接复用。")
        if sess_log:
            sess_log.log_note(
                f"剧集开始：{ep_id} {episode.get('title', '')}"
                f"（目标 {episode.get('target_seconds', 0)}s，{action}）", tag="episode")
        try:
            result = generate_episode(
                project, episode, resolution=resolution,
                resume=(action == "resume"), log=print,
            )
        except KeyboardInterrupt:
            print("\n已中断。已完成的镜头仍保留在项目文件夹中。")
            if sess_log:
                sess_log.log_note("用户中断（KeyboardInterrupt）", tag="drama")
            return
        except Exception as e:
            print(f"  ✗ 生成异常：{e}")
            project.log_episode(ep_id, f"异常：{e}")
            if sess_log:
                sess_log.log_exception(f"generate_episode({ep_id})", e)
            results.append({"episode": ep_id, "success": False, "error": str(e)})
            continue
        results.append(result)

    _hr("═")
    print("  生成结果")
    _hr("═")
    for r in results:
        if r.get("success"):
            print(f"  ✅ {r['episode']}  {r.get('duration', 0)}s  {r.get('video', '')}")
        else:
            print(f"  ⚠️ {r['episode']}  {r.get('error', '')}  失败镜头: {r.get('failures')}")
    print(f"\n📁 项目目录：{project.root}")
    print(f"📝 项目日志：{project.log_path}")
    if sess_log:
        print(f"🗒  完整日志：{sess_log.log_path}")
