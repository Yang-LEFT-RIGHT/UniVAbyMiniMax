"""Project layout, metadata and small file helpers for the drama mode."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

# ── locations ────────────────────────────────────────────────────────────────

_ILLEGAL = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def _mirror_to_session(text: str, tag: str = "") -> None:
    """Copy a project/episode log line into the unified session log, if attached."""
    try:
        try:
            from univa.utils.session_logger import get_current_logger
        except ImportError:
            from utils.session_logger import get_current_logger
        sess = get_current_logger()
        if sess:
            sess.log_note(text, tag=tag)
    except Exception:
        pass


def _probe_duration(video: Optional[Path]) -> float:
    """Seconds of a local video, or 0.0 when it cannot be read."""
    if not video:
        return 0.0
    try:
        try:
            from univa.utils.video_process import get_video_duration_seconds
        except ImportError:
            from utils.video_process import get_video_duration_seconds
        return float(get_video_duration_seconds(str(video)) or 0.0)
    except Exception:
        return 0.0


def univa_root() -> Path:
    """``UniVA/univa`` (this file lives in ``univa/drama/``)."""
    return Path(__file__).resolve().parents[1]


def results_root() -> Path:
    """``UniVA/univa/results`` — where every generation lands."""
    return univa_root() / "results"


def drama_root() -> Path:
    """``UniVA/univa/results/Drama`` — one sub-folder per project."""
    root = results_root() / "Drama"
    root.mkdir(parents=True, exist_ok=True)
    return root


def slugify_name(name: str, max_length: int = 40) -> str:
    """Make a project name safe for a directory while keeping CJK characters."""
    cleaned = _ILLEGAL.sub("_", str(name or "").strip())
    cleaned = re.sub(r"\s+", "_", cleaned)
    cleaned = cleaned.strip("._ ")
    return (cleaned[:max_length] or "untitled").strip("._ ") or "untitled"


def now_stamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# ── small io helpers ─────────────────────────────────────────────────────────


def read_json(path: Path, default: Any = None) -> Any:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def read_text(path: Path, default: str = "") -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    except Exception:
        return default


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def sha1_of(path: Path) -> str:
    try:
        h = hashlib.sha1()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()
    except Exception:
        return ""


# ── project ──────────────────────────────────────────────────────────────────


@dataclass
class DramaProject:
    """A drama project on disk.

    The instance only holds paths + metadata; all creative content lives in the
    ``info/`` JSON files so the planner can re-read it at any time.
    """

    name: str
    root: Path
    created_at: str = field(default_factory=now_stamp)
    script_hash: str = ""
    meta: Dict[str, Any] = field(default_factory=dict)

    # ── paths ────────────────────────────────────────────────────────────
    @property
    def script_path(self) -> Path:
        return self.root / "script.txt"

    @property
    def meta_path(self) -> Path:
        return self.root / "project.json"

    @property
    def info_dir(self) -> Path:
        return self.root / "info"

    @property
    def characters_dir(self) -> Path:
        return self.root / "characters"

    @property
    def props_dir(self) -> Path:
        return self.root / "props"

    @property
    def scenes_dir(self) -> Path:
        """Shared scene library.

        Holds both single-scene references (``<id>.jpg`` + ``<id>.txt``) and the
        per-episode flow diagrams (``flow_<ep>.jpg`` + ``flow_<ep>.txt``), as the
        spec requires every generated flow chart to be archived here.
        """
        return self.root / "scenes"

    @property
    def episodes_dir(self) -> Path:
        return self.root / "episodes"

    @property
    def log_path(self) -> Path:
        return self.root / "project_log.txt"

    # ── info files ───────────────────────────────────────────────────────
    @property
    def bible_path(self) -> Path:
        return self.info_dir / "bible.json"

    @property
    def characters_path(self) -> Path:
        return self.info_dir / "characters.json"

    @property
    def props_path(self) -> Path:
        return self.info_dir / "props.json"

    @property
    def episodes_path(self) -> Path:
        return self.info_dir / "episodes.json"

    # ── episode helpers ──────────────────────────────────────────────────
    def episode_dir(self, ep_id: str) -> Path:
        return self.episodes_dir / ep_id

    def episode_refs_dir(self, ep_id: str) -> Path:
        return self.episode_dir(ep_id) / "refs"

    def episode_shots_dir(self, ep_id: str) -> Path:
        return self.episode_dir(ep_id) / "shots"

    def episode_final_dir(self, ep_id: str) -> Path:
        return self.episode_dir(ep_id) / "final"

    def episode_log_path(self, ep_id: str) -> Path:
        return self.episode_dir(ep_id) / "log.txt"

    def episode_final_video(self, ep_id: str) -> Optional[Path]:
        final_dir = self.episode_final_dir(ep_id)
        if not final_dir.is_dir():
            return None
        videos = sorted(
            (p for p in final_dir.iterdir() if p.suffix.lower() == ".mp4"),
            key=lambda p: p.stat().st_mtime,
        )
        return videos[-1] if videos else None

    # ── creation / loading ───────────────────────────────────────────────
    @classmethod
    def create(cls, name: str) -> "DramaProject":
        root = drama_root() / slugify_name(name)
        if root.exists() and any(root.iterdir()):
            raise FileExistsError(f"项目文件夹已存在且非空: {root}")
        project = cls(name=slugify_name(name), root=root)
        project.ensure_dirs()
        project.save()
        project.log(f"项目创建: {project.name} @ {root}")
        return project

    def ensure_dirs(self) -> None:
        for d in (
            self.root, self.info_dir, self.characters_dir, self.props_dir,
            self.scenes_dir, self.episodes_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)

    @classmethod
    def load(cls, root: Path | str) -> "DramaProject":
        root = Path(root)
        meta = read_json(root / "project.json", {}) or {}
        return cls(
            name=meta.get("name") or root.name,
            root=root,
            created_at=meta.get("created_at") or "",
            script_hash=meta.get("script_hash") or "",
            meta=meta,
        )

    @classmethod
    def list_projects(cls) -> List["DramaProject"]:
        root = drama_root()
        projects = []
        for child in sorted(root.iterdir()):
            if child.is_dir() and (child / "project.json").exists():
                projects.append(cls.load(child))
        return projects

    def save(self) -> None:
        write_json(self.meta_path, {
            "name": self.name,
            "created_at": self.created_at,
            "script_hash": self.script_hash,
            **self.meta,
        })

    # ── logging ──────────────────────────────────────────────────────────
    def log(self, message: str) -> None:
        line = f"[{now_stamp()}] {message}\n"
        try:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(line)
        except Exception:
            pass
        _mirror_to_session(f"project · {message}")

    def log_episode(self, ep_id: str, message: str) -> None:
        self.log(f"{ep_id}: {message}")
        try:
            with open(self.episode_log_path(ep_id), "a", encoding="utf-8") as f:
                f.write(f"[{now_stamp()}] {message}\n")
        except Exception:
            pass
        _mirror_to_session(f"{ep_id} · {message}", tag="episode")

    # ── script import ────────────────────────────────────────────────────
    def import_script(self, source: Path) -> None:
        """Register *source* as this project's script.

        The wizard moves the user's file into place first, so copying must be
        skipped when source and destination are already the same file.
        """
        source = Path(source)
        if source.resolve() != self.script_path.resolve():
            shutil.copyfile(source, self.script_path)
        self.script_hash = sha1_of(self.script_path)
        self.save()

    def script_text(self) -> str:
        return read_text(self.script_path)

    # ── asset lookups ────────────────────────────────────────────────────
    def character_image(self, char_id: str) -> Optional[Path]:
        p = self.characters_dir / f"{char_id}.jpg"
        return p if p.exists() and p.stat().st_size > 0 else None

    def prop_image(self, prop_id: str) -> Optional[Path]:
        p = self.props_dir / f"{prop_id}.jpg"
        return p if p.exists() and p.stat().st_size > 0 else None

    def scene_image(self, scene_id: str) -> Optional[Path]:
        p = self.scenes_dir / f"{scene_id}.jpg"
        return p if p.exists() and p.stat().st_size > 0 else None

    def scene_note(self, scene_id: str) -> str:
        return read_text(self.scenes_dir / f"{scene_id}.txt")

    def episode_is_done(self, ep_id: str) -> bool:
        """True only when the plan, every clip *and* the merged film agree.

        A final mp4 on its own proves nothing: an interrupted run can leave a
        merged file that covers only the shots finished so far.
        """
        return bool(self.episode_state(ep_id).get("complete"))

    # ── resumable episode state ──────────────────────────────────────────

    def episode_shot_plan_path(self, ep_id: str) -> Path:
        return self.episode_dir(ep_id) / "shots.json"

    def episode_shot_plan(self, ep_id: str) -> List[Dict[str, Any]]:
        return read_json(self.episode_shot_plan_path(ep_id), []) or []

    def episode_clip(self, ep_id: str, shot_id: int) -> Optional[Path]:
        path = self.episode_shots_dir(ep_id) / f"shot_{int(shot_id):02d}" / "001_shot.mp4"
        return path if path.exists() and path.stat().st_size > 0 else None

    def episode_state(self, ep_id: str) -> Dict[str, Any]:
        """Inventory of what this episode already has on disk."""
        plan = self.episode_shot_plan(ep_id)
        planned_ids = [int(s.get("id") or i + 1) for i, s in enumerate(plan)]
        planned_seconds = sum(int(s.get("duration") or 0) for s in plan)

        have = [sid for sid in planned_ids if self.episode_clip(ep_id, sid)]
        missing = [sid for sid in planned_ids if sid not in have]
        final = self.episode_final_video(ep_id)
        duration = _probe_duration(final) if final else 0.0

        legacy = not plan and bool(final)        # planned before shots.json existed
        complete = False
        if plan and final and not missing:
            expected = planned_seconds or 0
            complete = abs(duration - expected) <= max(2.0, expected * 0.1)

        return {
            "episode": ep_id,
            "has_plan": bool(plan),
            "planned": len(planned_ids),
            "planned_seconds": planned_seconds,
            "clips": have,
            "missing": missing,
            "final": str(final) if final else "",
            "final_seconds": round(duration, 2),
            "complete": complete or legacy,
            "legacy": legacy,
            "has_any": bool(plan or have or final or self.episode_plot_path(ep_id).exists()),
        }

    def episode_plot_path(self, ep_id: str) -> Path:
        return self.episode_dir(ep_id) / "plot.json"
