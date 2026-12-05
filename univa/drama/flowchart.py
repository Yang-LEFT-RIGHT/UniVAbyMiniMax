"""Scene flow diagram ("场景流程图") composition.

Instead of throwing N unordered scene references at the video model, we tile them
into ONE image in the order they will appear, stamp each with a big index (1, 2,
3 …) and draw arrows between them. The prompt then says "follow the numbered
flow" — which anchors the episode's spatial continuity far better than a bag of
loose images, and costs nothing (pure PIL compositing).

The same helper is used by the wish-style ``storyvideo_gen`` path.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFont

PW, PH = 640, 360          # per-cell size (16:9)
MARGIN, GAP, HEADER = 40, 26, 74
BG = (250, 250, 250)
INK = (30, 30, 30)
ACCENT = (200, 30, 40)

_FONT_CANDIDATES = (
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\msyhbd.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/System/Library/Fonts/PingFang.ttc",
)


def _font(size: int) -> ImageFont.FreeTypeFont:
    for path in _FONT_CANDIDATES:
        try:
            if os.path.exists(path):
                return ImageFont.truetype(path, size)
        except Exception:
            continue
    try:
        return ImageFont.load_default()
    except Exception:  # pragma: no cover
        return ImageFont.load_default()


def _fit_cell(img: Image.Image) -> Image.Image:
    """Cover-crop an image into the cell box without distortion."""
    img = img.convert("RGB")
    target_ratio = PW / PH
    w, h = img.size
    ratio = w / h if h else target_ratio
    if ratio > target_ratio:      # too wide → crop sides
        new_w = int(h * target_ratio)
        left = (w - new_w) // 2
        img = img.crop((left, 0, left + new_w, h))
    elif ratio < target_ratio:    # too tall → crop top/bottom
        new_h = int(w / target_ratio)
        top = (h - new_h) // 2
        img = img.crop((0, top, w, top + new_h))
    return img.resize((PW, PH), Image.LANCZOS)


def _badge(draw: ImageDraw.ImageDraw, xy: Tuple[int, int], number: int) -> None:
    x, y = xy
    r = 34
    draw.ellipse([x, y, x + 2 * r, y + 2 * r], fill=ACCENT, outline=(255, 255, 255), width=4)
    text = str(number)
    font = _font(38)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text((x + r - tw / 2, y + r - th / 2 - 4), text, font=font, fill=(255, 255, 255))


def _arrow(draw: ImageDraw.ImageDraw, start: Tuple[int, int], end: Tuple[int, int]) -> None:
    draw.line([start, end], fill=ACCENT, width=6)
    # arrow head
    (x1, y1), (x2, y2) = start, end
    import math
    angle = math.atan2(y2 - y1, x2 - x1)
    size = 16
    for delta in (math.pi / 7, -math.pi / 7):
        draw.line(
            [end, (x2 - size * math.cos(angle + delta), y2 - size * math.sin(angle + delta))],
            fill=ACCENT, width=6,
        )


def compose_flow_chart(
    entries: Sequence[Any],
    out_path: Path | str,
    *,
    title: str = "",
    cols: Optional[int] = None,
) -> Optional[Path]:
    """Tile scene images into one numbered flow diagram.

    ``entries`` accepts either ``(path, label)`` tuples or dicts with ``path`` and
    ``label`` keys. Non-existent or unreadable images are skipped; if fewer than
    two usable images remain the function returns ``None`` (a one-cell "flow" is
    just a reference image and adds nothing).
    """
    usable: List[Tuple[str, str, Image.Image]] = []
    for item in entries:
        if isinstance(item, dict):
            path, label = item.get("path"), item.get("label", "")
        else:
            path, label = (item + ("",))[:2] if isinstance(item, tuple) else (item, "")
        if not path or not os.path.exists(str(path)):
            continue
        try:
            img = Image.open(str(path))
            img.load()
        except Exception:
            continue
        usable.append((str(path), str(label or ""), img))

    if len(usable) < 2:
        return None

    n = len(usable)
    if cols is None:
        cols = 2 if n <= 4 else 3
    rows = (n + cols - 1) // cols

    width = MARGIN * 2 + cols * PW + (cols - 1) * GAP
    height = MARGIN * 2 + HEADER + rows * PH + (rows - 1) * GAP

    canvas = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(canvas)

    if title:
        draw.text((MARGIN, MARGIN // 2 + 6), title, font=_font(34), fill=INK)

    cell_boxes: List[Tuple[int, int, int, int]] = []
    top0 = MARGIN + HEADER
    for index, (_path, label, img) in enumerate(usable):
        row, col = divmod(index, cols)
        x = MARGIN + col * (PW + GAP)
        y = top0 + row * (PH + GAP)
        canvas.paste(_fit_cell(img), (x, y))
        draw.rectangle([x, y, x + PW, y + PH], outline=(220, 220, 220), width=2)
        _badge(draw, (x + 14, y + 14), index + 1)
        if label:
            short = label if len(label) <= 24 else label[:23] + "…"
            bar_h = 40
            bar = Image.new("RGBA", (PW, bar_h), (0, 0, 0, 165))
            canvas.paste(bar, (x, y + PH - bar_h), bar)
            draw.text((x + 12, y + PH - bar_h + 7), short, font=_font(24),
                      fill=(255, 255, 255))
        cell_boxes.append((x, y, x + PW, y + PH))

    # arrows: left→right inside a row, then down at the row end
    for index in range(len(cell_boxes) - 1):
        x1, y1, x2, y2 = cell_boxes[index]
        nx1, ny1, nx2, ny2 = cell_boxes[index + 1]
        same_row = y1 == ny1
        if same_row:
            _arrow(draw, (x2 + 6, y1 + PH // 2), (nx1 - 6, ny1 + PH // 2))
        else:
            _arrow(draw, ((x1 + x2) // 2, y2 + 6), ((nx1 + nx2) // 2, ny1 - 6))

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="JPEG", quality=92)
    return out_path


def build_episode_flow(
    project,
    episode_id: str,
    ordered_scene_ids: Sequence[str],
    scene_paths: Dict[str, str],
    *,
    title: str = "",
    labels: Optional[Dict[str, str]] = None,
    log=print,
) -> Optional[Path]:
    """Compose (and archive) the flow chart for one episode.

    The chart is written to ``scenes/flow_<ep>_flow.jpg`` with a matching ``.txt``
    note, and a copy lands in the episode's ``refs/`` folder for generation.

    Keys may be *camera variants* (``scene_track__corner``) rather than bare scene
    ids; pass ``labels`` to give each one a readable name in the chart.
    """
    entries: List[Tuple[str, str]] = []
    seen = set()
    labels = labels or {}
    for sid in ordered_scene_ids:
        path = scene_paths.get(sid)
        if not path or sid in seen:
            continue
        seen.add(sid)
        label = labels.get(sid, "")
        if not label:
            note = ""
            try:
                note = project.scene_note(sid)
            except Exception:
                note = ""
            for line in note.splitlines():
                if line.startswith("场景：") or line.startswith("场景:"):
                    label = line.split("：", 1)[-1].split(":", 1)[-1].strip()
                    break
        entries.append((path, label or sid))

    if len(entries) < 2:
        return None

    out_path = project.scenes_dir / f"flow_{episode_id}.jpg"
    result = compose_flow_chart(
        entries, out_path,
        title=title or f"{episode_id} 场景流程图（按出场顺序）",
    )
    if not result:
        return None

    from .project import now_stamp, write_text

    lines = [
        f"场景流程图：{episode_id}",
        "",
        "出场顺序：",
    ]
    for i, (path, label) in enumerate(entries, 1):
        lines.append(f"{i}. {label}  （{Path(path).name}）")
    lines += [
        "",
        f"使用剧集：{episode_id}",
        f"更新时间：{now_stamp()}",
        "",
    ]
    write_text(project.scenes_dir / f"flow_{episode_id}.txt", "\n".join(lines))
    project.log(f"生成场景流程图 flow_{episode_id}.jpg（{len(entries)} 个场景）")
    log(f"    场景流程图：{len(entries)} 个场景 → {out_path.name}")
    return result
