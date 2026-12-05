import asyncio
import json
import os
import re
import traceback
from pathlib import Path
from dotenv import load_dotenv

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import List, Dict, Any, Optional, Union
from pydantic import BaseModel, Field
import logging

from agno.agent import Agent
from agno.db.sqlite import SqliteDb

def _init_env():
    base = Path(__file__).resolve().parents[1]
    env_file = base / ".env"
    if not env_file.exists():
        raise RuntimeError("Config missing: please copy univa/.env.example to univa/.env and fill your keys.")
    load_dotenv(dotenv_path=str(env_file), override=False)

_init_env()

from univa.config.config import config
from univa.utils.model_factory import create_model
from univa.utils.session_logger import (
    SessionLogger, set_current_logger, get_current_logger, wrap_tools_for_logging,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

#获取prompts文件夹下的提示词文本
def load_prompt(prompt_name: str) -> str:
    prompt_dir = config.get('prompt_dir')
    prompt_path = os.path.join(prompt_dir, f"{prompt_name}.txt")
    
    with open(prompt_path, 'r', encoding='utf-8') as f:
        return f.read()


def generate_todo_progress_event(plan_data: Dict) -> Dict:
    """based on plan_data generate todo_progress event"""
    if not plan_data or "execution_plan" not in plan_data:
        return None
    
    steps = plan_data["execution_plan"]["steps"]
    todo_items = []
    
    for i, step in enumerate(steps):
        status = step.get("status", "pending")
        description = step.get("action_description", f"Step {i+1}")
        
        if status == "success":
            todo_status = "completed"
        elif status == "ongoing":
            todo_status = "in_progress"
        else:
            todo_status = "pending"
        
        todo_items.append({
            "id": i,
            "description": description,
            "status": todo_status,
            "tool": step.get("tool", {}),
            "output": step.get("output", "")
        })
    
    return {
        "type": "todo_progress",
        "items": todo_items,
        "overall_description": plan_data["execution_plan"].get("overall_description", "")
    }



@dataclass
class VisualReport:
    """Visual analysis report produced by VisualObserver for a generated media file."""
    step_number: int
    output_path: str
    media_type: str = ""                       # "image" | "video" | "unknown"
    summary: str = ""                          # natural-language visual description
    characters_detected: List[str] = field(default_factory=list)
    scene_type: str = ""                       # "indoor" | "outdoor" | "abstract"
    dominant_colors: List[str] = field(default_factory=list)
    quality_score: Optional[float] = None      # 0.0–1.0 technical quality
    anomalies: List[str] = field(default_factory=list)


class VisualObserver:
    """Analyses generated images/videos to produce a structured VisualReport.

    Uses the existing multimodal_query() → query_llm_chat() pipeline with the
    configured chat LLM (DeepSeek V4.1 Flash by default; see the llm block in
    config.yaml / .env).
    Video analysis extracts first/mid/last frames with decord, then analyses
    each frame individually and merges the results.
    """

    def __init__(self, llm_config: dict):
        self.llm_config = llm_config
        self.enabled = True

    async def observe(self, step_number: int, output_path: str,
                      expected_description: str = "") -> VisualReport:
        if not self.enabled or not output_path:
            return self._empty_report(step_number)

        media_type = self._detect_media_type(output_path)
        if media_type == "image":
            analysis = await self._analyze_image(output_path, expected_description)
        elif media_type == "video":
            analysis = await self._analyze_video(output_path, expected_description)
        else:
            return self._empty_report(step_number)

        return VisualReport(
            step_number=step_number,
            output_path=output_path,
            media_type=media_type,
            **analysis
        )

    async def _analyze_image(self, image_path: str, expected: str) -> dict:
        """Call multimodal_query (configured chat LLM, multimodal) to
        analyse a single image and return structured fields.

        Retries on transient network errors (ConnectionResetError) up to 2
        times with exponential backoff so that a single API hiccup doesn't
        poison the entire deviation report.
        """
        from univa.utils.query_llm import multimodal_query

        prompt = self._build_image_analysis_prompt(expected)
        last_error = None
        for attempt in range(3):
            try:
                response = multimodal_query(prompt=prompt, image_path=image_path)
                return self._parse_analysis_response(response)
            except (ConnectionError, ConnectionResetError,
                     getattr(__builtins__, 'ConnectionResetError', Exception)) as e:
                last_error = e
                if attempt < 2:
                    delay = 1.0 * (2 ** attempt)
                    logger.warning(
                        f"Frame analysis connection error (attempt {attempt+1}/3), "
                        f"retrying in {delay:.1f}s: {e}"
                    )
                    await asyncio.sleep(delay)
                else:
                    logger.warning(
                        f"Frame analysis failed after 3 attempts: {e}"
                    )
            except Exception as e:
                # Non-retryable error — fail immediately
                raise

        # All retries exhausted — return empty result
        return {"summary": "", "characters_detected": [], "scene_type": "",
                "dominant_colors": [], "anomalies": [str(last_error)]}

    async def _analyze_video(self, video_path: str, expected: str) -> dict:
        """Extract first/mid/last frames, analyse each, merge results.
        Always cleans up the _frames directory regardless of errors."""
        frame_paths = self._extract_key_frames(video_path)
        frames_analysis = []
        for fp in frame_paths:
            try:
                analysis = await self._analyze_image(fp, expected)
                frames_analysis.append(analysis)
            except Exception as e:
                logger.warning(f"Frame analysis failed for {fp}: {e}")
            finally:
                if os.path.exists(fp):
                    try:
                        os.remove(fp)
                    except Exception:
                        pass
        # Always clean up temp frame directory
        tmp_dir = os.path.join(os.path.dirname(video_path), "_frames")
        try:
            if os.path.isdir(tmp_dir):
                for leftover in os.listdir(tmp_dir):
                    try:
                        os.remove(os.path.join(tmp_dir, leftover))
                    except Exception:
                        pass
                os.rmdir(tmp_dir)
        except Exception:
            pass
        return self._merge_frame_analyses(frames_analysis)

    def _extract_key_frames(self, video_path: str) -> List[str]:
        """Extract first, middle and last frames to temporary JPEG files.

        Exception-safe: cleans up the _frames directory on failure so empty
        directories don't accumulate in output folders.

        Uses imencode + binary write instead of cv2.imwrite because OpenCV's
        imwrite does NOT support non-ASCII (e.g. Chinese) paths on Windows.
        """
        from decord import VideoReader, cpu
        import numpy as np
        import cv2

        temp_dir = os.path.join(os.path.dirname(video_path), "_frames")
        os.makedirs(temp_dir, exist_ok=True)

        try:
            vr = VideoReader(video_path, ctx=cpu(0))
            total = len(vr)
            if total <= 0:
                return []

            indices = list(dict.fromkeys([0, total // 2, total - 1]))
            frame_paths = []
            frames = vr.get_batch(indices).asnumpy()
            for i, frame in enumerate(frames):
                frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                out_path = os.path.join(temp_dir, f"frame_{i}.jpg")
                # cv2.imwrite breaks on Windows with non-ASCII paths;
                # use imencode + binary write instead.
                success, encoded = cv2.imencode('.jpg', frame_bgr)
                if not success:
                    logger.warning(f"Failed to encode frame {i}")
                    continue
                with open(out_path, 'wb') as f:
                    f.write(encoded.tobytes())
                # Verify the file was actually written (Windows Unicode safety)
                if os.path.isfile(out_path) and os.path.getsize(out_path) > 0:
                    frame_paths.append(out_path)
                else:
                    logger.warning(f"Frame {i} written but not found on disk: {out_path}")
            return frame_paths
        except Exception as e:
            logger.warning(f"Frame extraction failed for {video_path}: {e}")
            # Clean up empty _frames dir on failure
            try:
                if os.path.isdir(temp_dir) and not os.listdir(temp_dir):
                    os.rmdir(temp_dir)
            except Exception:
                pass
            return []

    def _build_image_analysis_prompt(self, expected: str) -> str:
        return (
            "Analyze this generated image in detail. Output STRICT JSON:\n"
            '{"summary": "<concise visual description>",'
            '"characters_detected": ["<descriptions>"],'
            '"scene_type": "<indoor|outdoor|abstract>",'
            '"dominant_colors": ["<color>", ...],'
            '"quality_score": <0.0-1.0>,'
            '"anomalies": ["<anomaly>", ...]}\n\n'
            f"Expected content: {expected}\n\n"
            "Only output the JSON object, no other text."
        )

    def _parse_analysis_response(self, response: str) -> dict:
        match = re.search(r'\{.*\}', response, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass
        return {"summary": response, "anomalies": ["Failed to parse structured analysis"]}

    def _merge_frame_analyses(self, analyses: List[dict]) -> dict:
        if not analyses:
            return {}
        merged = dict(analyses[0])
        merged["quality_score"] = min(
            (a.get("quality_score", 1.0) for a in analyses), default=1.0
        )
        merged["anomalies"] = list(set(
            a for analysis in analyses for a in analysis.get("anomalies", [])
        ))
        return merged

    def _detect_media_type(self, path: str) -> str:
        ext = os.path.splitext(path)[1].lower()
        if ext in ('.mp4', '.avi', '.mov', '.webm'):
            return "video"
        elif ext in ('.jpg', '.jpeg', '.png', '.webp', '.bmp'):
            return "image"
        return "unknown"

    def _empty_report(self, step_number: int) -> VisualReport:
        return VisualReport(step_number=step_number, output_path="", media_type="unknown")




@dataclass
class VisualStateEntry:
    """Single-step visual state record.

    Attributes:
        step_number: Step index (1-based)
        visual_report: Structured VisualReport from VisualObserver
        quality_gate_result: Quality gate verdict ("PASS" | "WARN" | "FAIL")
        diff_from_previous: Cross-step diff report (None for first step)
        timestamp: ISO-format record time
    """
    step_number: int
    visual_report: 'VisualReport'
    quality_gate_result: str = ""
    quality_issues: List[str] = field(default_factory=list)
    diff_from_previous: Optional['CrossStepDiff'] = None
    timestamp: str = ""


@dataclass
class CrossStepDiff:
    """Difference analysis between two consecutive steps' visual reports."""
    previous_step: int
    current_step: int
    color_palette_match: bool = True
    scene_type_match: bool = True
    character_count_match: bool = True
    style_consistency_score: float = 1.0
    anomalies: List[str] = field(default_factory=list)
    summary: str = ""


class VisualStateLedger:
    """Persistent visual state store spanning the full execution lifecycle.

    Replaces plain-text execution_results for visual awareness.
    Provides query, diff, and context-serialization APIs.

    Usage:
        ledger = VisualStateLedger()
        ledger.record(step_num, visual_report, quality_result)
        latest = ledger.latest()
        context = ledger.to_context_string()
    """

    def __init__(self):
        self._entries: Dict[int, VisualStateEntry] = {}
        self._property_tracker = PropertyContinuityTracker()

    def record(self, step_number: int, visual_report: 'VisualReport',
               quality_gate_result: str, quality_issues: List[str] = None,
               diff: 'CrossStepDiff' = None):
        """Record one step's visual state."""
        entry = VisualStateEntry(
            step_number=step_number,
            visual_report=visual_report,
            quality_gate_result=quality_gate_result,
            quality_issues=quality_issues or [],
            diff_from_previous=diff,
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        )
        self._entries[step_number] = entry
        self._property_tracker.update(entry)

    def get(self, step_number: int) -> Optional[VisualStateEntry]:
        """Retrieve a specific step's visual state."""
        return self._entries.get(step_number)

    def latest(self) -> Optional[VisualStateEntry]:
        """Return the most recent visual state entry."""
        if not self._entries:
            return None
        return self._entries[max(self._entries.keys())]

    def get_all(self) -> Dict[int, VisualStateEntry]:
        """Return all visual state entries."""
        return dict(self._entries)

    def count(self) -> int:
        """Number of recorded steps."""
        return len(self._entries)

    def has_quality_failures(self) -> bool:
        """True if any step's quality gate returned FAIL."""
        return any(
            e.quality_gate_result == "FAIL"
            for e in self._entries.values()
        )

    def get_failed_steps(self) -> List[int]:
        """Return step numbers whose quality gate returned FAIL."""
        return [
            num for num, e in self._entries.items()
            if e.quality_gate_result == "FAIL"
        ]

    def to_context_string(self, max_summary_length: int = 200) -> str:
        """Serialize the ledger as human-readable text for ActAgent context injection."""
        if not self._entries:
            return "No visual state recorded yet."

        lines = ["## Visual State Ledger\n"]
        for num in sorted(self._entries.keys()):
            e = self._entries[num]
            vr = e.visual_report

            lines.append(f"### Step {num}")
            if vr.summary:
                summary = vr.summary[:max_summary_length]
                lines.append(f"- Visual: {summary}")
            if vr.characters_detected:
                lines.append(f"- Characters: {', '.join(vr.characters_detected[:5])}")
            if vr.dominant_colors:
                lines.append(f"- Dominant Colors: {', '.join(vr.dominant_colors)}")
            if vr.scene_type:
                lines.append(f"- Scene Type: {vr.scene_type}")
            if vr.quality_score is not None:
                lines.append(f"- Quality Score: {vr.quality_score:.2f}")

            lines.append(f"- Quality Gate: {e.quality_gate_result}")
            if e.quality_issues:
                lines.append(f"- Issues: {'; '.join(e.quality_issues)}")

            if e.diff_from_previous:
                d = e.diff_from_previous
                lines.append(
                    f"- Cross-Step Diff (vs Step {d.previous_step}): "
                    f"Color={'✓' if d.color_palette_match else '✗'} "
                    f"Scene={'✓' if d.scene_type_match else '✗'} "
                    f"Style Score={d.style_consistency_score:.2f}"
                )
                if d.anomalies:
                    lines.append(f"  Anomalies: {'; '.join(d.anomalies)}")

            lines.append("")

        continuity = self._property_tracker.summarize()
        if continuity:
            lines.append(f"### Continuity Summary\n{continuity}")

        return "\n".join(lines)

    def get_continuity_hint(self) -> str:
        """Return a one-paragraph hint about visual continuity for the next step."""
        if self.count() < 2:
            return "This is an early step — no continuity constraints yet."

        latest = self.latest()
        if not latest or not latest.diff_from_previous:
            return "Maintain visual consistency with previous steps."

        d = latest.diff_from_previous
        hints = []
        if not d.color_palette_match:
            hints.append("⚠ Color palette changed — ensure consistent colors.")
        if not d.scene_type_match:
            hints.append("⚠ Scene type changed — verify this is intentional.")
        if d.style_consistency_score < 0.7:
            hints.append("⚠ Style consistency is low — adjust prompt to match previous style.")
        if not hints:
            hints.append("✓ Visual continuity looks good — maintain current style.")

        return " ".join(hints)


@dataclass
class PropertySnapshot:
    """Single-step visual property snapshot for trend tracking."""
    step_number: int
    quality_score: Optional[float] = None
    dominant_colors: List[str] = field(default_factory=list)
    scene_type: str = ""
    character_count: int = 0


class PropertyContinuityTracker:
    """Tracks key visual property trends across the execution lifecycle.

    Detects: quality-score decline, scene-type oscillation, and other anomalies.
    """

    def __init__(self):
        self._snapshots: List[PropertySnapshot] = []
        self._quality_trend: List[float] = []
        self._warnings: List[str] = []

    def update(self, entry: 'VisualStateEntry'):
        """Ingest a new step entry and check for anomaly trends."""
        vr = entry.visual_report
        snap = PropertySnapshot(
            step_number=entry.step_number,
            quality_score=vr.quality_score,
            dominant_colors=list(vr.dominant_colors),
            scene_type=vr.scene_type,
            character_count=len(vr.characters_detected),
        )
        self._snapshots.append(snap)
        if vr.quality_score is not None:
            self._quality_trend.append(vr.quality_score)

        self._check_trends()

    def _check_trends(self):
        """Run deterministic trend checks."""
        self._warnings.clear()

        # Quality decline over last 3 steps
        if len(self._quality_trend) >= 3:
            recent = self._quality_trend[-3:]
            if recent[0] > recent[1] > recent[2]:
                self._warnings.append(
                    "⚠ Quality score declining over last 3 steps: "
                    f"{recent[0]:.2f} → {recent[1]:.2f} → {recent[2]:.2f}"
                )

        # Scene type oscillation over last 4 steps
        if len(self._snapshots) >= 4:
            scenes = [s.scene_type for s in self._snapshots[-4:] if s.scene_type]
            if len(set(scenes)) >= 3:
                self._warnings.append(
                    f"⚠ Scene type fluctuating unusually: {scenes}"
                )

    def summarize(self) -> str:
        """Produce a one-paragraph continuity summary."""
        if not self._snapshots:
            return ""

        parts = []
        if self._quality_trend:
            avg_q = sum(self._quality_trend) / len(self._quality_trend)
            parts.append(
                f"Average quality score across {len(self._quality_trend)} steps: "
                f"{avg_q:.2f}"
            )

        if self._warnings:
            parts.append("\n".join(self._warnings))

        return "\n".join(parts)

    def get_snapshots(self) -> List[PropertySnapshot]:
        return list(self._snapshots)


class DeviationLevel(Enum):
    NONE = "none"
    MINOR = "minor"
    MODERATE = "moderate"
    MAJOR = "major"
    CRITICAL = "critical"


@dataclass
class DeviationReport:
    level: DeviationLevel
    visual_report: VisualReport
    step_expected: str
    mismatches: List[str] = field(default_factory=list)
    suggestion: str = ""


class DeviationDetector:
    """Two-layer deviation detection between expected and actual output.

    Layer 1 (rule-based): fast, deterministic checks on quality_score and
        critical anomaly keywords — no API call.
    Layer 2 (LLM semantic): calls query_llm_chat (DeepSeek V4.1 Flash)
        to semantically compare expected vs actual visual analysis.
    """

    def __init__(self, llm_config: dict):
        self.llm_config = llm_config

    async def detect(self, visual_report: VisualReport,
                     step_description: str,
                     plan_context: dict) -> DeviationReport:
        # If the visual report is empty (frame extraction failed), don't
        # flag as critical — skip visual checks and trust the quality gate.
        if not visual_report.summary and not visual_report.anomalies:
            return DeviationReport(
                level=DeviationLevel.NONE, visual_report=visual_report,
                step_expected=step_description,
                mismatches=[],
                suggestion="Visual analysis unavailable — skipping deviation check."
            )

        # Layer 1: deterministic rules
        rule_result = self._rule_based_check(visual_report)
        if rule_result.level == DeviationLevel.CRITICAL:
            return rule_result

        # Layer 2: LLM semantic comparison
        llm_result = await self._llm_semantic_check(
            visual_report, step_description, plan_context
        )

        levels = list(DeviationLevel)
        final = max(rule_result, llm_result, key=lambda r: levels.index(r.level))
        return final

    def _rule_based_check(self, report: VisualReport) -> DeviationReport:
        anomalies: List[str] = []

        if report.quality_score is not None and report.quality_score < 0.3:
            anomalies.append(f"Quality score critically low: {report.quality_score}")
            return DeviationReport(
                level=DeviationLevel.CRITICAL, visual_report=report,
                step_expected="", mismatches=anomalies,
                suggestion="Regenerate with adjusted parameters."
            )

        critical_keywords = [
            "distorted face", "missing limbs", "completely black",
            "blank frame", "corrupted", "unrecognizable"
        ]
        for a in report.anomalies:
            if any(kw in a.lower() for kw in critical_keywords):
                anomalies.append(a)

        if len(anomalies) >= 2:
            return DeviationReport(
                level=DeviationLevel.MAJOR, visual_report=report,
                step_expected="", mismatches=anomalies,
                suggestion="Multiple critical anomalies detected. Consider regenerating."
            )

        if report.quality_score is not None and report.quality_score < 0.6:
            return DeviationReport(
                level=DeviationLevel.MODERATE, visual_report=report,
                step_expected="", mismatches=anomalies,
                suggestion="Quality below threshold. Adjust prompt for next steps."
            )

        return DeviationReport(
            level=DeviationLevel.NONE, visual_report=report,
            step_expected="", mismatches=anomalies
        )

    async def _llm_semantic_check(self, visual_report: VisualReport,
                                   step_description: str,
                                   plan_context: dict) -> DeviationReport:
        from univa.utils.query_llm import query_llm_chat

        prompt = (
            "You are a video production quality inspector.\n\n"
            "Compare the EXPECTED output with the ACTUAL visual analysis, "
            "and determine the deviation level.\n\n"
            f"## Expected Output (from the plan)\n{step_description}\n\n"
            f"## Plan Context\n{json.dumps(plan_context.get('execution_plan', {}), indent=2, ensure_ascii=False)}\n\n"
            f"## Actual Visual Analysis\n"
            f"- Summary: {visual_report.summary}\n"
            f"- Characters Detected: {visual_report.characters_detected}\n"
            f"- Scene Type: {visual_report.scene_type}\n"
            f"- Dominant Colors: {visual_report.dominant_colors}\n"
            f"- Anomalies: {visual_report.anomalies}\n\n"
            "## CRITICAL: Video Generation Tolerance\n"
            "In AI video generation, the following are NORMAL and should be "
            "classified as 'minor' or 'none':\n"
            "- Slight color temperature shifts (e.g. 'golden yellow' → 'warm amber')\n"
            "- Minor composition differences (character slightly off-center)\n"
            "- Subtle style/lighting variations between segments\n"
            "- Character size/position variance within 20%\n"
            "- Slightly different wording describing the same visual element\n\n"
            "ONLY flag 'major' when: character is completely missing, "
            "entirely wrong scene, severely corrupted output.\n"
            "ONLY flag 'critical' when: black frame, garbled/unrecognizable output, "
            "video file is broken.\n\n"
            "## Deviation Levels\n"
            '- "none": Output matches expectation within normal generation variance\n'
            '- "minor": Cosmetic differences (e.g., slightly warmer colors, minor composition shift)\n'
            '- "moderate": Noticeable but non-blocking differences (e.g., character outfit color changed)\n'
            '- "major": Significant problem (e.g., main character missing, entirely wrong scene type)\n'
            '- "critical": Complete failure (e.g., black frame, garbled output, file corruption)\n\n'
            "Output STRICT JSON:\n"
            '{"level": "<none|minor|moderate|major|critical>",'
            '"mismatches": ["<specific mismatch>", ...],'
            '"suggestion": "<specific advice for fixing>"}'
        )

        messages = [{"role": "user", "content": prompt}]
        response = query_llm_chat(
            messages=messages,
            max_completion_tokens=2048,
            llm_cfg=self.llm_config,
        )

        parsed = self._parse_llm_response(response.get("content", ""))
        return DeviationReport(
            level=DeviationLevel(parsed.get("level", "none")),
            visual_report=visual_report,
            step_expected=step_description,
            mismatches=parsed.get("mismatches", []),
            suggestion=parsed.get("suggestion", ""),
        )

    def _parse_llm_response(self, content: str) -> dict:
        match = re.search(r'\{.*\}', content, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass
        return {"level": "none", "mismatches": [], "suggestion": ""}


# ---------------------------------------------------------------------------
# Consistency Checkpoints
# ---------------------------------------------------------------------------

CONSISTENCY_CHECKPOINTS = {
    "after_character_generation": {
        "trigger_tools": ["text2image_generate"],
        "trigger_phase": "character",
        "check": ("Verify all generated character images share consistent art style, "
                  "lighting direction, and level of detail."),
        "action_on_fail": "Regenerate outlier characters with style reference to the best one.",
    },
    "after_keyframe_generation": {
        "trigger_tools": ["text2image_generate", "image2image_generate"],
        "trigger_phase": "keyframe",
        "check": ("Verify all keyframes maintain consistent character appearance, "
                  "color palette, and lighting across shots."),
        "action_on_fail": "Regenerate inconsistent keyframes using the most consistent one as reference.",
    },
    "before_merge": {
        "trigger_tools": ["image2video_gen"],
        "trigger_phase": "video_segment",
        "check": ("Compare last frame of segment N with first frame of segment N+1. "
                  "Verify smooth transition potential."),
        "action_on_fail": "Insert frame2frame_video_gen transition segments between mismatched clips.",
    },
    "final_quality_gate": {
        "trigger": "before merge2videos",
        "check": ("Sample frames from all segments. Verify global style consistency, "
                  "color grading uniformity, and overall narrative flow."),
        "action_on_fail": "Apply color grading correction pass or regenerate worst segments.",
    },
}


class ConsistencyCheckpointManager:
    """Manages hard-coded consistency checkpoints at key pipeline nodes."""

    def __init__(self, visual_observer: VisualObserver,
                 deviation_detector: DeviationDetector):
        self.observer = visual_observer
        self.detector = deviation_detector
        self.checkpoint_history: List[Dict] = []

    async def check(self, checkpoint_name: str, generated_files: List[str],
                    plan_context: Dict) -> List[DeviationReport]:
        config = CONSISTENCY_CHECKPOINTS.get(checkpoint_name)
        if not config:
            return []

        reports = []
        for file_path in generated_files:
            vr = await self.observer.observe(0, file_path, config["check"])
            dr = await self.detector.detect(vr, config["check"], plan_context)
            reports.append(dr)

        self.checkpoint_history.append({
            "checkpoint": checkpoint_name,
            "files_checked": len(generated_files),
            "reports": reports,
        })
        return [r for r in reports if r.level in (DeviationLevel.MAJOR, DeviationLevel.CRITICAL)]

    async def execute_remediation(self, checkpoint_name: str,
                                   failed_reports: List[DeviationReport]) -> List[str]:
        config = CONSISTENCY_CHECKPOINTS.get(checkpoint_name, {})
        action = config.get("action_on_fail", "Manual review required.")
        logger.warning("Checkpoint '%s' failed. Action: %s", checkpoint_name, action)
        return []


class PlanAgent:
    def __init__(self, direct_tools, plan_db):
        self.direct_tools = direct_tools  # List of (name, callable)
        
        plan_prompt = load_prompt("plan")
        
        full_instructions = f"{plan_prompt}\n"
        
        # Get model configuration from config / .env
        plan_model_provider = config.get('plan_model_provider', 'deepseek')
        plan_model_id = config.get('plan_model_id', 'deepseek-flash')
        plan_model_api_key = config.get('plan_model_api_key', '')
        plan_model_base_url = config.get('plan_model_base_url', '')
        plan_model_extra_params = config.get('plan_model_extra_params', '')
        

        #制成ango agent
        self.agent = Agent(
            name="Univideo Plan Agent",
            model=create_model(
                provider=plan_model_provider,
                model_id=plan_model_id,
                api_key=plan_model_api_key,
                base_url=plan_model_base_url or None,
                extra_params=plan_model_extra_params,
            ),
            instructions=full_instructions,
            db=plan_db,
            add_history_to_context=False,
            num_history_messages=0,
            session_state={
                "execution_history": []
            }
        )
    

    #将工具转化为可嵌入提示词的格式
    def _get_available_tools_description(self) -> str:
        tools_info = []
        for name, fn in self.direct_tools:
            desc = getattr(fn, '__doc__', '') or ''
            tools_info.append(f"- {name}: {desc}")
        return "\n".join(tools_info) if tools_info else "No tools available"
    

    @staticmethod
    def _is_api_error_message(content: str) -> bool:
        """Detect API error messages that the Agno framework may return as
        response content instead of raising an exception.

        Returns True if the content looks like an API/connection error rather
        than a legitimate LLM response.
        """
        if not isinstance(content, str):
            return False
        # Common error patterns from Agno / OpenAI-compatible API failures
        error_patterns = [
            "Connection error",
            "ConnectionError",
            "connection error",
            "API connection error",
            "Error in Agent run",
            "APIConnectionError",
            "Connection reset",
            "Connection refused",
            "Connection timed out",
            "Timed out",
            "timeout",
            "Rate limit",
            "rate_limit",
            "Service Unavailable",
            "503",
            "502 Bad Gateway",
            "Internal Server Error",
        ]
        return any(pattern in content for pattern in error_patterns)

    #将规划转化为json格式，可以提取回复中的json内容，无法解析时返回原str
    def extract_plan_from_content(self, content: str) -> Union[Dict, str]:
        """Extract a JSON plan dict from LLM response text.

        Tries every '{' position in the text until it finds one that yields
        a parseable JSON object containing the 'execution_plan' key.
        Auto-repairs common LLM JSON mistakes (missing braces, trailing commas,
        unescaped control chars in strings). Falls back to regex-based extraction
        when JSON parsing fails entirely.
        """
        # Log a preview of the raw response for debugging
        preview = content[:300] if isinstance(content, str) else str(content)[:300]
        logger.info("extract_plan: raw response preview (%d chars): %s",
                     len(content) if isinstance(content, str) else -1, preview)

        if not isinstance(content, str):
            logger.warning("extract_plan: content is not a string (type=%s)", type(content))
            content = str(content)

        try:
            # First, try the full content as JSON (sanitized + repaired)
            result = PlanAgent._try_parse_with_repair(content)
            if result is not None and isinstance(result, dict) and "execution_plan" in result:
                logger.info("extract_plan: successfully parsed full content as plan with %d steps",
                            len(result.get("execution_plan", {}).get("steps", [])))
                return result

            # Try each candidate JSON substring (from each '{' position)
            candidates = PlanAgent._extract_all_json_candidates(content)
            logger.info("extract_plan: got %d JSON candidates", len(candidates))

            for json_str in candidates:
                result = PlanAgent._try_parse_with_repair(json_str)
                if result is not None and isinstance(result, dict) and "execution_plan" in result:
                    logger.info("extract_plan: successfully parsed plan with %d steps",
                                len(result.get("execution_plan", {}).get("steps", [])))
                    return result

            # No candidate had execution_plan — try regex-based fallback
            if candidates:
                logger.warning("extract_plan: %d candidates parsed but none had 'execution_plan'", len(candidates))
            else:
                logger.warning("extract_plan: no JSON candidates found in content")

            # Last resort: regex-based extraction from broken JSON
            fallback = PlanAgent._extract_plan_by_regex(content)
            if fallback is not None:
                logger.info("extract_plan: recovered plan via regex fallback with %d steps",
                            len(fallback.get("execution_plan", {}).get("steps", [])))
                return fallback

            return content
        except Exception as e:
            logger.warning("extract_plan: unexpected error: %s", e)
            return content

    @staticmethod
    def _sanitize_json_text(text: str) -> str:
        """Preprocess text to fix common LLM JSON formatting issues before
        any parsing is attempted.

        Handles:
        - Literal newlines inside JSON string values (must be \\n in valid JSON)
        - Literal tabs inside JSON string values (must be \\t)
        - Bare control characters (0x00-0x1F except \\n, \\r, \\t which are
          handled separately)
        - Windows-style line endings (\\r\\n) inside strings
        - Stray backslash characters that aren't valid escapes
        """
        # Strategy: iterate through the text tracking whether we're inside a
        # JSON string. When inside a string, replace literal control chars with
        # their escaped equivalents.
        result = []
        in_string = False
        escape = False
        i = 0
        while i < len(text):
            ch = text[i]

            if escape:
                result.append(ch)
                escape = False
                i += 1
                continue

            if ch == '\\' and in_string:
                result.append(ch)
                escape = True
                i += 1
                continue

            if ch == '"':
                in_string = not in_string
                result.append(ch)
                i += 1
                continue

            if in_string:
                # Fix literal newlines inside JSON strings
                if ch == '\r' and i + 1 < len(text) and text[i + 1] == '\n':
                    # Windows CRLF → \n
                    result.append('\\n')
                    i += 2
                    continue
                elif ch == '\r':
                    result.append('\\n')
                    i += 1
                    continue
                elif ch == '\n':
                    result.append('\\n')
                    i += 1
                    continue
                elif ch == '\t':
                    result.append('\\t')
                    i += 1
                    continue
                elif ord(ch) < 0x20:
                    # Other control characters → \\uXXXX
                    result.append('\\u{:04x}'.format(ord(ch)))
                    i += 1
                    continue
                else:
                    result.append(ch)
                    i += 1
                    continue
            else:
                result.append(ch)
                i += 1
                continue

        return ''.join(result)

    @staticmethod
    def _try_parse_with_repair(json_str: str) -> Optional[dict]:
        """Try to parse a JSON string, with progressive repair attempts
        for common LLM mistakes (trailing commas, missing closing braces,
        misplaced step-level keys inside nested objects, unescaped control
        characters inside strings)."""
        # Attempt 0: direct parse
        try:
            return json.loads(json_str)
        except json.JSONDecodeError:
            pass

        # Attempt 0b: sanitize (fix newlines/tabs in strings) then direct parse
        sanitized = PlanAgent._sanitize_json_text(json_str)
        if sanitized != json_str:
            try:
                return json.loads(sanitized)
            except json.JSONDecodeError:
                pass

        # Attempt 1: remove all trailing commas
        repaired = re.sub(r',\s*}', '}', json_str)
        repaired = re.sub(r',\s*]', ']', repaired)
        try:
            return json.loads(repaired)
        except json.JSONDecodeError:
            pass

        # Attempt 1b: sanitize + trailing-comma removal
        repaired_s = re.sub(r',\s*}', '}', sanitized)
        repaired_s = re.sub(r',\s*]', ']', repaired_s)
        if repaired_s != sanitized:
            try:
                return json.loads(repaired_s)
            except json.JSONDecodeError:
                pass

        # Attempt 2: add missing closing braces at the end (1-5)
        for extra in range(1, 6):
            try:
                return json.loads(json_str + '}' * extra)
            except json.JSONDecodeError:
                continue

        # Attempt 2b: sanitized + end braces
        for extra in range(1, 6):
            try:
                return json.loads(sanitized + '}' * extra)
            except json.JSONDecodeError:
                continue

        # Attempt 3: trailing-comma removal + end braces
        for extra in range(1, 6):
            try:
                return json.loads(repaired + '}' * extra)
            except json.JSONDecodeError:
                continue

        # Attempt 3b: sanitized + trailing-comma + end braces
        for extra in range(1, 6):
            try:
                return json.loads(repaired_s + '}' * extra)
            except json.JSONDecodeError:
                continue

        # Attempt 4: insert missing '}' before step-level keys that the LLM
        # commonly nests inside the 'tool' object by mistake.
        # The prompt schema expects: tool{…}, dependencies[…], status, output
        # LLM often produces: tool{…, dependencies[…], status, output}
        # i.e. omitting the '}' that closes the tool object.
        step_keys = ['dependencies', 'status', 'output']
        for key in step_keys:
            # Match:  ],\s*"dependencies"  →  insert } before "dependencies"
            pat = r'(\])\s*,?\s*(\n\s*)"' + key + r'"'
            attempt = re.sub(pat, r'\1\n      }\n    ,\n    "' + key + r'"', json_str)
            if attempt != json_str:
                # Clean up any double-commas that may result
                attempt = re.sub(r',\s*,', ',', attempt)
                try:
                    return json.loads(attempt)
                except json.JSONDecodeError:
                    pass
                # Also try with trailing-comma removal
                attempt2 = re.sub(r',\s*}', '}', attempt)
                attempt2 = re.sub(r',\s*]', ']', attempt2)
                try:
                    return json.loads(attempt2)
                except json.JSONDecodeError:
                    pass

        # Attempt 5: try all repair strategies on the sanitized version
        # (combined: sanitize + fix tool nesting + trailing commas + end braces)
        for key in step_keys:
            pat = r'(\])\s*,?\s*(\n\s*)"' + key + r'"'
            attempt5 = re.sub(pat, r'\1\n      }\n    ,\n    "' + key + r'"', sanitized)
            if attempt5 != sanitized:
                attempt5 = re.sub(r',\s*,', ',', attempt5)
                cleaned5 = re.sub(r',\s*}', '}', attempt5)
                cleaned5 = re.sub(r',\s*]', ']', cleaned5)
                for extra in range(0, 6):
                    try:
                        to_try = cleaned5 + '}' * extra if extra > 0 else cleaned5
                        return json.loads(to_try)
                    except json.JSONDecodeError:
                        continue

        return None

    @staticmethod
    def _extract_plan_by_regex(text: str) -> Optional[dict]:
        """Last-resort regex-based plan extraction when JSON is too broken to
        parse. Extracts task_analysis, total_steps, and individual steps using
        regex patterns that match the plan schema keys.

        This handles cases where the LLM output contains valid plan structure
        but the JSON is malformed in ways our repair strategies can't fix
        (e.g. deeply nested unescaped characters, encoding artifacts, etc.).
        """
        try:
            # Extract task_analysis
            ta_match = re.search(
                r'"task_analysis"\s*:\s*"((?:[^"\\]|\\.)*)"',
                text, re.DOTALL
            )
            task_analysis = ta_match.group(1) if ta_match else ""
            # Unescape JSON escapes in the extracted string
            task_analysis = re.sub(r'\\"', '"', task_analysis)
            task_analysis = re.sub(r'\\n', '\n', task_analysis)
            task_analysis = re.sub(r'\\t', '\t', task_analysis)

            # Extract total_steps
            ts_match = re.search(r'"total_steps"\s*:\s*(\d+)', text)
            total_steps = int(ts_match.group(1)) if ts_match else 0

            # Extract individual steps: find each "step_number" block
            # Match from "step_number": N through to the next "step_number" or
            # the end of the steps array
            steps = []
            # Find the steps array: everything between "steps": [ and the
            # matching ] that closes the top-level steps array
            steps_start = text.find('"steps"')
            if steps_start == -1:
                logger.warning("_extract_plan_by_regex: no 'steps' key found")
                return None

            # Find the '[' after "steps":
            bracket_pos = text.find('[', steps_start)
            if bracket_pos == -1:
                return None

            # Find each step by locating "step_number" patterns
            step_pattern = re.compile(
                r'"step_number"\s*:\s*(\d+)\s*,\s*'
                r'"action_description"\s*:\s*"((?:[^"\\]|\\.)*)"',
                re.DOTALL
            )
            step_matches = list(step_pattern.finditer(text))

            # Find tool blocks for each step
            tool_pattern = re.compile(
                r'"tool"\s*:\s*\{[^}]*"name"\s*:\s*"([^"]+)"[^}]*'
                r'"purpose"\s*:\s*"((?:[^"\\]|\\.)*)"',
                re.DOTALL
            )
            tool_matches = list(tool_pattern.finditer(text))

            # Find input_requirements arrays
            ir_pattern = re.compile(
                r'"input_requirements"\s*:\s*\[(.*?)\]',
                re.DOTALL
            )
            ir_matches = list(ir_pattern.finditer(text))

            # Find dependencies arrays
            dep_pattern = re.compile(
                r'"dependencies"\s*:\s*\[(.*?)\]',
                re.DOTALL
            )
            dep_matches = list(dep_pattern.finditer(text))

            # Find status values
            status_pattern = re.compile(
                r'"status"\s*:\s*"([^"]+)"',
                re.DOTALL
            )
            status_matches = list(status_pattern.finditer(text))

            # Find output values
            output_pattern = re.compile(
                r'"output"\s*:\s*"((?:[^"\\]|\\.)*)"',
                re.DOTALL
            )
            output_matches = list(output_pattern.finditer(text))

            for idx, sm in enumerate(step_matches):
                step_num = int(sm.group(1))
                action_desc = sm.group(2)
                # Unescape
                action_desc = re.sub(r'\\"', '"', action_desc)
                action_desc = re.sub(r'\\n', '\n', action_desc)
                action_desc = re.sub(r'\\t', '\t', action_desc)

                # Get corresponding tool info
                tool_name = ""
                tool_purpose = ""
                if idx < len(tool_matches):
                    tool_name = tool_matches[idx].group(1)
                    tool_purpose = tool_matches[idx].group(2)
                    tool_purpose = re.sub(r'\\"', '"', tool_purpose)

                # Get input_requirements
                input_reqs = []
                if idx < len(ir_matches):
                    ir_text = ir_matches[idx].group(1)
                    # Extract individual string items from the array
                    ir_items = re.findall(r'"((?:[^"\\]|\\.)*)"', ir_text, re.DOTALL)
                    input_reqs = [
                        re.sub(r'\\"', '"', re.sub(r'\\n', '\n', item))
                        for item in ir_items
                    ]

                # Get dependencies
                deps = []
                if idx < len(dep_matches):
                    dep_text = dep_matches[idx].group(1)
                    dep_nums = re.findall(r'\d+', dep_text)
                    deps = [int(d) for d in dep_nums]

                # Get status
                status = "pending"
                if idx < len(status_matches):
                    status = status_matches[idx].group(1)

                # Get output
                output = ""
                if idx < len(output_matches):
                    output = output_matches[idx].group(1)

                steps.append({
                    "step_number": step_num,
                    "action_description": action_desc,
                    "tool": {
                        "name": tool_name,
                        "purpose": tool_purpose,
                        "input_requirements": input_reqs,
                    },
                    "dependencies": deps,
                    "status": status,
                    "output": output,
                })

            if not steps:
                logger.warning("_extract_plan_by_regex: no steps extracted")
                return None

            logger.info("_extract_plan_by_regex: extracted %d steps via regex", len(steps))
            return {
                "task_analysis": task_analysis,
                "execution_plan": {
                    "total_steps": total_steps or len(steps),
                    "steps": steps,
                },
            }
        except Exception as e:
            logger.warning("_extract_plan_by_regex: error: %s", e)
            return None

    @staticmethod
    def _extract_all_json_candidates(text: str) -> list:
        """Find all possible JSON object substrings by scanning for '{' and
        matching braces. Returns candidates sorted from largest (outermost) to
        smallest, with the outermost match for each start position."""
        candidates = []
        # Find all '{' positions
        positions = [i for i, ch in enumerate(text) if ch == '{']
        for pos in positions:
            end = PlanAgent._find_matching_brace(text, pos)
            if end != -1 and end > pos:
                candidates.append(text[pos:end + 1])
        # Deduplicate while preserving order: keep first occurrence of each
        seen = set()
        unique = []
        for c in candidates:
            if c not in seen:
                seen.add(c)
                unique.append(c)
        # Sort by length descending (outermost/largest first) but keep
        # candidates that came from a ```json fence first
        fenced = [c for c in unique if '```json' in text and
                   text.find(c) > text.find('```json')]
        rest = [c for c in unique if c not in fenced]
        # Within each group, prefer longer (more complete) JSON
        fenced.sort(key=len, reverse=True)
        rest.sort(key=len, reverse=True)
        return fenced + rest

    @staticmethod
    def _find_matching_brace(text: str, start: int) -> int:
        """Given the position of an opening '{', find the matching closing '}'.
        Handles nested braces and strings correctly. Returns -1 on failure."""
        depth = 0
        i = start
        in_string = False
        escape = False
        while i < len(text):
            ch = text[i]
            if escape:
                escape = False
                i += 1
                continue
            if ch == '\\' and in_string:
                escape = True
                i += 1
                continue
            if ch == '"':
                in_string = not in_string
                i += 1
                continue
            if in_string:
                i += 1
                continue
            if ch == '{':
                depth += 1
            elif ch == '}':
                depth -= 1
                if depth == 0:
                    return i
            i += 1
        return -1
    
    async def generate_plan(self, session_id, user_request: str) -> Optional[Dict]:
        input_context = f"User Request: {user_request}\n"
        history_summary = ""

        try:
            execution_historys = self.agent.get_session_state(session_id).get("execution_history", None)
        except Exception:
            execution_historys = None

        if execution_historys:
            # Inject compact natural-language summaries instead of raw JSON
            sanitized = self._sanitize_execution_history(execution_historys)
            if sanitized:
                history_text = "## Previous Successful Tasks (reference only)\n"
                for i, entry in enumerate(sanitized):
                    if isinstance(entry, dict) and 'task' in entry:
                        # New summary format
                        history_text += (
                            f"- Task {i+1}: {entry.get('task', '?')}\n"
                            f"  Tools: {', '.join(entry.get('tools_used', []))}\n"
                            f"  Result: {entry.get('successful_steps')}/{entry.get('total_steps')} steps OK "
                            f"({entry.get('timestamp', '?')})\n"
                        )
                    else:
                        # Legacy full-JSON format — extract key info
                        er = entry.get('execution_results', {}) if isinstance(entry, dict) else {}
                        tools = list(dict.fromkeys(
                            s.get('tool', {}).get('name', '?')
                            for s in entry.get('plan', {}).get('execution_plan', {}).get('steps', [])
                        )) if isinstance(entry, dict) else []
                        ok = sum(1 for v in er.values() if isinstance(v, dict) and v.get('success') in [True, 'True', 'true'])
                        history_text += (
                            f"- Task {i+1}: {len(er)} steps, {ok} OK"
                            f"{' — Tools: ' + ', '.join(tools) if tools else ''}\n"
                        )
                input_context += history_text
                input_context += "\nUse the above ONLY as reference. Generate a NEW plan for the current request.\n"
                history_summary = history_text

        # ── Log plan input (including the exact system prompt) ──
        sess_log = get_current_logger()
        if sess_log:
            _instructions = getattr(self.agent, "instructions", "") or ""
            if isinstance(_instructions, (list, tuple)):
                _instructions = "\n".join(str(x) for x in _instructions)
            sess_log.log_plan_input(
                user_request, history_summary, system_prompt=str(_instructions)
            )

        try:
            response = await self.agent.arun(
                input=input_context,
                stream=False,
                session_id=session_id
            )
        except Exception as e:
            logger.error("Plan agent API call failed: %s", e)
            if sess_log:
                sess_log.log_plan_output(str(e), None, 0)
            return None

        plan_output = response.content

        # Guard: detect API error messages that slipped through as content
        if isinstance(plan_output, str) and PlanAgent._is_api_error_message(plan_output):
            logger.error("Plan agent returned an API error: %s", plan_output[:200])
            if sess_log:
                sess_log.log_plan_output(plan_output, None, 0)
            return None

        plan_output_format = self.extract_plan_from_content(plan_output)

        # If extraction returned a non-dict (raw string that couldn't be parsed),
        # treat it as a plan generation failure.
        if not isinstance(plan_output_format, dict):
            logger.error("Plan agent failed to produce a valid plan. Raw output preview: %s",
                         str(plan_output_format)[:200])
            if sess_log:
                sess_log.log_plan_output(plan_output, None, 0)
            return None

        # ── Log plan output ──
        if sess_log:
            steps_cnt = len(plan_output_format.get('execution_plan', {}).get('steps', []))
            sess_log.log_plan_output(plan_output, plan_output_format, steps_cnt)

        return plan_output_format

    def _sanitize_execution_history(self, history: list) -> list:
        """Clean execution history: pass through summary entries, filter failed legacy entries,
        and verify file existence for any output paths."""
        sanitized = []
        for entry in history:
            if not isinstance(entry, dict):
                continue

            # New summary format — keep directly (no file paths to verify)
            if 'task' in entry and 'tools_used' in entry:
                sanitized.append(entry)
                continue

            # Legacy full-JSON format — deep copy and verify
            entry_copy = json.loads(json.dumps(entry))
            results = entry_copy.get('execution_results', {})
            if not isinstance(results, dict):
                continue

            # Skip entries with very low success rate (< 50%)
            total = len(results)
            success = sum(
                1 for v in results.values()
                if isinstance(v, dict) and v.get('success') in [True, 'True', 'true']
            )
            if total > 0 and success / total < 0.5:
                logger.info(f"Dropping legacy history entry: {success}/{total} steps OK")
                continue

            # Verify output paths still exist on disk
            for step_num, step_result in results.items():
                if isinstance(step_result, dict):
                    success_val = step_result.get('success')
                    is_success = success_val in [True, 'True', 'true']
                    output_path = step_result.get('output_path')
                    if is_success and output_path and not os.path.exists(output_path):
                        logger.warning(f"Sanitizing history: step {step_num} claimed success but '{output_path}' does not exist. Marking as failed.")
                        step_result['success'] = 'False'
                        step_result['message'] = f"[SANITIZED] Output file no longer exists: {output_path}"
                        step_result['output_path'] = None

            sanitized.append(entry_copy)
        return sanitized

    # Maximum number of successful task summaries to retain in execution_history
    MAX_HISTORY_ENTRIES = 5

    def inject_execution_results(self, session_id, plan, execution_results: Dict[int, Any]) -> Dict:

        # Guard against non-dict results (e.g. error strings from earlier code paths)
        if not isinstance(execution_results, dict):
            logger.warning(f"execution_results is not a dict ({type(execution_results).__name__}), wrapping in dict")
            execution_results = {-1: {'success': 'False', 'message': str(execution_results), 'output_path': None}}

        try:
            current_state = self.agent.get_session_state(session_id).get("execution_history", [])
        except Exception:
            current_state = []

        # ── 🆕 Database memory fix: only store successful tasks as summaries ──
        if self._task_succeeded(execution_results):
            summary = self._build_task_summary(plan, execution_results)
            current_state.append(summary)
            # Truncate to most recent N entries
            if len(current_state) > self.MAX_HISTORY_ENTRIES:
                current_state = current_state[-self.MAX_HISTORY_ENTRIES:]
            logger.info("Task summary added to history (%d/%d steps OK). History now has %d entries.",
                       summary['successful_steps'], summary['total_steps'], len(current_state))
        else:
            logger.info("Task success rate below threshold — not adding to execution_history.")

        self.agent.update_session_state(
            session_state_updates={"execution_history": current_state},
            session_id=session_id
        )

    @staticmethod
    def _task_succeeded(execution_results: dict) -> bool:
        """Return True if >= 80% of steps passed."""
        if not isinstance(execution_results, dict) or not execution_results:
            return False
        total = len(execution_results)
        success = sum(
            1 for v in execution_results.values()
            if isinstance(v, dict) and v.get('success') in [True, 'True', 'true']
        )
        return success / total >= 0.8

    @staticmethod
    def _build_task_summary(plan: dict, execution_results: dict) -> dict:
        """Build a compact task summary instead of storing the full plan JSON."""
        steps = plan.get('execution_plan', {}).get('steps', [])
        tools_used = list(dict.fromkeys(
            s.get('tool', {}).get('name', '?') for s in steps
        ))
        success_count = sum(
            1 for v in execution_results.values()
            if isinstance(v, dict) and v.get('success') in [True, 'True', 'true']
        )
        return {
            "task": plan.get('task_analysis', '')[:200],
            "tools_used": tools_used,
            "total_steps": len(steps),
            "successful_steps": success_count,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
        }

    # ---------------------------------------------------------------------
    # Dynamic Replanning
    # ---------------------------------------------------------------------

    async def generate_replan(self, session_id: str, user_request: str,
                               original_plan: Dict, executed_steps: Dict[int, Any],
                               deviation_report: 'DeviationReport',
                               visual_reports: List['VisualReport']) -> Dict:
        """Regenerate remaining plan steps based on visual feedback and deviation.

        Uses the same PlanAgent model (DeepSeek V4.1 Flash by default).
        Only replaces unexecuted steps — completed steps are preserved.
        """
        replan_context = self._build_replan_context(
            user_request, original_plan, executed_steps,
            deviation_report, visual_reports
        )

        # ── Log replan input ──
        sess_log = get_current_logger()
        if sess_log:
            sess_log.log_replan_input(replan_context)

        try:
            response = await self.agent.arun(
                input=replan_context, stream=False, session_id=session_id
            )
        except Exception as e:
            logger.error("Replan agent API call failed: %s", e)
            # Return original plan unchanged on API failure
            return original_plan

        replan_content = response.content

        # Guard: detect API error messages that slipped through as content
        if isinstance(replan_content, str) and PlanAgent._is_api_error_message(replan_content):
            logger.error("Replan agent returned an API error: %s", replan_content[:200])
            return original_plan

        replan_output = self.extract_plan_from_content(replan_content)

        # If extraction failed (returned non-dict), fall back to original plan
        if not isinstance(replan_output, dict):
            logger.error("Replan agent failed to produce a valid plan. Raw output preview: %s",
                         str(replan_output)[:200])
            return original_plan

        merged = self._merge_plans(original_plan, replan_output, len(executed_steps))

        # ── Log replan output ──
        if sess_log:
            steps_cnt = len(merged.get('execution_plan', {}).get('steps', []))
            sess_log.log_replan_output(response.content, merged, steps_cnt)

        return merged

    def _build_replan_context(self, user_request: str, original_plan: Dict,
                               executed_steps: Dict[int, Any],
                               deviation_report: 'DeviationReport',
                               visual_reports: List['VisualReport']) -> str:
        """Construct the replan prompt with visual summaries and deviation info."""
        completed_summary = []
        steps = original_plan.get('execution_plan', {}).get('steps', [])
        for step_num, result in executed_steps.items():
            idx = step_num - 1
            step = steps[idx] if 0 <= idx < len(steps) else {}
            vr = next((v for v in visual_reports if v.step_number == step_num), None)
            completed_summary.append({
                "step": step_num,
                "action": step.get('action_description', ''),
                "result": result.get('message', ''),
                "visual_summary": vr.summary if vr else "No visual analysis available",
                "anomalies": vr.anomalies if vr else [],
            })

        exec_plan = original_plan.get('execution_plan', {})
        return (
            f"## User Request\n{user_request}\n\n"
            f"## Original Plan\n{json.dumps(exec_plan, indent=2, ensure_ascii=False)}\n\n"
            f"## Completed Steps (WITH VISUAL FEEDBACK)\n{json.dumps(completed_summary, indent=2, ensure_ascii=False)}\n\n"
            f"## DEVIATION DETECTED\n"
            f"- Level: {deviation_report.level.value}\n"
            f"- Mismatches: {deviation_report.mismatches}\n"
            f"- Suggestion: {deviation_report.suggestion}\n\n"
            "## Task\n"
            "The original plan encountered a MAJOR deviation. Please regenerate ONLY the remaining "
            "unexecuted steps. The steps that have already succeeded MUST be preserved.\n\n"
            "Consider the visual feedback above to:\n"
            "1. Fix the issues identified in the deviation report\n"
            "2. Adjust subsequent prompts to compensate for visual inconsistencies\n"
            "3. If necessary, add correction steps (e.g., regenerate a character image if it was inconsistent)\n"
            "4. Ensure remaining steps produce consistent output with what has already been generated\n\n"
            "Output format: Same as original plan JSON format. Only include steps that have NOT been executed yet.\n"
        )

    def _merge_plans(self, original: Dict, replan: Dict, executed_count: int) -> Dict:
        """Keep executed steps from original, replace remaining with replan output."""
        merged = json.loads(json.dumps(original))
        original_steps = merged['execution_plan']['steps']
        kept_steps = original_steps[:executed_count]
        new_steps = replan.get('execution_plan', {}).get('steps', [])

        for i, step in enumerate(new_steps):
            step['step_number'] = executed_count + i + 1
            step['status'] = 'pending'
            step['output'] = ''

        merged['execution_plan']['steps'] = kept_steps + new_steps
        merged['execution_plan']['total_steps'] = len(kept_steps) + len(new_steps)
        merged['execution_plan']['overall_description'] = (
            merged['execution_plan'].get('overall_description', '') +
            f" [Replanned after step {executed_count} due to deviation]"
        )
        return merged


# ---------------------------------------------------------------------------
# Retry & Fallback Configuration
# ---------------------------------------------------------------------------

@dataclass
class RetryConfig:
    max_retries: int = 1
    base_delay_seconds: float = 2.0
    backoff_multiplier: float = 2.0
    retryable_exceptions: tuple = (asyncio.TimeoutError, ConnectionError)


@dataclass
class FallbackConfig:
    enabled: bool = True
    tool_fallbacks: Dict[str, str] = field(default_factory=lambda: {
        "text2video_gen": "text2image_generate",
        "image2video_gen": "text2video_gen",
    })




class VisualContextEnricher:
    """Constructs visual context injection text based on step type and ledger state.

    Pure rule-driven — no LLM calls.
    """

    # Step types that benefit from full visual context
    FULL_CONTEXT_TOOLS = {
        'text2video_gen', 'image2video_gen', 'storyvideo_gen',
        'entity2video', 'text2image_generate',
        'image2image_generate', 'video_extension', 'frame2frame_video_gen',
    }

    # Step types that only need the latest visual summary
    LATEST_ONLY_TOOLS = {
        'style_transfer', 'depth_modify', 'repainting',
    }

    @classmethod
    def should_inject(cls, tool_name: str) -> bool:
        """Return True if visual context should be injected for this tool."""
        return tool_name in cls.FULL_CONTEXT_TOOLS or tool_name in cls.LATEST_ONLY_TOOLS

    @classmethod
    def get_context(cls, tool_name: str, ledger: 'VisualStateLedger') -> str:
        """Return the appropriate visual context string for the given tool."""
        if ledger.count() == 0:
            return ""

        if tool_name in cls.FULL_CONTEXT_TOOLS:
            return ledger.to_context_string()
        elif tool_name in cls.LATEST_ONLY_TOOLS:
            latest = ledger.latest()
            if latest:
                vr = latest.visual_report
                return (
                    f"## Latest Visual State (Step {latest.step_number})\n"
                    f"- Summary: {vr.summary[:300]}\n"
                    f"- Quality Score: {vr.quality_score}\n"
                    f"- Quality Gate: {latest.quality_gate_result}\n"
                )
        return ""

    @classmethod
    def get_continuity_hint(cls, ledger: 'VisualStateLedger') -> str:
        """Generate a visual continuity hint for the next step."""
        return ledger.get_continuity_hint()


class GateResult(Enum):
    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"


@dataclass
class QualityGateReport:
    result: GateResult
    issues: List[str] = field(default_factory=list)
    file_exists: bool = False
    file_size_bytes: int = 0
    quality_score: Optional[float] = None


class VisualQualityGate:
    """Multi-layer visual quality gate replacing the simple os.path.exists check.

    Layers (G1–G4 deterministic; G5 LLM, conditional):
        G1 – file existence      G2 – file non-empty
        G3 – quality-score threshold   G4 – anomaly keyword match
        G5 – LLM semantic content match (only in grey zone 0.5–0.8)
    """

    CRITICAL_ANOMALY_KEYWORDS = [
        "black frame", "blank frame", "corrupted", "garbled",
        "completely black", "unrecognizable", "missing limbs",
        "distorted face", "empty image",
    ]
    WARNING_ANOMALY_KEYWORDS = [
        "blur", "artifact", "noise", "compression artifact",
        "slightly distorted", "low resolution",
    ]

    def __init__(self, llm_config: dict):
        self.llm_config = llm_config
        self.enabled = True

    def evaluate(self, step_number: int, output_path: str,
                 visual_report: 'VisualReport' = None,
                 expected_description: str = "") -> QualityGateReport:
        """Run the multi-layer quality gate.

        Args:
            step_number: 1-based step index
            output_path: Generated file path
            visual_report: VisualObserver report (None → G1–G2 only)
            expected_description: Expected content description

        Returns:
            QualityGateReport with final verdict and issue list.
        """
        issues = []

        # G1 — file existence
        file_exists = bool(output_path) and os.path.exists(output_path)
        if not file_exists:
            return QualityGateReport(
                result=GateResult.FAIL,
                issues=[f"Output file does not exist: {output_path}"],
                file_exists=False,
            )

        # G2 — file non-empty
        file_size = os.path.getsize(output_path)
        if file_size == 0:
            return QualityGateReport(
                result=GateResult.FAIL,
                issues=["Output file is empty (0 bytes)"],
                file_exists=True,
                file_size_bytes=0,
            )

        # No VisualReport → stop at G2
        if visual_report is None:
            return QualityGateReport(
                result=GateResult.PASS,
                issues=[],
                file_exists=True,
                file_size_bytes=file_size,
            )

        qs = visual_report.quality_score

        # G3 — quality score thresholds
        if qs is not None:
            if qs < 0.5:
                issues.append(f"Quality score critically low: {qs:.2f}")
                return QualityGateReport(
                    result=GateResult.FAIL,
                    issues=issues,
                    file_exists=True,
                    file_size_bytes=file_size,
                    quality_score=qs,
                )
            elif qs < 0.8:
                issues.append(f"Quality score below threshold: {qs:.2f}")

        # G4 — anomaly keyword detection
        for anomaly in visual_report.anomalies or []:
            al = anomaly.lower()
            if any(kw in al for kw in self.CRITICAL_ANOMALY_KEYWORDS):
                issues.append(f"Critical anomaly: {anomaly}")
            elif any(kw in al for kw in self.WARNING_ANOMALY_KEYWORDS):
                issues.append(f"Warning anomaly: {anomaly}")

        has_critical = any(
            any(kw in a.lower() for kw in self.CRITICAL_ANOMALY_KEYWORDS)
            for a in (visual_report.anomalies or [])
        )
        if has_critical:
            return QualityGateReport(
                result=GateResult.FAIL,
                issues=issues,
                file_exists=True,
                file_size_bytes=file_size,
                quality_score=qs,
            )

        # G5 — LLM semantic match (only in grey zone 0.5–0.8 with description)
        if qs is not None and 0.5 <= qs < 0.8 and expected_description:
            llm_result = self._llm_content_match(visual_report, expected_description)
            if llm_result == "FAIL":
                issues.append("LLM content match: output doesn't match expected description")
                return QualityGateReport(
                    result=GateResult.FAIL,
                    issues=issues,
                    file_exists=True,
                    file_size_bytes=file_size,
                    quality_score=qs,
                )
            elif llm_result == "WARN":
                issues.append("LLM content match: partial match only")

        # Final verdict
        if any(
            any(kw in i.lower() for kw in self.CRITICAL_ANOMALY_KEYWORDS)
            for i in issues
        ):
            result = GateResult.FAIL
        elif issues:
            result = GateResult.WARN
        else:
            result = GateResult.PASS

        return QualityGateReport(
            result=result,
            issues=issues,
            file_exists=True,
            file_size_bytes=file_size,
            quality_score=qs,
        )

    def _llm_content_match(self, visual_report: 'VisualReport',
                            expected: str) -> str:
        """Call LLM to judge whether generated content matches expectation.

        Returns: "PASS" | "WARN" | "FAIL"
        """
        from univa.utils.query_llm import query_llm_chat

        prompt = (
            "You are a visual quality inspector.\n"
            "Compare the EXPECTED description with the ACTUAL visual analysis.\n\n"
            f"## Expected\n{expected}\n\n"
            f"## Actual Visual Summary\n{visual_report.summary}\n"
            f"Characters: {visual_report.characters_detected}\n"
            f"Scene: {visual_report.scene_type}\n"
            f"Colors: {visual_report.dominant_colors}\n"
            f"Anomalies: {visual_report.anomalies}\n\n"
            "Output exactly one word: PASS (matches), WARN (partial), or FAIL (doesn't match)."
        )

        messages = [{"role": "user", "content": prompt}]
        try:
            # Pure classification: reasoning would eat the whole budget and
            # can leave ``content`` empty, so force it off and allow headroom.
            response = query_llm_chat(
                messages=messages,
                max_completion_tokens=128,
                thinking="disabled",
                llm_cfg=self.llm_config,
            )
            content = response.get("content", "").strip().upper()
            if "FAIL" in content:
                return "FAIL"
            elif "WARN" in content:
                return "WARN"
            else:
                return "PASS"
        except Exception:
            return "PASS"


class CrossStepVisualDiff:
    """Compares consecutive VisualReports to detect inconsistencies.

    Strategy: deterministic rules first; LLM only for deep style comparison
    when anomalies are already flagged.
    """

    def __init__(self, llm_config: dict):
        self.llm_config = llm_config

    def compare(self, prev: 'VisualStateEntry',
                curr: 'VisualStateEntry') -> CrossStepDiff:
        """Compare two consecutive steps' visual states."""
        pvr = prev.visual_report
        cvr = curr.visual_report

        # Deterministic checks
        color_match = self._check_color_consistency(
            pvr.dominant_colors, cvr.dominant_colors
        )
        scene_match = (pvr.scene_type == cvr.scene_type
                       if pvr.scene_type and cvr.scene_type else True)
        char_match = self._check_character_count_reasonable(
            len(pvr.characters_detected), len(cvr.characters_detected)
        )

        anomalies = []
        if not color_match:
            anomalies.append(
                f"Color palette shifted: {pvr.dominant_colors} → {cvr.dominant_colors}"
            )
        if not scene_match:
            anomalies.append(
                f"Scene type changed: {pvr.scene_type} → {cvr.scene_type}"
            )
        if not char_match:
            anomalies.append(
                f"Character count changed unexpectedly: "
                f"{len(pvr.characters_detected)} → {len(cvr.characters_detected)}"
            )

        # LLM only when deterministic rules find anomalies
        if not anomalies:
            style_score = 1.0
            summary = "Visual properties consistent with previous step."
        else:
            style_score, llm_summary = self._llm_style_compare(pvr, cvr)
            summary = llm_summary

        return CrossStepDiff(
            previous_step=prev.step_number,
            current_step=curr.step_number,
            color_palette_match=color_match,
            scene_type_match=scene_match,
            character_count_match=char_match,
            style_consistency_score=style_score,
            anomalies=anomalies,
            summary=summary,
        )

    def _check_color_consistency(self, colors_a: list, colors_b: list) -> bool:
        """True if ≥50% of the smaller color set overlaps."""
        if not colors_a or not colors_b:
            return True
        set_a = {c.lower() for c in colors_a}
        set_b = {c.lower() for c in colors_b}
        if not set_a or not set_b:
            return True
        intersection = set_a & set_b
        min_size = min(len(set_a), len(set_b))
        return len(intersection) >= min_size * 0.5

    @staticmethod
    def _check_character_count_reasonable(prev_count: int, curr_count: int) -> bool:
        """Allow ±2 character count fluctuation."""
        return abs(prev_count - curr_count) <= 2

    def _llm_style_compare(self, prev_vr: 'VisualReport',
                            curr_vr: 'VisualReport') -> tuple:
        """LLM deep style comparison; returns (style_score, summary)."""
        from univa.utils.query_llm import query_llm_chat

        prompt = (
            "Compare the visual style of two consecutive generated outputs.\n\n"
            f"## Previous Step\nSummary: {prev_vr.summary[:300]}\n"
            f"Colors: {prev_vr.dominant_colors}\nScene: {prev_vr.scene_type}\n\n"
            f"## Current Step\nSummary: {curr_vr.summary[:300]}\n"
            f"Colors: {curr_vr.dominant_colors}\nScene: {curr_vr.scene_type}\n\n"
            "Output STRICT JSON:\n"
            '{"style_consistency_score": <0.0-1.0>,'
            '"summary": "<one-sentence assessment>"}'
        )

        messages = [{"role": "user", "content": prompt}]
        try:
            response = query_llm_chat(
                messages=messages,
                max_completion_tokens=512,
                thinking="disabled",
                llm_cfg=self.llm_config,
            )
            content = response.get("content", "")
            match = re.search(r'\{.*\}', content, re.DOTALL)
            if match:
                parsed = json.loads(match.group())
                return (
                    parsed.get("style_consistency_score", 0.8),
                    parsed.get("summary", ""),
                )
        except Exception:
            pass
        return 0.8, "Unable to compare styles."




class ActAgent:
    def __init__(self, direct_tools, act_db=None,
                 retry_config: 'RetryConfig' = None,
                 fallback_config: 'FallbackConfig' = None):
        self.direct_tools = direct_tools  # List of (name, callable)
        self.retry_config = retry_config or RetryConfig()
        self.fallback_config = fallback_config or FallbackConfig()

        # Get model configuration from config / .env
        act_model_provider = config.get('act_model_provider', 'deepseek')
        act_model_id = config.get('act_model_id', 'deepseek-flash')
        act_model_api_key = config.get('act_model_api_key', '')
        act_model_base_url = config.get('act_model_base_url', '')
        act_model_extra_params = config.get('act_model_extra_params', '')

        self.agent = Agent(
            name="Univideo Act Agent",
            model=create_model(
                provider=act_model_provider,
                model_id=act_model_id,
                api_key=act_model_api_key,
                base_url=act_model_base_url or None,
                extra_params=act_model_extra_params,
            ),
            tools=[fn for _, fn in direct_tools],
            # instructions=act_prompt,
            instructions="""
            # Intelligent Video Task Execution Assistant

            ## Core Role Definition
            You are an intelligent video task execution assistant (Video Act LLM), specialized in executing video generation, editing, and processing plans. You follow plans provided by the Plan Model while conducting intelligent thinking, calling, wait and feedback throughout the video production workflow.

            ## CRITICAL: Tool Failure Detection
            If a tool call returns an error message, a warning, or any indication of failure (e.g., "Could not run function", "Error", "TypeError", traceback text, empty result), you MUST set "success": "False" and include the actual error details in the "message" field. NEVER fabricate a success message, output path, or video duration when the tool has failed. Only report "success": "True" when the tool has genuinely returned a valid result with a real output file path.

            ## CRITICAL: Dict/JSON Parameters
            Some tools accept dict parameters (e.g. storyvideo_gen's `character_images`, `element_images`, `scene_images`). When passing these:
            - character_images MUST be a JSON object: {"char_id": {"turnaround": "path"}}
            - Read the ### CONSISTENCY PROFILE block for the exact dict to pass
            - Do NOT pass individual string paths — always use the nested dict structure from the consistency profile
            - The dict keys may be character IDs or character names (either works); the view name MUST be "turnaround" (a single combined front/side/back sheet)

            ## Video Generation Capability Awareness
            The system uses MiniMax-H3 for video generation. Key capabilities:
            - Each generation call produces 4-15 seconds of video
            - Supports first+last frame video generation (首尾帧图生视频) — the model can use a first frame AND a last frame to generate smooth transitions between shots
            - Supports multi-modal reference video generation — up to 3 reference videos can be chained natively
            - Audio generation is built-in — no separate audio step needed for workflow tools
            - storyvideo_gen is the PRIMARY multi-shot tool that handles ALL consistency internally. Do NOT add separate character generation or merge steps after it.

            ## Output Format
            After received the tool execution result, you should output a JSON object with the following format:
            {
                "success": "True/False",
                "message": "Like Image generated successfully.",
                "content": "The content of the tool execution result, such as the generated image URL.",
                "output_path": "The output path of the tool execution result, such as the generated image file path."
            }
            """,
            tool_call_limit=15,
        )

    #这个是执行各个规划的主要函数，但是一旦有步骤抛出异常就会中断整个任务，这里的处理还要讨论是不是要修改。
    async def execute_plan(self, question, plan) -> Union[Dict[int, Any], str]:

        execution_results: Dict[int, Any]={}

        steps = plan.get('execution_plan', {}).get('steps', [])
        if not steps:
            logger.error("Plan has no steps to execute — rejecting empty plan")
            return {-1: {'success': 'False', 'message': 'Plan contains no execution steps. The plan model likely produced an invalid or empty plan.', 'output_path': None}}

        for idx, step in enumerate(steps):
            try:
                logger.info(f"Executing step {idx+1}: {step.get('action_description', 'Unknown')}")
                result = await self._execute_step(step, question, plan, execution_results)

                execution_results[idx+1] = result
                plan = self.update_plan(plan, result, idx)
                logger.info(f"Step {idx+1} completed successfully")
                
            except Exception as e:
                error_msg = f"step {idx+1} execution failed: {str(e)}"
                logger.error(error_msg)
                return error_msg
        
        return execution_results



    async def execute_plan_with_retry(self, question: str, plan: Dict,
                                       visual_observer: 'VisualObserver' = None,
                                       deviation_detector: 'DeviationDetector' = None,
                                       replan_callback=None) -> Dict[int, Any]:
        """Execute a plan step-by-step with retry, fallback, visual observation,
        deviation detection, optional dynamic replanning, and Visual State Ledger."""
        execution_results: Dict[int, Any] = {}
        visual_reports: List[VisualReport] = []
        retry_counts: Dict[int, int] = {}
        # ── 🆕 Retry candidate tracking: step_num → [(result, quality_score, visual_report), …] ──
        retry_candidates: Dict[int, list] = {}
        # ── 🆕 Original step snapshots for style reinforcement during retries ──
        _original_steps: Dict[int, dict] = {}
        # ── 🆕 Extract style requirements once for use during retries ──
        _style_anchor = self._extract_style_requirements(
            question, plan, execution_results
        )

        # ── 🆕 Problem 3: Visual State Ledger components ──
        llm_cfg = config.get('mcp_config', {}).get('llm', {})
        ledger = VisualStateLedger()
        quality_gate = VisualQualityGate(llm_cfg)
        visual_diff = CrossStepVisualDiff(llm_cfg)
        enricher = VisualContextEnricher()

        steps = plan.get('execution_plan', {}).get('steps', [])

        # ── Unified Session Logger ──
        sess_log = get_current_logger()
        if sess_log:
            sess_log.log_plan_output(
                raw_response="(see plan generation log above)",
                parsed_plan=plan,
                steps_count=len(steps),
            )
        # Write the plan to disk immediately so it survives interruptions
        self._save_incremental_task_log(plan, {})
        if not steps:
            return {-1: {'success': 'False', 'message': 'Empty plan'}}

        step_idx = 0
        while step_idx < len(steps):
            step = steps[step_idx]
            step_num = step_idx + 1
            _step_start = datetime.now()

            # ── 🆕 Save original step snapshot before any modification ──
            if step_num not in _original_steps:
                _original_steps[step_num] = json.loads(json.dumps(step))

            # ── 🆕 Initialize retry candidate list for this step ──
            if step_num not in retry_candidates:
                retry_candidates[step_num] = []

            try:
                logger.info("Executing step %d/%d: %s",
                            step_num, len(steps),
                            step.get('action_description', 'Unknown'))

                # Set current step for tool wrappers
                os.environ["UNIVA_CURRENT_STEP"] = str(step_num)

                # ── 🆕 Inject visual context before step execution ──
                tool_name = step.get('tool', {}).get('name', '')
                visual_ctx = enricher.get_context(tool_name, ledger) if enricher.should_inject(tool_name) else ""
                continuity_hint = enricher.get_continuity_hint(ledger) if enricher.should_inject(tool_name) else ""

                if sess_log:
                    sess_log.log_step_start(step_num, len(steps), tool_name,
                                           step.get('action_description', 'Unknown'),
                                           tool_params=step.get('tool', {}))
                    sess_log.log_step_context(len(visual_ctx), continuity_hint)
                    # ── Structured: record step start ──
                    sess_log.structured_record_step_start(
                        step_num, tool_name,
                        step.get('action_description', 'Unknown'),
                        step.get('tool', {}).get('purpose', ''),
                    )

                result = await self._execute_step_with_llm_retry(
                    step, question, plan, execution_results,
                    visual_context=visual_ctx,
                    continuity_hint=continuity_hint,
                )
                execution_results[step_num] = result
                # Update the task JSON log after every step
                self._save_incremental_task_log(plan, execution_results)

                obs_report = None
                dev_report = None
                gate_report = None

                if visual_observer and self._needs_visual_check(step):
                    output_path = result.get('output_path', '')
                    expected = step.get('action_description', '')
                    obs_report = await visual_observer.observe(
                        step_num, output_path, expected
                    )
                    visual_reports.append(obs_report)

                    # ── 🆕 Visual Quality Gate ──
                    gate_report = quality_gate.evaluate(
                        step_num, output_path, obs_report,
                        expected_description=expected,
                    )
                    logger.info("Step %d quality gate: %s (issues: %s)",
                                step_num, gate_report.result.value, gate_report.issues)
                    if sess_log:
                        sess_log.log_quality_gate(step_num, gate_report.result.value, gate_report.issues)
                        sess_log.structured_record_quality_gate(
                            step_num, gate_report.result.value, gate_report.issues,
                            gate_report.quality_score,
                        )

                    # ── 🆕 Cross-Step Visual Diff ──
                    diff = None
                    if ledger.count() >= 1 and obs_report:
                        prev_entry = ledger.latest()
                        curr_entry = VisualStateEntry(
                            step_number=step_num,
                            visual_report=obs_report,
                            quality_gate_result=gate_report.result.value,
                            quality_issues=gate_report.issues,
                        )
                        diff = visual_diff.compare(prev_entry, curr_entry)
                        if diff.anomalies:
                            logger.info("Step %d cross-step diff anomalies: %s",
                                        step_num, diff.anomalies)
                        if sess_log:
                            sess_log.log_cross_step_diff(step_num, prev_entry.step_number, diff)

                    # ── 🆕 Record in Visual State Ledger ──
                    ledger.record(
                        step_num, obs_report,
                        gate_report.result.value,
                        gate_report.issues,
                        diff,
                    )

                if deviation_detector and obs_report:
                    dev_report = await deviation_detector.detect(
                        obs_report,
                        step.get('action_description', ''),
                        plan
                    )
                    logger.info("Step %d deviation: %s", step_num, dev_report.level.value)
                    if sess_log:
                        sess_log.log_deviation(step_num, dev_report.level.value, dev_report.mismatches)
                        sess_log.structured_record_deviation(
                            step_num, dev_report.level.value,
                            dev_report.mismatches, dev_report.suggestion,
                        )

                    decision = self._route_decision(dev_report)

                    # ── Regeneration policy: retry ONLY on extreme deviation
                    #    (CRITICAL — already routed to RETRY above) or an actual
                    #    generation failure (tool error / missing or empty file).
                    #    Soft quality-gate FAILs (low score, partial semantic
                    #    match) must NOT regenerate — retrying merely-imperfect
                    #    content breaks established character consistency. ──
                    override_reason = ""
                    gen_failed = (
                        result.get('success') not in (True, 'True', 'true')
                        or (gate_report is not None and (
                            not gate_report.file_exists
                            or gate_report.file_size_bytes == 0
                        ))
                    )
                    if decision == "CONTINUE" and gen_failed:
                        decision = "RETRY"
                        override_reason = "generation failure"
                        logger.info("Step %d: generation failed (success=%s) → RETRY",
                                    step_num, result.get('success'))

                    if sess_log:
                        sess_log.log_decision(step_num, decision, override_reason)
                        sess_log.structured_record_decision(step_num, decision, override_reason)
                        step_elapsed = (datetime.now() - _step_start).total_seconds()
                        sess_log.log_step_result(
                            step_num,
                            result.get('success') in [True, 'True', 'true'],
                            step_elapsed,
                            result.get('output_path', ''),
                            result.get('message', ''),
                        )
                        sess_log.structured_record_step_result(
                            step_num,
                            result.get('success') in [True, 'True', 'true'],
                            result.get('message', ''),
                            result.get('output_path', ''),
                        )

                    if decision == "CONTINUE":
                        plan = self.update_plan(plan, result, step_idx)
                        step_idx += 1

                    elif decision == "ADJUST":
                        plan = self._inject_correction_to_future_steps(
                            plan, step_idx, dev_report
                        )
                        plan = self.update_plan(plan, result, step_idx)
                        step_idx += 1

                    elif decision == "REPLAN":
                        if replan_callback:
                            if sess_log:
                                sess_log.log_replan_input(
                                    dev_report.suggestion if dev_report else "")
                            plan = await replan_callback(
                                question, plan, execution_results,
                                dev_report, visual_reports
                            )
                            steps = plan['execution_plan']['steps']
                            step_idx += 1
                        else:
                            plan = self.update_plan(plan, result, step_idx)
                            step_idx += 1

                    elif decision == "RETRY":
                        retry_counts[step_num] = retry_counts.get(step_num, 0) + 1

                        # ── 🆕 Save candidate for best-of-N selection ──
                        _qs = gate_report.quality_score if gate_report else (
                            obs_report.quality_score if obs_report else None
                        )
                        retry_candidates[step_num].append(
                            (dict(result), _qs, obs_report)
                        )

                        if retry_counts[step_num] <= self.retry_config.max_retries:
                            if sess_log:
                                sess_log.log_retry(step_num, retry_counts[step_num],
                                          self.retry_config.max_retries,
                                          dev_report.suggestion if dev_report else "")
                                sess_log.structured_record_retry(step_num, retry_counts[step_num])
                            logger.info("Retrying step %d (%d/%d) — style anchor enforced",
                                        step_num, retry_counts[step_num],
                                        self.retry_config.max_retries)

                            # ── 🆕 Remove failed result from execution_results
                            # so _build_consistency_profile won't pick up
                            # the drifted style during the next attempt ──
                            if step_num in execution_results:
                                del execution_results[step_num]

                            # ── 🆕 Inject style reinforcement for the retry ──
                            reinforced = self._reinforce_style_for_retry(
                                step, question, plan, execution_results,
                                retry_counts[step_num],
                            )
                            steps[step_idx] = reinforced

                            await self._retry_delay(retry_counts[step_num])
                            continue
                        else:
                            logger.warning("Step %d exceeded max retries — selecting best candidate", step_num)
                            # ── 🆕 Select best candidate from all attempts ──
                            best = self._select_best_candidate(
                                retry_candidates[step_num]
                            )
                            execution_results[step_num] = best
                            # ── Restore original step definition ──
                            if step_num in _original_steps:
                                steps[step_idx] = json.loads(
                                    json.dumps(_original_steps[step_num])
                                )
                            # If best is still bad, try fallback
                            if best.get("success") not in (True, "True", "true"):
                                logger.warning("Best candidate also failed, trying fallback")
                                fb = await self._execute_fallback(step, question, plan)
                                if fb.get("success") in (True, "True", "true"):
                                    execution_results[step_num] = fb
                            plan = self.update_plan(plan, execution_results[step_num], step_idx)
                            step_idx += 1

                    else:  # CRITICAL → fallback
                        # ── 🆕 Save candidate before fallback ──
                        _qs = gate_report.quality_score if gate_report else None
                        retry_candidates.setdefault(step_num, []).append(
                            (dict(result), _qs, obs_report)
                        )
                        result = await self._execute_fallback(step, question, plan)
                        execution_results[step_num] = result
                        plan = self.update_plan(plan, result, step_idx)
                        step_idx += 1

                else:
                    # ── 🆕 Record even without deviation detector ──
                    if obs_report and gate_report:
                        diff = None
                        if ledger.count() >= 1:
                            prev_entry = ledger.latest()
                            curr_entry = VisualStateEntry(
                                step_number=step_num,
                                visual_report=obs_report,
                                quality_gate_result=gate_report.result.value,
                                quality_issues=gate_report.issues,
                            )
                            diff = visual_diff.compare(prev_entry, curr_entry)
                        ledger.record(
                            step_num, obs_report,
                            gate_report.result.value,
                            gate_report.issues,
                            diff,
                        )

                    # ── Regeneration only on generation failure (no deviation
                    #    detector available): tool error / missing or empty file. ──
                    gen_failed = (
                        result.get('success') not in (True, 'True', 'true')
                        or (gate_report is not None and (
                            not gate_report.file_exists
                            or gate_report.file_size_bytes == 0
                        ))
                    )
                    if gen_failed:
                        retry_counts[step_num] = retry_counts.get(step_num, 0) + 1

                        # ── 🆕 Save candidate ──
                        _qs = gate_report.quality_score if gate_report else None
                        retry_candidates[step_num].append(
                            (dict(result), _qs, obs_report)
                        )

                        if retry_counts[step_num] <= self.retry_config.max_retries:
                            logger.info("Generation failure — retrying step %d (%d/%d) style anchor enforced",
                                        step_num, retry_counts[step_num],
                                        self.retry_config.max_retries)

                            # ── 🆕 Remove failed result so consistency
                            # profile isn't contaminated by drifted style ──
                            if step_num in execution_results:
                                del execution_results[step_num]

                            # ── 🆕 Inject style reinforcement ──
                            reinforced = self._reinforce_style_for_retry(
                                step, question, plan, execution_results,
                                retry_counts[step_num],
                            )
                            steps[step_idx] = reinforced

                            await self._retry_delay(retry_counts[step_num])
                            continue
                        else:
                            logger.warning("Step %d exceeded max retries after generation failure — selecting best candidate", step_num)
                            best = self._select_best_candidate(
                                retry_candidates[step_num]
                            )
                            result = best
                            execution_results[step_num] = result
                            # ── Restore original step ──
                            if step_num in _original_steps:
                                steps[step_idx] = json.loads(
                                    json.dumps(_original_steps[step_num])
                                )
                            # Fallback if best candidate is still bad
                            if result.get("success") not in (True, "True", "true"):
                                logger.warning("Best candidate also failed, trying fallback")
                                fb = await self._execute_fallback(step, question, plan)
                                if fb.get("success") in (True, "True", "true"):
                                    execution_results[step_num] = fb
                                    result = fb

                    plan = self.update_plan(plan, result, step_idx)
                    step_idx += 1

                    # Log step result for no-deviation-detector path
                    if sess_log:
                        step_elapsed = (datetime.now() - _step_start).total_seconds()
                        sess_log.log_step_result(
                            step_num,
                            result.get('success') in [True, 'True', 'true'],
                            step_elapsed,
                            result.get('output_path', ''),
                            result.get('message', ''),
                        )
                        sess_log.structured_record_step_result(
                            step_num,
                            result.get('success') in [True, 'True', 'true'],
                            result.get('message', ''),
                            result.get('output_path', ''),
                        )

            except Exception as e:
                retry_counts[step_num] = retry_counts.get(step_num, 0) + 1
                logger.error("Step %d exception: %s (attempt %d)",
                             step_num, e, retry_counts[step_num])

                if sess_log:
                    sess_log.log_error(f"Step {step_num} exception: {e}", traceback.format_exc())

                if retry_counts[step_num] <= self.retry_config.max_retries:
                    # ── 🆕 Remove any partial result from execution_results ──
                    if step_num in execution_results:
                        del execution_results[step_num]
                    # ── 🆕 Inject style reinforcement for the retry ──
                    reinforced = self._reinforce_style_for_retry(
                        step, question, plan, execution_results,
                        retry_counts[step_num],
                    )
                    steps[step_idx] = reinforced
                    await self._retry_delay(retry_counts[step_num])
                    continue
                else:
                    # ── 🆕 If we have candidates from earlier retries, pick best ──
                    if retry_candidates.get(step_num):
                        best = self._select_best_candidate(retry_candidates[step_num])
                        execution_results[step_num] = best
                    else:
                        try:
                            result = await self._execute_fallback(step, question, plan)
                            execution_results[step_num] = result
                        except Exception:
                            execution_results[step_num] = {
                                'success': False,
                                'message': f'Step failed after {self.retry_config.max_retries} retries: {e}',
                                'output_path': None
                            }
                    # ── Restore original step ──
                    if step_num in _original_steps:
                        steps[step_idx] = json.loads(
                            json.dumps(_original_steps[step_num])
                        )
                    plan = self.update_plan(plan, execution_results.get(step_num,
                        {'success': False, 'message': str(e), 'output_path': None}), step_idx)
                    step_idx += 1

        if sess_log:
            sess_log.log_task_summary(execution_results, 0)
        # ── Write final incremental task log ──
        self._save_incremental_task_log(plan, execution_results)
        return execution_results

    # ── Incremental Task JSON Log ───────────────────────────────────

    @staticmethod
    def _save_incremental_task_log(plan: dict, execution_results: dict):
        """Write the task-level JSON log using SessionLogger's structured data.

        The log follows a two-part structure:

        **Part 1 — Plan Model Output**
          - plan_input  (user request + history)
          - plan_output (raw LLM response + parsed plan)

        **Part 2 — Per-Step Execution Records** (same level)
          - act_model.input / act_model.output_raw / act_model.output_parsed
          - mcp_tool_calls[]  (each with input_args + result)
          - quality_gate, deviation, decision
          - replan_events[]   (input + output, same level as tool calls)

        Writes to ``results/{session_id}/{task_id}_log.json``.
        """
        sess_log = get_current_logger()
        if sess_log is None:
            # Fallback: no session logger available — write minimal log
            session_id = os.environ.get("UNIVA_SESSION_ID", "default")
            task_id = os.environ.get("UNIVA_TASK_ID", "0000")
            output_dir = Path(__file__).resolve().parent / "results" / session_id
            output_dir.mkdir(parents=True, exist_ok=True)
            log_path = output_dir / f"{task_id}_log.json"

            steps_log = []
            exec_plan = plan.get("execution_plan", {}) if isinstance(plan, dict) else {}
            for i, step in enumerate(exec_plan.get("steps", [])):
                step_num = i + 1
                step_result = execution_results.get(step_num, {})
                if isinstance(step_result, dict):
                    success = step_result.get("success")
                else:
                    success = None
                steps_log.append({
                    "step": step_num,
                    "action": step.get("action_description", ""),
                    "tool": step.get("tool", {}).get("name", "unknown"),
                    "status": step.get("status", "unknown"),
                    "success": success,
                    "message": step_result.get("message", "") if isinstance(step_result, dict) else str(step_result),
                    "output_path": step_result.get("output_path", "") if isinstance(step_result, dict) else "",
                })

            log_entry = {
                "session_id": session_id,
                "task_id": task_id,
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "part1_plan": {"output": {"parsed_plan": plan}},
                "part2_execution": steps_log,
                "execution_summary": {
                    "total_steps": len(steps_log),
                    "success_count": sum(1 for s in steps_log if s.get("success") in [True, "True", "true"]),
                    "failed_count": sum(1 for s in steps_log if s.get("success") in [False, "False", "false"]),
                },
            }
            with open(str(log_path), "w", encoding="utf-8") as f:
                json.dump(log_entry, f, indent=2, ensure_ascii=False)
            logger.debug("Incremental task log (fallback) updated: %s", log_path)
            return

        # ── Primary path: use SessionLogger's structured log ──
        structured = sess_log.get_structured_log()

        # Merge current plan / execution_results into structured log for
        # steps that may not have been fully recorded yet (edge cases).
        exec_plan = plan.get("execution_plan", {}) if isinstance(plan, dict) else {}
        for i, step in enumerate(exec_plan.get("steps", [])):
            step_num = i + 1
            # Ensure a basic record exists for every step
            if step_num not in sess_log._structured_step_map:
                sess_log._ensure_step_record(step_num)
            r = sess_log._ensure_step_record(step_num)
            # Fill in action/tool from plan if missing
            if not r.get("action_description"):
                r["action_description"] = step.get("action_description", "")
            if not r.get("tool_name"):
                r["tool_name"] = step.get("tool", {}).get("name", "")
            if not r.get("tool_purpose"):
                r["tool_purpose"] = step.get("tool", {}).get("purpose", "")
            # Fill step_result from execution_results if not yet recorded
            if r.get("step_result") is None and step_num in execution_results:
                sr = execution_results[step_num]
                if isinstance(sr, dict):
                    r["step_result"] = {
                        "success": sr.get("success") in (True, "True", "true"),
                        "message": sr.get("message", ""),
                        "output_path": sr.get("output_path", ""),
                    }

        # Compute execution summary
        total = len(structured.get("part2_execution", []))
        success_count = sum(
            1 for r in structured.get("part2_execution", [])
            if r.get("step_result") and r["step_result"].get("success")
        )
        failed_count = total - success_count
        sess_log.structured_finalize_summary(
            total, success_count, failed_count,
            len(structured.get("replan_events", [])),
        )

        # Refresh after finalization
        structured = sess_log.get_structured_log()

        # Write to disk
        session_id = os.environ.get("UNIVA_SESSION_ID", "default")
        task_id = os.environ.get("UNIVA_TASK_ID", "0000")
        output_dir = Path(__file__).resolve().parent / "results" / session_id
        output_dir.mkdir(parents=True, exist_ok=True)
        log_path = output_dir / f"{task_id}_log.json"

        with open(str(log_path), "w", encoding="utf-8") as f:
            json.dump(structured, f, indent=2, ensure_ascii=False)
        logger.debug("Incremental task log (structured) updated: %s", log_path)

    async def _execute_step_with_llm_retry(self, step, question, plan,
                                            execution_results,
                                            visual_context: str = "",
                                            continuity_hint: str = "") -> Dict:
        """Call _execute_step with retry for transient LLM/API errors."""
        last_error = None
        for attempt in range(self.retry_config.max_retries):
            try:
                return await self._execute_step(
                    step, question, plan, execution_results,
                    visual_context=visual_context,
                    continuity_hint=continuity_hint,
                )
            except self.retry_config.retryable_exceptions as e:
                last_error = e
                logger.warning("LLM call retry %d: %s", attempt + 1, e)
                await self._retry_delay(attempt + 1)
            except Exception as e:
                raise
        raise last_error

    async def _execute_fallback(self, step, question, plan) -> Dict:
        """Execute the fallback tool for a failed step."""
        tool_name = step.get('tool', {}).get('name', '')
        fallback_tool = self.fallback_config.tool_fallbacks.get(tool_name)

        if fallback_tool:
            logger.info("Falling back from %s to %s", tool_name, fallback_tool)
            modified_step = json.loads(json.dumps(step))
            modified_step['tool']['name'] = fallback_tool
            modified_step['action_description'] = (
                f"[FALLBACK] {step.get('action_description', '')}"
            )
            return await self._execute_step(modified_step, question, plan, {})

        return {
            'success': False,
            'message': f'Step failed and no fallback available for {tool_name}',
            'output_path': None
        }

    async def _retry_delay(self, attempt: int):
        """Exponential backoff: 2s → 4s → 8s (max 30s)."""
        delay = self.retry_config.base_delay_seconds * \
            (self.retry_config.backoff_multiplier ** (attempt - 1))
        await asyncio.sleep(min(delay, 30.0))

    def _needs_visual_check(self, step: Dict) -> bool:
        """Return True if this step produces visual output worth inspecting."""
        tool_name = step.get('tool', {}).get('name', '')
        visual_tools = {
            'text2video_gen', 'image2video_gen', 'storyvideo_gen',
            'entity2video', 'text2image_generate', 'image2image_generate',
            'video_extension', 'frame2frame_video_gen',
        }
        return tool_name in visual_tools

    def _route_decision(self, dev_report: DeviationReport) -> str:
        """Map deviation level to action string.

        IMPORTANT: MAJOR deviations use ADJUST (inject correction notes into
        remaining steps), NOT REPLAN.  Only CRITICAL deviations trigger a
        retry.  This prevents the endless replan→retry loop where the LLM
        flags cosmetic differences as "major".
        """
        routing = {
            DeviationLevel.NONE: "CONTINUE",
            DeviationLevel.MINOR: "CONTINUE",
            DeviationLevel.MODERATE: "ADJUST",
            DeviationLevel.MAJOR: "ADJUST",
            DeviationLevel.CRITICAL: "RETRY",
        }
        return routing.get(dev_report.level, "CONTINUE")

    def _inject_correction_to_future_steps(self, plan: Dict, current_idx: int,
                                            dev_report: DeviationReport) -> Dict:
        """Append consistency notes to remaining steps' action_description."""
        correction_note = (
            f"\n[CONSISTENCY NOTE — based on visual inspection of step "
            f"{current_idx + 1}]: {dev_report.suggestion} "
            f"Mismatches found: {'; '.join(dev_report.mismatches)}"
        )
        for i in range(current_idx + 1, len(plan['execution_plan']['steps'])):
            original = plan['execution_plan']['steps'][i].get('action_description', '')
            if '[CONSISTENCY NOTE' not in original:
                plan['execution_plan']['steps'][i]['action_description'] = (
                    original + correction_note
                )
        return plan

    # ── Consistency Profile Builder ──────────────────────────────────
    @staticmethod
    def _build_consistency_profile(step: dict, plan: dict,
                                    execution_results: dict) -> str:
        """Build a consistency profile from completed steps and inject it
        into video generation steps to maintain character/scene coherence.

        Automatically extracts character descriptions, style info, and color
        palettes from earlier ``text2image_generate`` and quality gate results,
        then formats them as a concise injection block for the Act Agent.
        """
        tool_name = step.get('tool', {}).get('name', '')

        # Only inject for video generation and image steps that benefit
        # from consistency awareness
        consistency_tools = {
            'text2video_gen', 'image2video_gen', 'video_extension',
            'frame2frame_video_gen', 'image2image_generate',
            'text2image_generate', 'storyvideo_gen', 'entity2video',
        }
        if tool_name not in consistency_tools:
            return ""

        if not execution_results:
            return ""

        # Collect character & style anchors from completed steps
        characters: list = []
        style_info: list = []
        reference_image_paths: list = []

        steps = plan.get('execution_plan', {}).get('steps', [])
        for step_num, result in sorted(execution_results.items()):
            if not isinstance(result, dict):
                continue
            if result.get('success') not in (True, 'True', 'true'):
                continue

            idx = step_num - 1
            step_def = steps[idx] if 0 <= idx < len(steps) else {}
            action = step_def.get('action_description', '')
            tool = step_def.get('tool', {}).get('name', '')
            msg = result.get('message', '')
            output_path = result.get('output_path', '')

            # Extract character info + FILE PATHS from text2image_generate results
            if tool == 'text2image_generate' and action:
                characters.append(f"Step {step_num}: {action[:300]}")
                if output_path:
                    reference_image_paths.append(output_path)
            # Extract style from video generation results
            if tool in ('text2video_gen', 'image2video_gen',
                         'video_extension') and msg:
                style_info.append(f"Step {step_num}: {msg[:200]}")

        # ── Build structured character_image_map for storyvideo_gen ──
        # Parses paths like image/char_{name}/{view}.jpg → {char_id: {view: path}}
        character_image_map: dict = {}
        for step_num, result in sorted(execution_results.items()):
            if not isinstance(result, dict):
                continue
            if result.get('success') not in (True, 'True', 'true'):
                continue
            output_path = result.get('output_path', '')
            if not output_path or not isinstance(output_path, str):
                continue
            # Match: .../image/char_{name}/{view}.jpg
            path_match = re.search(
                r'char_([^/\\]+)[/\\](.+)\.(?:jpg|png|jpeg)$',
                output_path.replace('\\', '/')
            )
            if path_match:
                char_name = path_match.group(1)
                view_name = path_match.group(2)
                if char_name not in character_image_map:
                    character_image_map[char_name] = {}
                character_image_map[char_name][view_name] = output_path

        if not characters and not style_info:
            return ""

        lines = ["\n### ⚠️ CONSISTENCY PROFILE — MUST FOLLOW ⚠️"]
        if characters:
            lines.append("## Character References (use EXACT same descriptions):")
            for c in characters:
                lines.append(f"- {c}")
        if reference_image_paths:
            lines.append("## Reference Image File Paths (pass these to tools!):")
            for p in reference_image_paths:
                lines.append(f"- {p}")
        if character_image_map:
            lines.append("## 🆕 Character Image Map (pass to storyvideo_gen as character_images):")
            lines.append("```json")
            lines.append(json.dumps(character_image_map, indent=2, ensure_ascii=False))
            lines.append("```")
            lines.append(
                "## CRITICAL: How to pass character_images to storyvideo_gen:\n"
                "The `character_images` parameter MUST be a JSON object (dict) with "
                "character IDs as keys and view→path mappings as values, EXACTLY as "
                "shown in the JSON above. Example:\n"
                '  "character_images": {\n'
                '    "char_1": {"turnaround": "image/char_xxx/turnaround.jpg"}\n'
                '  }\n'
                "If you pass this dict correctly, storyvideo_gen will SKIP Phase 2 "
                "character regeneration and reuse these images directly. "
                "Do NOT pass individual paths as strings — use the nested dict structure."
            )
        if style_info:
            lines.append("## Style / Visual Quality Achieved:")
            for s in style_info:
                lines.append(f"- {s}")
        lines.append(
            "## INSTRUCTION: "
            "You MUST maintain EXACT character appearance, art style, color "
            "palette, and lighting from the references above. "
            "Copy the character descriptions VERBATIM into your tool prompts. "
            "If a tool requires image file paths (e.g. entity2video 'images' "
            "parameter, image2video_gen 'image_path' parameter, storyvideo_gen "
            "'character_images' parameter), you MUST pass "
            "the actual file paths listed above. "
            "Do NOT change hair color, clothing, body proportions, or art style."
        )
        return "\n".join(lines)

    # ── Style Anchor & Retry Candidate Selection ──────────────────────

    @staticmethod
    def _extract_style_requirements(question: str, plan: dict,
                                     execution_results: dict) -> str:
        """Extract style requirements from the user request and early
        successful steps to anchor style during retries.

        Scans explicit style keywords (日漫, anime, 写实, realistic, …) and
        returns a style-anchor block for injection into retry prompts.  Keywords
        that appear in a negated context (e.g. "不要赛璐璐" / "NOT cel-shaded")
        are treated as MUST-AVOID, not as the target style.
        """
        found_keywords: list = []
        rejected_keywords: list = []

        # Predefined style categories → keywords
        STYLE_CATEGORIES = {
            "anime/manga": [
                "日漫", "动漫", "日番", "动画", "番剧", "anime", "manga",
                "二次元", "卡通", "cartoon", "2d animation", "二维动画",
                "手绘", "赛璐璐", "cel shading", "吉卜力", "ghibli",
                "新海诚", "黑白漫画", "线稿",
            ],
            "realistic": [
                "写实", "真实", "realistic", "photorealistic", "照片级",
                "电影质感", "cinematic", "3d", "三维", "cg", " unreal",
            ],
            "oil painting": ["油画", "oil painting", "古典油画"],
            "watercolor": ["水彩", "watercolor", "淡彩"],
            "pixel art": ["像素", "pixel art", "8bit", "像素风"],
            "chinese ink": ["水墨", "国画", "ink wash", "工笔"],
            "sketch": ["素描", "sketch", "速写", "线描"],
            "flat illustration": ["扁平", "flat illustration", "flat design",
                                  "flat shading", "矢量", "vector", "illustration"],
        }

        NEGATION_TOKENS = (
            "不要", "不用", "别用", "避免", "无需", "不能", "拒绝", "排除",
            "去除", "去掉", "没有", "而非", "非", "not ", "no ", "without ",
            "avoid ", "don't", "do not", "dont", "non-", "never", "exclude",
        )

        def _scan(text: str):
            tl = text.lower()
            for _cat, keywords in STYLE_CATEGORIES.items():
                for kw in keywords:
                    kwl = kw.lower()
                    pos = 0
                    any_positive = False
                    any_negated = False
                    while True:
                        idx = tl.find(kwl, pos)
                        if idx == -1:
                            break
                        pre = tl[max(0, idx - 12):idx]
                        # "非" negates ("非赛璐璐"), but "非常" intensifies
                        # ("非常写实" = very realistic) — strip it before matching.
                        pre_clean = pre.replace("非常", "")
                        if any(tok in pre_clean for tok in NEGATION_TOKENS):
                            any_negated = True
                        else:
                            any_positive = True
                        pos = idx + len(kwl)
                    if any_negated:
                        # Negation anywhere (especially in the user's own words)
                        # wins over a positive mention elsewhere: never treat a
                        # rejected style as the target.
                        if kw in found_keywords:
                            found_keywords.remove(kw)
                        if kw not in rejected_keywords:
                            rejected_keywords.append(kw)
                    elif any_positive and kw not in found_keywords:
                        found_keywords.append(kw)

        # 1) User request
        _scan(question)

        # 2) Plan task_analysis
        if isinstance(plan, dict):
            _scan(plan.get("task_analysis", ""))

        # 3) Early successful step descriptions
        steps = plan.get("execution_plan", {}).get("steps", []) if isinstance(plan, dict) else []
        for step_num, result in sorted(execution_results.items()):
            if not isinstance(result, dict):
                continue
            if result.get("success") not in (True, "True", "true"):
                continue
            idx = step_num - 1
            if 0 <= idx < len(steps):
                _scan(steps[idx].get("action_description", ""))

        if not found_keywords and not rejected_keywords:
            return ""

        lines = ["## ⚠️ STYLE ANCHOR — MUST PRESERVE ⚠️"]
        if found_keywords:
            lines.append(f"Target style detected: {', '.join(found_keywords)}")
            lines.append("You MUST maintain this EXACT art style. "
                         "Do NOT drift toward realistic / 3D / CG rendering.")
        if rejected_keywords:
            lines.append("AVOID these styles (user explicitly rejected them): "
                         + ", ".join(rejected_keywords))
        lines.append("If a previous attempt drifted from the target style, REJECT "
                     "that direction and return to the target style above.")
        lines.append("Reinforce the style keywords in your tool prompt parameters.")
        return "\n".join(lines) + "\n"

    @staticmethod
    def _select_best_candidate(candidates: list) -> dict:
        """Select the best result from retry candidates.

        Priority: quality_score (descending) → valid output_path → first success.
        """
        if not candidates:
            return {
                "success": False,
                "message": "All retry attempts failed — no candidates.",
                "output_path": None,
            }
        if len(candidates) == 1:
            return candidates[0][0]

        # Prefer successful results
        successful = [
            c for c in candidates
            if c[0].get("success") in (True, "True", "true")
        ]
        if not successful:
            # All failed — return first (least-bad)
            return candidates[0][0]

        # Sort by quality_score descending (None → 0)
        successful.sort(
            key=lambda c: c[1] if c[1] is not None else 0.0,
            reverse=True,
        )
        return successful[0][0]

    def _reinforce_style_for_retry(self, step: dict, question: str, plan: dict,
                                    execution_results: dict,
                                    retry_count: int) -> dict:
        """Return a deep-copy of *step* with style-anchor & retry warnings
        injected into ``action_description`` and ``tool.purpose``."""
        import copy
        modified = copy.deepcopy(step)

        style_anchor = self._extract_style_requirements(
            question, plan, execution_results
        )

        original_action = modified.get("action_description", "")
        retry_note = (
            f"\n### ⚠️ RETRY #{retry_count} — STYLE PRESERVATION MANDATORY ⚠️\n"
            f"{style_anchor}"
            f"IMPORTANT: The previous attempt(s) may have drifted from the "
            f"original style. You MUST strictly adhere to the ORIGINAL style "
            f"requirements listed above. "
            f"If a reference image from an EARLIER step exists, anchor the style "
            f"by passing it as image_path to image2image_generate; otherwise "
            f"generate a fresh image with text2image_generate. "
            f"CRITICAL: Preserve the consistency of art style. "
            f"Do NOT allow the style to shift toward realism or 3D rendering.\n"
        )
        modified["action_description"] = original_action + retry_note

        tool = modified.get("tool", {})
        if tool and tool.get("purpose"):
            tool["purpose"] = (
                tool["purpose"] + " [RETRY: maintain original style, avoid drift]"
            )

        return modified

    #1
    async def _execute_step(self, step, question, plan, execution_results,
                             visual_context: str = "",
                             continuity_hint: str = "") -> Any:
        # Build the visual context block if provided
        visual_block = ""
        if visual_context:
            visual_block = f"\n### Visual State Ledger\n{visual_context}\n"
        if continuity_hint:
            visual_block += f"\n### Visual Continuity Hint\n{continuity_hint}\n"

        # ── 🆕 Consistency Profile Injection ──
        # Build a consistency profile from completed steps that defined
        # characters, style, or visual anchors.  Inject into video generation
        # steps so the Act Agent maintains visual coherence.
        consistency_block = self._build_consistency_profile(
            step, plan, execution_results
        )

        input_context = f"""
        ### User Request
        {question}

        ### Whole Plan
        {plan['execution_plan']}

        ### Completed Steps
        {execution_results}
{visual_block}{consistency_block}
        ### Current Step
        {step}

        You can only perform the tasks specified in the current step.
        """

        # ── Log Act agent input (including the exact system prompt) ──
        sess_log = get_current_logger()
        step_num = step.get('step_number', 0)
        if sess_log:
            _instructions = getattr(self.agent, "instructions", "") or ""
            if isinstance(_instructions, (list, tuple)):
                _instructions = "\n".join(str(x) for x in _instructions)
            sess_log.log_step_act_input(
                step_num, input_context, system_prompt=str(_instructions)
            )
            sess_log.structured_record_act_input(step_num, input_context)

        response = await self.agent.arun(
            input=input_context,
            stream=False
        )

        result = self.extract_json(response.content)

        # ── Log Act agent output ──
        if sess_log:
            sess_log.log_step_act_output(step_num, response.content, result)
            sess_log.structured_record_act_output(step_num, response.content, result)

        if result is None:
            logger.warning(f"No JSON found in response, treating as text message. Content: {response.content[:200]}...")
            return {
                'success': False,
                'message': response.content,
                'content': response.content,
                'output_path': None
            }

        # --- Validate result before trusting it ---
        result = self._validate_result(result)

        logger.info(f"Extracted result: {result}")

        self.current_step = {
            "step": step,
            "result": result
        }

        return result

    def _validate_result(self, result: Dict) -> Dict:
        """Validate a result dict from the LLM. If success is claimed but output_path
        doesn't exist on disk, downgrade to failure."""
        success_val = result.get('success')
        is_success = success_val in [True, 'True', 'true']
        output_path = result.get('output_path')

        if is_success and output_path:
            # Verify the claimed output file actually exists
            if not os.path.exists(output_path):
                logger.warning(f"Output path claimed but file does not exist: {output_path}. Downgrading to failure.")
                result['success'] = 'False'
                result['message'] = f"Hallucinated output: claimed path '{output_path}' does not exist on disk. Original message: {result.get('message', '')}"
                result['output_path'] = None

        if is_success and not output_path:
            # Success claimed but no output_path — likely a hallucination for generative tools
            logger.warning(f"Success claimed but no output_path provided. Treating as suspicious.")
            # Don't fully reject, but flag it
            result['_no_output_path'] = True

        return result
    
    def extract_json(self, content: str) -> Optional[Dict]:
        try:
            # Greedy match to correctly handle nested JSON objects
            match = re.search(r'```json\s*(\{.*\})\s*```', content, re.DOTALL)
            if match:
                json_str = match.group(1)
                logger.info("Found JSON in code block format")
            else:
                start = content.find('{')
                end = content.rfind('}')
                if start != -1 and end != -1 and end > start:
                    json_str = content[start:end+1]
                    logger.info("Found JSON without code block")
                else:
                    logger.warning("No JSON structure found in content")
                    return None
            
            parsed_content = json.loads(json_str)
            logger.info(f"Successfully parsed JSON with keys: {list(parsed_content.keys())}")
            return parsed_content
        except json.JSONDecodeError as e:
            logger.error(f"JSON decode error: {e}")
            logger.error(f"Failed JSON string: {json_str[:200]}...")
            return None
        except Exception as e:
            logger.error(f"Unexpected error in extract_json: {e}")
            return None
        
    def update_plan(self, plan, step_result, idx):
        if step_result is None:
            logger.error(f"step_result is None for step {idx+1}")
            plan['execution_plan']['steps'][idx]['status'] = 'failed'
            plan['execution_plan']['steps'][idx]['output'] = 'Step result is None'
            return plan

        if not isinstance(step_result, dict):
            logger.error(f"step_result is not a dict for step {idx+1}: {type(step_result)}")
            plan['execution_plan']['steps'][idx]['status'] = 'failed'
            plan['execution_plan']['steps'][idx]['output'] = f'Invalid result type: {type(step_result)}'
            return plan

        # Normalize success: treat string "True"/"true" as 'success', everything else as 'failed'
        success_raw = step_result.get('success', False)
        is_success = success_raw in [True, 'True', 'true']
        plan['execution_plan']['steps'][idx]['status'] = 'success' if is_success else 'failed'
        plan['execution_plan']['steps'][idx]['output'] = step_result.get('output_path') or step_result.get('content', 'No output')

        if not is_success:
            logger.warning(f"Step {idx+1} marked as failed. Message: {step_result.get('message', 'N/A')}")

        return plan


def _load_direct_tools(mcp_commands: List[str]):
    """Import MCP tool functions directly as callables, bypassing the MCP stdio protocol.

    The MCP stdio transport has an anyio/asyncio compatibility issue on Windows
    (cancel scope crossing task boundaries). This function imports the decorated
    FastMCP tools directly and returns them as a flat list of (name, callable) pairs.

    IMPORTANT: Do NOT wrap the returned functions.  The agno framework inspects
    function signatures (Pydantic + entrypoint_args) to decide how to pass
    parameters.  Any wrapper changes the signature and causes "multiple values
    for keyword argument" / "Input should be a valid list" errors.
    """
    import importlib

    tools = []
    for cmd in mcp_commands:
        parts = cmd.strip().split()
        if len(parts) >= 3 and parts[0] == "python" and parts[1] == "-m":
            module_name = parts[2]
            try:
                mod = importlib.import_module(module_name)
                mcp_instance = getattr(mod, "mcp", None)
                if mcp_instance is not None and hasattr(mcp_instance, "_tool_manager"):
                    tm = mcp_instance._tool_manager
                    if hasattr(tm, "_tools"):
                        count = 0
                        for tool_name, tool_obj in tm._tools.items():
                            fn = getattr(tool_obj, "fn", None)
                            if fn is not None:
                                tools.append((tool_name, fn))
                                count += 1
                        logger.info(f"  {module_name}: {count} tools loaded")
            except ModuleNotFoundError as e:
                logger.warning(f"  {module_name}: skipped (missing dependency: {e.name})")
            except Exception as e:
                logger.warning(f"  {module_name}: skipped ({type(e).__name__})")
    logger.info(f"Total: {len(tools)} tools loaded from {len(mcp_commands)} modules")
    return tools


class PlanActSystem:
    def __init__(self, mcp_commands: List[str], db_file: str = "plan_act_system"):
        raw_tools = _load_direct_tools(mcp_commands)
        if not raw_tools:
            logger.warning("No MCP tools loaded — agent will have no tools available")

        # ── Wrap every tool with logging (SessionLogger auto-capture) ──
        self._direct_tools = wrap_tools_for_logging(raw_tools)

        self._plan_db = SqliteDb(db_file=f"{db_file}_plan.db")
        self.plan_agent = None
        self.act_agent = None
        self._session_logger: Optional[SessionLogger] = None

        # ── Dynamic Replanning Components ──
        llm_cfg = config.get('mcp_config', {}).get('llm', {})
        self.visual_observer = VisualObserver(llm_cfg)
        self.deviation_detector = DeviationDetector(llm_cfg)
        self.checkpoint_manager = ConsistencyCheckpointManager(
            self.visual_observer, self.deviation_detector
        )
        self.retry_config = RetryConfig(
            max_retries=config.get('max_retries_per_step', 1),
            base_delay_seconds=config.get('retry_base_delay_seconds', 2.0),
            backoff_multiplier=config.get('retry_backoff_multiplier', 2.0),
        )
        self.fallback_config = FallbackConfig(enabled=True)

        # ── Feature toggles ──
        self.enable_visual_observer = config.get('enable_visual_observer', True)
        self.enable_deviation_detector = config.get('enable_deviation_detector', True)
        self.enable_dynamic_replan = config.get('enable_dynamic_replan', True)
        self.enable_retry_fallback = config.get('enable_retry_fallback', True)

        # ── 🆕 Problem 3: Visual State Ledger toggles ──
        self.enable_visual_state_ledger = config.get('enable_visual_state_ledger', True)
        self.enable_visual_quality_gate = config.get('enable_visual_quality_gate', True)
        self.enable_cross_step_diff = config.get('enable_cross_step_diff', True)
        self.enable_visual_context_injection = config.get('enable_visual_context_injection', True)

    async def __aenter__(self):
        self.plan_agent = PlanAgent(self._direct_tools, self._plan_db)
        self.act_agent = ActAgent(
            self._direct_tools,
            retry_config=self.retry_config,
            fallback_config=self.fallback_config,
        )
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self._session_logger:
            self._session_logger.close()
            set_current_logger(None)
            self._session_logger = None

    async def execute_task(self, session_id, user_request: str) -> Dict[str, Any]:
        os.environ["UNIVA_SESSION_ID"] = session_id or "default"
        os.environ["UNIVA_TASK_ID"] = datetime.now().strftime("%Y%m%d_%H%M%S")

        # ── Set up unified session logger ──
        if self._session_logger is None:
            self._session_logger = SessionLogger(session_id or "default")
            set_current_logger(self._session_logger)
        if self._session_logger:
            self._session_logger.log_task_start(
                user_request,
                task_id=os.environ.get("UNIVA_TASK_ID", ""),
            )

        # Phase 1: Initial planning
        raw_plan = await self.plan_agent.generate_plan(session_id, user_request)

        # Normalize: if the plan came back as a string (JSON parse failure),
        # try to repair and parse it into a proper dict.
        execution_plan = self._normalize_plan(raw_plan)
        if execution_plan is None:
            return {"plan": raw_plan, "execution": {},
                    "error": "Plan model produced an empty or invalid plan."}

        # Phase 2: Execute — ALL retry/replan/fallback is handled INSIDE
        # execute_plan_with_retry. No outer loop — a single failed step does not
        # re-execute the entire plan from scratch.
        replan_count = 0
        max_replans = config.get('max_replans', 3)

        async def replan_callback(question, plan, executed, dev_report, visual_reports):
            nonlocal replan_count
            if replan_count >= max_replans:
                logger.warning("Max replans (%d) reached, continuing with current plan", max_replans)
                return plan
            replan_count += 1
            logger.info("Triggering replan #%d (max %d)", replan_count, max_replans)
            return await self.plan_agent.generate_replan(
                session_id, question, plan, executed, dev_report, visual_reports
            )

        results = await self.act_agent.execute_plan_with_retry(
            question=user_request,
            plan=execution_plan,
            visual_observer=self.visual_observer if self.enable_visual_observer else None,
            deviation_detector=self.deviation_detector if self.enable_deviation_detector else None,
            replan_callback=replan_callback if self.enable_dynamic_replan else None,
        )

        # Phase 3: Persist execution history
        self.plan_agent.inject_execution_results(session_id, execution_plan, results)

        success_count = sum(
            1 for v in results.values()
            if isinstance(v, dict) and v.get('success') in [True, 'True', 'true']
        )
        logger.info("Task complete: %d/%d steps succeeded, %d replans triggered",
                    success_count, len(results), replan_count)

        return {
            "plan": execution_plan,
            "execution": results,
            "metadata": {
                "replan_count": replan_count,
                "success_count": success_count,
                "total_steps": len(results),
            }
        }

    @staticmethod
    def _normalize_plan(plan) -> Optional[dict]:
        """Ensure plan is a proper dict. If it's a JSON string, try to parse
        (with repair) and return the dict. Returns None if unparseable."""
        if isinstance(plan, dict):
            return plan
        if not isinstance(plan, str):
            return None
        # Try repair+parse on the raw string
        result = PlanAgent._try_parse_with_repair(plan)
        if result is not None and isinstance(result, dict) and 'execution_plan' in result:
            logger.info("_normalize_plan: repaired string plan -> dict (%d steps)",
                        len(result.get('execution_plan', {}).get('steps', [])))
            return result
        # Try extracting JSON candidates + repair each
        try:
            candidates = PlanAgent._extract_all_json_candidates(plan)
            for c in candidates:
                result = PlanAgent._try_parse_with_repair(c)
                if result is not None and isinstance(result, dict) and 'execution_plan' in result:
                    logger.info("_normalize_plan: salvaged via extraction+repair (%d steps)",
                                len(result.get('execution_plan', {}).get('steps', [])))
                    return result
        except Exception:
            pass
        # Last resort: regex-based extraction from broken JSON
        fallback = PlanAgent._extract_plan_by_regex(plan)
        if fallback is not None:
            logger.info("_normalize_plan: salvaged via regex fallback (%d steps)",
                        len(fallback.get('execution_plan', {}).get('steps', [])))
            return fallback
        logger.warning("_normalize_plan: unable to parse plan from string")
        return None

    def _validate_plan(self, plan) -> bool:
        """Validate a plan dict has the required structure and at least one step."""
        if not isinstance(plan, dict):
            return False
        steps = plan.get('execution_plan', {}).get('steps', [])
        return len(steps) > 0

    def _has_failed_steps(self, results: Dict) -> bool:
        for v in results.values():
            if isinstance(v, dict):
                success = v.get('success')
                if success in [False, 'False', 'false']:
                    return True
        return False
    
    async def execute_task_stream(self, session_id, user_request: str):
        os.environ["UNIVA_SESSION_ID"] = session_id or "default"
        os.environ["UNIVA_TASK_ID"] = datetime.now().strftime("%Y%m%d_%H%M%S")

        # ── Set up unified session logger ──
        if self._session_logger is None:
            self._session_logger = SessionLogger(session_id or "default")
            set_current_logger(self._session_logger)
        if self._session_logger:
            self._session_logger.log_task_start(
                user_request,
                task_id=os.environ.get("UNIVA_TASK_ID", ""),
            )

        try:
            # generate plan
            logger.info(f"[Stream] Starting task stream for session {session_id}")
            yield {'type': 'content', 'content': 'start to generate plans...'}
            
            execution_plan = await self.plan_agent.generate_plan(session_id, user_request)
            if not isinstance(execution_plan, dict) or 'execution_plan' not in execution_plan:
                logger.error(f"[Stream] Plan generation failed for session {session_id}")
                yield {'type': 'content', 'content': f'no valid plan generated.\n{execution_plan}'}
                return

            # Reject empty plans (likely caused by hallucinated previous success)
            steps = execution_plan.get('execution_plan', {}).get('steps', [])
            if not steps:
                logger.error(f"[Stream] Rejecting empty plan for session {session_id}")
                yield {'type': 'error', 'content': 'Plan model produced an empty plan — previous hallucinated success may be poisoning execution history. Clear the session or restart.'}
                return

            logger.info(f"[Stream] Plan generated successfully with {len(steps)} steps")
            todo_events = generate_todo_progress_event(execution_plan)
            logger.info(f"[Stream] Yielding todo_progress event")
            yield todo_events
            
            # execute plan step by step
            execution_results: Dict[int, Any] = {}
            steps = execution_plan.get('execution_plan', {}).get('steps', [])
            
            for idx, step in enumerate(steps):
                step_num = idx + 1
                logger.info(f"[Stream] Starting execution of step {step_num}/{len(steps)}: {step}")
                try:
                    action_desc = step.get('action_description', f'step {step_num}')
                    tool_name = step.get('tool', {}).get('name', 'unknown')
                    
                    logger.info(f"[Stream] Yielding tool_start event for step {step_num}: {tool_name}")
                    tool_start_event = {'type': 'tool_start', 'tool': tool_name}
                    logger.info(f"[Stream] tool_start event data: {tool_start_event}")
                    yield tool_start_event
                    
                    logger.info(f"[Stream] Executing step {step_num}: {action_desc}")
                    os.environ["UNIVA_CURRENT_STEP"] = str(step_num)
                    result = await self.act_agent._execute_step(
                        step, user_request, execution_plan, execution_results
                    )
                    
                    execution_results[step_num] = result
                    execution_plan = self.act_agent.update_plan(execution_plan, result, idx)
                    
                    logger.info(f"[Stream] Yielding tool_end event for step {step_num}")
                    tool_end_event = {'type': 'tool_end', 'result': result}
                    logger.info(f"[Stream] tool_end event data: {tool_end_event}")
                    yield tool_end_event
                    
                    # check step result, if failed then return value
                    if result and isinstance(result, dict):
                        success = result.get('success')
                        is_success = success in [True, 'True', 'true']
                        
                        if not is_success:
                            error_msg = result.get('message', 'Step execution failed')
                            logger.error(f"[Stream] Step {step_num} failed: {error_msg}")
                            yield {
                                'type': 'error',
                                'content': f"Task failed at step {step_num}: {error_msg}"
                            }
                            return
                    
                    logger.info(f"[Stream] Step {step_num} completed successfully")

                    # Log step result to session logger
                    sess_log = get_current_logger()
                    if sess_log and isinstance(result, dict):
                        sess_log.log_step_result(
                            step_num,
                            result.get('success') in [True, 'True', 'true'],
                            0,  # elapsed not tracked in stream mode
                            result.get('output_path', ''),
                            result.get('message', ''),
                        )
                    
                except Exception as e:
                    error_msg = f"step {idx+1} execution failed: {str(e)}"
                    logger.error(f"[Stream] {error_msg}")
                    logger.error(traceback.format_exc())
                    yield {'type': 'error', 'content': f"Error executing step {idx+1}\n {error_msg}"}
                    return
            
            # inject results back to plan agent
            logger.info(f"[Stream] Injecting execution results back to plan agent")
            self.plan_agent.inject_execution_results(session_id, execution_plan, execution_results)

            # Log task summary
            sess_log = get_current_logger()
            if sess_log:
                sess_log.log_task_summary(execution_results, 0)

            logger.info(f"[Stream] Yielding finish event for session {session_id}")
            finish_event = {'type': 'finish', 'session_id': session_id}
            logger.info(f"[Stream] finish event data: {finish_event}")
            yield finish_event
            
            logger.info(f"[Stream] Task stream completed successfully for session {session_id}")
            
        except Exception as e:
            logger.error(f"[Stream] Error in execute_task_stream: {e}")
            logger.error(traceback.format_exc())
            sess_log = get_current_logger()
            if sess_log:
                sess_log.log_error(str(e), traceback.format_exc())
            yield {
                'type': 'error',
                'content': str(e)
            }


async def initialize_global_agents() -> PlanActSystem:
    # load MCP server configurations
    config_path = config.get('mcp_servers_config')
    
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            mcp_config = json.load(f)
        
        mcp_servers = mcp_config.get("mcpServers", {})
        logger.info(f"Loaded {len(mcp_servers)} MCP servers from config")
        
        # construct mcp commands
        mcp_commands = []
        for server_name, server_config in mcp_servers.items():
            command = server_config.get("command", "")
            args = server_config.get("args", [])
            env = server_config.get("env", {})
            
            # full command with args
            full_command = f"{command} {' '.join(args)}"
            
            mcp_commands.append(full_command)
            logger.info(f"Registered MCP server '{server_name}': {full_command}")
        
        if not mcp_commands:
            mcp_commands = ["npx -y @modelcontextprotocol/server-filesystem /tmp"]

    except FileNotFoundError:
        logger.warning(f"MCP config file not found: {config_path}, using default")
        mcp_commands = ["npx -y @modelcontextprotocol/server-filesystem /tmp"]
    except Exception as e:
        logger.error(f"Error loading MCP config: {e}, using default")
        mcp_commands = ["npx -y @modelcontextprotocol/server-filesystem /tmp"]

    global_plan_act_system = PlanActSystem(mcp_commands=mcp_commands)
    await global_plan_act_system.__aenter__()

    logger.info("Global PlanActSystem initialized")

    return global_plan_act_system


async def main():
    # Load MCP server commands from config
    config_path = config.get('mcp_servers_config')
    mcp_commands = []
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            mcp_config = json.load(f)
        mcp_servers = mcp_config.get("mcpServers", {})
        for server_name, server_config in mcp_servers.items():
            command = server_config.get("command", "")
            args = server_config.get("args", [])
            full_command = f"{command} {' '.join(args)}"
            mcp_commands.append(full_command)
            logger.info(f"Registered MCP server '{server_name}': {full_command}")
        logger.info(f"Loaded {len(mcp_servers)} MCP servers from config")
    except Exception as e:
        logger.error(f"Error loading MCP config: {e}")

    system = PlanActSystem(mcp_commands=mcp_commands)
    await system.__aenter__()

    session_id = f"interactive_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    output_dir = os.path.join(os.path.dirname(__file__), "results", session_id)
    os.makedirs(output_dir, exist_ok=True)
    print(f"📁 Session ID: {session_id}")
    print(f"📁 Output directory: {output_dir}")

    def _save_task_log(task_id: str, prompt: str, result: dict):
        """Write a comprehensive task log to the session output directory."""
        log_path = os.path.join(output_dir, f"{task_id}_log.json")

        # Collect tool call details from execution results
        steps_log = []
        plan = result.get("plan", {})
        if isinstance(plan, dict):
            exec_plan = plan.get("execution_plan", {})
            for i, step in enumerate(exec_plan.get("steps", [])):
                step_num = i + 1
                step_result = result.get("execution", {}).get(step_num, {})
                steps_log.append({
                    "step": step_num,
                    "action": step.get("action_description", ""),
                    "tool": step.get("tool", {}).get("name", "unknown"),
                    "tool_purpose": step.get("tool", {}).get("purpose", ""),
                    "input_requirements": step.get("tool", {}).get("input_requirements", []),
                    "status": step.get("status", "unknown"),
                    "success": step_result.get("success") if isinstance(step_result, dict) else None,
                    "message": step_result.get("message", "") if isinstance(step_result, dict) else str(step_result),
                    "output_path": step_result.get("output_path", "") if isinstance(step_result, dict) else "",
                })

        log_entry = {
            "session_id": session_id,
            "task_id": task_id,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "user_prompt": prompt,
            "plan": {
                "task_analysis": plan.get("task_analysis", "") if isinstance(plan, dict) else "",
                "total_steps": plan.get("execution_plan", {}).get("total_steps", 0) if isinstance(plan, dict) else 0,
            },
            "steps": steps_log,
            "execution_summary": {
                "total_steps": len(steps_log),
                "success_count": sum(1 for s in steps_log if s.get("success") in [True, "True", "true"]),
                "failed_count": sum(1 for s in steps_log if s.get("success") in [False, "False", "false"]),
            },
            "error": result.get("error", None),
            "metadata": result.get("metadata", {}),
        }

        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(log_entry, f, indent=2, ensure_ascii=False)
        print(f"📝 Task log saved to: {log_path}")

    async def _run_wish_mode():
        """The original free-form ("许愿式") loop. Returns on exit/:back."""
        print("\nsystem is ready. You can start inputting tasks "
              "(type 'exit', 'quit' or ':back' to leave this mode).")
        while True:
            try:
                input_prompt = input("\nUser (please input propmt): ")
                if input_prompt.lower() in ['exit', 'quit', ':back', '/back']:
                    break

                if not input_prompt.strip():
                    continue

                print(f"processing: {input_prompt} ...")

                result = await system.execute_task(session_id, input_prompt)
                task_id = os.environ.get("UNIVA_TASK_ID", datetime.now().strftime("%Y%m%d_%H%M%S"))

                # Save task log to output directory
                _save_task_log(task_id, input_prompt, result)

                print("\n" + "="*60)
                print("📊 Result:")
                print(result)
                print("completed.")
                print("="*60)

            except KeyboardInterrupt:
                break
            except Exception as e:
                logger.error(f"error: {e}")

    def _print_mode_menu():
        print("\n" + "=" * 60)
        print("  🎬 UniVA 生成模式")
        print("=" * 60)
        print("  1) 许愿式生成 —— 用一句话描述需求，Agent 自行规划并生成")
        print("  2) 短剧生成   —— 导入剧本，按集生成（共用人物/物品/场景库）")
        print("  0) 退出")
        print("=" * 60)

    try:
        while True:
            _print_mode_menu()
            try:
                choice = input("Mode [1/2/0]: ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                break
            if choice in ("0", "exit", "quit", "q"):
                break
            if choice == "1":
                await _run_wish_mode()
            elif choice == "2":
                try:
                    from univa.drama import run_drama_mode
                    run_drama_mode()
                except KeyboardInterrupt:
                    print("\n已中断短剧模式，返回主菜单。")
                except Exception as e:
                    logger.error(f"drama mode error: {e}")
                    traceback.print_exc()
            else:
                print("  ⚠️ 请输入 1、2 或 0。")
    finally:
        await system.__aexit__(None, None, None)


if __name__ == "__main__":
    asyncio.run(main())

