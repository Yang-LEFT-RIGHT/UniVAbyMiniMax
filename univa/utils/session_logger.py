"""
Unified session logger — one continuously writable log file per session.

Captures ALL I/O in one place:
  - Plan LLM input/output (raw + parsed)
  - Replan LLM input/output (raw + merged)
  - Act LLM input/output (raw + parsed) for every step
  - Tool call input/output (args + result) for every tool invocation
  - Quality gate, deviation, retry, decision events
  - Cross-step visual diffs and orchestration decisions

Output: ``logs/sessions/{session_id}.log`` — line-buffered so real-time
readable.  Box-drawing characters ('┌─…', '│ …', '└─…') make the log
scannable at a glance.

Usage::

    from univa.utils.session_logger import SessionLogger, set_current_logger

    logger = SessionLogger("my_session_001")
    set_current_logger(logger)

    logger.log_task_start("生成冒险动画")
    logger.log_plan_input(user_request, history)
    logger.log_plan_output(raw_response, parsed_plan)
    # … steps … tool calls …
    logger.log_task_summary(results, replan_count)
    logger.close()
"""

from __future__ import annotations

import asyncio
import functools
import inspect
import json
import os
import re
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

# ---------------------------------------------------------------------------
# Module-level singleton — tool wrappers read this
# ---------------------------------------------------------------------------

_current_logger: Optional["SessionLogger"] = None


def set_current_logger(logger: Optional["SessionLogger"]) -> None:
    """Set the SessionLogger instance that tool wrappers should write to."""
    global _current_logger
    _current_logger = logger


def get_current_logger() -> Optional["SessionLogger"]:
    """Return the current SessionLogger, or None if not yet initialised."""
    return _current_logger


_fallback_logger: Optional["SessionLogger"] = None


def get_or_open_session_logger(session_id: Optional[str] = None) -> Optional["SessionLogger"]:
    """Logger for this process, opening one for the active session if needed.

    MCP tools run as **separate processes** (``python -m mcp_tools.video_gen``),
    so ``get_current_logger()`` there is always ``None`` and per-shot records
    silently vanished. The session id is inherited through the environment, so a
    tool process can open the same append-mode log file and write its own
    sections (shot records, file operations) into the agent's log.
    """
    global _fallback_logger

    if _current_logger is not None:
        return _current_logger

    sid = session_id or os.environ.get("UNIVA_SESSION_ID") or ""
    if not sid or sid == "default":
        return None

    if _fallback_logger is None or getattr(_fallback_logger, "session_id", "") != sid:
        try:
            _fallback_logger = SessionLogger(sid)
            _fallback_logger._write(
                f"↳ tool process attached (pid={os.getpid()}) — "
                f"shot/file records below are written from a subprocess"
            )
        except Exception:
            _fallback_logger = None
    return _fallback_logger


# ---------------------------------------------------------------------------
# Lightweight section helpers (box-drawing)
# ---------------------------------------------------------------------------

_SEP_THIN   = "─" * 78
_SEP_DOUBLE = "═" * 78
_SEP_DOT    = "·" * 78

# How much of one LLM message / response is copied into the readable .log.
# Everything (prompt + response) is written into the log itself, in full.
INLINE_LLM_CHARS = 8000


def _header(title: str) -> str:
    return f"\n┌{_SEP_THIN}┐\n│  {title:<74} │\n└{_SEP_THIN}┘\n"


def _sub_header(title: str) -> str:
    return f"\n── [{title}] {_SEP_THIN[len(title)+5:]}\n"


def _section(title: str) -> str:
    """Small inline section marker."""
    return f"── [{title}] ─{'─' * (74 - len(title))}\n"


def _slug(name: str, max_len: int = 48) -> str:
    """Filename-safe fragment for artifact names."""
    cleaned = re.sub(r"[^0-9A-Za-z_.-]+", "_", str(name or "")).strip("_")
    return (cleaned[:max_len] or "artifact")


# ---------------------------------------------------------------------------
# SessionLogger
# ---------------------------------------------------------------------------


class SessionLogger:
    """One log file per session — simple, readable, and complete.

    The log is written with line buffering so that every ``write()`` call
    hits disk immediately.  This means the file is always up-to-date, even
    if the process is killed mid-task.

    Also maintains a *structured log* (dict) that can be flushed to a JSON
    file at the end of each task.  The structure mirrors the user's desired
    two-part format:

        Part 1 — Plan model output (input + output)
        Part 2 — Per-step records (Act I/O, MCP tool calls, Replan I/O)

    Parameters
    ----------
    session_id : str
        Session identifier (used in the filename).
    log_dir : str or Path, optional
        Root log directory.  Defaults to ``<project>/logs/sessions/``.
    """

    def __init__(self, session_id: str, log_dir: Optional[str] = None):
        self._session_id = session_id

        if log_dir is None:
            log_dir = str(
                Path(__file__).resolve().parents[2] / "logs" / "sessions"
            )
        os.makedirs(log_dir, exist_ok=True)

        safe_id = session_id.replace("\\", "_").replace("/", "_")
        self._log_path = os.path.join(log_dir, f"{safe_id}.log")

        # Everything lives in this ONE file: prompts, responses, tool payloads and
        # shot records are written in full, not dumped into a sibling folder.
        self._artifact_dir = ""

        # Open with line buffering (buffering=1) — every line flushed to disk
        self._fh = open(self._log_path, "a", encoding="utf-8", buffering=1)

        self._task_count = 0
        self._replan_count = 0

        # ── Structured log accumulator ──
        self._structured: Dict[str, Any] = {}
        self._reset_structured()

        # Write session banner
        self._write_raw(
            f"\n{_SEP_DOUBLE}\n"
            f"SESSION START — {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"Session ID: {session_id}\n"
            f"{_SEP_DOUBLE}\n"
        )

    # ── Helpers ──────────────────────────────────────────────────────

    def _write_raw(self, text: str) -> None:
        """Write raw text directly to the file."""
        try:
            self._fh.write(text)
        except Exception:
            pass  # never let logging break the application

    def _write(self, *lines: str) -> None:
        """Write lines, each suffixed with a newline."""
        stamp = datetime.now().strftime("%H:%M:%S")
        for line in lines:
            self._write_raw(f"{stamp}  {line}\n")

    def _write_json(self, label: str, obj: Any) -> None:
        """Pretty-print a JSON-serialisable object."""
        try:
            text = json.dumps(obj, indent=2, ensure_ascii=False, default=str)
        except Exception:
            text = str(obj)
        self._write(f"{label}")
        for line in text.split("\n"):
            self._write(f"  {line}")

    def _truncate(self, text: str, max_len: int = 0) -> str:
        """No truncation: the log is meant to hold the complete record."""
        return text

    # ── Artifacts are inlined now ─────────────────────────────────────

    def _dump_artifact(self, kind: str, name: str, payload: Any) -> str:
        """Historically wrote a sibling JSON file; now everything is inline.

        Kept as a no-op so every existing call site keeps working, and returns an
        empty string so callers can skip their "Full … → path" line.
        """
        return ""

    # ── Structured log accumulator (for JSON output) ──────────────────

    def _reset_structured(self) -> None:
        """Reset the structured log for a new task."""
        self._structured = {
            "session_id": self._session_id,
            "task_id": "",
            "timestamp": "",
            "part1_plan": {
                "input": {"user_request": "", "history_context": ""},
                "output": {"raw_response": "", "parsed_plan": {}, "steps_count": 0},
            },
            "part2_execution": [],
            "replan_events": [],
            "file_operations": [],
            "execution_summary": {
                "total_steps": 0,
                "success_count": 0,
                "failed_count": 0,
                "replan_count": 0,
            },
        }
        self._structured_step_map: Dict[int, int] = {}  # step_num → index in part2_execution

    def _ensure_step_record(self, step_num: int) -> dict:
        """Get or create the structured record for *step_num*."""
        if step_num in self._structured_step_map:
            idx = self._structured_step_map[step_num]
            return self._structured["part2_execution"][idx]

        record = {
            "step_number": step_num,
            "action_description": "",
            "tool_name": "",
            "tool_purpose": "",
            "storyboard": None,
            "act_model": {
                "input": "",
                "output_raw": "",
                "output_parsed": None,
            },
            "mcp_tool_calls": [],
            "shots": [],
            "quality_gate": None,
            "deviation": None,
            "decision": "",
            "decision_reason": "",
            "retry_count": 0,
            "step_result": None,
        }
        self._structured["part2_execution"].append(record)
        idx = len(self._structured["part2_execution"]) - 1
        self._structured_step_map[step_num] = idx
        return record

    # ── Structured recording methods ──────────────────────────────────

    def structured_set_task(self, task_id: str) -> None:
        self._structured["task_id"] = task_id
        self._structured["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def structured_record_plan_input(self, user_request: str, history: str = "") -> None:
        self._structured["part1_plan"]["input"] = {
            "user_request": user_request,
            "history_context": history,
        }

    def structured_record_plan_output(
        self, raw: str, parsed: dict, steps_count: int
    ) -> None:
        self._structured["part1_plan"]["output"] = {
            "raw_response": raw,
            "parsed_plan": parsed,
            "steps_count": steps_count,
        }

    def structured_record_step_start(
        self, step_num: int, tool_name: str, action_desc: str,
        tool_purpose: str = "",
    ) -> None:
        r = self._ensure_step_record(step_num)
        r["tool_name"] = tool_name
        r["action_description"] = action_desc
        r["tool_purpose"] = tool_purpose
        # Reset per-attempt fields for fresh step or retry
        r["act_model"] = {"input": "", "output_raw": "", "output_parsed": None}
        r["mcp_tool_calls"] = []
        r["quality_gate"] = None
        r["deviation"] = None
        r["decision"] = ""
        r["decision_reason"] = ""
        r["step_result"] = None

    def structured_record_act_input(self, step_num: int, input_text: str) -> None:
        r = self._ensure_step_record(step_num)
        r["act_model"]["input"] = input_text

    def structured_record_act_output(
        self, step_num: int, raw: str, parsed: dict
    ) -> None:
        r = self._ensure_step_record(step_num)
        r["act_model"]["output_raw"] = raw
        r["act_model"]["output_parsed"] = parsed

    def structured_record_tool_call(
        self, step_num: int, tool_name: str, args: dict
    ) -> int:
        """Record a tool call; returns a *call_id* for matching the result."""
        r = self._ensure_step_record(step_num)
        call_id = len(r["mcp_tool_calls"]) + 1
        r["mcp_tool_calls"].append({
            "call_id": call_id,
            "tool_name": tool_name,
            "input_args": args,
            "result": None,
            "success": None,
            "timestamp": datetime.now().strftime("%H:%M:%S.%f")[:-3],
        })
        return call_id

    def structured_record_tool_result(
        self, step_num: int, call_id: int, success: bool, result: Any
    ) -> None:
        r = self._ensure_step_record(step_num)
        for tc in r["mcp_tool_calls"]:
            if tc["call_id"] == call_id:
                tc["success"] = success
                tc["result"] = self._safe_serialise(result)
                break

    def structured_record_quality_gate(
        self, step_num: int, result: str, issues: list, quality_score: float = None
    ) -> None:
        r = self._ensure_step_record(step_num)
        r["quality_gate"] = {
            "result": result,
            "issues": issues,
            "quality_score": quality_score,
        }

    def structured_record_deviation(
        self, step_num: int, level: str, mismatches: list, suggestion: str = ""
    ) -> None:
        r = self._ensure_step_record(step_num)
        r["deviation"] = {
            "level": level,
            "mismatches": mismatches,
            "suggestion": suggestion,
        }

    def structured_record_decision(
        self, step_num: int, decision: str, reason: str = ""
    ) -> None:
        r = self._ensure_step_record(step_num)
        r["decision"] = decision
        r["decision_reason"] = reason

    def structured_record_retry(self, step_num: int, retry_count: int) -> None:
        r = self._ensure_step_record(step_num)
        r["retry_count"] = retry_count

    def structured_record_storyboard(self, step_num: int, storyboard: dict) -> None:
        """Record storyboard generated inside a tool (e.g. storyvideo_gen)."""
        r = self._ensure_step_record(step_num)
        r["storyboard"] = self._safe_serialise(storyboard)

    def structured_record_shot(self, step_num: int, shot: Dict[str, Any]) -> None:
        """Record one shot generated inside a multi-shot tool call."""
        r = self._ensure_step_record(step_num)
        r.setdefault("shots", []).append(self._safe_serialise(shot))

    def structured_record_file_op(
        self, op: str, src: str = "", dst: str = "", size: int = 0, note: str = ""
    ) -> None:
        """Record a local file create / copy / move / merge."""
        entry = {
            "op": op,
            "src": str(src),
            "dst": str(dst),
            "size_bytes": int(size or 0),
            "note": note,
            "at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        self._structured.setdefault("file_operations", []).append(entry)

    def structured_record_step_result(
        self, step_num: int, success: bool, message: str, output_path: str
    ) -> None:
        r = self._ensure_step_record(step_num)
        r["step_result"] = {
            "success": success,
            "message": message,
            "output_path": output_path,
        }

    def structured_record_replan(
        self, replan_num: int, triggered_by_step: int,
        input_text: str, output_raw: str, merged_plan: dict,
    ) -> None:
        self._structured["replan_events"].append({
            "replan_number": replan_num,
            "triggered_by_step": triggered_by_step,
            "input": input_text,
            "output_raw": output_raw,
            "merged_plan": merged_plan,
        })

    def structured_finalize_summary(self, total_steps: int, success_count: int,
                                     failed_count: int, replan_count: int = 0) -> None:
        self._structured["execution_summary"] = {
            "total_steps": total_steps,
            "success_count": success_count,
            "failed_count": failed_count,
            "replan_count": replan_count,
        }

    def get_structured_log(self) -> Dict[str, Any]:
        """Return the complete structured log for JSON serialisation."""
        return dict(self._structured)

    @staticmethod
    def _safe_serialise(val: Any) -> Any:
        """Make a value JSON-safe for structured logging."""
        if isinstance(val, bytes):
            return f"<bytes: {len(val)} bytes>"
        if isinstance(val, (str, int, float, bool, type(None))):
            return val
        if isinstance(val, (list, tuple)):
            return [SessionLogger._safe_serialise(v) for v in val[:100]]
        if isinstance(val, dict):
            return {str(k): SessionLogger._safe_serialise(v) for k, v in val.items()}
        try:
            return str(val)[:1000]
        except Exception:
            return f"<{type(val).__name__}>"

    # ── Task lifecycle ───────────────────────────────────────────────

    def log_task_start(self, user_request: str, task_id: str = "") -> int:
        """Called at the beginning of a new task.  Returns task number."""
        self._task_count += 1
        self._replan_count = 0
        # ── Reset structured log for new task ──
        self._reset_structured()
        if task_id:
            self.structured_set_task(task_id)
        self._write_raw(
            f"\n╔{_SEP_DOUBLE}╗\n"
            f"║  TASK #{self._task_count:<66} ║\n"
            f"║  {self._truncate(user_request, 64):<66} ║\n"
            f"╚{_SEP_DOUBLE}╝\n"
        )
        self._write("📋 User Request:", f"  {user_request}")
        return self._task_count

    def log_task_summary(self, results: dict, replan_count: int = 0) -> None:
        """Called when a task finishes (or is abandoned)."""
        success = sum(
            1
            for v in results.values()
            if isinstance(v, dict) and v.get("success") in [True, "True", "true"]
        )
        total = len(results)
        self._write_raw(
            f"\n{_SEP_DOUBLE}\n"
            f"TASK #{self._task_count} COMPLETE — "
            f"{success}/{total} steps OK | {replan_count} replans\n"
            f"{_SEP_DOUBLE}\n"
        )

    def log_task_error(self, error: str) -> None:
        """Called when a task terminates with an unrecoverable error."""
        self._write_raw(f"\n── ❌ TASK ERROR ───────────────────────────────\n")
        self._write(f"ERROR: {self._truncate(error, 1000)}")

    # ── Plan generation I/O ──────────────────────────────────────────

    def log_plan_input(
        self, user_request: str, history_context: str = "", system_prompt: str = ""
    ) -> None:
        self._write_raw(_header("PLAN GENERATION — INPUT"))
        if system_prompt:
            self._write(f"System Prompt: {len(system_prompt)} chars")
            self._write(self._truncate(system_prompt, 2000))
        self._write("User Request:", f"  {user_request}")
        if history_context:
            self._write("History Context:")
            for line in history_context.split("\n"):
                self._write(f"  {line}")
        # ── Full-fidelity artifact (nothing truncated) ──
        art = self._dump_artifact("plan_input", "plan_input", {
            "system_prompt": system_prompt,
            "user_request": user_request,
            "history_context": history_context,
        })
        if art:
            self._write(f"Full input")
        # ── Structured ──
        self.structured_record_plan_input(user_request, history_context)
        if system_prompt:
            self._structured["part1_plan"]["input"]["system_prompt"] = system_prompt

    def log_plan_output(
        self, raw_response: str, parsed_plan: dict, steps_count: int
    ) -> None:
        self._write_raw(_header("PLAN GENERATION — OUTPUT"))
        self._write(f"Steps: {steps_count}")
        self._write_raw(f"{_sub_header('RAW LLM RESPONSE')}")
        self._write(self._truncate(raw_response, 6000))
        self._write_raw(f"{_sub_header('PARSED PLAN')}")
        self._write_json("Plan:", parsed_plan)
        art = self._dump_artifact("plan_output", "plan_output", {
            "raw_response": raw_response,
            "parsed_plan": parsed_plan,
            "steps_count": steps_count,
        })
        if art:
            self._write(f"Full output")
        # ── Structured (only for real data, not placeholder re-logs) ──
        if "(see plan generation log above)" not in raw_response:
            self.structured_record_plan_output(raw_response, parsed_plan, steps_count)

        # Tool pipeline overview
        steps = parsed_plan.get("execution_plan", {}).get("steps", [])
        if steps:
            tools = [
                f"{s.get('step_number', i+1)}.{s.get('tool', {}).get('name', '?')}"
                for i, s in enumerate(steps)
            ]
            self._write("Pipeline:", " → ".join(tools))

    # ── Replan generation I/O ───────────────────────────────────────

    def log_replan_input(self, context: str, triggered_by_step: int = 0) -> None:
        self._replan_count += 1
        # ── Structured: save raw input for later pairing with output ──
        self._replan_pending_input = context
        self._replan_pending_step = triggered_by_step
        self._write_raw(_header(f"REPLAN #{self._replan_count} — INPUT"))
        self._write(self._truncate(context, 5000))

    def log_replan_output(
        self, raw_response: str, merged_plan: dict, steps_count: int
    ) -> None:
        self._write_raw(_header(f"REPLAN #{self._replan_count} — OUTPUT"))
        self._write(f"New total steps: {steps_count}")
        self._write_raw(f"{_sub_header('RAW LLM RESPONSE')}")
        self._write(self._truncate(raw_response, 3000))
        self._write_raw(f"{_sub_header('MERGED PLAN')}")
        self._write_json("Plan:", merged_plan)
        # ── Structured ──
        self.structured_record_replan(
            replan_num=self._replan_count,
            triggered_by_step=getattr(self, "_replan_pending_step", 0),
            input_text=getattr(self, "_replan_pending_input", ""),
            output_raw=raw_response,
            merged_plan=merged_plan,
        )

    # ── Step / Act agent I/O ────────────────────────────────────────

    def log_step_start(
        self,
        step_num: int,
        total_steps: int,
        tool_name: str,
        action_desc: str,
        tool_params: dict = None,
    ) -> None:
        self._write_raw(
            _header(f"STEP {step_num}/{total_steps} — {tool_name}")
        )
        self._write(f"Action: {action_desc}")
        if tool_params:
            self._write_json("Tool Parameters:", tool_params)

    def log_step_act_input(
        self, step_num: int, context: str, system_prompt: str = ""
    ) -> None:
        self._write_raw(f"{_sub_header(f'ACT AGENT INPUT (step {step_num})')}")
        if system_prompt:
            self._write(f"System Prompt: {len(system_prompt)} chars")
        self._write(self._truncate(context, 8000))
        art = self._dump_artifact(f"act_input/step{step_num:02d}", "act_input", {
            "system_prompt": system_prompt,
            "context": context,
        })
        if art:
            self._write(f"Full input")

    def log_step_act_output(
        self, step_num: int, raw_response: str, parsed_result: dict
    ) -> None:
        self._write_raw(f"{_sub_header(f'ACT AGENT OUTPUT (step {step_num})')}")
        self._write("Raw Response:")
        self._write(self._truncate(raw_response, 6000))
        if parsed_result:
            self._write_json("Parsed Result:", parsed_result)
        art = self._dump_artifact(f"act_output/step{step_num:02d}", "act_output", {
            "raw_response": raw_response,
            "parsed_result": parsed_result,
        })
        if art:
            self._write(f"Full output")

    # ── Per-shot records (multi-shot tools) ─────────────────────────

    def log_shot(
        self,
        step_num: int,
        shot_id: Any,
        duration: float,
        strategy: str,
        prompt: str,
        references: Optional[list] = None,
        output_path: str = "",
        elapsed_s: float = 0.0,
        success: bool = True,
        error: str = "",
    ) -> None:
        """Log one shot inside a multi-shot tool call (storyvideo_gen et al).

        Without this a 4-shot run left a single tool-level line, so you could not
        tell which shot used which references, prompt or duration.
        """
        icon = "✓" if success else "✗"
        self._write_raw(f"{_section(f'SHOT {shot_id} — {strategy}')}")
        self._write(
            f"Status:   {icon} {'ok' if success else 'failed'}",
            f"Duration: {duration}s",
            f"Elapsed:  {elapsed_s:.1f}s",
            f"Output:   {output_path or '(none)'}",
        )
        if error:
            self._write(f"Error:    {self._truncate(error, 800)}")
        if references:
            self._write(f"References ({len(references)}):")
            for ref in references:
                self._write(f"  - {ref}")
        self._write_raw(f"{_sub_header('PROMPT SENT TO MODEL')}")
        self._write(self._truncate(prompt, 4000))

        art = self._dump_artifact(f"shots/step{step_num:02d}", f"shot_{shot_id}", {
            "shot_id": shot_id,
            "strategy": strategy,
            "duration": duration,
            "success": success,
            "elapsed_s": elapsed_s,
            "output_path": output_path,
            "error": error,
            "references": references or [],
            "prompt": prompt,
        })
        if art:
            self._write(f"Full record")
        self.structured_record_shot(step_num, {
            "shot_id": shot_id,
            "strategy": strategy,
            "duration": duration,
            "success": success,
            "elapsed_s": round(elapsed_s, 2),
            "output_path": output_path,
            "error": error,
            "references": references or [],
            "prompt": prompt,
        })

    # ── Console mirroring ───────────────────────────────────────────

    def log_console(self, data: str) -> None:
        """Copy raw console text (print output) into the log."""
        if not data:
            return
        try:
            for line in data.splitlines(keepends=True):
                if line.strip():
                    self._write_raw("│ " + line)
                else:
                    self._write_raw(line)
        except Exception:
            pass

    # ── Small notes from other components ───────────────────────────

    def log_note(self, text: str, tag: str = "") -> None:
        """Write a plain line (used to mirror project / episode logs)."""
        prefix = f"[{tag}] " if tag else ""
        for line in str(text).splitlines() or [""]:
            self._write(f"{prefix}{line}")

    # ── Internal LLM calls (refine / storyboard / quality / planning) ─

    def log_llm_io(
        self,
        stage: str,
        messages: list,
        response: str,
        model: str = "",
        note: str = "",
    ) -> None:
        """Record one internal LLM round-trip with the full messages and reply."""
        self._write_raw(f"{_section(f'LLM CALL — {stage}')}")
        self._write(f"Model: {model or '(default)'}   Messages: {len(messages)}")
        if note:
            self._write(f"Note: {note}")
        for msg in messages or []:
            role = msg.get("role", "?") if isinstance(msg, dict) else "?"
            content = str(msg.get("content", "")) if isinstance(msg, dict) else str(msg)
            self._write(f"[{role}] {len(content)} chars")
            self._write(content if len(content) <= INLINE_LLM_CHARS
                        else self._truncate(content, INLINE_LLM_CHARS))
        self._write("Response:")
        self._write(self._truncate(response or "", INLINE_LLM_CHARS))

        art = self._dump_artifact(f"llm/{_slug(stage)}", stage, {
            "stage": stage,
            "model": model,
            "messages": messages,
            "response": response,
            "note": note,
        })
        if art:
            self._write(f"Full I/O")

    # ── Local file operations ───────────────────────────────────────

    def log_file_op(
        self, op: str, src: str = "", dst: str = "", size: int = 0, note: str = ""
    ) -> None:
        """Record a file create / copy / move / merge in the local workspace."""
        arrow = "→" if dst else ""
        line = f"📄 {op}: {src} {arrow} {dst}".strip()
        if size:
            line += f"  ({size / 1024:.1f} KB)"
        if note:
            line += f"  [{note}]"
        self._write(line)
        self.structured_record_file_op(op, src, dst, size, note)

    def log_step_context(self, visual_ctx_len: int, continuity: str) -> None:
        if visual_ctx_len > 0:
            self._write(f"Visual Context: {visual_ctx_len} chars")
        if continuity:
            self._write(f"Continuity Hint: {continuity}")

    def log_step_result(
        self,
        step_num: int,
        success: bool,
        elapsed_s: float,
        output_path: str,
        message: str,
    ) -> None:
        status = "✅ OK" if success else "❌ FAIL"
        self._write(
            f"STEP {step_num} RESULT: {status}",
            f"  Duration: {elapsed_s:.1f}s",
            f"  Output:   {output_path or '(none)'}",
            f"  Message:  {self._truncate(message, 300)}",
        )

    # ── Tool call I/O (called by tool wrappers) ─────────────────────

    def log_tool_call(
        self, step_num: int, tool_name: str, call_args: dict
    ) -> None:
        self._write_raw(f"{_section(f'TOOL CALL — {tool_name}')}")
        # Try to redact binary/large arguments for readability
        clean_args = {}
        for k, v in (call_args or {}).items():
            if isinstance(v, bytes):
                clean_args[k] = f"<bytes: {len(v)} bytes>"
            elif isinstance(v, str) and len(v) > 6000:
                clean_args[k] = self._truncate(v, 6000)
            else:
                clean_args[k] = v
        self._write_json("Input Arguments:", clean_args)
        art = self._dump_artifact(f"tool_calls/step{step_num:02d}",
                                  f"{tool_name}_call", {
                                      "step": step_num,
                                      "tool": tool_name,
                                      "arguments": call_args,
                                  })
        if art:
            self._write(f"Full arguments")

    def log_tool_result(
        self,
        step_num: int,
        tool_name: str,
        success: bool,
        result: Any,
        elapsed_s: float = 0.0,
    ) -> None:
        status = "✅ Success" if success else "❌ Failed"
        self._write_raw(f"{_section(f'TOOL RESULT — {tool_name}')}")
        self._write(f"Status: {status}")
        if elapsed_s:
            self._write(f"Elapsed: {elapsed_s:.1f}s")

        # Serialise result intelligently
        if isinstance(result, dict):
            clean = {}
            for k, v in result.items():
                if isinstance(v, str) and len(v) > 6000:
                    clean[k] = self._truncate(v, 6000)
                elif isinstance(v, bytes):
                    clean[k] = f"<bytes: {len(v)} bytes>"
                else:
                    clean[k] = v
            self._write_json("Result:", clean)
        elif isinstance(result, str):
            self._write(f"Result: {self._truncate(result, 6000)}")
        else:
            self._write(f"Result: {self._truncate(str(result), 6000)}")

        art = self._dump_artifact(f"tool_calls/step{step_num:02d}",
                                  f"{tool_name}_result", {
                                      "step": step_num,
                                      "tool": tool_name,
                                      "success": success,
                                      "elapsed_s": round(elapsed_s, 3),
                                      "result": result,
                                  })
        if art:
            self._write(f"Full result")

    def log_tool_error(
        self, step_num: int, tool_name: str, error: str, trace: str = ""
    ) -> None:
        self._write_raw(f"{_section(f'TOOL ERROR — {tool_name}')}")
        self._write(f"❌ Error: {self._truncate(error, 1000)}")
        if trace:
            self._write(f"Traceback:\n{trace}")

    # ── Quality gate ─────────────────────────────────────────────────

    def log_quality_gate(self, step_num: int, result: str, issues: list) -> None:
        icon = {"PASS": "✓", "WARN": "⚠", "FAIL": "✗"}.get(result, result)
        self._write(f"QUALITY GATE: {icon} {result}")
        if issues:
            for issue in issues:
                self._write(f"  - {issue}")

    # ── Deviation ────────────────────────────────────────────────────

    def log_deviation(self, step_num: int, level: str, mismatches: list) -> None:
        self._write(f"DEVIATION: level={level}")
        if mismatches:
            for m in mismatches[:10]:
                self._write(f"  - {self._truncate(m, 200)}")

    # ── Decision ─────────────────────────────────────────────────────

    def log_decision(self, step_num: int, decision: str, reason: str = "") -> None:
        suffix = f"  ({reason})" if reason else ""
        self._write(f"DECISION: {decision}{suffix}")

    # ── Retry ────────────────────────────────────────────────────────

    def log_retry(
        self, step_num: int, attempt: int, max_retries: int, reason: str = ""
    ) -> None:
        msg = f"RETRY: {attempt}/{max_retries}"
        if reason:
            msg += f" — {self._truncate(reason, 100)}"
        self._write(f"🔄 {msg}")

    # ── Cross-step visual diff ──────────────────────────────────────

    def log_cross_step_diff(self, step_num: int, prev_step: int, diff: Any) -> None:
        if diff is None:
            return
        anomalies = getattr(diff, "anomalies", [])
        score = getattr(diff, "style_consistency_score", 1.0)
        if anomalies:
            self._write(
                f"CROSS-STEP DIFF vs step {prev_step}: "
                f"style={score:.2f} | {'; '.join(anomalies)}"
            )
        else:
            self._write(f"CROSS-STEP DIFF vs step {prev_step}: consistent (style={score:.2f})")

    # ── Error ────────────────────────────────────────────────────────

    def log_error(self, message: str, trace: str = "") -> None:
        self._write(f"❌ ERROR: {self._truncate(message, 1000)}")
        if trace:
            self._write(f"Traceback:\n{trace}")

    def log_exception(self, context: str, exc: Exception) -> None:
        self._write(f"❌ EXCEPTION ({context}): {type(exc).__name__}: {exc}")
        self._write(f"Traceback:\n{traceback.format_exc()}")

    # ── Close ────────────────────────────────────────────────────────

    def close(self) -> None:
        """Flush and close the underlying file handle."""
        self._write_raw(
            f"\n{_SEP_DOUBLE}\n"
            f"SESSION END — {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"{_SEP_DOUBLE}\n"
        )
        try:
            self._fh.flush()
            self._fh.close()
        except Exception:
            pass

    @property
    def log_path(self) -> str:
        return self._log_path

    @property
    def session_id(self) -> str:
        return self._session_id


# ---------------------------------------------------------------------------
# Tool wrapper factory — auto-logs every tool invocation
# ---------------------------------------------------------------------------


def _serialise_arg(val: Any) -> Any:
    """Make a tool argument JSON-safe for logging."""
    if isinstance(val, bytes):
        return f"<bytes: {len(val)} bytes>"
    if isinstance(val, (str, int, float, bool, type(None))):
        return val
    if isinstance(val, (list, tuple)):
        return [_serialise_arg(v) for v in val[:100]]  # cap lists
    if isinstance(val, dict):
        return {str(k): _serialise_arg(v) for k, v in val.items()}
    return str(val)[:500]


def _make_logged_tool_fn(fn, tool_name: str):
    """Wrap a tool function so every call is logged via SessionLogger.

    The wrapper preserves the original function's ``__signature__`` so that
    frameworks (e.g. agno) that inspect the function signature can still
    discover the correct parameter types.  The wrapper accepts ``**kwargs``
    internally but ``inspect.signature(wrapper)`` returns the original
    signature.
    """
    original_sig = inspect.signature(fn)

    if inspect.iscoroutinefunction(fn):

        @functools.wraps(fn)
        async def _wrapper_async(**kwargs):
            sess_logger = get_current_logger()
            step_info = os.environ.get("UNIVA_CURRENT_STEP", "?")
            try:
                step_num = int(step_info)
            except ValueError:
                step_num = 0

            # Serialise args for logging (avoid mutating the originals)
            safe_args = {k: _serialise_arg(v) for k, v in kwargs.items()}

            if sess_logger:
                sess_logger.log_tool_call(step_num, tool_name, safe_args)
                # ── Structured log: record tool call, get call_id ──
                call_id = sess_logger.structured_record_tool_call(
                    step_num, tool_name, safe_args
                )

            try:
                started = time.time()
                result = await fn(**kwargs)
            except Exception as e:
                if sess_logger:
                    sess_logger.log_tool_error(
                        step_num, tool_name, str(e), traceback.format_exc()
                    )
                    sess_logger.structured_record_tool_result(
                        step_num, call_id, False, {"error": str(e)}
                    )
                raise

            if sess_logger:
                success = True
                if isinstance(result, dict):
                    success = result.get("success", True) in [True, "True", "true"]
                elif hasattr(result, "success"):
                    success = getattr(result, "success", True) in [True, "True", "true"]
                sess_logger.log_tool_result(
                    step_num, tool_name, success, result,
                    elapsed_s=time.time() - started,
                )
                # ── Structured ──
                sess_logger.structured_record_tool_result(
                    step_num, call_id, success, result
                )

            return result

        _wrapper_async.__signature__ = original_sig  # preserve for agno inspection
        _wrapper_async.__annotations__ = getattr(fn, '__annotations__', {})
        return _wrapper_async
    else:

        @functools.wraps(fn)
        def _wrapper_sync(**kwargs):
            sess_logger = get_current_logger()
            step_info = os.environ.get("UNIVA_CURRENT_STEP", "?")
            try:
                step_num = int(step_info)
            except ValueError:
                step_num = 0

            safe_args = {k: _serialise_arg(v) for k, v in kwargs.items()}

            if sess_logger:
                sess_logger.log_tool_call(step_num, tool_name, safe_args)
                # ── Structured log ──
                call_id = sess_logger.structured_record_tool_call(
                    step_num, tool_name, safe_args
                )

            try:
                started = time.time()
                result = fn(**kwargs)
            except Exception as e:
                if sess_logger:
                    sess_logger.log_tool_error(
                        step_num, tool_name, str(e), traceback.format_exc()
                    )
                    sess_logger.structured_record_tool_result(
                        step_num, call_id, False, {"error": str(e)}
                    )
                raise

            if sess_logger:
                success = True
                if isinstance(result, dict):
                    success = result.get("success", True) in [True, "True", "true"]
                elif hasattr(result, "success"):
                    success = getattr(result, "success", True) in [True, "True", "true"]
                sess_logger.log_tool_result(
                    step_num, tool_name, success, result,
                    elapsed_s=time.time() - started,
                )
                # ── Structured ──
                sess_logger.structured_record_tool_result(
                    step_num, call_id, success, result
                )

            return result

        _wrapper_sync.__signature__ = original_sig  # preserve for agno inspection
        _wrapper_sync.__annotations__ = getattr(fn, '__annotations__', {})
        return _wrapper_sync


def wrap_tools_for_logging(
    tools: List[tuple],
) -> List[tuple]:
    """Wrap a list of (name, callable) tool pairs with logging.

    Each tool function is wrapped so that every invocation automatically
    logs its input arguments and output/error to the current SessionLogger
    (if one has been set via ``set_current_logger()``).

    Returns a new list of (name, wrapped_callable) pairs; the original
    functions are not mutated.
    """
    wrapped = []
    for name, fn in tools:
        wrapped.append((name, _make_logged_tool_fn(fn, name)))
    return wrapped
