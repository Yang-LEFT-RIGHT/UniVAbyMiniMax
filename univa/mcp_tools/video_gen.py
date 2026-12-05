import yaml
import json
import os
import time
from typing import Dict, List, Optional
from datetime import datetime
from mcp.server.fastmcp import FastMCP

from mcp_tools.base import ToolResponse, setup_logger, load_env_overrides, get_output_dir, \
    get_image_dir, get_character_dir, get_element_dir, get_story_dir, get_shot_dir, \
    get_final_dir, file_exists_and_valid, redact_config, safe_filename
from utils.video_process import merge_videos, storyboard_generate, save_last_frame_decord
from utils.env_utils import env_or_dotenv, env_flag
from utils.query_llm import refine_gen_prompt, audio_prompt_gen
from utils.image_process import download_image
#from utils.wavespeed_api import text_to_video_generate, image_to_video_generate, frame_to_frame_video, text_to_image_generate, image_to_image_generate, audio_gen, hailuo_i2v_pro
from utils.H3_api import text_to_video_generate, text_to_image_generate, image_to_image_generate, image_to_video_generate, frame_to_frame_video_seedance, multimodal_reference_video_generate, get_last_image_error


# Load configuration
_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
config_path = os.path.join(_BASE_DIR, "config/mcp_tools_config/config.yaml")
with open(config_path, 'r', encoding='utf-8') as f:
    config = yaml.safe_load(f)

video_gen_config = load_env_overrides(config.get('video_gen', {}), 'video_gen')
image_gen_config = load_env_overrides(config.get('image_gen', {}), 'image_gen')
# base_output_path = video_gen_config.get('base_output_path', '/share/project/liangzy/liangzy2/UniVideo/generated_videos')

# Configure logging
logger = setup_logger(__name__, "logs/mcp_tools", "video_gen.log")
logger.info("Loaded video_gen_config: %s", redact_config(video_gen_config))


def _image_api_key() -> str:
    """Token for the image backend (AutoDL key first, legacy MiniMax key second)."""
    return (image_gen_config.get("image_api")
            or image_gen_config.get("h3_api")
            or "")


def _h3_relay_active() -> bool:
    """True when H3 calls go through the AutoDL relay rather than MiniMax itself."""
    from utils.H3_api import BASE_URL as _h3_base
    return "autodl.art" in (_h3_base or "")


def _use_shot_continuity() -> bool:
    """Whether consecutive shots try to share frames (OFF by default).

    Off means every shot is an independent camera cut, composed fresh from the
    reference sheets — which is what an edited piece actually looks like. It is
    also the only reliable option: H3 rejects ``first_frame`` together with
    ``reference_image``, so frame-level chaining would mean giving up the
    character sheets. Enable with ``H3_SHOT_CONTINUITY=true``.
    """
    return env_or_dotenv("H3_SHOT_CONTINUITY", "").strip().lower() in (
        "1", "true", "yes", "on"
    )


def _use_reference_video() -> bool:
    """Whether the previous shot's clip is sent as ``reference_video``.

    Off by default. Two reasons:
      * the AutoDL relay rejects data-URI reference videos ("content[4].video_url
        扩展名 .jpg 不支持"), which failed every shot after the first;
      * an input video is billed at the output rate, roughly doubling cost.
    The previous shot's last *frame* is still passed as a reference image, which
    is what actually anchors continuity.
    """
    return env_or_dotenv("H3_USE_REFERENCE_VIDEO", "").strip().lower() in (
        "1", "true", "yes", "on"
    )


def _video_resolution(override: str = "") -> str:
    """H3 output resolution: explicit argument > ``VIDEO_RESOLUTION`` > 768P.

    H3 only offers 768P and 2K, and 2K costs 60% more per second, so 768P is the
    default and 2K has to be asked for.
    """
    raw = (override or env_or_dotenv("VIDEO_RESOLUTION", "768p")).strip().lower()
    return "2K" if raw in ("2k", "1440p", "2160p", "4k") else "768P"


H3_MIN_DURATION = 4
H3_MAX_DURATION = 15


def _fit_shots_to_target(shots: list, target_duration: int) -> list:
    """Clamp shot durations to H3's 4-15s range and keep the total near target.

    The planner chooses each shot's length (a 2s insert vs an 8s master shot is a
    directing decision, not ours), so durations are NOT flattened to a uniform
    value here. We only:
      * clamp each shot into ``[4, 15]`` (H3 rejects anything outside),
      * cap the shot count so a 15s brief cannot become a 7-shot 21s piece,
      * scale everything down proportionally if the total overshoots the target.
    """
    if not shots:
        return shots

    for shot in shots:
        try:
            raw = int(shot.get("duration") or 5)
        except (TypeError, ValueError):
            raw = 5
        shot["duration"] = max(H3_MIN_DURATION, min(raw, H3_MAX_DURATION))

    target = int(target_duration or 0)
    if target <= 0:
        return shots

    max_shots = max(1, target // H3_MIN_DURATION)
    if len(shots) > max_shots:
        keep, dropped = shots[:max_shots], shots[max_shots:]
        logger.warning(
            "%d shots requested for a %ds target (max %d at %ds each); folding %d "
            "surplus shot(s) into the last one", len(shots), target, max_shots,
            H3_MIN_DURATION, len(dropped))
        tail = " ".join(
            f"{s.get('setting_description', '')} {s.get('plot_correspondence', '')}".strip()
            for s in dropped
        ).strip()
        if tail:
            last = keep[-1]
            last["plot_correspondence"] = (
                f"{last.get('plot_correspondence', '')} Then: {tail}".strip()
            )
        shots = keep

    # Only rescale when the planned total clearly overshoots the brief; a slightly
    # long or short cut plan is left alone so the planner keeps its pacing.
    total = sum(s["duration"] for s in shots)
    if total > target * 1.25:
        scale = target / total
        for shot in shots:
            shot["duration"] = max(
                H3_MIN_DURATION,
                min(H3_MAX_DURATION, max(1, round(shot["duration"] * scale))))
        logger.info("Scaled %d shots down to a %.1fs total (target %ds): %s",
                    len(shots), sum(s["duration"] for s in shots), target,
                    [s["duration"] for s in shots])
    return shots


mcp = FastMCP("Video_Generation_Server")


from dataclasses import dataclass


@dataclass
class ConsistencyAnchor:
    """Global visual consistency baseline extracted from the storyboard."""
    style: str = ""
    global_color_palette: str = ""
    lighting_direction: str = ""
    atmosphere: str = ""
    character_art_style: str = ""
    transition_style: str = ""


# Multi-angle character reference views for consistent appearance across shots
CHARACTER_VIEWS = {
    "turnaround": "character turnaround sheet, three full-body views arranged left to right: front view, side profile view, back view, all aligned on a single ground line, equal height, and equally spaced; neutral standing pose, arms relaxed, consistent face/body/outfit across all three views, plain white background, no scene, no props",
}

# Keyframe image size. Seedream 5.0 accepts explicit WxH pixel sizes; this
# 16:9 size keeps keyframes natively at the video's default output ratio so
# the H3 video model doesn't have to blur-pad them (see H3_api.py).
KEYFRAME_SIZE_16_9 = "2048x1152"


def _refine_video_prompt(prompt: str, media_type: str) -> str:
    """Refine a video-generation prompt through the Chinese H3 templates.

    Falls back to the original prompt if refinement fails or returns empty,
    so video generation never hard-fails on the LLM refinement step.
    """
    try:
        refined = refine_gen_prompt(prompt, media_type=media_type)
        return refined if refined else prompt
    except Exception as e:
        logger.warning("Video prompt refinement failed (%s), using raw prompt", e)
        return prompt


def build_consistency_anchor(storyboard: dict) -> ConsistencyAnchor:
    """Extract global visual consistency parameters from the storyboard via LLM.

    Analyses the storyboard's style field and sample shot settings to produce
    a ConsistencyAnchor that will be injected into all subsequent generation
    prompts.

    Uses: the configured chat LLM via query_llm_chat (DeepSeek V4.1 Flash by
    default).
    """
    import re as _re
    from univa.utils.query_llm import query_llm_chat
    from univa.config.config import config as _cfg

    style_raw = storyboard.get("style", "")
    shots = storyboard.get("shots", [])
    settings_summary = "\n".join([
        f"Shot {s.get('id', '?')}: {s.get('setting_description', '')}"
        for s in shots[:5]
    ])

    prompt = (
        "You are a video production consistency expert.\n\n"
        "Analyze the storyboard and extract GLOBAL visual consistency parameters.\n"
        "These will be injected into EVERY subsequent image/video generation prompt\n"
        "to ensure visual coherence across all shots.\n\n"
        f"## Storyboard Style\n{style_raw}\n\n"
        f"## Sample Shot Settings\n{settings_summary}\n\n"
        "## Output (STRICT JSON only)\n"
        '{"global_color_palette": "<dominant colors>",'
        '"lighting_direction": "<primary lighting>",'
        '"atmosphere": "<overall mood>",'
        '"character_art_style": "<character rendering style>",'
        '"transition_style": "<recommended transition type>"}'
    )

    llm_cfg = _cfg.get('mcp_config', {}).get('llm', {})
    messages = [{"role": "user", "content": prompt}]
    try:
        response = query_llm_chat(
            messages=messages,
            max_completion_tokens=2048,
            llm_cfg=llm_cfg,
        )
        content = response.get("content", "")
        match = _re.search(r'\{.*\}', content, _re.DOTALL)
        parsed = {}
        if match:
            try:
                parsed = json.loads(match.group())
            except json.JSONDecodeError:
                pass
    except Exception:
        parsed = {}

    return ConsistencyAnchor(
        style=style_raw,
        global_color_palette=parsed.get("global_color_palette", ""),
        lighting_direction=parsed.get("lighting_direction", ""),
        atmosphere=parsed.get("atmosphere", ""),
        character_art_style=parsed.get("character_art_style", ""),
        transition_style=parsed.get("transition_style", ""),
    )


def build_style_prompt_suffix(anchor: ConsistencyAnchor) -> str:
    """Convert a ConsistencyAnchor into a prompt suffix string."""
    parts = []
    if anchor.global_color_palette:
        parts.append(f"Color palette: {anchor.global_color_palette}.")
    if anchor.lighting_direction:
        parts.append(f"Lighting: {anchor.lighting_direction}.")
    if anchor.atmosphere:
        parts.append(f"Atmosphere: {anchor.atmosphere}.")
    if anchor.style:
        parts.append(f"Overall style: {anchor.style}.")
    return " " + " ".join(parts) if parts else ""


def select_character_reference_for_shot(
    char_images: dict,
    shot_perspective: dict
) -> str:
    """Select the best-matching character reference image based on camera angle.

    Args:
        char_images: {view_name: file_path} dict for one character
        shot_perspective: {distance, angle, lens} from the storyboard

    Returns:
        File path to the most appropriate character reference image.
    """
    angle = shot_perspective.get("angle", "").lower()
    distance = shot_perspective.get("distance", "").lower()

    if "back" in angle:
        preferred = "back"
    elif "side" in angle:
        preferred = "side"
    else:
        preferred = "front"

    return char_images.get(preferred, list(char_images.values())[0] if char_images else "")


def build_shot_prompt(
    shot: dict,
    anchor: ConsistencyAnchor = None,
    include_style: bool = True
) -> str:
    """Construct a generation prompt for a single shot with optional style injection.

    Args:
        shot: The shot dict from the storyboard
        anchor: Global consistency anchor (for style injection)
        include_style: Whether to append the style suffix

    Returns:
        Complete prompt string for image/video generation.
    """
    setting = shot.get("setting_description", "")
    plot = shot.get("plot_correspondence", "")
    static = shot.get("static_shot_description", "")
    perspective = shot.get("shot_perspective_design", {})
    distance = perspective.get("distance", "")
    angle = perspective.get("angle", "")
    lens = perspective.get("lens", "")

    base_prompt = f"{setting} {plot} {static} {distance}, {angle}, {lens}"

    if include_style and anchor:
        suffix = build_style_prompt_suffix(anchor)
        if suffix:
            base_prompt += suffix

    shot_id = shot.get("id", 0)
    if shot_id > 1:
        base_prompt += (
            " Maintain visual continuity with the previous shot — same characters "
            "should appear with consistent clothing, proportions, and lighting."
        )

    return base_prompt


def build_character_appearance_block(
    characters: list,
    onstage_characters: list,
    outfit_map: Optional[dict] = None,
) -> str:
    """Build an explicit character-appearance prompt block for on-stage characters.

    Injects each on-stage character's static description and key visual traits
    (including clothing) with a hard constraint that hair, face, and clothing
    MUST match the reference images. When a character is wearing a non-default
    outfit in this shot, the outfit's description/traits are used instead.

    Args:
        characters: The storyboard ``characters`` list.
        onstage_characters: List of character ``id`` strings present in this shot.
        outfit_map: Optional ``{char_id: outfit_id}`` mapping for this shot.

    Returns:
        A prompt suffix string, or "" if there are no on-stage characters.
    """
    if not onstage_characters:
        return ""
    outfit_map = outfit_map or {}
    char_by_id = {c.get("id"): c for c in characters if isinstance(c, dict)}

    blocks = []
    for char_id in onstage_characters:
        char = char_by_id.get(char_id)
        if not char:
            continue

        # Resolve the outfit worn in this shot (if any).
        outfit_id = outfit_map.get(char_id)
        outfit = None
        if outfit_id:
            for o in (char.get("outfits") or []):
                if isinstance(o, dict) and o.get("id") == outfit_id:
                    outfit = o
                    break

        name = char.get("name", char_id)
        if outfit:
            desc = outfit.get("description") or char.get("description", "")
            traits = outfit.get("key_visual_traits") or char.get("key_visual_traits", [])
            outfit_note = f" (wearing: {outfit.get('name', outfit_id)})"
        else:
            desc = char.get("description", "")
            traits = char.get("key_visual_traits", [])
            outfit_note = ""

        traits_text = ", ".join(traits) if traits else ""
        detail = f"{name}{outfit_note}: {desc}".rstrip()
        if traits_text:
            detail += f" Distinctive features: {traits_text}."
        blocks.append(detail)

    if not blocks:
        return ""

    return (
        " CHARACTER APPEARANCE (hair, face, and clothing MUST match the "
        "reference images exactly — identical color, style, and detail; do NOT "
        "change clothing unless an outfit change is explicitly specified): "
        + " ".join(blocks)
    )


@mcp.tool()
async def text2video_gen(prompt: str, resolution: str = "") -> str:
    """
    Generates a short video (approx. 5 seconds) from a text description.
    If segment_id is provided, it updates the corresponding segment in the server timeline.
    Otherwise, it generates a video without adding it to the timeline.

    Args:
        prompt (str): The prompt to generate the video.
        save_path (str): The path to save the generated video. Suggest numbering each video when naming them.

    Returns:
        dict: A dictionary containing the success status, output video path, and a message.
              - 'success' (bool): True if the video was generated successfully, False otherwise.
              - 'output_path' (str, optional): The path to the generated video if successful.
              - 'message' (str, optional): A success message.
              - 'error' (str, optional): An error message if the generation failed.
    """
    model = video_gen_config.get("text_to_video")
    
    if model == "MiniMax-H3":
        api_key = video_gen_config.get("h3_api")
        folder_name = f"{datetime.now().strftime('%Y%m%d%H%M%S')}_{safe_filename(prompt, 30, 'video')}"
        save_dir = get_story_dir()
        os.makedirs(save_dir, exist_ok=True)
        _time = datetime.now().strftime("%m%d%H%M%S")
        save_path = os.path.join(save_dir, f"{_time}.mp4")
        return_dict = text_to_video_generate(api_key, _refine_video_prompt(prompt, media_type="video"), save_path=save_path,
                                             resolution=_video_resolution(resolution))

        return return_dict


def _shot_output_exists(shot_dir: str, file_type: str = "video") -> bool:
    """Check if a shot's output already exists in its directory."""
    if not os.path.isdir(shot_dir):
        return False
    if file_type == "keyframe":
        return file_exists_and_valid(os.path.join(shot_dir, "keyframe.jpg"))
    if file_type == "video":
        for f in os.listdir(shot_dir):
            if f.endswith('.mp4') and not f.startswith('_lastframe'):
                if file_exists_and_valid(os.path.join(shot_dir, f)):
                    return True
    return False


def _match_ref_images(ref_map: Optional[dict], ref_id: str, ref_name: str = "") -> Optional[dict]:
    """Find the pre-generated reference entry for a storyboard character/element.

    The Act Agent passes reference images keyed by the *name* derived from the
    file path (e.g. ``char_haruto`` → key ``"haruto"``), while the storyboard
    identifies characters by their own ``id`` (``char_1``) and ``name``
    (``Haruto``/``春人``).  Without name matching, pre-generated references are
    silently discarded and everything is regenerated from scratch.

    Returns the matching value (dict for characters, str for elements/scenes),
    or ``None`` if nothing matches.
    """
    if not ref_map:
        return None
    if ref_id in ref_map:
        return ref_map[ref_id]

    # Case-insensitive exact name match.
    norm_name = (ref_name or "").strip().lower()
    if norm_name:
        for key, val in ref_map.items():
            if str(key).strip().lower() == norm_name:
                return val
        # Substring fallback: "haruto" ⊂ "haruto" / "Haruto-kun" etc.
        for key, val in ref_map.items():
            kl = str(key).strip().lower()
            if len(kl) >= 2 and kl in norm_name:
                return val
            if len(norm_name) >= 2 and norm_name in kl:
                return val
    return None


@mcp.tool()
async def storyvideo_gen(
    prompt: str,
    mode: str = "auto",
    target_duration: int = 60,
    enable_audio: bool = True,
    quality_preset: str = "balanced",
    resolution: str = "",
    single_take: bool = False,
    character_images: Optional[Dict[str, Dict[str, str]]] = None,
    element_images: Optional[Dict[str, str]] = None,
    scene_images: Optional[Dict[str, str]] = None,
    force_regenerate: bool = False,
) -> ToolResponse:
    """Generates a complete story-based video of any length with automatic
    character/scene/element consistency control.

    This is the PRIMARY multi-shot video generation tool. It internally handles:
    1. Storyboard creation (LLM generates characters, shots, style, key elements,
       and scene references)
    2. Multi-view character reference generation (front / side / back) for
       visual consistency across all shots
    3. Key element & scene reference generation for environment consistency
    4. Direct shot-by-shot video generation via multimodal reference — each
       shot anchors on the character reference sheets, the scene/element refs,
       and the previous shot (reference_video) for seamless continuity
    5. Audio generation from storyboard audio descriptions
    6. Smart merge with cross-fade and color alignment

    Args:
        prompt (str): A text description of the story or video content.
        mode (str): "auto" (default, auto-detects based on story complexity),
                    "fast" (fewer API calls, simpler output — single-view chars,
                           no extra ref images),
                    "quality" (full pipeline with multi-view chars, scene refs,
                               frame2frame transitions, audio, smart merge).
        target_duration (int): Approximate desired video length in seconds.
            Helps calibrate shot count. Default 60.
        enable_audio (bool): Whether to generate audio for the final video.
            Default True.
        quality_preset (str): Legacy Seedance-era knob. With MiniMax-H3 every
                              value resolves to the same model, so it no longer
                              changes resolution or quality tier.
        resolution (str): H3 output resolution, "768P" (cheaper) or "2K".
                          Leave empty to use VIDEO_RESOLUTION from .env
                          (default 768P). 2K costs ~60% more per second.
        single_take (bool): Generate the whole story as ONE continuous clip
                          (4-15s) instead of stitching shots. Use it when the
                          user wants a seamless result and the target fits in
                          15 seconds — with a single clip there is no join at all.
        character_images (dict, optional): Pre-generated character images as
            {char_id: {view_name: file_path}}. When provided, Phase 2
            (character reference generation) is SKIPPED entirely.
        element_images (dict, optional): Pre-generated element images as
            {elem_id: file_path}. When provided, Phase 3 element generation
            is SKIPPED.
        scene_images (dict, optional): Pre-generated scene reference images as
            {scene_id: file_path}. When provided, Phase 3 scene generation
            is SKIPPED.
        force_regenerate (bool): If True, bypass all existence checks and
            regenerate everything. Default False.

    Returns:
        ToolResponse with output_path and message.
    """
    model = video_gen_config.get("text_to_video")
    if model != "MiniMax-H3":
        return ToolResponse(
            success=False,
            message="storyvideo_gen requires MiniMax-H3."
        )

    # Select the video generation model based on quality preset
    from univa.utils.H3_api import get_seedance_model, seedance_video_extension
    seedance_model = get_seedance_model(quality_preset)

    # ── Normalize character_images: support both flat list and proper dict ──
    # Act Agent may pass character_images as a simple list of paths or even a
    # single string path.  Normalize into the expected {char_id: {view: path}}.
    if character_images is not None and not isinstance(character_images, dict):
        logger.warning("character_images is not a dict (type=%s), attempting normalization",
                       type(character_images).__name__)
        normalized = {}
        raw_paths = []
        if isinstance(character_images, list):
            raw_paths = character_images
        elif isinstance(character_images, str):
            raw_paths = [character_images]
        else:
            raw_paths = [str(character_images)]

        for path in raw_paths:
            if not isinstance(path, str):
                continue
            path_str = path.replace('\\', '/')
            # Try to extract char_name and view from path like image/char_xxx/view.jpg
            m = re.search(r'char_([^/]+)/([^/]+)\.(?:jpg|png|jpeg)$', path_str)
            if m:
                char_name = m.group(1)
                view_name = m.group(2)
                if char_name not in normalized:
                    normalized[char_name] = {}
                normalized[char_name][view_name] = path
            else:
                # Fallback: assign as front view for "char_0"
                fallback_id = f"char_{len(normalized)}"
                if fallback_id not in normalized:
                    normalized[fallback_id] = {}
                normalized[fallback_id][f"view_{len(normalized[fallback_id])}"] = path

        if normalized:
            logger.info("Normalized character_images: %d chars, views: %s",
                        len(normalized),
                        {k: list(v.keys()) for k, v in normalized.items()})
            character_images = normalized
        else:
            logger.warning("Could not normalize character_images, will regenerate Phase 2")
            character_images = None

    # ── Normalize element_images similarly ──
    if element_images is not None and not isinstance(element_images, dict):
        normalized_el = {}
        raw = element_images if isinstance(element_images, list) else [str(element_images)]
        for i, path in enumerate(raw):
            if not isinstance(path, str):
                continue
            normalized_el[f"elem_{i}"] = path
        element_images = normalized_el if normalized_el else None

    if scene_images is not None and not isinstance(scene_images, dict):
        normalized_sc = {}
        raw = scene_images if isinstance(scene_images, list) else [str(scene_images)]
        for i, path in enumerate(raw):
            if not isinstance(path, str):
                continue
            normalized_sc[f"scene_{i}"] = path
        scene_images = normalized_sc if normalized_sc else None

    # ── Structured output directories ──
    story_dir = get_story_dir()
    os.makedirs(story_dir, exist_ok=True)

    # ═══════════════════════════════════════════════════════════════
    # Phase 1: Storyboard Generation
    # ═══════════════════════════════════════════════════════════════
    logger.info("[Phase 1/6] Generating storyboard...")
    storyboard = await storyboard_generate(prompt)
    time_str = datetime.now().strftime("%m%d%H%M%S")

    # ── Write storyboard into the unified session log (real-time) ──
    # MCP tools run in their own process, so get_current_logger() is None here;
    # get_or_open_session_logger() opens the same append-mode log file instead.
    from utils.session_logger import get_or_open_session_logger
    sess_log = get_or_open_session_logger()
    if sess_log:
        step_num = int(os.environ.get("UNIVA_CURRENT_STEP", "0"))
        sess_log.structured_record_storyboard(step_num, storyboard)
    logger.info("Storyboard recorded to session log.")

    if "error" in storyboard:
        return ToolResponse(
            success=False,
            error=f"Storyboard generation failed: {storyboard.get('error')}",
            message="Failed to generate storyboard. The prompt may be too complex or the LLM response was truncated."
        )

    shots = _fit_shots_to_target(storyboard.get("shots", []), target_duration)

    # Optional one-take mode: a single H3 call can cover 4-15s, so any short brief
    # can be generated as ONE continuous clip — the only way to get a truly
    # seamless result, since there is no join at all.
    if single_take and len(shots) > 1:
        merged = dict(shots[0])
        merged["duration"] = max(H3_MIN_DURATION,
                                 min(H3_MAX_DURATION, int(target_duration or 15)))
        merged["plot_correspondence"] = " ".join(
            s.get("plot_correspondence", "") for s in shots).strip()
        merged["setting_description"] = " then ".join(
            dict.fromkeys(s.get("setting_description", "") for s in shots)).strip()
        merged["continuity_from_previous"] = ""
        merged["transition_type"] = "none"
        merged["onstage_characters"] = list(dict.fromkeys(
            c for s in shots for c in (s.get("onstage_characters") or [])))
        merged["plot_correspondence"] = (
            "One continuous handheld take with no cuts: "
            + merged["plot_correspondence"])
        shots = [merged]
        logger.info("single_take: collapsed %d shots into one %ds clip",
                    len(storyboard.get("shots", [])), merged["duration"])

    characters = storyboard.get("characters") or []
    key_elements = storyboard.get("key_elements") or []
    scene_references = storyboard.get("scene_references") or []
    style = storyboard.get("style", "")
    logger.info("Storyboard: %d characters, %d shots, %d key elements, %d scenes, style='%s'",
                len(characters), len(shots), len(key_elements), len(scene_references),
                style[:80] if style else "")

    # Auto-detect mode based on story complexity
    if mode == "auto":
        unique_settings = len(set(s.get("setting_description", "")[:50] for s in shots))
        if len(characters) <= 1 and len(shots) <= 3 and unique_settings <= 1:
            mode = "fast"
        else:
            mode = "quality"
        logger.info("Auto-detected mode: %s", mode)

    # ═══════════════════════════════════════════════════════════════
    # Phase 1.5: Build Consistency Anchor (quality mode only)
    # ═══════════════════════════════════════════════════════════════
    anchor = None
    if mode == "quality":
        anchor = build_consistency_anchor(storyboard)
        logger.info("Consistency anchor: style='%s...', palette='%s...'",
                    anchor.style[:60] if anchor.style else "",
                    anchor.global_color_palette[:60] if anchor.global_color_palette else "")

    global_style_hint = f"Overall visual style: {style}. " if style else ""

    # ═══════════════════════════════════════════════════════════════
    # Phase 2: Character Multi-View Reference Generation
    # ═══════════════════════════════════════════════════════════════
    logger.info("[Phase 2/6] Generating character references (mode=%s)...", mode)
    characters_image_path: Dict[str, Dict[str, str]] = {}
    # {char_id: {outfit_id: {view_name: path}}} — additional outfit references
    outfit_image_path: Dict[str, Dict[str, Dict[str, str]]] = {}

    views_to_generate = CHARACTER_VIEWS  # single turnaround sheet for every mode

    ref_values = list(character_images.values()) if character_images else []
    for char_idx, character in enumerate(characters):
        char_id = character.get("id")
        char_name = character.get("name", char_id)
        char_description = character.get("description", "")
        key_traits = character.get("key_visual_traits", [])
        # Per-character view set (copy so we never mutate the outer list across characters).
        views = dict(views_to_generate)

        # ── Check if pre-generated character images are provided ──
        provided_views = (_match_ref_images(character_images, char_id, char_name)
                          if character_images and not force_regenerate else None)
        # Last-resort positional fallback: the plan generates characters in a
        # stable order and the storyboard lists them in the same order, so when
        # id/name matching fails (e.g. Japanese vs English names) but the counts
        # line up, pair them by position rather than silently regenerating.
        if (provided_views is None and character_images
                and len(ref_values) == len(characters) and char_idx < len(ref_values)):
            _cand = ref_values[char_idx]
            if isinstance(_cand, dict):
                provided_views = _cand
                logger.info("  Character '%s': id/name match failed, using "
                            "positional fallback (index %d)", char_id, char_idx)
        if provided_views:
            valid_views = {}
            for view_name in views:
                path = provided_views.get(view_name, "")
                if file_exists_and_valid(path):
                    valid_views[view_name] = path
            if len(valid_views) == len(views):
                characters_image_path[char_id] = valid_views
                logger.info("  Character '%s': using %d pre-generated views (Phase 2 skipped)",
                            char_id, len(valid_views))
                continue
            elif valid_views:
                # Partially provided — only generate missing views
                characters_image_path[char_id] = valid_views
                views = {k: v for k, v in views.items() if k not in valid_views}
                logger.info("  Character '%s': %d views provided, generating %d missing",
                            char_id, len(valid_views), len(views))

        # Build enriched character description
        if mode == "quality":
            style_hint = anchor.character_art_style if anchor and anchor.character_art_style else ""
            traits_text = " ".join(key_traits) if key_traits else ""
            full_desc = f"{char_description}. {traits_text}"
            if style_hint:
                full_desc = f"{full_desc}. Character art style: {style_hint}"
        else:
            full_desc = char_description

        refined = refine_gen_prompt(full_desc, media_type="character")
        if char_id not in characters_image_path:
            characters_image_path[char_id] = {}

        # Save to structured character directory: image/char_{name}/
        char_dir = get_character_dir(char_name)

        api_key = _image_api_key()
        # One combined turnaround sheet (front/side/back arranged left-to-right)
        # keeps the three views internally consistent and collapses 3 refs → 1.
        for view_name, view_prompt in views.items():
            target_path = os.path.join(char_dir, f"{view_name}.jpg")
            if file_exists_and_valid(target_path) and not force_regenerate:
                characters_image_path[char_id][view_name] = target_path
                logger.info("    Turnaround sheet already exists, skipping")
                continue

            # `refined` (from character_prompt_refine.txt) already IS a complete
            # turnaround-sheet prompt — front/side/back arranged left-to-right.
            # Do NOT re-append view_prompt: it duplicates the layout text and
            # pushes the prompt past image-01's ~1500-char hard limit (the 2013
            # "prompt length must be less than 1500" error). Fall back to the
            # bare view_prompt only if refinement returned empty.
            multi_view_prompt = refined or view_prompt
            image_url = text_to_image_generate(api_key, multi_view_prompt, size="2048x2048")

            if not image_url:
                reason = get_last_image_error() or "no reason reported by the API"
                logger.error("Turnaround sheet for '%s' failed: %s", char_id, reason)
                return ToolResponse(
                    success=False,
                    error=f"Failed to generate turnaround sheet for character "
                          f"'{char_id}'. Reason: {reason}",
                    message="Image generation API returned empty result."
                )
            os.makedirs(char_dir, exist_ok=True)
            characters_image_path[char_id][view_name] = target_path
            download_image(image_url, save_path=target_path)
        logger.info("  Character '%s': turnaround sheet generated", char_id)

        # ── Generate additional outfit references (outfit change support) ──
        outfits = character.get("outfits") or []
        if mode == "quality" and outfits:
            # Anchor on the base character reference so face/hair/body stay identical.
            base_views = characters_image_path.get(char_id, {})
            base_anchor = base_views.get("turnaround") or next(iter(base_views.values()), None)

            for outfit in outfits:
                if not isinstance(outfit, dict):
                    continue
                outfit_id = outfit.get("id", f"{char_id}_outfit")
                outfit_name = outfit.get("name", outfit_id)
                outfit_desc = outfit.get("description", "")
                outfit_traits = outfit.get("key_visual_traits", [])
                outfit_dir = os.path.join(char_dir, f"outfit_{outfit_id}")
                outfit_image_path.setdefault(char_id, {})[outfit_id] = {}

                outfit_full = (
                    f"{refined} but now wearing {outfit_desc}. "
                    f"Same face, same hairstyle, same body proportions as the base "
                    f"reference. Outfit: {outfit_name}"
                )
                if outfit_traits:
                    outfit_full += f"; distinctive outfit traits: {', '.join(outfit_traits)}"
                outfit_full += "."

                first_outfit_view = None
                for view_name, view_prompt in views.items():
                    out_target = os.path.join(outfit_dir, f"{view_name}.jpg")
                    if file_exists_and_valid(out_target) and not force_regenerate:
                        outfit_image_path[char_id][outfit_id][view_name] = out_target
                        if first_outfit_view is None:
                            first_outfit_view = out_target
                        logger.info("    Outfit '%s' view '%s' already exists, skipping",
                                    outfit_id, view_name)
                        continue

                    # outfit_full already embeds the full turnaround layout via
                    # `refined`; re-appending view_prompt would overflow the 1500
                    # char image-01 limit.
                    out_prompt = outfit_full or view_prompt
                    anchor_src = first_outfit_view or base_anchor
                    if anchor_src and os.path.exists(anchor_src):
                        out_url = image_to_image_generate(
                            api_key, out_prompt, anchor_src, size="2048x2048"
                        )
                    else:
                        out_url = text_to_image_generate(api_key, out_prompt, size="2048x2048")

                    if not out_url:
                        logger.warning("    Outfit '%s' view '%s' generation failed, skipping: %s",
                                       outfit_id, view_name,
                                       get_last_image_error() or "no reason reported")
                        continue
                    os.makedirs(outfit_dir, exist_ok=True)
                    outfit_image_path[char_id][outfit_id][view_name] = out_target
                    download_image(out_url, save_path=out_target)
                    if first_outfit_view is None:
                        first_outfit_view = out_target
                logger.info("  Character '%s' outfit '%s': %d views generated",
                            char_id, outfit_id, len(outfit_image_path[char_id][outfit_id]))

    # ═══════════════════════════════════════════════════════════════
    # Phase 3: Key Element & Scene Reference Generation (quality only)
    # ═══════════════════════════════════════════════════════════════
    element_refs: Dict[str, str] = {}
    scene_refs: Dict[str, str] = {}

    if mode == "quality" and (key_elements or scene_references):
        logger.info("[Phase 3/6] Generating element & scene references...")
        api_key = _image_api_key()

        # Generate key element reference images (only for those not already provided)
        for elem in key_elements:
            elem_id = elem.get("id")
            elem_name = elem.get("name")
            # Pre-generated element image (matched by id or name)
            provided_elem = (_match_ref_images(element_images, elem_id, elem_name)
                             if element_images and not force_regenerate else None)
            if provided_elem and file_exists_and_valid(provided_elem):
                element_refs[elem_id] = provided_elem
                logger.info("  Element '%s' (%s): using pre-generated image, skipped", elem_id, elem_name)
                continue
            if elem_id in element_refs:
                continue
            elem_desc = elem.get("description", "")
            elem_category = elem.get("category", "prop")

            # Check if already exists on disk to avoid duplicate generation
            elem_dir = get_element_dir(elem_name)
            save_path = os.path.join(elem_dir, "reference.jpg")
            if file_exists_and_valid(save_path) and not force_regenerate:
                element_refs[elem_id] = save_path
                logger.info("  Element '%s' (%s): already exists, skipping", elem_id, elem_name)
                continue

            ref_prompt = (
                f"{global_style_hint}A reference image of {elem_name}, a {elem_category}. "
                f"{elem_desc} Isolated on white background, product-shot style, "
                f"detailed textures and materials visible, no people."
            )
            refined_ref = refine_gen_prompt(ref_prompt, media_type="image")
            image_url = text_to_image_generate(api_key, refined_ref, size="2048x2048")
            if image_url:
                os.makedirs(elem_dir, exist_ok=True)
                element_refs[elem_id] = save_path
                download_image(image_url, save_path=save_path)
                logger.info("  Element '%s' (%s): reference generated", elem_id, elem_name)

        # Generate scene reference images (only for those not already provided)
        for scene in scene_references:
            scene_id = scene.get("id")
            scene_name = scene.get("name")
            # Pre-generated scene image (matched by id or name)
            provided_scene = (_match_ref_images(scene_images, scene_id, scene_name)
                              if scene_images and not force_regenerate else None)
            if provided_scene and file_exists_and_valid(provided_scene):
                scene_refs[scene_id] = provided_scene
                logger.info("  Scene '%s' (%s): using pre-generated image, skipped", scene_id, scene_name)
                continue
            if scene_id in scene_refs:
                continue
            scene_desc = scene.get("description", "")

            # Check if already exists on disk to avoid duplicate generation
            scene_dir = get_element_dir(f"{scene_name}_scene")
            save_path = os.path.join(scene_dir, "reference.jpg")
            if file_exists_and_valid(save_path) and not force_regenerate:
                scene_refs[scene_id] = save_path
                logger.info("  Scene '%s' (%s): already exists, skipping", scene_id, scene_name)
                continue

            ref_prompt = (
                f"{global_style_hint}A establishing shot of {scene_name}. "
                f"{scene_desc} Wide angle, no characters, empty scene, "
                f"cinematic composition, rich atmosphere."
            )
            refined_ref = refine_gen_prompt(ref_prompt, media_type="image")
            image_url = text_to_image_generate(api_key, refined_ref, size="2304x1728")
            if image_url:
                os.makedirs(scene_dir, exist_ok=True)
                scene_refs[scene_id] = save_path
                download_image(image_url, save_path=save_path)
                logger.info("  Scene '%s' (%s): reference generated", scene_id, scene_name)

    # ═══════════════════════════════════════════════════════════════
    # Phase 4: Shot-by-Shot Video Generation with Frame2Frame Continuity
    # ═══════════════════════════════════════════════════════════════
    logger.info("[Phase 4/6] Generating video segments (%d shots, mode=%s)...",
                len(shots), mode)
    shots_image_path: Dict[int, str] = {}
    video_segment_list = []
    failed_shot_ids: list = []  # shots that produced no usable clip
    last_frame_path = None  # Carries over from previous shot for frame2frame chain
    prev_cast: set = set()      # onstage cast of the previous shot
    prev_outfit: dict = {}      # wardrobe map of the previous shot

    # ── Scene flow diagram (场景流程图) ─────────────────────────────────────
    # Tile the storyboard's environments into ONE numbered image (1, 2, 3 … =
    # order of appearance) and hand it to the model as its first reference. A
    # single glance conveys the whole spatial sequence, which loose per-shot
    # scene refs never do.
    flow_chart_path = None
    if env_flag("STORY_FLOWCHART", True):
        try:
            from univa.drama.flowchart import compose_flow_chart
            scene_names = {
                r.get("id"): (r.get("name") or r.get("id"))
                for r in (scene_references or []) if isinstance(r, dict)
            }
            order: List[str] = []
            for s in shots:
                sid = s.get("scene_id")
                if sid and sid in scene_refs and sid not in order:
                    order.append(sid)
            entries = [(scene_refs[sid], scene_names.get(sid, sid)) for sid in order]
            if len(entries) >= 2:
                flow_chart_path = compose_flow_chart(
                    entries,
                    os.path.join(get_story_dir(), "scene_flow.jpg"),
                    title="场景流程图（按出场顺序）",
                )
                if flow_chart_path:
                    logger.info("Scene flow chart: %s (%d scenes)",
                                flow_chart_path, len(entries))
        except Exception as e:
            logger.warning("Scene flow chart skipped: %s", e)

    for idx, shot in enumerate(shots):
        shot_id = shot.get("id")
        shot_duration = max(H3_MIN_DURATION,
                            min(int(shot.get("duration", 5) or 5), H3_MAX_DURATION))
        onstage_characters = shot.get("onstage_characters", [])
        onstage_key_elements = shot.get("onstage_key_elements", [])
        scene_id = shot.get("scene_id", "")
        perspective = shot.get("shot_perspective_design", {})
        video_type = shot.get("video_type", "image2video")
        continuity = shot.get("continuity_from_previous", "")
        transition_type = shot.get("transition_type", "cut")
        outfit_map = shot.get("outfit_map", {}) or {}

        # ── Per-shot structured directory ──
        shot_dir = get_shot_dir(shot_id)
        os.makedirs(shot_dir, exist_ok=True)

        logger.info("  Shot %d/%d (id=%d, %ds, type=%s, dir=%s)...",
                    idx + 1, len(shots), shot_id, shot_duration, video_type,
                    os.path.basename(shot_dir))

        # ── Build enriched shot prompt ──
        if mode == "quality" and anchor:
            shot_prompt = build_shot_prompt(shot, anchor, include_style=True)
        else:
            shot_prompt = build_shot_prompt(shot, None, include_style=True)

        # Add key element descriptions to prompt
        if onstage_key_elements:
            elem_descs = []
            for elem_id in onstage_key_elements:
                elem = next((e for e in key_elements if e.get("id") == elem_id), None)
                if elem:
                    elem_descs.append(f"{elem.get('name')}: {elem.get('description', '')[:150]}")
            if elem_descs:
                shot_prompt += " Key elements: " + "; ".join(elem_descs) + "."

        # Add scene reference to prompt
        if scene_id and scene_id in scene_refs:
            shot_prompt += f" Environment reference available for this scene."

        # Add continuity hint
        if continuity:
            shot_prompt += f" CONTINUITY: {continuity}"

        # ── Inject explicit character appearance/clothing constraint ──
        appearance_block = build_character_appearance_block(
            characters, onstage_characters, outfit_map
        )
        if appearance_block:
            shot_prompt += appearance_block

        # Dialogue / SFX must travel inside the video prompt: H3 speaks what it is
        # told, and the separate audio pass is unavailable through the relay. Until
        # now ``audio_description`` was only used by that (skipped) pass, so the
        # storyboard's lines never reached the model and the clips had no speech.
        audio_desc = (shot.get("audio_description") or "").strip()
        if audio_desc:
            shot_prompt += (
                f"\n\nDIALOGUE AND SOUND: {audio_desc}\n"
                f"Speak the quoted lines exactly as written; do not invent extra "
                f"dialogue. No background music."
            )

        # ── Direct video generation via multimodal reference (no keyframe) ──
        vid_api_key = video_gen_config.get("h3_api")

        # ── Reference images (r2va "全能参考") ──
        # H3 lets the prompt designate what each reference image is for, so a
        # single call can carry BOTH the character sheets and the previous shot's
        # last frame — consistency and continuity are no longer a tradeoff.
        # The prompts below reference images as "Image N", so the order here and
        # the numbering must stay in sync.
        ref_images: List[str] = []
        ref_labels: List[str] = []
        _seen = set()

        for char_id in onstage_characters:
            outfit_id = outfit_map.get(char_id)
            if outfit_id and outfit_image_path.get(char_id, {}).get(outfit_id):
                char_views = outfit_image_path[char_id][outfit_id]
            else:
                char_views = characters_image_path.get(char_id, {})
            char_name = next(
                (c.get("name") or c.get("id") for c in characters
                 if c.get("id") == char_id), char_id)
            # Each character contributes ONE turnaround sheet (front/side/back L→R).
            for p in char_views.values():
                if p and file_exists_and_valid(p) and p not in _seen:
                    ref_images.append(p)
                    ref_labels.append(
                        f"character reference sheet for {char_name} "
                        f"(front / side / back views in one sheet)")
                    _seen.add(p)

        for elem_id in onstage_key_elements:
            path = element_refs.get(elem_id)
            if path and file_exists_and_valid(path) and path not in _seen:
                elem_name = next(
                    (e.get("name") or e.get("id") for e in key_elements
                     if e.get("id") == elem_id), elem_id)
                ref_images.append(path)
                ref_labels.append(f"key element reference: {elem_name}")
                _seen.add(path)

        if scene_id in scene_refs and file_exists_and_valid(scene_refs[scene_id]):
            if scene_refs[scene_id] not in _seen:
                ref_images.append(scene_refs[scene_id])
                ref_labels.append(f"environment reference for this scene ({scene_id})")
                _seen.add(scene_refs[scene_id])

        # The scene flow diagram goes first: it is the map of the whole sequence.
        if flow_chart_path:
            ref_images.insert(0, flow_chart_path)
            ref_labels.insert(
                0, "the scene flow diagram — each environment is stamped with 1, 2, 3 … "
                   "in the order the shots visit it")

        # The previous shot's last frame is passed separately as reference image #1.
        # Only when frame continuity is explicitly enabled (it is off by default —
        # shots are independent cuts, and H3 forbids mixing this role with refs).
        continuity_frame = None
        if (_use_shot_continuity() and idx > 0 and last_frame_path
                and os.path.exists(last_frame_path)):
            continuity_frame = last_frame_path

        # H3 accepts at most 9 reference images in total.
        budget = 9 - (1 if continuity_frame else 0)
        if len(ref_images) > budget:
            logger.warning("    Shot %d: trimming %d reference image(s) to fit H3's "
                           "9-image limit", shot_id, len(ref_images) - budget)
            ref_images = ref_images[:budget]
            ref_labels = ref_labels[:budget]

        # Reference videos: the previous shot's clip for motion transfer.
        # Off by default — see _use_reference_video(): the relay rejects data-URI
        # reference videos and an input video is billed at the output rate.
        ref_videos = []
        if _use_reference_video() and idx > 0 and video_segment_list:
            prev_seg = video_segment_list[-1]
            if os.path.exists(prev_seg):
                ref_videos.append(prev_seg)

        logger.info("    Shot %d: %d onstage character(s), %d reference image(s) "
                    "(continuity frame: %s), %d reference video(s)",
                    shot_id, len(onstage_characters),
                    len(ref_images) + (1 if continuity_frame else 0),
                    "yes" if continuity_frame else "no", len(ref_videos))

        # Use incrementing counter for retries in the same shot directory
        existing_vids = sorted([
            f for f in os.listdir(shot_dir)
            if f.endswith('.mp4') and not f.startswith('_')
        ])
        next_num = len(existing_vids) + 1
        save_path = os.path.join(shot_dir, f"{next_num:03d}_shot.mp4")

        # ── Shot construction: pick the strategy per shot ──
        # H3 hard-rejects combining first_frame with reference_image
        # ("reference 图不能和 first_frame/middle_frame/last_frame 一起用，二选一"),
        # so there is no single call that carries both. Instead:
        #   * cast & wardrobe unchanged -> i2va straight from the previous shot's
        #     last frame (measured 1.7% frame drift = a genuinely seamless join);
        #   * cast/wardrobe changed    -> compose an opening keyframe from the
        #     reference sheets first, then i2va from it (18.7% drift, but identity
        #     is re-anchored on the sheets);
        #   * first shot               -> single r2va call with the sheets, which
        #     gives the richest opening frame.
        cast_changed = (
            idx == 0
            or set(onstage_characters) != prev_cast
            or outfit_map != prev_outfit
        )
        keyframe_path = None
        if continuity_frame and cast_changed:
            try:
                kf_prompt = (
                    "This image is the OPENING FRAME of the next shot and must continue "
                    "seamlessly from the supplied final frame of the previous shot: same "
                    "characters, wardrobe, location, camera angle and lighting, with only "
                    "the described change of action.\n\n" + shot_prompt
                )
                kf_refs = [continuity_frame] + ref_images
                kf_url = image_to_image_generate(
                    _image_api_key(), kf_prompt, kf_refs, size=KEYFRAME_SIZE_16_9
                )
                if kf_url:
                    keyframe_path = os.path.join(shot_dir, f"keyframe_{next_num:03d}.jpg")
                    download_image(kf_url, save_path=keyframe_path)
                    logger.info("    Shot %d: cast changed -> opening keyframe composed",
                                shot_id)
                    if sess_log and os.path.exists(keyframe_path):
                        sess_log.log_file_op(
                            "keyframe_created", src="i2i (last frame + reference sheets)",
                            dst=keyframe_path, size=os.path.getsize(keyframe_path),
                            note=f"shot {shot_id}",
                        )
                else:
                    logger.warning("    Shot %d: keyframe generation returned no image (%s)",
                                   shot_id, get_last_image_error() or "no reason reported")
            except Exception as e:
                logger.warning("    Shot %d: keyframe generation failed (%s)", shot_id, e)

        # Refine the shot body first: refinement rewrites prose and would drop a
        # numbered reference legend, so the legend is prepended verbatim after it.
        video_prompt = _refine_video_prompt(shot_prompt, media_type="i2v")
        video_prompt += (
            " Keep the subject in natural, continuous motion throughout the clip; "
            "avoid any prolonged stillness, frozen frames, or static holds."
        )

        # House rules applied to every shot:
        #  * in cut mode each shot is its own camera set-up (no forced continuity);
        #  * no background music — a score per clip can never join across cuts, so
        #    only dialogue and diegetic sound are requested for now;
        #  * dialogue lines come from the storyboard's audio_description.
        _aud_dir = ("AUDIO: on-screen dialogue and natural diegetic sound only. "
                    "Do NOT generate background music, a score, a soundtrack, or any "
                    "non-diegetic music.")
        _cut_dir = ("EDIT: this shot is an independent camera cut. Do NOT continue the "
                    "previous shot's framing or action — compose this shot on its own.")
        _dirs = ([_cut_dir] if not _use_shot_continuity() else []) + [_aud_dir]
        video_prompt = "\n\n".join(_dirs) + "\n\n" + video_prompt

        legend_lines = []
        image_no = 0
        if continuity_frame:
            image_no += 1
            legend_lines.append(
                f"Image {image_no} is the FINAL FRAME of the previous shot. This shot "
                f"MUST open on exactly that frame — same composition, subject position "
                f"and lighting — and continue the action from it."
            )
        for label in ref_labels:
            image_no += 1
            legend_lines.append(
                f"Image {image_no} is a {label}. Use it only for identity, outfit and "
                f"environment; never reproduce the sheet layout or the reference framing."
            )
        r2va_prompt = video_prompt
        if legend_lines:
            r2va_prompt = (
                "REFERENCE IMAGES (in the order supplied):\n"
                + "\n".join(f"- {line}" for line in legend_lines)
                + "\n\nSHOT:\n" + video_prompt
            )

        shot_started = time.time()
        if continuity_frame and not cast_changed:
            shot_strategy = "i2va — chained from previous shot's last frame"
            shot_refs = [f"first_frame: {continuity_frame}"]
            # Exact chain: start the clip on the previous shot's final frame.
            logger.info("    Shot %d: exact chain from previous last frame (i2va)", shot_id)
            return_dict = image_to_video_generate(
                api_key=vid_api_key,
                prompt=video_prompt,
                image=continuity_frame,
                save_path=save_path,
                model=seedance_model,
                duration=shot_duration,
                resolution=_video_resolution(resolution),
                return_last_frame=(mode == "quality"),
                normalize_ratio=False,
            )
        elif keyframe_path:
            shot_strategy = "i2va — animated from a composed opening keyframe"
            shot_refs = [f"first_frame(keyframe): {keyframe_path}"] + list(ref_images)
            # Cast changed: animate the sheet-anchored opening frame.
            return_dict = image_to_video_generate(
                api_key=vid_api_key,
                prompt=video_prompt,
                image=keyframe_path,
                save_path=save_path,
                model=seedance_model,
                duration=shot_duration,
                resolution=_video_resolution(resolution),
                return_last_frame=(mode == "quality"),
                normalize_ratio=False,
            )
        else:
            # First shot (or no chain available): single omni-reference call.
            shot_strategy = "r2va — omni reference (character / prop / scene sheets)"
            shot_refs = list(ref_images)
            return_dict = multimodal_reference_video_generate(
                api_key=vid_api_key,
                prompt=r2va_prompt,
                reference_images=ref_images,
                reference_videos=ref_videos,
                save_path=save_path,
                model=seedance_model,
                duration=shot_duration,
                resolution=_video_resolution(resolution),
                generate_audio=False,
                return_last_frame=(mode == "quality"),
            )

        if return_dict.get("success"):
            video_segment_list.append(return_dict.get("output_path"))
            if _use_shot_continuity():
                # Capture the tail frame so the next shot can start on it.
                new_last_frame = return_dict.get("last_frame_path")
                if new_last_frame and os.path.exists(new_last_frame):
                    last_frame_path = new_last_frame
                    logger.info("    Last frame captured for next shot continuity")
                else:
                    try:
                        lf_path = os.path.join(shot_dir, "lastframe.png")
                        save_last_frame_decord(return_dict.get("output_path"), output_path=lf_path)
                        if os.path.exists(lf_path):
                            last_frame_path = lf_path
                    except Exception as e:
                        logger.warning("    Failed to extract tail frame: %s", e)
            else:
                last_frame_path = None  # cut-driven edit: no frame chaining
        else:
            logger.error("    Shot %d video generation failed: %s", shot_id,
                        return_dict.get('error', 'unknown'))
            failed_shot_ids.append(shot_id)
            # Continue with next shot even if this one failed
            last_frame_path = None

        # ── Per-shot log record ──────────────────────────────────────
        # One MCP call can generate many shots; without this the log showed a
        # single tool-level line and no way to tell which shot used which
        # prompt / references / duration.
        if sess_log:
            _step = int(os.environ.get("UNIVA_CURRENT_STEP", "0") or 0)
            _ok = bool(return_dict.get("success"))
            _out = return_dict.get("output_path", "") if _ok else ""
            sess_log.log_shot(
                step_num=_step,
                shot_id=shot_id,
                duration=shot_duration,
                strategy=shot_strategy,
                prompt=video_prompt,
                references=shot_refs,
                output_path=_out,
                elapsed_s=time.time() - shot_started,
                success=_ok,
                error="" if _ok else str(return_dict.get("error") or ""),
            )
            if _ok and _out and os.path.exists(_out):
                sess_log.log_file_op(
                    "shot_saved", src=f"shot {shot_id} ({shot_strategy.split(' —')[0]})",
                    dst=_out, size=os.path.getsize(_out),
                )

        prev_cast = set(onstage_characters or [])
        prev_outfit = dict(outfit_map or {})

    if not video_segment_list:
        return ToolResponse(
            success=False,
            error="All video segments failed to generate.",
            message="Video generation failed for all shots."
        )

    # ═══════════════════════════════════════════════════════════════
    # Phase 5: Smart Merge → save to final_video/
    # ═══════════════════════════════════════════════════════════════
    logger.info("[Phase 5/6] Merging %d video segments...", len(video_segment_list))
    time_str = datetime.now().strftime("%m%d%H%M%S")
    prompt_name = safe_filename(prompt, 50, "video")
    final_dir = get_final_dir()
    os.makedirs(final_dir, exist_ok=True)
    movie_save_path = os.path.join(final_dir, f"{time_str}_{prompt_name}.mp4")

    if len(video_segment_list) > 1:
        # Fade only *inside* a scene; cut between scenes. Dissolving two
        # unrelated scenes reads as a mistake, a cut reads as intentional.
        pair_count = max(0, min(len(shots), len(video_segment_list)) - 1)
        if _use_shot_continuity():
            transitions = []
            for i in range(1, pair_count + 1):
                same_scene = shots[i].get("scene_id") == shots[i - 1].get("scene_id")
                same_cast = (set(shots[i].get("onstage_characters") or []) ==
                             set(shots[i - 1].get("onstage_characters") or []))
                transitions.append(0.5 if (same_scene and same_cast) else 0.0)
        else:
            # Cut-driven edit: every join is a hard cut, by design.
            transitions = [0.0] * pair_count
        try:
            from univa.utils.video_process import smart_merge_videos
            video_path = smart_merge_videos(
                video_segments=video_segment_list,
                transition_segments=None,
                output_file=movie_save_path,
                crossfade_duration=0.5,
                transitions=transitions,
                target_fps=24,
                color_correct=True,
            )
        except Exception as e:
            logger.warning("Smart merge failed, falling back to concat: %s", e)
            video_path = merge_videos(video_segment_list, output_file=movie_save_path)
    else:
        video_path = merge_videos(video_segment_list, output_file=movie_save_path)

    if sess_log and video_path and os.path.exists(video_path):
        sess_log.log_file_op(
            "merged", src=f"{len(video_segment_list)} shot clip(s)",
            dst=video_path, size=os.path.getsize(video_path),
            note=f"transitions={transitions if len(video_segment_list) > 1 else 'n/a'}",
        )

    # Never report success for a merge that wrote nothing. A prompt containing
    # ":" once produced a truncated 0-byte file (illegal Windows path) while the
    # tool still returned success=True and handed that path to the agent.
    if not video_path or not os.path.exists(video_path) or os.path.getsize(video_path) == 0:
        return ToolResponse(
            success=False,
            message=(
                f"Video merge produced no usable file at {movie_save_path}. "
                f"{len(video_segment_list)} shot clip(s) succeeded and remain under "
                f"story/, but the merged deliverable is missing."
            ),
        )

    # ═══════════════════════════════════════════════════════════════
    # Phase 6: Audio Generation → save to final_video/
    # ═══════════════════════════════════════════════════════════════
    if enable_audio and video_gen_config.get("if_audio", True) and not _h3_relay_active():
        logger.info("[Phase 6/6] Generating audio...")
        audio_descriptions = [
            f"Shot {s.get('id', '?')}: {s.get('audio_description', '')}"
            for s in shots if s.get('audio_description')
        ]
        if audio_descriptions:
            try:
                from univa.utils.H3_api import generate_audio_for_video

                combined = "Generate audio for:\n" + "\n".join(audio_descriptions)
                try:
                    refined = audio_prompt_gen(video_path)
                    final_audio_prompt = f"{combined}\nVisual-based refinement: {refined}"
                except Exception:
                    final_audio_prompt = combined

                time_str = datetime.now().strftime("%m%d%H%M%S")
                audio_save_path = os.path.join(final_dir, f"{time_str}_audio.mp4")
                audio_result = generate_audio_for_video(
                    api_key=video_gen_config.get("h3_api"),
                    prompt=final_audio_prompt,
                    video_path=video_path,
                    save_path=audio_save_path,
                )
                if audio_result.get("success"):
                    final_with_audio = os.path.join(final_dir, f"{time_str}_{prompt_name}_with_audio.mp4")
                    video_path = merge_videos(
                        [video_path, audio_result.get("output_path")],
                        output_file=final_with_audio,
                    )
            except Exception as e:
                logger.warning("Audio generation failed (non-fatal): %s", e)
    else:
        logger.info("[Phase 6/6] Audio skipped.")

    # A partial merge must never be reported as a success: previously a run with
    # 3 of 4 shots failed still returned success=True, so the agent told the user
    # "15-second ad generated" while the file was a single 4-second clip.
    if failed_shot_ids:
        logger.error("[Phase 5/6] %d/%d shots failed: %s",
                     len(failed_shot_ids), len(shots), failed_shot_ids)
        # Rename so a partial merge can never be mistaken for the deliverable.
        partial_path = video_path
        try:
            base, ext = os.path.splitext(video_path)
            partial_path = f"{base}_PARTIAL{ext}"
            if os.path.exists(video_path):
                os.replace(video_path, partial_path)
        except Exception as e:
            logger.warning("Could not mark partial output: %s", e)
        return ToolResponse(
            success=False,
            output_path=partial_path,
            message=(
                f"Only {len(video_segment_list)}/{len(shots)} shots succeeded "
                f"(failed shot ids: {failed_shot_ids}). The file at output_path is "
                f"PARTIAL (marked _PARTIAL) and is NOT the requested video — retry "
                f"the failed shots before delivering."
            ),
        )

    return ToolResponse(
        success=True,
        output_path=video_path,
        message=f"Video generated successfully ({mode} mode, {len(video_segment_list)} shots, {len(characters)} characters).",
    )



@mcp.tool()
async def entity2video(prompt: str, images: Optional[List[str]] = None, resolution: str = "") -> ToolResponse:
    """
    Generates a story-based video from a text prompt and a list of character images by creating a storyboard,
    using the provided images for characters, generating keyframes, creating video segments, and merging them
    into a final video.

    This function is similar to storyvideo_gen but allows users to provide their own character images instead
    of generating them from descriptions. It follows these steps:
    1. Generates a storyboard based on the input prompt
    2. Uses the provided images as character images
    3. For each shot in the storyboard:
       - Generates keyframe images based on shot descriptions and characters
       - Converts keyframes to video segments
    4. Merges all video segments into a final video

    Args:
        prompt (str): A text description of the story or video content to generate.
        images (List[str], optional): A list of file paths to character images that
            should be used in the video. REQUIRED — if not provided, the function
            returns an error telling the caller to generate character images first.

    Returns:
        ToolResponse: A dictionary containing the success status, output video path, and a message.
    """
    if not images:
        return ToolResponse(
            success=False,
            message=(
                "entity2video requires a list of character image file paths. "
                "Generate character reference images first using text2image_generate, "
                "then call entity2video with the saved image paths in the 'images' parameter."
            ),
        )

    model = video_gen_config.get("text_to_video")
    if model != "MiniMax-H3":
        return ToolResponse(
            success=False,
            message="entity2video requires MiniMax-H3."
        )

    folder_name = f"{datetime.now().strftime('%Y%m%d%H%M%S')}_{prompt[:30].replace(' ', '_')}"
    save_dir = get_story_dir()
    os.makedirs(save_dir, exist_ok=True)

    prompt_with_images = f"{prompt}\nsource images path: {str(images)}"
    storyboard = await storyboard_generate(prompt_with_images, gentype="entity2video")

    # Check for storyboard generation failure
    if "error" in storyboard:
        return ToolResponse(
            success=False,
            error=f"Storyboard generation failed: {storyboard.get('error')}",
            message="Failed to generate storyboard."
        )

    # ── Use style from storyboard ──
    style = storyboard.get("style", "")
    global_style_hint = f"Overall visual style: {style}. " if style else ""

    characters = storyboard.get("characters") or []
    characters_image_path = dict()
    for idx, character in enumerate(characters):
        char_id = character.get("id", f"char_{idx+1}")
        character_path = character.get("path") or (images[idx] if idx < len(images) else None)
        if character_path:
            characters_image_path[char_id] = character_path

    shots = storyboard.get("shots") or []
    video_segment_list = []
    failed_shot_ids: list = []
    for idx, shot in enumerate(shots):
        shot_id = shot.get("id")
        setting_description = shot.get("setting_description", "")
        plot_correspondence = shot.get("plot_correspondence", "")
        static_shot_description = shot.get("static_shot_description", "")
        onstage_characters = shot.get("onstage_characters") or []
        shot_duration = max(H3_MIN_DURATION,
                            min(int(shot.get("duration", 5) or 5), H3_MAX_DURATION))

        shot_perspective_design = shot.get("shot_perspective_design") or {}
        distance = shot_perspective_design.get("distance", "")
        angle = shot_perspective_design.get("angle", "")
        lens = shot_perspective_design.get("lens", "")

        # ── Enhanced prompt with style and character context ──
        onstage_names = ", ".join(onstage_characters) if onstage_characters else ""
        narrative_hint = f"Characters: {onstage_names}. " if onstage_names else ""
        shot_prompt = (
            f"{global_style_hint}"
            f"Setting: {setting_description}. "
            f"Plot: {plot_correspondence}. "
            f"{narrative_hint}"
            f"Composition: {static_shot_description}. "
            f"Camera: {distance} shot{f', {angle} angle' if angle else ''}{f', {lens} lens' if lens else ''}. "
            f"Duration: {shot_duration} seconds."
        )

        # Reference images: the on-stage characters' provided images.
        ref_images = [
            characters_image_path[char_id]
            for char_id in onstage_characters
            if char_id in characters_image_path and file_exists_and_valid(characters_image_path[char_id])
        ]

        # Reference videos: the previous shot's segment for continuity.
        # Off by default — see _use_reference_video().
        ref_videos = []
        if _use_reference_video() and idx > 0 and video_segment_list:
            prev_seg = video_segment_list[-1]
            if os.path.exists(prev_seg):
                ref_videos.append(prev_seg)

        api_key = video_gen_config.get("h3_api")
        time_str = datetime.now().strftime("%m%d%H%M%S")
        save_path = f"{save_dir}/{time_str}_{shot_id}.mp4"

        video_prompt = _refine_video_prompt(shot_prompt, media_type="i2v")
        video_prompt += (
            " Keep the subject in natural, continuous motion throughout the clip; "
            "avoid any prolonged stillness, frozen frames, or static holds."
        )

        return_dict = multimodal_reference_video_generate(
            api_key=api_key,
            prompt=video_prompt,
            reference_images=ref_images,
            reference_videos=ref_videos,
            save_path=save_path,
            duration=shot_duration,
            resolution=_video_resolution(resolution),
        )

        if return_dict.get("success"):
            video_segment_list.append(return_dict.get("output_path"))
        else:
            failed_shot_ids.append(shot_id)
            logger.warning("Shot %d video generation failed: %s", shot_id,
                           return_dict.get('error', 'unknown'))

    if not video_segment_list:
        return ToolResponse(
            success=False,
            error="All video segments failed to generate.",
            message="Video generation failed for all shots."
        )

    time_str = datetime.now().strftime("%m%d%H%M%S")
    prompt_name = safe_filename(prompt, 50, "video")
    movie_save_path = f"{save_dir}/{time_str}_{prompt_name}.mp4"
    video_path = merge_videos(video_segment_list, output_file=movie_save_path)

    if not video_path or not os.path.exists(video_path) or os.path.getsize(video_path) == 0:
        return ToolResponse(
            success=False,
            message=(
                f"Video merge produced no usable file at {movie_save_path}. "
                f"{len(video_segment_list)} shot clip(s) succeeded and remain under "
                f"story/, but the merged deliverable is missing."
            ),
        )

    if failed_shot_ids:
        return ToolResponse(
            success=False,
            output_path=video_path,
            message=(
                f"Only {len(video_segment_list)}/{len(shots)} shots succeeded "
                f"(failed shot ids: {failed_shot_ids}). The file at output_path is "
                f"PARTIAL and is NOT the requested video."
            ),
        )

    return ToolResponse(
        success=True,
        output_path=video_path,
        message="Video generated successfully."
    )




@mcp.tool()
async def image2video_gen(prompt: str, image_path: Optional[str] = None, resolution: str = "") -> str:
    """
    Generates a short video (approx. 5 seconds) using a text prompt and an input image as a visual reference.
    This tool is useful for creating videos that maintain visual consistency with a provided image while incorporating new elements described in the prompt.

    Args:
        prompt (str): The prompt to generate the video.
        image_path (str): Input image path for use as video content reference, supporting common formats (.jpg/.png/.bmp, etc.).

    Returns:
        dict: A dictionary containing the success status, output video path, and a message.
              - 'success' (bool): True if the video was generated successfully, False otherwise.
              - 'output_path' (str, optional): The path to the generated video if successful.
              - 'message' (str, optional): A success message.
              - 'error' (str, optional): An error message if the generation failed.
    """
    if not image_path:
        return ToolResponse(
            success=False,
            message="image2video_gen requires an image_path. Provide a valid image file path.",
        )
    model = video_gen_config.get("image_to_video")

    if model == "MiniMax-H3":
        api_key = video_gen_config.get("h3_api")
        folder_name = f"{datetime.now().strftime('%Y%m%d%H%M%S')}_{safe_filename(prompt, 30, 'video')}"
        save_dir = get_story_dir()
        os.makedirs(save_dir, exist_ok=True)
        _time = datetime.now().strftime("%m%d%H%M%S")
        save_path = os.path.join(save_dir, f"{_time}.mp4")
        return_dict = image_to_video_generate(api_key, _refine_video_prompt(prompt, media_type="i2v"), image_path, save_path=save_path,
                                              resolution=_video_resolution(resolution))
        if return_dict.get("success"):
            if return_dict['success']:
                output_video_path = return_dict.get("output_path")
        else:
            return ToolResponse(
                success=False,
                message="Video generation failed at image_to_video_generate step.",
            )
        return ToolResponse(
            success=True,
            output_path=output_video_path,
            message="Video generated successfully."
        )


@mcp.tool()
async def video_extension(prompt: str, video_path: Optional[str] = None, resolution: str = "") -> Dict:
    """
    Extends an existing video by generating new content based on a text prompt and the last frame of the input video.
    If segment_id is provided, it updates the corresponding segment in the server timeline.
    Otherwise, it generates a video without adding it to the timeline.

    Args:
        prompt (str): The prompt to generate the video.
        video_path (str): Input video path for use as video content reference, supporting common formats (.mp4/.avi, etc.).

    Returns:
        dict: A dictionary containing the success status, output video path, and a message.
              - 'success' (bool): True if the video was extended successfully, False otherwise.
              - 'output_path' (str, optional): The path to the extended video if successful.
              - 'message' (str, optional): A success message.
              - 'error' (str, optional): An error message if the extension failed.
    """
    if not video_path:
        return ToolResponse(
            success=False,
            message="video_extension requires a video_path. Provide a valid video file path.",
        )
    time_ = datetime.now().strftime("%m%d%H%M%S")
    last_frame_save_path = os.path.join(get_story_dir(), f"{time_}_last_frame.png")
    # Extract the actual last frame from the input video BEFORE calling image2video
    try:
        saved = save_last_frame_decord(video_path, last_frame_save_path)
        if not saved or not os.path.exists(last_frame_save_path):
            return ToolResponse(
                success=False,
                message=f"Failed to extract last frame from video: {video_path}"
            )
    except Exception as e:
        logger.error(f"Last-frame extraction failed: {e}")
        return ToolResponse(
            success=False,
            message=f"Failed to extract last frame from video: {str(e)}"
        )
    extend_result = await image2video_gen(prompt, last_frame_save_path, resolution=resolution)
    if extend_result.success:
        new_segment_path = extend_result.output_path
        # Merge original video + new segment into one continuous video
        save_dir = os.path.dirname(new_segment_path)
        merged_save_path = os.path.join(save_dir, f"{time_}_extended.mp4")
        merged_path = merge_videos([video_path, new_segment_path], output_file=merged_save_path)
        if merged_path:
            return ToolResponse(
                success=True,
                output_path=merged_path,
                message="Video extended and merged successfully."
            )
        else:
            # Merge failed, fall back to returning just the new segment
            return ToolResponse(
                success=True,
                output_path=new_segment_path,
                message="Video extension generated but merge failed, returning new segment only."
            )

    else:
        return ToolResponse(
            success=False,
            message="Video extension failed at image2video generation step.",
        )


@mcp.tool()
async def frame2frame_video_gen(prompt: str, first_frame_path: Optional[str] = None, last_frame_path: Optional[str] = None,
                                resolution: str = "") -> str:
    """
    Generates a short video (approx. 5 seconds) that transitions between a specified first frame and a last frame, guided by a text prompt.
    This tool is effective for creating dynamic action sequences or smooth transitions between two distinct visual states.

    Args:
        prompt (str): The prompt to generate the video.
        first_frame_path (str): The path to the first frame.
        last_frame_path (str): The path to the last frame.
        save_path (str): The path to save the generated video. Suggest numbering each video when naming them.

    Returns:
        dict: A dictionary containing the success status and a message.
              - 'success' (bool): True if the video was generated successfully, False otherwise.
              - 'message' (str, optional): A success message.
              - 'error' (str, optional): An error message if the generation failed.
    """
    if not first_frame_path or not last_frame_path:
        return ToolResponse(
            success=False,
            message="frame2frame_video_gen requires both first_frame_path and last_frame_path.",
        )
    model = video_gen_config.get("frame_to_frame_video")

    if model == "MiniMax-H3":
        api_key = video_gen_config.get("h3_api")
        folder_name = f"{datetime.now().strftime('%Y%m%d%H%M%S')}_{safe_filename(prompt, 30, 'video')}"
        save_dir = get_story_dir()
        os.makedirs(save_dir, exist_ok=True)
        _time = datetime.now().strftime("%m%d%H%M%S")
        save_path = os.path.join(save_dir, f"{_time}.mp4")
        images=[first_frame_path, last_frame_path]
        return_dict = frame_to_frame_video_seedance(api_key, _refine_video_prompt(prompt, media_type="fl2v"), images, save_path=save_path,
                                                    resolution=_video_resolution(resolution))
        if return_dict.get("success"):
            if return_dict['success']:
                output_video_path = return_dict.get("output_path")
        else:
            return ToolResponse(
                success=False,
                message="Video generation failed at frame_to_frame_video_seedance step.",
            )
        return ToolResponse(
            success=True,
            output_path=output_video_path,
            message="Video generated successfully."
        )


@mcp.tool()
async def merge2videos(video_paths: Optional[list[str]] = None):
    """
    Merges multiple video files into a single video file.

    Args:
        video_paths (list[str]): A list of paths to the video files to merge, or a folder path containing videos.

    Returns:
        dict: A dictionary containing the success status and a message.
              - 'success' (bool): True if the video was generated successfully, False otherwise.
              - 'output_path' (str): The path to the merged video.
              - 'message' (str): A success message.
    """
    if not video_paths:
        return ToolResponse(
            success=False,
            message="merge2videos requires a list of video file paths.",
        )
    save_dir = get_final_dir()
    os.makedirs(save_dir, exist_ok=True)
    _time = datetime.now().strftime("%m%d%H%M%S")
    save_path = os.path.join(save_dir, f"{_time}_merged.mp4")
    video_path = merge_videos(video_paths, output_file=save_path)

    return ToolResponse(
        success=True,
        output_path=video_path,
        message="Videos merged successfully."
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")
