import os
import re
import requests
from decord import VideoReader, cpu
import base64
import cv2
from typing import List, Optional, Tuple, Union, Dict
import json
import numpy as np
try:
    from utils.text_process import extract_dict
except ImportError:  # imported as univa.utils.query_llm (agent process)
    from .text_process import extract_dict


from univa.config.config import config

_PROMPT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "prompts")

llm_config = config.get('mcp_config', {}).get('llm', {})


def _encode_image_to_base64(image_path: str) -> str:
    """
    encode image file to base64 data URI
    """
    try:
        ext = os.path.splitext(image_path)[1].lower()
        mime_types = {
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".png": "image/png",
            ".gif": "image/gif",
            ".webp": "image/webp",
        }
        mime_type = mime_types.get(ext)
        if not mime_type:
            raise ValueError(f"not support: {ext}")

        with open(image_path, "rb") as image_file:
            encoded_string = base64.b64encode(image_file.read()).decode("utf-8")
        return f"data:{mime_type};base64,{encoded_string}"
    except FileNotFoundError:
        raise FileNotFoundError(f"image file not found: {image_path}")
    except Exception as e:
        raise RuntimeError(f"encode image failed {image_path}: {e}")

def _extract_and_encode_video_frames(
    video_path: str, 
    frames_to_extract: int = 10,
    target_resolution: Optional[Union[Tuple[int, int], int]] = None,
    maintain_aspect_ratio: bool = True
) -> List[str]:
    """    
    use decord for video processing for better performance
    
    Args:
        video_path: video path
        frames_to_extract: number of frames to extract
        target_resolution: target resolution for each frame
            - None: keep original resolution
            - (width, height): specify width and height
            - int: specify the length of the shorter side, keep aspect ratio
        maintain_aspect_ratio: whether to maintain aspect ratio when target_resolution is (width, height)
    
    Returns:
        List of base64 encoded frames
    """
    try:
        vr = VideoReader(video_path, ctx=cpu(0))
        total_frames = len(vr)
        if total_frames <= 0:
            raise ValueError("Video has no frames")
        
        num_frames = min(frames_to_extract, total_frames)
        base64_frames = []
        
        if num_frames == 1:
            indices = [0]
        else:
            indices = np.linspace(0, total_frames - 1, num_frames, dtype=int).tolist()
        
        frames = vr.get_batch(indices).asnumpy()
        
        for frame in frames:
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            
            if target_resolution is not None:
                frame_bgr = _resize_frame(frame_bgr, target_resolution, maintain_aspect_ratio)
            
            _, buffer = cv2.imencode(".jpg", frame_bgr)
            encoded_string = base64.b64encode(buffer).decode("utf-8")
            base64_frames.append(f"data:image/jpeg;base64,{encoded_string}")
        
        return base64_frames
        
    except Exception as e:
        raise RuntimeError(f"process video failed {video_path}: {e}")


def _resize_frame(
    frame: np.ndarray, 
    target_resolution: Union[Tuple[int, int], int], 
    maintain_aspect_ratio: bool = True
) -> np.ndarray:
    """
    resize frame to target resolution
    """
    if isinstance(target_resolution, int):
        h, w = frame.shape[:2]
        if w < h:
            new_w = target_resolution
            new_h = int(h * target_resolution / w)
        else:
            new_h = target_resolution
            new_w = int(w * target_resolution / h)
        return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
    
    elif isinstance(target_resolution, tuple):
        target_w, target_h = target_resolution
        
        if not maintain_aspect_ratio:
            return cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
        else:
            h, w = frame.shape[:2]
            
            scale = min(target_w / w, target_h / h)
            new_w = int(w * scale)
            new_h = int(h * scale)
            
            resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
            
            result = np.zeros((target_h, target_w, 3), dtype=np.uint8)
            
            y_offset = (target_h - new_h) // 2
            x_offset = (target_w - new_w) // 2
            
            result[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
            
            return result


def prepare_multimodal_messages_openai_format(
    prompt_text: str,
    image_paths: Optional[List[str]] = None,
    video_paths: Optional[List[str]] = None,
    video_frames_to_extract: int = 10,
    existing_messages: Optional[List[Dict]] = None,
) -> List[Dict]:
    messages = list(existing_messages) if existing_messages else []
    
    content_parts = []

    content_parts.append({"type": "text", "text": prompt_text})

    if image_paths:
        for path in image_paths:
            base64_image = _encode_image_to_base64(path)
            content_parts.append({
                "type": "image_url",
                "image_url": {"url": base64_image}
            })

    if video_paths:
        for path in video_paths:
            base64_frames = _extract_and_encode_video_frames(path, video_frames_to_extract, (360, 420))
            for frame_data in base64_frames:
                content_parts.append({
                    "type": "image_url",
                    "image_url": {"url": frame_data}
                })

    messages.append({
        "role": "user",
        "content": content_parts
    })

    return messages



def query_openrouter(
    api_key: str,
    model: str,
    messages: list[dict],
    max_tokens: int = 1024,
    temperature: float = 0.7,
    base_url: str = "https://openrouter.ai/api/v1"
) -> dict:
    url = f"{base_url}/chat/completions"
    
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
        "HTTP-Referer": "https://your-app-url.com",
        "X-Title": "Your App Name"
    }
    
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature
    }
    
    try:
        resp = requests.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        
        data = resp.json()
        
        if "choices" in data and len(data["choices"]) > 0:
            return {
                "content": data["choices"][0]["message"]["content"],
                "response": data,
                "usage": data.get("usage", {}),
                "model": data.get("model", model)
            }
        else:
            raise ValueError("Invalid response format from OpenRouter")
            
    except requests.exceptions.RequestException as e:
        if hasattr(e, 'response') and e.response is not None:
            error_detail = e.response.text
            try:
                error_data = json.loads(error_detail)
                raise Exception(f"OpenRouter error: {error_data}")
            except json.JSONDecodeError:
                raise Exception(f"HTTP error: {e.response.status_code}, {error_detail}")
        raise
    except Exception as e:
        raise Exception(f"Error occurred during OpenRouter call: {str(e)}")

def query_gemini(
    api_key: str,
    model: str,
    messages: list[dict],
    max_tokens: int = 1024,
    base_url: str = "https://generativelanguage.googleapis.com/v1beta"
) -> dict:
    url = f"{base_url}/models/{model}:generateContent"
    headers = {
        "Content-Type": "application/json",
        "X-goog-api-key": api_key
    }

    contents = []
    for message in messages:
        parts = []
        if isinstance(message["content"], str):
            parts.append({"text": message["content"]})
        elif isinstance(message["content"], list):
            for content in message["content"]:
                if content["type"] == "text":
                    parts.append({"text": content["text"]})
                elif content["type"] == "image":
                    parts.append({
                        "inline_data": {
                            "mime_type": content["source"]["media_type"],
                            "data": content["source"]["data"]
                        }
                    })
                elif content["type"] == "image_url":
                    data_uri = content["image_url"]["url"]
                    if data_uri.startswith("data:"):
                        mime_type_and_data = data_uri[5:]
                        if "," in mime_type_and_data:
                            mime_type, data = mime_type_and_data.split(",", 1)
                            if ";base64" in mime_type:
                                mime_type = mime_type.replace(";base64", "")
                            parts.append({
                                "inline_data": {
                                    "mime_type": mime_type,
                                    "data": data
                                }
                            })
        
        contents.append({"parts": parts})

    payload = {
        "contents": contents,
        "generationConfig": {
            "maxOutputTokens": max_tokens
        }
    }

    resp = requests.post(url, headers=headers, json=payload)
    resp.raise_for_status()
    res = resp.json()
    res = res['candidates'][0]['content']['parts'][0]['text']
    return res

def prepare_video_messages(
    video_path: str,
    text_prompt: str,
    fps: float = 1.0
) -> List[Dict]:
    try:
        vr = VideoReader(video_path)
        frame_indices = range(0, len(vr), int(vr.get_avg_fps() / fps))
        frames = vr.get_batch(frame_indices).asnumpy()

        content = []
        for frame in frames:
            _, buffer = cv2.imencode('.jpg', frame)
            frame_b64 = base64.b64encode(buffer).decode('utf-8')
            
            content.append({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/jpeg",
                    "data": frame_b64
                }
            })

        content.append({
            "type": "text",
            "text": text_prompt
        })

        return [{
            "role": "user",
            "content": content
        }]

    except Exception as e:
        raise ValueError(f"error: {str(e)}")

def query_claude(
    api_key: str,
    model: str,
    messages: list[dict],
    max_tokens: int = 1024,
    endpoint_id: str = None,
    base_url: str = "https://api.anthropic.com"
) -> dict:
    # url = f"{base_url}/{endpoint_id}/claude/anthropic/v1/messages"
    # url = f"{base_url}/v1/chat/completions"
    url = f"{base_url}/v1/messages"
    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "Content-Type": "application/json"
    }
    payload = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": messages
    }

    resp = requests.post(url, headers=headers, json=payload)
    resp.raise_for_status()
    return resp.json()


def _image_url_to_anthropic(url: str) -> dict:
    """Convert an OpenAI-style image reference into an Anthropic image block.

    Handles both ``data:...;base64,...`` data URIs (used for local files /
    extracted video frames) and plain ``http(s)`` URLs.
    """
    if url.startswith("data:"):
        header, data = url.split(",", 1)
        media_type = header[5:].split(";")[0]  # strip "data:" then drop ";base64"
        return {
            "type": "image",
            "source": {"type": "base64", "media_type": media_type, "data": data},
        }
    return {"type": "image", "source": {"type": "url", "url": url}}


def _content_part_to_anthropic(part) -> dict:
    """Convert a single OpenAI-style content part into an Anthropic content block."""
    if isinstance(part, str):
        return {"type": "text", "text": part}
    if not isinstance(part, dict):
        return {"type": "text", "text": str(part)}

    t = part.get("type")
    if t == "text":
        return {"type": "text", "text": part.get("text", "")}
    if t == "image":
        return part  # already Anthropic format
    if t == "image_url":
        return _image_url_to_anthropic((part.get("image_url") or {}).get("url", ""))
    # Unknown block types are flattened to text so nothing is silently dropped.
    return {"type": "text", "text": json.dumps(part, ensure_ascii=False)}


def _to_anthropic_messages(messages: list[dict]) -> list[dict]:
    """Convert OpenAI-style messages into Anthropic Messages API format.

    ``content`` may be a plain string or a list of parts (text / image_url /
    image).  Roles are passed through unchanged (``system`` is not used by any
    current caller; mapped to ``user`` defensively since Anthropic disallows it
    inside ``messages``).
    """
    out = []
    for msg in messages or []:
        role = msg.get("role", "user")
        if role == "system":
            role = "user"
        content = msg.get("content", "")
        if isinstance(content, str):
            blocks = [{"type": "text", "text": content}]
        elif isinstance(content, list):
            blocks = [_content_part_to_anthropic(p) for p in content]
        else:
            blocks = [{"type": "text", "text": str(content)}]
        out.append({"role": role, "content": blocks})
    return out


def query_minimax(
    api_key: str,
    model: str = "MiniMax-M3",
    messages: list[dict] = None,
    max_completion_tokens: int = 1024,
    temperature: float = 1.0,
    system: str = None,
    base_url: str = "https://api.minimaxi.com/v1",
) -> dict:
    """Call the MiniMax text model through its OpenAI-compatible endpoint.

    MiniMax exposes an OpenAI-compatible Chat Completions API at
    ``/v1/chat/completions`` (base_url ``https://api.minimaxi.com/v1``).
    The OpenAI-style ``messages`` produced by
    ``prepare_multimodal_messages_openai_format`` are sent as-is;
    ``max_completion_tokens`` maps to OpenAI ``max_tokens``.
    """
    url = f"{base_url}/chat/completions"

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    payload_messages = list(messages) if messages else []
    if system:
        payload_messages = [{"role": "system", "content": system}] + payload_messages

    payload = {
        "model": model,
        "messages": payload_messages,
    }
    if max_completion_tokens is not None:
        payload["max_tokens"] = max_completion_tokens
    if temperature is not None:
        payload["temperature"] = temperature

    try:
        resp = requests.post(url, headers=headers, json=payload)
        resp.raise_for_status()

        data = resp.json()

        # Concatenate text content across all choices.
        content = ""
        for choice in data.get("choices", []):
            message = choice.get("message") or {}
            c = message.get("content")
            if isinstance(c, str):
                content += c
            elif isinstance(c, list):
                for part in c:
                    if isinstance(part, dict) and part.get("type") == "text":
                        content += part.get("text", "")
        return {
            "content": content,
            "response": data,
            "usage": data.get("usage", {}),
            "model": data.get("model", model),
        }

    except requests.exceptions.RequestException as e:
        if hasattr(e, 'response') and e.response is not None:
            error_detail = e.response.text
            try:
                error_data = json.loads(error_detail)
                raise Exception(f"MiniMax error: {error_data}")
            except json.JSONDecodeError:
                raise Exception(f"HTTP error: {e.response.status_code}, {error_detail}")
        raise
    except Exception as e:
        raise Exception(f"Error occurred during MiniMax call: {str(e)}")


# ---------------------------------------------------------------------------
# DeepSeek (V4.1 Flash)
# ---------------------------------------------------------------------------

DEFAULT_DEEPSEEK_MODEL = "deepseek-flash"
DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com"

# Reasoning is ON by default on the DeepSeek V4 family and its tokens are
# billed against the SAME ``max_tokens`` budget as the final answer.  A request
# whose budget is eaten by reasoning comes back HTTP 200 with an EMPTY
# ``content`` field, so short calls must not be given a small budget.
_THINKING_MIN_TOKENS = 1024


def _deepseek_chat_url(base_url: str) -> str:
    """Build the OpenAI-compatible chat-completions URL for DeepSeek.

    Both documented spellings of the base URL are accepted
    (``https://api.deepseek.com`` and ``https://api.deepseek.com/v1``).
    """
    base = (base_url or DEFAULT_DEEPSEEK_BASE_URL).rstrip("/")
    if base.endswith("/v1"):
        base = base[: -len("/v1")]
    return f"{base}/chat/completions"


def _deepseek_post(url: str, headers: dict, payload: dict, model: str) -> dict:
    """POST one payload to DeepSeek and normalise the response."""
    try:
        resp = requests.post(url, headers=headers, json=payload)
        resp.raise_for_status()
    except requests.exceptions.RequestException as e:
        if hasattr(e, "response") and e.response is not None:
            error_detail = e.response.text
            try:
                error_data = json.loads(error_detail)
                raise Exception(f"DeepSeek error: {error_data}")
            except json.JSONDecodeError:
                raise Exception(f"HTTP error: {e.response.status_code}, {error_detail}")
        raise
    except Exception as e:
        raise Exception(f"Error occurred during DeepSeek call: {str(e)}")

    data = resp.json()

    content = ""
    reasoning = ""
    finish_reason = None
    for choice in data.get("choices", []):
        message = choice.get("message") or {}
        c = message.get("content")
        if isinstance(c, str):
            content += c
        elif isinstance(c, list):
            for part in c:
                if isinstance(part, dict) and part.get("type") == "text":
                    content += part.get("text", "")
        reasoning += message.get("reasoning_content") or ""
        finish_reason = finish_reason or choice.get("finish_reason")

    return {
        "content": content,
        "reasoning_content": reasoning,
        "finish_reason": finish_reason,
        "response": data,
        "usage": data.get("usage", {}),
        "model": data.get("model", model),
    }


def query_deepseek(
    api_key: str,
    model: str = DEFAULT_DEEPSEEK_MODEL,
    messages: list[dict] = None,
    max_completion_tokens: int = 8192,
    temperature: float = 1.0,
    thinking: Optional[str] = None,
    system: str = None,
    base_url: str = DEFAULT_DEEPSEEK_BASE_URL,
) -> dict:
    """Call a DeepSeek model through its OpenAI-compatible endpoint.

    ``thinking`` controls the V4 reasoning mode: ``"disabled"`` turns it off,
    ``None``/``""`` leaves the server default (on).  Disabling it is the right
    call for short classification/extraction prompts — it cuts latency and
    cost and avoids the empty-content failure mode described above.

    If a response comes back with no content AND no reasoning (the documented
    truncated-thinking bug), the call is retried once with thinking disabled.
    """
    url = _deepseek_chat_url(base_url)
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    payload_messages = list(messages) if messages else []
    if system:
        payload_messages = [{"role": "system", "content": system}] + payload_messages

    def _build(thinking_mode: Optional[str]) -> dict:
        payload = {"model": model, "messages": payload_messages}
        if max_completion_tokens is not None:
            budget = max_completion_tokens
            if thinking_mode != "disabled" and budget < _THINKING_MIN_TOKENS:
                budget = _THINKING_MIN_TOKENS
            payload["max_tokens"] = budget
        if temperature is not None:
            payload["temperature"] = temperature
        if thinking_mode:
            # NB: the value must be {"type": "disabled"} — a bare ``false`` 400s.
            payload["thinking"] = {"type": thinking_mode}
        return payload

    result = _deepseek_post(url, headers, _build(thinking), model)

    # Known V4 failure mode: the whole token budget is spent on reasoning, so
    # the answer is empty.  Retry once with thinking explicitly off.
    if not result["content"].strip() and thinking != "disabled":
        result = _deepseek_post(url, headers, _build("disabled"), model)

    return result


def _resolve_llm_settings(llm_cfg: Optional[dict] = None) -> dict:
    """Read the active LLM provider settings from the mcp ``llm`` config block."""
    cfg = llm_cfg if llm_cfg is not None else llm_config
    provider = (cfg.get("provider") or "deepseek").lower()
    return {
        "provider": provider,
        "model": cfg.get("model"),
        "thinking": cfg.get("thinking"),
        "deepseek_api_key": cfg.get("deepseek_api_key"),
        "deepseek_base_url": cfg.get("deepseek_base_url") or DEFAULT_DEEPSEEK_BASE_URL,
        "minimax_api_key": cfg.get("minimax_api_key"),
        "minimax_model": cfg.get("minimax_model") or "MiniMax-M3",
    }


def query_llm_chat(
    messages: list[dict],
    max_completion_tokens: int = 8192,
    temperature: float = 1.0,
    thinking: Optional[str] = None,
    llm_cfg: Optional[dict] = None,
) -> dict:
    """Provider-agnostic chat entry point used by every internal LLM call.

    Dispatches to DeepSeek (default) or MiniMax based on ``llm.provider`` in
    ``config/mcp_tools_config/config.yaml`` / ``.env``.
    """
    settings = _resolve_llm_settings(llm_cfg)

    if settings["provider"] == "deepseek":
        result = query_deepseek(
            api_key=settings["deepseek_api_key"],
            model=settings["model"] or DEFAULT_DEEPSEEK_MODEL,
            messages=messages,
            max_completion_tokens=max_completion_tokens,
            temperature=temperature,
            thinking=settings["thinking"] if thinking is None else thinking,
            base_url=settings["deepseek_base_url"],
        )
    else:
        result = query_minimax(
            api_key=settings["minimax_api_key"],
            model=settings["model"] or settings["minimax_model"],
            messages=messages,
            max_completion_tokens=max_completion_tokens,
            temperature=temperature,
        )

    # Full input/output of every internal LLM round-trip (prompt refinement,
    # storyboard, quality gate, drama planning …). Without this the log showed
    # only agent-level records and the actual prompts were invisible.
    try:
        try:
            from univa.utils.session_logger import get_or_open_session_logger
        except ImportError:
            from .session_logger import get_or_open_session_logger
        _logger = get_or_open_session_logger()
        if _logger:
            _logger.log_llm_io(
                stage=_stage_name(),
                messages=messages,
                response=(result or {}).get("content", ""),
                model=settings.get("model") or settings.get("minimax_model") or "",
            )
    except Exception:
        pass

    return result


def _stage_name() -> str:
    """Best-effort caller label for the LLM log (e.g. 'plan_episode_detail')."""
    skip = {
        "_stage_name", "query_llm_chat", "_chat_json",
        "query_deepseek", "query_minimax", "query_openai",
    }
    try:
        import inspect
        frame = inspect.currentframe()
        for _ in range(6):  # walk past the query helpers
            frame = frame.f_back if frame else None
            if frame is None:
                break
            name = frame.f_code.co_name
            if name not in skip and not name.startswith("<"):
                return name
    except Exception:
        pass
    return "chat"


def query_openai(
    api_key: str,
    model: str = "MiniMax-M3",
    messages: list[dict] = None,
    max_completion_tokens: int = 1024,
    temperature: float = 1.0,
    base_url: str = None,
) -> dict:
    """Deprecated alias for :func:`query_minimax`.

    Kept so any legacy import site still routes to MiniMax instead of the
    removed Volcano Ark (doubao) endpoint.
    """
    return query_minimax(
        api_key=api_key,
        model=model,
        messages=messages,
        max_completion_tokens=max_completion_tokens,
        temperature=temperature,
    )



def refine_gen_prompt(prompt: str, media_type: str = "image") -> str:
    prompt_file = {
        "image": "generation/keyframe_refine.txt",
        "video": "generation/t2v_refine_prompt.txt",
        "character": "generation/character_prompt_refine.txt",
        "i2v": "generation/i2v_refine_prompt.txt",
        "fl2v": "generation/fl2v_refine_prompt.txt",
    }.get(media_type, "generation/keyframe_refine.txt")

    with open(os.path.join(_PROMPT_DIR, prompt_file), "r", encoding="utf-8") as f:
        ins_prompt = f.read()

    text = f"{ins_prompt}\n\n{prompt}"
    message = prepare_multimodal_messages_openai_format(text)
    response = query_llm_chat(
                        messages=message,
                        max_completion_tokens=8192
                    )
    return_content = response.get("content", "")

    # H3 视频类提示词（t2v/i2v/fl2v）直接输出最终提示词文本（对齐说明 + 三个核心字段），
    # 无需 JSON 包裹；图像类（image/character）仍输出 {"prompt": "..."}。
    if media_type in ("video", "i2v", "fl2v"):
        return _strip_code_fences(return_content)

    context_json = extract_dict(return_content)
    refined_prompt = context_json.get("prompt", "")

    return refined_prompt


def _strip_code_fences(s: str) -> str:
    """去掉 LLM 可能包裹输出的 markdown 代码围栏与首尾空白。"""
    s = (s or "").strip()
    m = re.search(r"```(?:text|txt)?\s*\n(.*?)\n?```", s, re.DOTALL)
    if m:
        return m.group(1).strip()
    return s


def audio_prompt_gen(video_path: str) -> str:
    with open(os.path.join(_PROMPT_DIR, "generation/audio_prompt.txt"), "r", encoding="utf-8") as f:
        ins_prompt = f.read()
    
    message = prepare_multimodal_messages_openai_format(ins_prompt, video_paths=[video_path], video_frames_to_extract=64)
    response = query_llm_chat(
        messages=message,
        max_completion_tokens=8192
    )

    content = response.get("content")
    context_json = extract_dict(content)
    audio_prompt = context_json.get("description", "")

    return audio_prompt


def speech_prompt_gen(video_path: str) -> str:
    """Generate speech content for video narration/dubbing based on video content."""
    with open(os.path.join(_PROMPT_DIR, "generation/speech_prompt.txt"), "r", encoding="utf-8") as f:
        ins_prompt = f.read()
    
    message = prepare_multimodal_messages_openai_format(ins_prompt, video_paths=[video_path], video_frames_to_extract=64)
    response = query_llm_chat(
        messages=message,
        max_completion_tokens=8192
    )

    content = response.get("content")
    context_json = extract_dict(content)
    speech_text = context_json.get("speech_text", "")

    return speech_text


def multimodal_query(prompt: str, image_path: str=None , video_path: str=None, video_frames_to_extract: int=256):
    multimodal_messages = prepare_multimodal_messages_openai_format(
                            prompt_text=prompt,
                            image_paths=[image_path] if image_path else None,
                            video_paths=[video_path] if video_path else None,
                            video_frames_to_extract=video_frames_to_extract if video_path else None,
                        )

    # Both the video and image paths send the same OpenAI-style multimodal
    # payload, so a single call covers them.
    response = query_llm_chat(
                    messages=multimodal_messages,
                    max_completion_tokens=8192
                )

    content = response["content"]

    return content

    
