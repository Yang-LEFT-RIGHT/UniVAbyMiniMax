import time
import logging
import os
import base64
from datetime import datetime

from typing import Optional

import requests
from volcenginesdkarkruntime import Ark

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger()

client = Ark(
    base_url="https://ark.cn-beijing.volces.com/api/v3",
    api_key="placeholder",  # Never used — _get_client() recreates on first call.
)


# Track the currently-active API key so we only recreate the client
# when the key actually changes (avoid unnecessary connections).
_current_api_key: str = ""


def _model_supports_sequential(model: str) -> bool:
    """Pro models (doubao-seedream-*-pro-*) do NOT support the
    ``sequential_image_generation`` / ``sequential_image_generation_options``
    parameters.  Passing them causes a 400 error."""
    return "pro" not in model.lower()


def _get_client(api_key: str) -> Ark:
    """Return an Ark client authenticated with *api_key*.

    Reuses the global client when the key hasn't changed; creates a new one
    otherwise.  This is necessary because the Ark SDK reads ``api_key`` from
    the constructor — there is no per-call override.
    """
    global _current_api_key, client
    if _current_api_key != api_key:
        client = Ark(
            base_url="https://ark.cn-beijing.volces.com/api/v3",
            api_key=api_key,
        )
        _current_api_key = api_key
    return client


# ============================================================
#  Seedance 2.0 Model Variants
#  From PDF: doubao-seedance-2-0-260128 (Pro),
#            doubao-seedance-2-0-fast-260128 (Fast),
#            doubao-seedance-2-0-mini-260615 (Mini)
# ============================================================
SEEDANCE_MODELS = {
    "pro": "doubao-seedance-2-0-260128",
    "fast": "doubao-seedance-2-0-fast-260128",
    "mini": "doubao-seedance-2-0-mini-260615",
}


def get_seedance_model(quality_preset: str = "balanced") -> str:
    """Map a quality preset to the appropriate Seedance 2.0 model ID.

    Args:
        quality_preset: One of 'draft', 'balanced', 'cinematic'.

    Returns:
        Model ID string for use with content_generation.tasks.create.
    """
    return {
        "draft": SEEDANCE_MODELS["mini"],
        "balanced": SEEDANCE_MODELS["fast"],
        "cinematic": SEEDANCE_MODELS["pro"],
    }.get(quality_preset, SEEDANCE_MODELS["fast"])


#唯一需要传入的参数为prompt，其余相关设置如分辨率等需要在此处修改
def text_to_image_generate(api_key: str,
                            prompt: str,
                            model: str = "doubao-seedream-5-0-pro-260628",
                            size: str = "2K",
                            output_format: str = "jpeg",
                            watermark: bool = False,
                            **kwargs) -> dict:

    try:
        begin = time.time()
        response = _get_client(api_key).images.generate(
            model=model,
            prompt=prompt,
            size=size,
            output_format=output_format,
            response_format="url",
            watermark=watermark
        )
        end = time.time()
        logger.info(f"Task completed in {end - begin:.2f} seconds.")
        
        if response.data and len(response.data) > 0:
            image_url = response.data[0].url
            logger.info(f"Generated image URL: {image_url}")
            return image_url
        else:
            return None
            
    except Exception as e:
        error_str = str(e)
        if "ModelNotOpen" in error_str:
            logger.error(
                "Model not activated! Please activate '%s' in Ark Console: "
                "https://console.volcengine.com/ark",
                model
            )
        else:
            logger.error(f"Error in text_to_image_generate: {e}")
        return None

#
def image_to_image_generate(api_key: str,
                            prompt: str,
                            image,
                            model: str = "doubao-seedream-5-0-pro-260628",
                            size: str = "2K",
                            output_format: str = "jpeg",
                            watermark: bool = False,
                            sequential_image_generation: Optional[str] = None,
                            **kwargs) -> dict:

    processed_images = []

    try:
        if isinstance(image, list):
            for img in image:
                if isinstance(img, str) and (img.startswith("http://") or img.startswith("https://")):
                    processed_images.append(img)
                elif os.path.exists(img):
                    with open(img, "rb") as f:
                        img_bytes = f.read()
                    b64 = base64.b64encode(img_bytes).decode("utf-8")
                    ext = os.path.splitext(img)[1].lower().lstrip(".")
                    if ext in ("jpg", "jpeg"):
                        ext = "jpeg"
                    elif ext not in ("png", "webp", "bmp", "tiff", "gif", "heic", "heif"):
                        ext = "png"
                    processed_images.append(f"data:image/{ext};base64,{b64}")
                else:
                    logger.warning(f"Invalid image path or URL, skipping: {img}")
        else:
            if isinstance(image, str) and (image.startswith("http://") or image.startswith("https://")):
                processed_images.append(image)
            elif os.path.exists(image):
                with open(image, "rb") as f:
                    img_bytes = f.read()
                b64 = base64.b64encode(img_bytes).decode("utf-8")
                ext = os.path.splitext(image)[1].lower().lstrip(".")
                if ext in ("jpg", "jpeg"):
                    ext = "jpeg"
                elif ext not in ("png", "webp", "bmp", "tiff", "gif", "heic", "heif"):
                    ext = "png"
                processed_images.append(f"data:image/{ext};base64,{b64}")
            else:
                logger.warning(f"Invalid image path or URL, skipping: {image}")

        params = {
            "model": model,
            "prompt": prompt,
            "image": processed_images,
            "size": size,
            "output_format": output_format,
            "response_format": "url",
            "watermark": watermark,
        }
        # sequential_image_generation is NOT supported by Pro models.
        # Only include it when the caller explicitly requests it AND the
        # model actually supports it.
        if sequential_image_generation is not None and _model_supports_sequential(model):
            params["sequential_image_generation"] = sequential_image_generation

        begin = time.time()
        response = _get_client(api_key).images.generate(**params)
        end = time.time()
        logger.info(f"Task completed in {end - begin:.2f} seconds.")

        if response.data and len(response.data) > 0:
            output_url = response.data[0].url
            logger.info(f"Generated image URL: {output_url}")
            return output_url
        else:
            return None

    except Exception as e:
        logger.error(f"Error in image_to_image_generate: {e}")
        return None

def text_to_video_generate(api_key: str,
                           prompt: str,
                           save_path: str,
                           model: str = "doubao-seedance-2-0-260128",
                           ratio: str = "16:9",
                           duration: int = 5,
                           generate_audio: bool = True,
                           watermark: bool = False,
                           resolution: str = "1080p",
                           return_last_frame: bool = False,
                           ) -> dict:

    try:
        content = [{"type": "text", "text": prompt}]

        begin = time.time()
        create_result = _get_client(api_key).content_generation.tasks.create(
            model=model,
            content=content,
            ratio=ratio,
            duration=duration,
            generate_audio=generate_audio,
            watermark=watermark,
            resolution=resolution,
            return_last_frame=return_last_frame,
        )
        task_id = create_result.id
        logger.info(f"Task submitted successfully. Request ID: {task_id}")

        while True:
            get_result = _get_client(api_key).content_generation.tasks.get(task_id=task_id)
            status = get_result.status
            if status == "succeeded":
                end = time.time()
                logger.info(f"Task completed in {end - begin:.2f} seconds.")

                video_url = get_result.content.video_url

                resp = requests.get(video_url, stream=True)
                resp.raise_for_status()
                with open(save_path, "wb") as f:
                    for chunk in resp.iter_content(8192):
                        f.write(chunk)

                result = {
                    'success': True,
                    'output_path': save_path,
                    'message': "Video generated successfully.",
                }

                # Download last frame if requested and available
                if return_last_frame:
                    try:
                        last_frame_url = getattr(get_result.content, 'last_frame_url', None)
                        if last_frame_url:
                            last_frame_path = os.path.splitext(save_path)[0] + "_lastframe.png"
                            resp_lf = requests.get(last_frame_url, stream=True)
                            resp_lf.raise_for_status()
                            with open(last_frame_path, "wb") as f:
                                for chunk in resp_lf.iter_content(8192):
                                    f.write(chunk)
                            result['last_frame_path'] = last_frame_path
                            logger.info(f"Last frame saved to {last_frame_path}")
                    except Exception as e:
                        logger.warning(f"Failed to download last frame: {e}")

                return result

            elif status == "failed":
                error_msg = get_result.error.message
                logger.error(f"Task failed: {error_msg}")
                return {
                    'success': False,
                    'error': error_msg
                }
            else:
                logger.info(f"Task still processing. Status: {status}")
                time.sleep(30)

    except Exception as e:
        logger.error(f"Error in text_to_video_generate: {e}")
        return {'success': False, 'error': str(e)}


# 这个函数调用seedance2，支持音频生成和尾帧返回。
# generate_audio: 设为True可直接生成有声视频（Seedance 2.0原生能力，无需后处理）
# return_last_frame: 设为True可获取生成视频的尾帧图，用于下一段视频的帧间连续性
# image: 支持单个图片路径/URL，也支持列表（Seedance 2.0 多模态模式，最多 9 张参考图）。
def image_to_video_generate(api_key: str,
                            prompt: str,
                            image,
                            model: str = "doubao-seedance-2-0-260128",
                            ratio: str = "16:9",
                            duration: int = 5,
                            generate_audio: bool = False,
                            watermark: bool = False,
                            resolution: str = "1080p",
                            return_last_frame: bool = False,
                            save_path: str = None) -> dict:

    try:
        # Normalize to a list of reference images (multimodal reference mode).
        if image is None:
            image_list = []
        elif isinstance(image, (list, tuple)):
            image_list = list(image)
        else:
            image_list = [image]

        content = [{"type": "text", "text": prompt}]
        for img in image_list:
            if not img:
                continue
            if isinstance(img, str) and (img.startswith(("http://", "https://")) or img.startswith("asset://")):
                image_url = img
            elif os.path.exists(img):
                with open(img, "rb") as f:
                    img_bytes = f.read()
                b64 = base64.b64encode(img_bytes).decode("utf-8")
                ext = os.path.splitext(img)[1].lower()
                mime = "jpeg" if ext in [".jpg", ".jpeg"] else ext.strip(".")
                image_url = f"data:image/{mime};base64,{b64}"
            else:
                logger.warning(f"Invalid image path or URL, skipping: {img}")
                continue
            content.append({
                "type": "image_url",
                "image_url": {"url": image_url},
                "role": "reference_image"
            })

        begin = time.time()
        create_result = _get_client(api_key).content_generation.tasks.create(
            model=model,
            content=content,
            ratio=ratio,
            duration=duration,
            generate_audio=generate_audio,
            watermark=watermark,
            resolution=resolution,
            return_last_frame=return_last_frame,
        )
        task_id = create_result.id
        logger.info(f"Task submitted successfully. Request ID: {task_id}")

        while True:
            get_result = _get_client(api_key).content_generation.tasks.get(task_id=task_id)
            status = get_result.status
            if status == "succeeded":
                end = time.time()
                logger.info(f"Task completed in {end - begin:.2f} seconds.")

                video_url=get_result.content.video_url

                if not save_path:
                    time_ft = datetime.now().strftime("%m%d%H%M%S")
                    url_name = video_url.split("/")[-1]
                    save_path = f"{time_ft}_{url_name}"

                resp = requests.get(video_url, stream=True)
                resp.raise_for_status()
                with open(save_path, "wb") as f:
                    for chunk in resp.iter_content(8192):
                        f.write(chunk)

                result = {
                    'success': True,
                    'output_path': save_path,
                    'message': "Video generated successfully.",
                }

                # Download last frame if requested and available
                if return_last_frame:
                    try:
                        last_frame_url = getattr(get_result.content, 'last_frame_url', None)
                        if last_frame_url:
                            last_frame_path = os.path.splitext(save_path)[0] + "_lastframe.png"
                            resp_lf = requests.get(last_frame_url, stream=True)
                            resp_lf.raise_for_status()
                            with open(last_frame_path, "wb") as f:
                                for chunk in resp_lf.iter_content(8192):
                                    f.write(chunk)
                            result['last_frame_path'] = last_frame_path
                            logger.info(f"Last frame saved to {last_frame_path}")
                    except Exception as e:
                        logger.warning(f"Failed to download last frame: {e}")

                return result

            elif status == "failed":
                error_msg=get_result.error.message
                logger.error(f"Task failed: {error_msg}")
                return {'success': False, 'error': error_msg}
            else:
                logger.info(f"Task still processing. Status: {status}")
                time.sleep(30)

    except Exception as e:
        logger.error(f"Error in image_to_video_generate: {e}")
        return {'success': False, 'error': str(e)}

def seedance_video_extension(
    api_key: str,
    prompt: str,
    video_urls: list,
    save_path: str = None,
    model: str = "doubao-seedance-2-0-260128",
    ratio: str = "16:9",
    duration: int = 15,
    generate_audio: bool = False,
    watermark: bool = False,
    return_last_frame: bool = False,
) -> dict:
    """Chain up to 3 videos using Seedance 2.0's 延长视频 (video extension) capability.

    From PDF (pages 26-35): Seedance 2.0 can extend video forward or backward,
    or connect up to 3 video segments into one continuous video with smooth
    transitions between them.

    Args:
        api_key: Volcano Engine Ark API key.
        prompt: Description of how the videos should be connected.
        video_urls: List of 2-3 video file paths or URLs to chain together.
        save_path: Where to save the resulting video.
        model: Seedance 2.0 model ID.
        ratio: Output aspect ratio.
        duration: Total desired duration in seconds (max 15).
        generate_audio: Whether to generate audio for the connected video.
        watermark: Whether to add watermark.
        return_last_frame: Whether to download and return the last frame.

    Returns:
        dict with success, output_path, and optionally last_frame_path.
    """
    if len(video_urls) < 2 or len(video_urls) > 3:
        return {
            'success': False,
            'error': f'seedance_video_extension requires 2-3 videos, got {len(video_urls)}'
        }

    try:
        content = [{"type": "text", "text": prompt}]

        for v in video_urls:
            video_ref = _prepare_video_for_api(v)
            content.append({
                "type": "video_url",
                "video_url": {"url": video_ref},
                "role": "reference_video",
            })

        logger.info("Submitting Seedance 2.0 video extension task...")
        create_result = _get_client(api_key).content_generation.tasks.create(
            model=model,
            content=content,
            ratio=ratio,
            duration=duration,
            generate_audio=generate_audio,
            watermark=watermark,
            return_last_frame=return_last_frame,
        )
        task_id = create_result.id
        logger.info(f"Task submitted. ID: {task_id}")

        begin = time.time()
        while True:
            get_result = _get_client(api_key).content_generation.tasks.get(task_id=task_id)
            status = get_result.status
            if status == "succeeded":
                end = time.time()
                logger.info(f"Task succeeded in {end - begin:.2f} seconds.")

                video_url = get_result.content.video_url
                if not video_url:
                    return {"success": False, "error": "No video URL found in result."}

                time_ft = datetime.now().strftime("%m%d%H%M%S")
                url_name = video_url.split("/")[-1].split("?")[0]
                output_filename = save_path if save_path else f"{time_ft}_{url_name}"

                out_dir = os.path.dirname(output_filename)
                if out_dir:
                    os.makedirs(out_dir, exist_ok=True)

                resp = requests.get(video_url, stream=True)
                resp.raise_for_status()
                with open(output_filename, "wb") as f:
                    for chunk in resp.iter_content(8192):
                        f.write(chunk)

                result = {
                    "success": True,
                    "output_path": output_filename,
                    "message": "Videos extended successfully.",
                }

                if return_last_frame:
                    try:
                        last_frame_url = getattr(get_result.content, 'last_frame_url', None)
                        if last_frame_url:
                            lf_path = os.path.splitext(output_filename)[0] + "_lastframe.png"
                            resp_lf = requests.get(last_frame_url, stream=True)
                            resp_lf.raise_for_status()
                            with open(lf_path, "wb") as f:
                                for chunk in resp_lf.iter_content(8192):
                                    f.write(chunk)
                            result['last_frame_path'] = lf_path
                    except Exception as e:
                        logger.warning(f"Failed to download last frame: {e}")

                return result

            elif status == "failed":
                error_msg = get_result.error if hasattr(get_result, "error") else "Unknown failure"
                logger.error(f"Task failed: {error_msg}")
                return {"success": False, "error": f"Task failed: {error_msg}"}
            else:
                logger.info(f"Status: {status}, retrying in 30s...")
                time.sleep(30)

    except Exception as e:
        logger.error(f"Video extension error: {e}")
        return {"success": False, "error": str(e)}


def frame_to_frame_video_seedance(api_key: str,
                                    prompt: str,
                                    images: list,
                                    save_path: str = None,
                                    model: str = "doubao-seedance-2-0-260128",
                                    duration: int = 5,
                                    ratio: str = "16:9",
                                    generate_audio: bool = False,
                                    watermark: bool = False,
                                    return_last_frame: bool = False,
                                    reference_images: Optional[list] = None,
):


    def prepare_image(image_src):
        if isinstance(image_src, str) and image_src.startswith(("http://", "https://")):
            return image_src
        with open(image_src, "rb") as f:
            img_bytes = f.read()

        ext = os.path.splitext(image_src)[1].lower().lstrip(".")
        if ext not in ("jpg", "jpeg", "png", "webp", "bmp", "tiff", "gif", "heic", "heif"):
            ext = "jpeg"
        b64 = base64.b64encode(img_bytes).decode("utf-8")
        return f"data:image/{ext};base64,{b64}"

    # Multimodal reference mode: every image is passed as a "reference_image".
    # The first frame / last frame are NOT sent via dedicated roles; instead we
    # describe them in the prompt text by their image index (图片1 = first frame,
    # 图片2 = last frame, char/element refs start at 图片3).
    ordered_refs = [images[0], images[-1]] + [r for r in (reference_images or []) if r]

    frame_hint = "首帧为图片1，尾帧定格为图片2。"
    content = [{"type": "text", "text": f"{prompt} {frame_hint}"}]
    for ref in ordered_refs:
        try:
            ref_url = prepare_image(ref)
        except Exception as e:
            logger.warning(f"Skipping invalid reference image {ref}: {e}")
            continue
        content.append({
            "type": "image_url",
            "image_url": {"url": ref_url},
            "role": "reference_image",
        })

    logger.info("Submitting Seedance 2.0 frame-to-frame task...")
    try:
        create_result = _get_client(api_key).content_generation.tasks.create(
            model=model,
            content=content,
            generate_audio=generate_audio,
            ratio=ratio,
            duration=duration,
            watermark=watermark,
            return_last_frame=return_last_frame,
        )
        task_id = create_result.id
        logger.info(f"Task submitted. ID: {task_id}")
    except Exception as e:
        logger.error(f"Task creation failed: {e}")
        return {"success": False, "error": str(e)}


    begin = time.time()
    while True:
        try:
            get_result = _get_client(api_key).content_generation.tasks.get(task_id=task_id)
            status = get_result.status
            if status == "succeeded":
                end = time.time()
                logger.info(f"Task succeeded in {end - begin:.2f} seconds.")

                video_url = get_result.content.video_url
                if not video_url:
                    return {"success": False, "error": "No video URL found in result."}

                time_ft = datetime.now().strftime("%m%d%H%M%S")
                url_name = video_url.split("/")[-1].split("?")[0]
                output_filename = save_path if save_path else f"{time_ft}_{url_name}"
                resp = requests.get(video_url, stream=True)
                resp.raise_for_status()
                with open(output_filename, "wb") as f:
                    for chunk in resp.iter_content(8192):
                        f.write(chunk)
                logger.info(f"Video saved to {output_filename}")

                result = {
                    "success": True,
                    "output_path": output_filename,
                    "message": f"{prompt} success generate video",
                }

                # Download last frame if requested
                if return_last_frame:
                    try:
                        last_frame_url = getattr(get_result.content, 'last_frame_url', None)
                        if last_frame_url:
                            lf_path = os.path.splitext(output_filename)[0] + "_lastframe.png"
                            resp_lf = requests.get(last_frame_url, stream=True)
                            resp_lf.raise_for_status()
                            with open(lf_path, "wb") as f:
                                for chunk in resp_lf.iter_content(8192):
                                    f.write(chunk)
                            result['last_frame_path'] = lf_path
                            logger.info(f"Last frame saved to {lf_path}")
                    except Exception as e:
                        logger.warning(f"Failed to download last frame: {e}")

                return result
            elif status == "failed":
                error_msg = get_result.error if hasattr(get_result, "error") else "Unknown failure"
                logger.error(f"Task failed: {error_msg}")
                return {"success": False, "error": f"Task failed: {error_msg}"}
            else:
                logger.info(f"Status: {status}, retrying in 30s...")
                time.sleep(30)
        except Exception as e:
            logger.error(f"Polling error: {e}")
            return {"success": False, "error": str(e)}

#def audio_gen():
#火山引擎内没有根据视频的音频生成，要做替换

def _prepare_video_for_api(video_src: str) -> str:
    """Prepare a video source (local file or URL) for Volcano Engine API consumption.

    Returns a data URI for local files, or the original URL for HTTP/asset URLs.
    """
    if video_src.startswith(("http://", "https://")) or video_src.startswith("asset://"):
        return video_src

    if os.path.exists(video_src):
        with open(video_src, "rb") as f:
            video_bytes = f.read()
        ext = os.path.splitext(video_src)[1].lower().lstrip(".")
        if ext not in ("mp4", "mov", "avi", "mkv", "webm"):
            ext = "mp4"
        b64 = base64.b64encode(video_bytes).decode("utf-8")
        return f"data:video/{ext};base64,{b64}"

    raise FileNotFoundError(f"Video source not found or not a valid URL: {video_src}")


def _prepare_image_for_api(image_src: str) -> str:
    """Prepare an image source (local file or URL) for Volcano Engine API consumption."""
    if image_src.startswith(("http://", "https://")) or image_src.startswith("asset://"):
        return image_src

    if os.path.exists(image_src):
        with open(image_src, "rb") as f:
            img_bytes = f.read()
        ext = os.path.splitext(image_src)[1].lower().lstrip(".")
        if ext in ("jpg", "jpeg"):
            ext = "jpeg"
        elif ext not in ("png", "webp", "bmp", "tiff", "gif", "heic", "heif"):
            ext = "png"
        b64 = base64.b64encode(img_bytes).decode("utf-8")
        return f"data:image/{ext};base64,{b64}"

    raise FileNotFoundError(f"Image source not found or not a valid URL: {image_src}")


def seedance_video_editing(
    api_key: str,
    prompt: str,
    video_url: str,
    aspect_ratio: str = "16:9",
    save_path: str = None,
    model: str = "doubao-seedance-2-0-260128",
    duration: int = 5,
    generate_audio: bool = False,
    watermark: bool = False,
    reference_images: list = None,
    **kwargs
):


    try:
        video_url = _prepare_video_for_api(video_url)
    except FileNotFoundError as e:
        return {"success": False, "error": str(e)}

    content = [
        {"type": "text", "text": prompt},
        {
            "type": "video_url",
            "video_url": {"url": video_url},
            "role": "reference_video",
        },
    ]


    if reference_images:
        for img_url in reference_images:

            if not (img_url.startswith(("http://", "https://")) or img_url.startswith("asset://")):
                logger.warning(f"Ignoring invalid image URL: {img_url}")
                continue
            content.append({
                "type": "image_url",
                "image_url": {"url": img_url},
                "role": "reference_image",
            })


    logger.info("Submitting Seedance 2.0 video editing task...")
    try:
        create_result = _get_client(api_key).content_generation.tasks.create(
            model=model,
            content=content,
            generate_audio=generate_audio,
            ratio=aspect_ratio,
            duration=duration,
            watermark=watermark,
        )
        task_id = create_result.id
        logger.info(f"Task submitted. ID: {task_id}")
    except Exception as e:
        logger.error(f"Task creation failed: {e}")
        return {"success": False, "error": str(e)}

    begin = time.time()
    while True:
        try:
            get_result = _get_client(api_key).content_generation.tasks.get(task_id=task_id)
            status = get_result.status
            if status == "succeeded":
                end = time.time()
                logger.info(f"Task succeeded in {end - begin:.2f} seconds.")

                video_url_out = get_result.content.video_url
                if not video_url_out:
                    return {"success": False, "error": "No video URL found in result."}

                time_ft = datetime.now().strftime("%m%d%H%M%S")

                url_name = video_url_out.split("/")[-1].split("?")[0]
                output_filename = save_path if save_path else f"results/{time_ft}_{url_name}"


                out_dir = os.path.dirname(output_filename)
                if out_dir:
                    os.makedirs(out_dir, exist_ok=True)
                else:
                    os.makedirs("results", exist_ok=True)
                    output_filename = os.path.join("results", output_filename)


                resp = requests.get(video_url_out, stream=True)
                resp.raise_for_status()
                with open(output_filename, "wb") as f:
                    for chunk in resp.iter_content(8192):
                        f.write(chunk)

                logger.info(f"Video saved to {output_filename}")
                return {
                    "success": True,
                    "output_path": output_filename,
                    "message": f"{prompt} success generate video",
                }
            elif status == "failed":
                error_msg = get_result.error if hasattr(get_result, "error") else "Unknown failure"
                logger.error(f"Task failed: {error_msg}")
                return {"success": False, "error": f"Task failed: {error_msg}"}
            else:
                logger.info(f"Status: {status}, retrying in 10s...")
                time.sleep(10)
        except Exception as e:
            logger.error(f"Polling error: {e}")
            return {"success": False, "error": str(e)}

#def speech_gen():
#火山引擎的语音合成api格式差太多，人物对话这些最好均使用seedance 2.0直接生成

import os
import base64
import logging
from typing import List, Optional, Union, Dict, Any
from volcenginesdkarkruntime import Ark
from volcenginesdkarkruntime.types.images.images import SequentialImageGenerationOptions

logger = logging.getLogger(__name__)


def seedream5_sequential_edit(
    api_key: str,
    prompt: str,
    images: List[str],
    max_images: int,
    size: str = "2K",
    output_format: str = "jpeg",
    watermark: bool = False,
    response_format: str = "url",
    model="doubao-seedream-5-0-pro-260628",
    sequential_image_generation="auto",
) -> Dict[str, Any]:
    """Generate a sequence of images with consistent style.

    NOTE: Pro models (doubao-seedream-*-pro-*) do NOT support sequential
    image generation.  This function requires a standard (non-Pro) model.
    """
    if not _model_supports_sequential(model):
        return {
            "success": False,
            "error": (
                f"Sequential image generation is not supported by the Pro model "
                f"('{model}').  Use a standard model (doubao-seedream-5-0-*) "
                f"for sequential editing, or use text2image_generate / "
                f"image2image_generate for single-image generation."
            ),
        }

    processed_images = []
    for img in images:
        if not img:
            continue
        if isinstance(img, str) and (img.startswith("http://") or img.startswith("https://")):
            processed_images.append(img)
        elif os.path.exists(img):
            with open(img, "rb") as f:
                img_bytes = f.read()
            b64 = base64.b64encode(img_bytes).decode("utf-8")
            ext = os.path.splitext(img)[1].lower().lstrip(".")
            if ext in ("jpg", "jpeg"):
                ext = "jpeg"
            elif ext not in ("png", "webp", "bmp", "tiff", "gif", "heic", "heif"):
                ext = "png"
            processed_images.append(f"data:image/{ext};base64,{b64}")
        else:
            logger.warning(f"Invalid image path or URL, skipping: {img}")

    if not processed_images:
        return {"success": False, "error": "No valid reference images provided."}


    try:
        resp = _get_client(api_key).images.generate(
            model=model,
            prompt=prompt,
            image=processed_images,
            size=size,
            sequential_image_generation=sequential_image_generation,
            sequential_image_generation_options=SequentialImageGenerationOptions(
                max_images=max_images
            ),
            output_format=output_format,
            response_format=response_format,
            watermark=watermark,
        )
    except Exception as e:
        logger.error(f"Seedream 5.0 generation failed: {e}")
        return {"success": False, "error": str(e)}

    urls = [img.url for img in resp.data if img.url]
    if not urls:
        return {"success": False, "error": "No image URLs returned."}

    logger.info(f"Generated {len(urls)} images.")
    return {
        "success": True,
        "output_urls": urls,
        "message": f"Generated {len(urls)} images successfully.",
    }

# 这个函数暂时未用到
def seedream5_edit(
    api_key: str,
    prompt: str,
    images: Union[str, List[str]],
    size: str = "1024*1024",
    enable_base64_output: bool = False, 
    enable_sync_mode: bool = False,
    save_path: str = None
) -> Dict[str, Any]:


    if isinstance(images, str):
        images = [images]

    processed = []
    for img in images:
        if not img:
            continue
        if img.startswith(("http://", "https://")):
            processed.append(img)
        elif os.path.exists(img):
            with open(img, "rb") as f:
                img_bytes = f.read()
            b64 = base64.b64encode(img_bytes).decode("utf-8")
            ext = os.path.splitext(img)[1].lower().lstrip(".")
            if ext in ("jpg", "jpeg"):
                ext = "jpeg"
            elif ext not in ("png", "webp", "bmp", "tiff", "gif", "heic", "heif"):
                ext = "png"  # 默认
            processed.append(f"data:image/{ext};base64,{b64}")
        else:
            logger.warning(f"Ignoring invalid image: {img}")

    if not processed:
        return {"success": False, "error": "No valid images provided."}

    
    try:
        resp = _get_client(api_key).images.generate(
            model="doubao-seedream-5-0-pro-260628",
            prompt=prompt,
            image=processed if len(processed) > 1 else processed[0],
            size=size,
            output_format="png",
            response_format="url",
            watermark=False,
        )
    except Exception as e:
        logger.error(f"Seedream 5.0 edit failed: {e}")
        return {"success": False, "error": str(e)}

    if not resp or not resp.data:
        return {"success": False, "error": "No data returned from API."}

    output_url = resp.data[0].url
    return {
        "success": True,
        "output_path": output_url,
        "message": "Image editing completed successfully."
    }


# ============================================================
#  Volcano Engine TTS (Text-to-Speech)
#  Uses Ark SDK's audio.speech endpoint (OpenAI-compatible TTS)
# ============================================================
def volcano_tts_generate(
    api_key: str,
    text: str,
    model: str = "volcano-tts",
    voice: str = "zh_female_qingxin",
    speed: float = 1.0,
    volume: float = 1.0,
    pitch: int = 0,
    save_path: str = None,
    response_format: str = "mp3",
) -> dict:
    """Generate speech from text using Volcano Engine TTS via Ark SDK.

    Args:
        api_key: Volcano Engine Ark API key
        text: Text to convert to speech
        model: TTS model ID
        voice: Voice ID (e.g. 'zh_female_qingxin', 'zh_male_qingxin')
        speed: Speech speed (0.5-2.0)
        volume: Volume multiplier (0.1-3.0)
        pitch: Pitch adjustment (-12 to 12)
        save_path: Path to save the generated audio file
        response_format: Output audio format (mp3, wav, pcm, etc.)

    Returns:
        dict: {'success': bool, 'output_path': str, 'message': str}
    """
    import time as _time
    from datetime import datetime as _datetime

    try:
        begin = _time.time()

        resp = _get_client(api_key).audio.speech.create(
            model=model,
            input=text,
            voice=voice,
            speed=speed,
            response_format=response_format,
        )

        end = _time.time()
        logger.info(f"TTS task completed in {end - begin:.2f} seconds.")

        if not save_path:
            time_ft = _datetime.now().strftime("%m%d%H%M%S")
            save_path = f"{time_ft}_tts_output.{response_format}"

        out_dir = os.path.dirname(save_path) or "."
        os.makedirs(out_dir, exist_ok=True)

        # Ark SDK returns audio bytes via resp.content (stream)
        audio_bytes = resp.content if hasattr(resp, "content") else resp.read()
        with open(save_path, "wb") as f:
            f.write(audio_bytes)

        logger.info(f"TTS audio saved to {save_path}")
        return {
            "success": True,
            "output_path": save_path,
            "message": f"TTS generated successfully, saved to {save_path}",
        }

    except Exception as e:
        logger.error(f"Volcano TTS generation failed: {e}")
        return {"success": False, "error": str(e)}


# ============================================================
#  Audio generation for existing videos
#  Since Volcano Engine has no direct mmaudio-v2 equivalent,
#  the recommended approach is to use Seedance 2.0's built-in
#  generate_audio=True during video generation (text_to_video,
#  image_to_video). For standalone audio-from-video needs,
#  this function returns a clear error pointing to the
#  recommended workflow.
# ============================================================
def generate_audio_for_video(
    api_key: str,
    prompt: str,
    video_path: str,
    save_path: str = None,
) -> dict:
    """Generate audio for an existing video.

    NOTE: Volcano Engine does not provide a standalone video-to-audio API
    equivalent to mmaudio-v2. The recommended approach is to:
    1. Use Seedance 2.0's generate_audio=True during initial video generation
    2. Or re-generate the video with audio using seedance_video_editing
       with generate_audio=True

    This function uses seedance_video_editing with generate_audio=True
    as a workaround, which will re-process the video and add audio.
    """
    logger.warning(
        "generate_audio_for_video: Volcano Engine has no direct mmaudio-v2 equivalent. "
        "Falling back to seedance_video_editing with generate_audio=True."
    )

    return seedance_video_editing(
        api_key=api_key,
        prompt=prompt,
        video_url=video_path,
        generate_audio=True,
        save_path=save_path,
    )
