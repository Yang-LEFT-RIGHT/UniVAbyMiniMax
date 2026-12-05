import base64
import yaml
import os
from typing import Optional
from datetime import datetime
from mcp.server.fastmcp import FastMCP

from mcp_tools.base import ToolResponse, setup_logger, load_env_overrides, get_output_dir, \
    get_image_dir, get_character_dir, get_element_dir, file_exists_and_valid, safe_filename
from utils.image_process import download_image
#from utils.wavespeed_api import text_to_image_generate, seedream_v4_edit, seedream_v4_sequential_edit
from utils.H3_api import text_to_image_generate, image_to_image_generate,seedream5_sequential_edit, get_last_image_error



# Load configuration
# config_path = "config/mcp_tools_config/config.yaml"
# os.chdir(os.path.dirname(os.path.dirname(__file__)))
config_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "config/mcp_tools_config/config.yaml")
with open(config_path, 'r', encoding='utf-8') as f:
    config = yaml.safe_load(f)

image_gen_config = load_env_overrides(config.get('image_gen', {}), 'image_gen')

# Configure logging
logger = setup_logger(__name__, "logs/mcp_tools", "image_gen.log")
mcp = FastMCP("Image_Generation_Server")

# 这些工具都没有加生成失败的输出，先进行修改，修改结束后再决定添加

@mcp.tool()
def text2image_generate(
    prompt: str,
    character_name: Optional[str] = None,
    element_name: Optional[str] = None,
    view: Optional[str] = None,
    force: bool = False,
) -> ToolResponse:
    """
    Generates a new image based on a textual prompt.
    This tool is useful for creating visual content from scratch.

    Args:
        prompt (str): The text prompt to use for image generation.
        character_name (str, optional): When generating a character reference,
            pass the character name here. Image saved to image/char_{name}/.
        element_name (str, optional): When generating a key element reference,
            pass the element name here. Image saved to image/elem_{name}/.
        view (str, optional): "turnaround" for a combined front/side/back sheet.
            Used with character_name to name the file {view}.jpg (e.g. turnaround.jpg).
        force (bool): If False, skip generation when target file already exists.

    Returns:
        dict: A dictionary containing the success status, output image path, and a message.
              - 'success' (bool): True if the image was generated successfully, False otherwise.
              - 'output_image' (str, optional): The path to the generated image if successful.
              - 'message' (str, optional): A success message.
              - 'error' (str, optional): An error message if the generation failed.
    """
    model = image_gen_config.get("text_to_image", "doubao-seedream-5-0-flash")
    api_key = _image_api_key()

    if not api_key:
        return ToolResponse(
            success=False,
            message="Image API token not configured. Set AUTODL_API_KEY (or "
                    "IMAGE_API_KEY) in UniVA/.env."
        )

    unsupported = _unsupported_model(model)
    if unsupported:
        return ToolResponse(success=False, message=unsupported)

    # ── Determine structured save path ──
    _time = datetime.now().strftime("%m%d%H%M%S")
    if character_name:
        save_dir = get_character_dir(character_name)
        view_suffix = view if view else _time
        image_save_path = os.path.join(save_dir, f"{view_suffix}.jpg")
    elif element_name:
        save_dir = get_element_dir(element_name)
        image_save_path = os.path.join(save_dir, "reference.jpg")
    else:
        save_dir = get_image_dir()
        image_save_path = os.path.join(save_dir, f"{_time}_{safe_filename(prompt, 30, 'image')}.jpg")

    # ── Existence check ──
    if not force and file_exists_and_valid(image_save_path):
        logger.info(f"File already exists, skipping generation: {image_save_path}")
        return ToolResponse(
            success=True,
            output_path=image_save_path,
            message="Image already exists (skipped regeneration)."
        )

    try:
        # The turnaround sheet (front/side/back left-to-right) is generated as
        # ONE image, so no per-view chaining is needed — internal consistency
        # comes from the single generation call.
        image_url = text_to_image_generate(api_key, prompt, model=model)
    except Exception as e:
        logger.error(f"text2image_generate: API call crashed: {e}")
        return ToolResponse(
            success=False,
            message=f"Image generation API call failed: {str(e)}"
        )

    # Check if API returned a valid URL
    if not image_url:
        # Report the reason the API actually gave, rather than guessing —
        # a speculative cause here sends the agent down the wrong path.
        reason = get_last_image_error() or "no reason reported by the API"
        logger.error("text2image_generate failed (model=%s): %s", model, reason)
        return ToolResponse(
            success=False,
            message=f"Image generation failed. Model: {model}. Reason: {reason}"
        )

    logger.info(f"Image URL: {image_url}")
    try:
        download_image(image_url, save_path=image_save_path)
        logger.info(f"Image saved to: {image_save_path}")
    except Exception as e:
        logger.error(f"Failed to download image: {e}")
        return ToolResponse(
            success=False,
            message=f"Failed to download generated image: {str(e)}"
        )

    return ToolResponse(
        success=True,
        output_path=image_save_path,
        message="Image generated successfully."
    )




@mcp.tool()
def image2image_generate(
    prompt: str,
    image_path: Optional[str|list[str]] = None,
    character_name: Optional[str] = None,
    element_name: Optional[str] = None,
    view: Optional[str] = None,
    force: bool = False,
):
    """
    Generates a new image based on a text prompt and an input image or a list of images, while maintaining consistency with characters or styles from the reference images.
    This tool is useful for modifying existing images or generating new ones with specific visual references.

    Args:
        prompt (str): The text prompt describing the desired image modifications or style.
        image_path (str | list[str], optional): The file path to the initial image to be used as a base for generation. Can be a single path or a list of paths.
        character_name (str, optional): Target character directory for organized storage.
        element_name (str, optional): Target element directory for organized storage.
        view (str, optional): "turnaround" for a combined front/side/back sheet.
            Used with character_name to name the file {view}.jpg (e.g. turnaround.jpg).
        force (bool): If False, skip generation when target file already exists.

    Returns:
        dict: A dictionary containing the success status, output image path, and a message.
              - 'success' (bool): True if the image was generated successfully, False otherwise.
              - 'output_image' (str, optional): The path to the generated image if successful.
              - 'message' (str, optional): A success message.
              - 'error' (str, optional): An error message if the generation failed.
    """
    if not image_path:
        # No reference provided — fall back to pure text-to-image so a
        # style-anchoring call without a prior reference still produces a
        # valid image (instead of a hard error).
        logger.warning("image2image_generate called without image_path; falling back to text2image.")
        return text2image_generate(
            prompt=prompt,
            character_name=character_name,
            element_name=element_name,
            view=view,
            force=force,
        )

    model = image_gen_config.get("image_to_image", "doubao-seedream-5-0-flash")
    api_key = _image_api_key()

    if not api_key:
        return ToolResponse(
            success=False,
            message="Image API token not configured. Set AUTODL_API_KEY (or "
                    "IMAGE_API_KEY) in UniVA/.env."
        )

    unsupported = _unsupported_model(model)
    if unsupported:
        return ToolResponse(success=False, message=unsupported)

    # ── Determine structured save path ──
    _time = datetime.now().strftime("%m%d%H%M%S")
    if character_name:
        save_dir = get_character_dir(character_name)
        image_save_path = os.path.join(save_dir, f"{view}.jpg" if view else f"i2i_{_time}.jpg")
    elif element_name:
        save_dir = get_element_dir(element_name)
        image_save_path = os.path.join(save_dir, f"i2i_{_time}.jpg")
    else:
        save_dir = get_image_dir()
        image_save_path = os.path.join(save_dir, f"{_time}_{safe_filename(prompt, 30, 'image')}.jpg")

    # ── Existence check ──
    if not force and file_exists_and_valid(image_save_path):
        logger.info(f"File already exists, skipping generation: {image_save_path}")
        return ToolResponse(
            success=True,
            output_path=image_save_path,
            message="Image already exists (skipped regeneration)."
        )

    try:
        image_url = image_to_image_generate(api_key, prompt, image_path, model=model)
    except Exception as e:
        logger.error(f"image2image_generate: API call crashed: {e}")
        return ToolResponse(
            success=False,
            message=f"Image generation API call failed: {str(e)}"
        )

    # Check if API returned a valid URL
    if not image_url:
        # Report the reason the API actually gave, rather than guessing —
        # a speculative cause here sends the agent down the wrong path.
        reason = get_last_image_error() or "no reason reported by the API"
        logger.error("image2image_generate failed (model=%s): %s", model, reason)
        return ToolResponse(
            success=False,
            message=f"Image editing failed. Model: {model}. Reason: {reason}"
        )

    logger.info(f"Image URL: {image_url}")
    try:
        download_image(image_url, save_path=image_save_path)
        logger.info(f"Image saved to: {image_save_path}")
    except Exception as e:
        logger.error(f"Failed to download image: {e}")
        return ToolResponse(
            success=False,
            message=f"Failed to download generated image: {str(e)}"
        )

    return ToolResponse(
        success=True,
        output_path=image_save_path,
        message="Image generated successfully."
    )


@mcp.tool()
def sequential_image_gen(prompt: str, images: Optional[list[str]] = None,
                         images_num: int = 2) -> ToolResponse:
    """
    Generates a series of same style or consistency images or based on input images and a prompt.
    This tool is useful for creating multiple related images based on input images and a prompt.

    Args:
        prompt (str): The text prompt describing the desired image modifications or style.
        images (list[str], optional): List of image file paths to be used as base for generation (up to 10 images).
        images_num (int): Number of images to generate, must align with the number of input images.

    Returns:
        ToolResponse: success flag, the saved local paths in ``output_path`` (a
        list, one entry per generated image), and a message.
    """
    if not images:
        return ToolResponse(
            success=False,
            message="sequential_image_gen requires a list of image file paths.",
        )

    api_key = _image_api_key()
    if not api_key:
        return ToolResponse(
            success=False,
            message="Image API token not configured. Set AUTODL_API_KEY (or "
                    "IMAGE_API_KEY) in UniVA/.env."
        )

    count = max(1, min(int(images_num or 1), 10))

    try:
        result = seedream5_sequential_edit(
            api_key=api_key,
            prompt=prompt,
            images=images,
            max_images=count,
        )
    except Exception as e:
        logger.error("sequential_image_gen: API call crashed: %s", e)
        return ToolResponse(
            success=False,
            message=f"Error during sequential image editing: {str(e)}"
        )

    if not result.get("success"):
        reason = result.get("error") or get_last_image_error() or "unknown error"
        logger.error("sequential_image_gen failed: %s", reason)
        return ToolResponse(
            success=False,
            message=f"Sequential image editing failed: {reason}"
        )

    output_urls = result.get("output_urls") or []
    if not output_urls:
        return ToolResponse(
            success=False,
            message="Sequential image editing returned no images."
        )

    # One timestamp for the whole batch plus a per-image index. The previous
    # version recomputed the timestamp and returned from *inside* the loop, so
    # only the first image was ever saved (and later images could have
    # overwritten it within the same second).
    stamp = datetime.now().strftime("%m%d%H%M%S")
    stem = safe_filename(prompt, 30, "seq")
    target_dir = get_output_dir("image")

    output_paths: list[str] = []
    failures: list[str] = []
    for index, url in enumerate(output_urls, start=1):
        save_path = os.path.join(target_dir, f"{stamp}_{stem}_{index:02d}.jpg")
        try:
            download_image(url, save_path=save_path)
            output_paths.append(save_path)
        except Exception as e:
            logger.error("Failed to download sequential image %d: %s", index, e)
            failures.append(f"#{index}: {e}")

    if not output_paths:
        return ToolResponse(
            success=False,
            message="Sequential image editing produced images but none could be "
                    f"downloaded ({'; '.join(failures)})."
        )

    message = (f"Sequential image editing completed: {len(output_paths)} image(s) "
               f"saved (requested {count}).")
    if failures:
        message += f" {len(failures)} download(s) failed."
    return ToolResponse(success=True, output_path=output_paths, message=message)



def _image_api_key() -> str:
    """Token for the active image backend.

    ``image_api`` is the AutoDL relay token; ``h3_api`` is kept as a fallback so
    existing .env files (which only had the MiniMax key) keep working.
    """
    return (image_gen_config.get("image_api")
            or image_gen_config.get("h3_api")
            or "")


def _unsupported_model(model: str) -> Optional[str]:
    """Return an error message when *model* falls outside the configured allow-list."""
    allowed = image_gen_config.get("supported_models") or []
    if not allowed:
        return None
    if any(str(model).startswith(str(prefix)) for prefix in allowed):
        return None
    return (f"Unsupported image model: '{model}'. "
            f"Allowed prefixes: {', '.join(map(str, allowed))}")


if __name__ == "__main__":
    mcp.run(transport="stdio")
