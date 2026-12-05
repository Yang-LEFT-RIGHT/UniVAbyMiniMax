import yaml
import os
from datetime import datetime
from mcp.server.fastmcp import FastMCP

from mcp_tools.base import ToolResponse, setup_logger, load_env_overrides, get_output_dir, redact_config
from utils.H3_api import minimax_tts_generate, minimax_get_voices, generate_audio_for_video
from utils.query_llm import audio_prompt_gen, speech_prompt_gen

# Load configuration
config_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "config/mcp_tools_config/config.yaml")
with open(config_path, 'r', encoding='utf-8') as f:
    config = yaml.safe_load(f)

audio_gen_config = load_env_overrides(config.get('audio_gen', {}), 'audio_gen')

# Configure logging
logger = setup_logger(__name__, "logs/mcp_tools", "audio_gen.log")
logger.info("Loaded audio_gen_config: %s", redact_config(audio_gen_config))

mcp = FastMCP("Audio_Generation_Server")

@mcp.tool()
async def generate_audio_for_video_tool(video_path: str) -> ToolResponse:
    """
    Generates audio for a given video using AI audio generation with automatic prompt generation.

    NOTE: MiniMax-H3 has no standalone video-to-audio API.
    This tool regenerates the video with H3 (reference_video) to produce matching audio.
    For best results, prefer using H3's built-in audio during initial video generation
    (text2video_gen, image2video_gen) instead.

    Args:
        video_path (str): Path to the input video file (local file path or URL)

    Returns:
        ToolResponse: A response object containing:
                     - success (bool): True if audio was generated successfully
                     - output_path (str): Path to the generated audio file
                     - message (str): Success or error message
                     - error (str, optional): Error details if generation failed
    """
    try:
        # Get API key from config (H3 video regeneration)
        api_key = audio_gen_config.get("h3_api")
        if not api_key:
            return ToolResponse(
                success=False,
                message="API key not found in configuration",
                error="Missing h3_api key in audio_gen config"
            )

        # Validate video file exists if it's a local path
        if not video_path.startswith('http') and not os.path.exists(video_path):
            return ToolResponse(
                success=False,
                message=f"Video file not found: {video_path}",
                error=f"Input video file does not exist: {video_path}"
            )

        # Auto-generate save path
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_output_path = get_output_dir("audio")
        os.makedirs(base_output_path, exist_ok=True)
        save_path = f"{base_output_path}/audio_{timestamp}.mp4"

        # Auto-generate prompt based on video content
        try:
            prompt = audio_prompt_gen(video_path)
            logger.info(f"Generated audio prompt: {prompt[:100]}...")
        except Exception as e:
            logger.warning(f"Failed to generate dynamic prompt, using fallback: {e}")
            prompt = "Generate appropriate background audio and sound effects for this video content"

        # Generate audio using H3 (reference_video) video regeneration
        logger.info(f"Generating audio for video: {video_path}")
        result = generate_audio_for_video(
            api_key=api_key,
            prompt=prompt,
            video_path=video_path,
            save_path=save_path,
        )

        if result and result.get('success'):
            logger.info(f"Audio generation successful: {result.get('output_path')}")
            return ToolResponse(
                success=True,
                output_path=result.get('output_path'),
                message=result.get('message', 'Audio generated successfully')
            )
        else:
            error_msg = result.get('error', 'Unknown error occurred') if result else 'No result returned'
            logger.error(f"Audio generation failed: {error_msg}")
            return ToolResponse(
                success=False,
                message="Audio generation failed",
                error=error_msg
            )

    except Exception as e:
        logger.error(f"Exception in generate_audio_for_video: {str(e)}")
        return ToolResponse(
            success=False,
            message="An error occurred during audio generation",
            error=str(e)
        )


@mcp.tool()
async def generate_speech(text: str = None, video_path: str = None, voice: str = None) -> ToolResponse:
    """
    Generates speech audio from text using MiniMax TTS.

    This function converts text into natural-sounding speech using MiniMax's
    asynchronous TTS service with configurable voice characteristics.
    Can also automatically generate speech text based on video content.

    Args:
        text (str, optional): The text content to convert to speech
        video_path (str, optional): Path to video file for automatic speech text generation
        voice (str, optional): MiniMax voice_id to use. If omitted, the configured
            default voice is used. Use the `list_voices` tool to discover available
            voice IDs. IMPORTANT: when generating multiple speech segments for the
            same video/project (e.g. multi-scene narration), reuse the SAME voice_id
            for every segment so the voice stays consistent.

    Note:
        Either text or video_path must be provided. If video_path is provided,
        speech text will be auto-generated from the video content.

    Returns:
        ToolResponse: A response object containing:
                     - success (bool): True if speech was generated successfully
                     - output_path (str): Path to the generated speech audio file
                     - message (str): Success or error message
                     - error (str, optional): Error details if generation failed
    """
    try:
        # Get API key from config (MiniMax TTS)
        api_key = audio_gen_config.get("h3_api")
        if not api_key:
            return ToolResponse(
                success=False,
                message="API key not found in configuration",
                error="Missing h3_api key in audio_gen config"
            )

        # Validate input parameters
        if not text and not video_path:
            return ToolResponse(
                success=False,
                message="Either text or video_path must be provided",
                error="Input text or video_path is required for speech generation"
            )

        # If video_path is provided, generate text from video
        if video_path:
            # Validate video file exists if it's a local path
            if not video_path.startswith('http') and not os.path.exists(video_path):
                return ToolResponse(
                    success=False,
                    message=f"Video file not found: {video_path}",
                    error=f"Input video file does not exist: {video_path}"
                )

            try:
                text = speech_prompt_gen(video_path)
                logger.info(f"Generated speech text from video: {text[:100]}...")
            except Exception as e:
                logger.warning(f"Failed to generate speech text from video, using fallback: {e}")
                text = "This is an automatically generated speech for the video content."

        # Validate final text
        if not text or not text.strip():
            return ToolResponse(
                success=False,
                message="Generated text content is empty",
                error="Failed to generate valid text content for speech"
            )

        # Get default values from config
        tts_model = audio_gen_config.get("tts_model", "speech-2.8-hd")
        default_voice = audio_gen_config.get("tts_voice", "Chinese (Mandarin)_Lyrical_Voice")
        # Agent-specified voice_id wins over the config default.
        voice_id = voice or default_voice

        # Auto-generate save path
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_output_path = get_output_dir("audio")
        os.makedirs(base_output_path, exist_ok=True)
        save_path = f"{base_output_path}/speech_{timestamp}.mp3"

        # Generate speech using MiniMax TTS
        logger.info(f"Generating speech for text: {text[:50]}...")
        result = minimax_tts_generate(
            api_key=api_key,
            text=text,
            model=tts_model,
            voice=voice_id,
            save_path=save_path,
        )

        if result and result.get('success'):
            logger.info(f"Speech generation successful: {result.get('output_path')}")
            return ToolResponse(
                success=True,
                output_path=result.get('output_path'),
                message=result.get('message', 'Speech generated successfully')
            )
        else:
            error_msg = result.get('error', 'Unknown error occurred') if result else 'No result returned'
            logger.error(f"Speech generation failed: {error_msg}")
            return ToolResponse(
                success=False,
                message="Speech generation failed",
                error=error_msg
            )

    except Exception as e:
        logger.error(f"Exception in generate_speech: {str(e)}")
        return ToolResponse(
            success=False,
            message="An error occurred during speech generation",
            error=str(e)
        )


@mcp.tool()
async def list_voices(voice_type: str = "all") -> ToolResponse:
    """
    Queries the MiniMax voice IDs available to the current account.

    Use this to discover which voice_id values can be passed to `generate_speech`.
    System voices include a human-readable `voice_name` and `description`; cloned
    and generated voices only expose their `voice_id`.

    Args:
        voice_type (str, optional): Which voices to list. One of "system",
            "voice_cloning", "voice_generation", or "all" (default).

    Returns:
        ToolResponse: A response object containing:
                     - success (bool): True if voices were retrieved successfully
                     - content (list): List of voice dicts {voice_id, voice_name,
                                       type, description, created_time}
                     - message (str): Success or error message
                     - error (str, optional): Error details if the query failed
    """
    try:
        api_key = audio_gen_config.get("h3_api")
        if not api_key:
            return ToolResponse(
                success=False,
                message="API key not found in configuration",
                error="Missing h3_api key in audio_gen config"
            )

        result = minimax_get_voices(api_key, voice_type=voice_type)
        if result and result.get("success"):
            voices = result.get("voices", [])
            logger.info(f"Retrieved {len(voices)} voice(s) (voice_type={voice_type})")
            return ToolResponse(
                success=True,
                content=voices,
                message=result.get("message", f"Retrieved {len(voices)} voice(s)")
            )
        else:
            error_msg = result.get("error", "Unknown error occurred") if result else "No result returned"
            logger.error(f"Voice listing failed: {error_msg}")
            return ToolResponse(
                success=False,
                message="Failed to list voices",
                error=error_msg
            )

    except Exception as e:
        logger.error(f"Exception in list_voices: {str(e)}")
        return ToolResponse(
            success=False,
            message="An error occurred while listing voices",
            error=str(e)
        )


if __name__ == "__main__":
    mcp.run()
