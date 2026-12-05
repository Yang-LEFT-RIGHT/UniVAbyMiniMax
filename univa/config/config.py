import os
import sys
import toml
import json
import yaml
from pathlib import Path

def get_default_config():
    """Get default configuration"""
    # Get project root directory (assuming config.py is in univa/config/)
    # Use pathlib.Path.resolve() instead of os.path.abspath() to correctly
    # handle Unicode/CJK characters in file paths on Windows.
    project_root = str(Path(__file__).resolve().parents[2])
        
    return {
        # Auth configuration
        "auth_config_file": os.path.join(project_root, "univa/config/auth_config.json"),
        "auth_enabled": True,
        "admin_access_code": "",  # Will be generated on first init
        
        # Session configuration
        "session_timeout_minutes": 60,
        "max_sessions_per_user": 10,
        
        # Agent configuration paths
        "mcp_servers_config": os.path.join(project_root, "univa/config/mcp_configs.json"),
        "prompt_dir": os.path.join(project_root, "univa/prompts"),
        "mcp_tools_path": os.path.join(project_root, "univa"),  # Default UniVideo path
        
        # Model configuration for Plan Agent (DeepSeek V4.1 Flash)
        "plan_model_provider": "deepseek",
        "plan_model_id": "deepseek-flash",
        "plan_model_api_key": "",
        "plan_model_base_url": "https://api.deepseek.com",
        "plan_model_extra_params": "",

        # Model configuration for Act Agent (DeepSeek V4.1 Flash)
        "act_model_provider": "deepseek",
        "act_model_id": "deepseek-flash",
        "act_model_api_key": "",
        "act_model_base_url": "https://api.deepseek.com",
        "act_model_extra_params": "",
        
        # ── Dynamic Replanning Configuration ──
        "enable_visual_observer": True,
        "enable_deviation_detector": True,
        "enable_dynamic_replan": True,
        "enable_retry_fallback": True,
        "max_replans": 3,
        "max_retries_per_step": 1,
        "retry_base_delay_seconds": 2.0,
        "retry_backoff_multiplier": 2.0,

        # ── Visual State Ledger Configuration (Problem 3) ──
        "enable_visual_state_ledger": True,
        "enable_visual_quality_gate": True,
        "enable_cross_step_diff": True,
        "enable_visual_context_injection": True,
        "quality_score_pass_threshold": 0.8,
        "quality_score_fail_threshold": 0.5,
        "max_quality_gate_llm_calls": 10,

        # Other settings
        "proxy_host": "",
        "proxy_port": "",
        
        # MCP Configuration (Merged from yaml and env)
        "mcp_config": {}
    }

def load_mcp_config(project_root, env_vars):
    """
    Load MCP tools configuration from YAML and override with environment variables.
    """
    config_path = os.path.join(project_root, "univa/config/mcp_tools_config/config.yaml")
    
    mcp_config = {}
    if os.path.exists(config_path):
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                mcp_config = yaml.safe_load(f) or {}
        except Exception as e:
            print(f"Warning: Failed to load MCP config from {config_path}: {e}")

    # --- Override with Environment Variables ---
    
    # Helper to safely set nested dict values
    def set_config(section, key, value):
        if value:
            if section not in mcp_config:
                mcp_config[section] = {}
            mcp_config[section][key] = value

    # 1. API Keys
    """
    wavespeed_key = env_vars.get("WAVESPEED_API_KEY")
    if wavespeed_key:
        for section in ["image_gen", "video_editing", "video_gen", "audio_gen"]:
            if section in mcp_config or section == "video_gen": # Ensure video_gen exists if key provided
                set_config(section, "wavespeed_api", wavespeed_key)
    """

    ark_key = env_vars.get("ARK_API_KEY")
    if ark_key:
        for section in ["image_gen", "video_editing", "video_gen", "audio_gen"]:
            if section in mcp_config or section == "video_gen":
                set_config(section, "ark_api", ark_key)

    h3_key = env_vars.get("H3_API_KEY") or env_vars.get("MINIMAX_API_KEY")
    if h3_key:
        for section in ["image_gen", "video_editing", "video_gen", "audio_gen"]:
            set_config(section, "h3_api", h3_key)

    # AutoDL relay token (doubao images + H3 video through one gateway).
    autodl_key = env_vars.get("AUTODL_API_KEY") or env_vars.get("IMAGE_API_KEY")
    if autodl_key:
        set_config("image_gen", "image_api", autodl_key)
        for section in ["video_gen", "video_editing", "audio_gen"]:
            set_config(section, "h3_api", autodl_key)

    set_config("image_gen", "provider", env_vars.get("IMAGE_PROVIDER") or "doubao")
    set_config("image_gen", "autodl_image_base", env_vars.get("AUTODL_IMAGE_BASE"))
    set_config("image_gen", "doubao_model", env_vars.get("DOUBAO_IMAGE_MODEL"))

    minimax_llm_key = (
        env_vars.get("MINIMAX_API_KEY")
        or env_vars.get("H3_API_KEY")
        or env_vars.get("LLM_OPENAI_API_KEY")
    )
    set_config("llm", "minimax_api_key", minimax_llm_key)

    # DeepSeek is the default provider for every internal LLM call
    # (prompt refinement, storyboard generation, quality inspection, ...).
    set_config("llm", "provider", env_vars.get("LLM_PROVIDER") or "deepseek")
    set_config("llm", "model", env_vars.get("DEEPSEEK_MODEL") or "deepseek-flash")
    set_config("llm", "deepseek_api_key", env_vars.get("DEEPSEEK_API_KEY"))
    set_config(
        "llm",
        "deepseek_base_url",
        env_vars.get("DEEPSEEK_BASE_URL") or "https://api.deepseek.com",
    )
    # Empty value means "use the server default" (reasoning on).
    if "DEEPSEEK_THINKING" in env_vars:
        set_config("llm", "thinking", env_vars["DEEPSEEK_THINKING"])

    # 2. Local Model Paths
    set_config("video_editing", "model_path", env_vars.get("VIDEO_EDIT_MODEL_PATH"))
    set_config("video_understanding", "model_path", env_vars.get("VIDEO_UNDERSTAND_MODEL_PATH"))
    set_config("video_understanding", "retriever_model_path", env_vars.get("VIDEO_RETRIEVER_MODEL_PATH"))
    set_config("video_tracking", "sa2va_model_path", env_vars.get("VIDEO_TRACK_SA2VA_PATH"))
    set_config("video_tracking", "sam_model_path", env_vars.get("VIDEO_TRACK_SAM_PATH"))

    return mcp_config

def load_config():
    """Load configuration from TOML file or create with defaults if it doesn't exist"""
    app_name = "univa"
    # toml config file - use Preferences dir on macOS
    if sys.platform == "darwin":
        CONFIG_FILE = os.path.expanduser(f"~/Library/Preferences/{app_name}/config.toml")
    else:
        CONFIG_FILE = os.path.expanduser(f"~/.config/{app_name}/config.toml")
    # ensure the directory exists
    os.makedirs(os.path.dirname(CONFIG_FILE), exist_ok=True)

    # Create default config if file doesn't exist
    if not os.path.exists(CONFIG_FILE):
        config = get_default_config()
        with open(CONFIG_FILE, "w", encoding="utf-8") as f:
            toml.dump(config, f)
    else:
        # read existing config file
        with open(CONFIG_FILE, "r", encoding="utf-8") as f:
            config = toml.load(f)
            # Merge with defaults to ensure all required fields exist
            defaults = get_default_config()
            for key, value in defaults.items():
                if key not in config:
                    config[key] = value

    # Set up data files
    for file_key in ["auth_config_file"]:
        config[file_key] = os.path.expanduser(config[file_key])
        os.makedirs(os.path.dirname(config[file_key]), exist_ok=True)

    # Load model configuration from .env if present (project root .env)
    try:
        project_root = str(Path(__file__).resolve().parents[2])
        univa_root = str(Path(__file__).resolve().parents[1])
        env_candidates = [
            os.path.join(univa_root, ".env"),
            os.path.join(project_root, ".env"),
        ]
        env_path = next((p for p in env_candidates if os.path.exists(p)), None)
        
        env_vars = {}
        if env_path:
            with open(env_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    if "=" in line:
                        k, v = line.split("=", 1)
                        env_vars[k.strip()] = v.strip().strip('"').strip("'")

            # --- Update Core Config from ENV ---
            
            # Auth & System
            if "AUTH_ENABLED" in env_vars:
                config["auth_enabled"] = env_vars["AUTH_ENABLED"].lower() == "true"
            if "ADMIN_ACCESS_CODE" in env_vars:
                config["admin_access_code"] = env_vars["ADMIN_ACCESS_CODE"]
            if "SESSION_TIMEOUT_MINUTES" in env_vars:
                config["session_timeout_minutes"] = int(env_vars["SESSION_TIMEOUT_MINUTES"])
            if "MAX_SESSIONS_PER_USER" in env_vars:
                config["max_sessions_per_user"] = int(env_vars["MAX_SESSIONS_PER_USER"])
            
            # Proxy
            if "PROXY_HOST" in env_vars: config["proxy_host"] = env_vars["PROXY_HOST"]
            if "PROXY_PORT" in env_vars: config["proxy_port"] = env_vars["PROXY_PORT"]

            # Helper to get default base URL based on provider
            def get_default_base_url(provider):
                p = provider.lower()
                if p == "anthropic":
                    return "https://api.minimaxi.com/anthropic"
                if p == "openai":
                    return "https://api.minimaxi.com/v1"
                if p == "deepseek":
                    return "https://api.deepseek.com"
                if p == "dashscope":
                    return "https://dashscope.aliyuncs.com/compatible-mode/v1"
                return ""

            def resolve_agent_key(prefix, provider):
                """API key for a Plan/Act agent.

                ``<PREFIX>_MODEL_API_KEY`` wins; otherwise a DeepSeek agent
                falls back to the shared ``DEEPSEEK_API_KEY`` so the key only
                has to be filled in once.
                """
                explicit = env_vars.get(f"{prefix}_MODEL_API_KEY", "").strip()
                if explicit:
                    return explicit
                if (provider or "").lower() == "deepseek":
                    return env_vars.get("DEEPSEEK_API_KEY", "").strip()
                return config.get(f"{prefix.lower()}_model_api_key", "")

            # Plan model
            config["plan_model_provider"] = env_vars.get("PLAN_MODEL_PROVIDER", config.get("plan_model_provider"))
            config["plan_model_id"] = env_vars.get("PLAN_MODEL_ID", config.get("plan_model_id"))
            config["plan_model_api_key"] = resolve_agent_key("PLAN", config["plan_model_provider"])

            plan_base_url = env_vars.get("PLAN_MODEL_BASE_URL", "").strip()
            if not plan_base_url:
                plan_base_url = get_default_base_url(config["plan_model_provider"])
            config["plan_model_base_url"] = plan_base_url
            
            plan_extra = env_vars.get("PLAN_MODEL_EXTRA_PARAMS", config.get("plan_model_extra_params", ""))
            config["plan_model_extra_params"] = plan_extra

            # Act model
            config["act_model_provider"] = env_vars.get("ACT_MODEL_PROVIDER", config.get("act_model_provider"))
            config["act_model_id"] = env_vars.get("ACT_MODEL_ID", config.get("act_model_id"))
            config["act_model_api_key"] = resolve_agent_key("ACT", config["act_model_provider"])

            act_base_url = env_vars.get("ACT_MODEL_BASE_URL", "").strip()
            if not act_base_url:
                act_base_url = get_default_base_url(config["act_model_provider"])
            config["act_model_base_url"] = act_base_url
            
            act_extra = env_vars.get("ACT_MODEL_EXTRA_PARAMS", config.get("act_model_extra_params", ""))
            config["act_model_extra_params"] = act_extra
            
        # --- Load and Merge MCP Config ---
        config["mcp_config"] = load_mcp_config(project_root, env_vars)

    except Exception as e:
        print(f"Error loading configuration: {e}")
        pass

    # Set up proxy settings if configured
    PROXY_HOST = config.get("proxy_host")
    PROXY_PORT = config.get("proxy_port")
    if PROXY_HOST and PROXY_PORT:
        os.environ["http_proxy"] = f"http://{PROXY_HOST}:{PROXY_PORT}"
        os.environ["https_proxy"] = f"http://{PROXY_HOST}:{PROXY_PORT}"

    return CONFIG_FILE, config

CONFIG_FILE, config = load_config()

# Initialize auth service
from univa.auth.auth_service import AuthService
auth_service = AuthService(config['auth_config_file'])

