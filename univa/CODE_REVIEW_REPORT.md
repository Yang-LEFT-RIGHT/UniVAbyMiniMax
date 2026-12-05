# UniVA 项目代码审查报告

> 审查日期：2026-07-02
> 审查范围：`UniVA/univa/` 全部 Python 后端代码、配置、Prompt 文件
> 审查人：Claude Code

---

## 目录

1. [项目架构概览](#1-项目架构概览)
2. [🔴 严重问题 (Critical)](#2-严重问题-critical)
3. [🟠 高危问题 (High)](#3-高危问题-high)
4. [🟡 中等问题 (Medium)](#4-中等问题-medium)
5. [🔵 低危/建议 (Low/Suggestions)](#5-低危建议-lowsuggestions)
6. [⚠️ 功能缺失与依赖分析](#6️-功能缺失与依赖分析)
7. [总结与优先级建议](#7-总结与优先级建议)

---

## 1. 项目架构概览

```
univa/
├── univa_agent.py          # Plan-Agent + Act-Agent 双智能体架构
├── univa_server.py         # FastAPI HTTP 服务 (SSE 流式)
├── config/
│   ├── config.py           # 配置加载 (TOML + .env + YAML)
│   ├── mcp_configs.json    # MCP 服务配置
│   └── mcp_tools_config/
│       └── config.yaml     # MCP 工具详细配置
├── auth/                   # 认证模块 (Access Code 管理)
├── mcp_tools/              # MCP 工具 (视频生成/编辑/理解/追踪/图像/音频)
├── utils/                  # 工具函数 (API 封装、视频处理、LLM 调用等)
└── prompts/                # LLM 提示词模板
```

**核心流程**：用户请求 → Plan Agent (生成执行计划) → Act Agent (逐步执行 MCP 工具) → 返回结果

---

## 2. 🔴 严重问题 (Critical)

### 2.1 硬编码 API Token 泄露

**文件**: `utils/image_upload.py:16`

```python
'Authorization': 'Bearer <REDACTED-REVOKED>',
```

**问题**: Bearer Token 硬编码在源代码中，如果代码被提交到公开仓库或分享给他人，该 Token 将直接泄露，攻击者可利用该 Token 访问 `web.aizex.top` 的 API。

**建议**: 立即删除该硬编码 Token（已改为环境变量 `AIZEX_API_KEY` 读取）：
```python
'Authorization': f'Bearer {os.environ.get("AIZEX_API_KEY", "")}',
```
**同时**：在服务端重新生成一个新的 API Key 以撤销旧 Token。

---

### 2.2 `eval()` 远程代码执行漏洞

**文件**: `utils/image_upload.py:38`

```python
url = eval(response.text)['fileUrl']
```

**问题**: `eval()` 可以执行任意 Python 代码。如果上游 API 服务被攻破或中间人攻击篡改响应内容，攻击者可在服务器上执行任意代码（如删库、反弹 Shell 等）。

**建议**: 替换为 `json.loads()` 或 `ast.literal_eval()`：
```python
url = json.loads(response.text)['fileUrl']
```

---

### 2.3 CORS 全开放

**文件**: `univa_server.py:40-46`

```python
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    ...
)
```

**问题**: `allow_origins=["*"]` 配合 `allow_credentials=True` 是一个**不安全的组合**。任何网站都可以向该 API 发起跨域请求并携带 Cookie/认证信息，易受 CSRF 攻击。

**建议**: 将 `allow_origins` 设置为具体的前端域名白名单：
```python
allow_origins=[
    "https://your-frontend-domain.com",
    "http://localhost:3000",  # 仅开发环境
]
```

---

### 2.4 管理员认证绕过风险

**文件**: `auth/middleware.py:87-93`

```python
if self._is_admin_endpoint(request.url.path):
    request.state.access_code = access_code
    request.state.user_id = "admin"  # 临时设置，实际验证在 verify_admin 中
    return await call_next(request)
```

**问题**: 中间件对 `/admin/` 路径不做 access code 的有效性验证（只检查是否存在），直接放行。实际验证交由 `verify_admin` 依赖注入完成。这种设计存在隐患——如果未来某个 admin 端点忘记添加 `Depends(verify_admin)`，则该端点将**无任何认证保护**。

**建议**: 在中间件层面就进行 admin code 验证，不要依赖每个端点自行添加 `Depends(verify_admin)`：
```python
if self._is_admin_endpoint(request.url.path):
    admin_code = config.get('admin_access_code')
    if access_code != admin_code:
        return JSONResponse(status_code=403, ...)
```

---

### 2.5 `os.chdir()` 全局副作用

**文件**: `mcp_tools/video_gen.py:17`

```python
os.chdir(os.path.dirname(os.path.dirname(__file__)))
```

**问题**: 在模块导入时修改全局进程的工作目录。这是一个**全局副作用**，会影响到所有其他模块的相对路径解析、日志文件位置、临时文件创建等。在多线程/异步环境中尤其危险。

**建议**: 使用绝对路径计算，不修改全局 CWD：
```python
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
config_path = os.path.join(BASE_DIR, "config/mcp_tools_config/config.yaml")
```

---

## 3. 🟠 高危问题 (High)

### 3.1 API 轮询无限循环无超时保护

**文件**: `utils/Seedance_api.py`

以下函数均存在无超时的 `while True` 轮询：
- `text_to_video_generate` (line 168)
- `image_to_video_generate` (line 253)
- `frame_to_frame_video_seedance` (line 352)
- `seedance_video_editing` (line 491)

**问题**: 如果火山引擎 API 任务卡在 "processing" 状态（不回退到 "failed"/"succeeded"），这些函数将**永远阻塞**，耗尽连接资源。

**建议**: 添加最大等待时间（如 10 分钟）：
```python
max_wait = 600  # 10 minutes
start = time.time()
while True:
    if time.time() - start > max_wait:
        return {'success': False, 'error': 'Task timed out after 10 minutes'}
    ...
```

---

### 3.2 GPU 显存异常时未清理

**文件**: `mcp_tools/video_tracking.py:113-115`

```python
torch.cuda.empty_cache()
del model
del tokenizer
```

**问题**: `torch.cuda.empty_cache()` 和 `del model` 只在 `try` 块的成功路径中执行。如果模型推理过程中抛出异常，GPU 显存将不会被释放，导致显存泄漏，后续调用 OOM。

**建议**: 将清理代码移入 `finally` 块：
```python
try:
    model = AutoModel.from_pretrained(...)
    ...
except Exception as e:
    return {'success': False, 'error': str(e)}
finally:
    if 'model' in locals(): del model
    if 'tokenizer' in locals(): del tokenizer
    torch.cuda.empty_cache()
```

---

### 3.3 硬编码 CUDA 设备号

**文件**: `mcp_tools/video_tracking.py:17`

```python
os.environ["CUDA_VISIBLE_DEVICES"] = "3"
```

**问题**: 
1. 强制使用 GPU 3，如果机器只有 1 张卡则会出错
2. 环境变量设置在模块导入时全局生效，影响同一进程中的所有 CUDA 操作
3. 不同部署环境 GPU 配置不同，硬编码值不可移植

**建议**: 通过配置或环境变量指定：
```python
cuda_device = os.environ.get("UNIVA_CUDA_DEVICE", "0")
os.environ["CUDA_VISIBLE_DEVICES"] = cuda_device
```

---

### 3.4 全局单例 PlanActSystem 无线程安全

**文件**: `univa_server.py:55`

```python
global_plan_act_system: Optional[PlanActSystem] = None
```

以及在 `univa_agent.py:448` 的 `PlanActSystem.__init__` 中直接创建 SqliteDb。

**问题**:
1. 全局单例在多个并发请求共享时，SQLite 可能报 `database is locked`
2. `PlanActSystem.plan_agent` 和 `act_agent` 共享同一个 `_direct_tools` 列表，无任何并发保护
3. `ActAgent.current_step` 是实例变量，并发请求会互相覆盖

**建议**: 
- 使用连接池或为每个 session 创建独立实例
- 或将 SQLite 替换为 PostgreSQL
- 添加 `asyncio.Lock` 保护共享状态

---

### 3.5 重复代码：两个 `initialize_global_agents`

**文件**: 
- `univa_agent.py:584-623`
- `univa_server.py:58-94`

两处代码几乎完全相同（~40 行），加载 MCP 配置、遍历 mcpServers、构建 mcp_commands 列表。

**建议**: 删除一处，统一使用 `univa_agent.py` 中的版本（该版本有默认 fallback），在 `univa_server.py` 中直接导入使用。

---

### 3.6 `generate_audio_for_video` 缺少 api_key 参数

**文件**: `utils/Seedance_api.py:786-791`

```python
return seedance_video_editing(
    prompt=prompt,
    video_url=video_path,
    generate_audio=True,
    save_path=save_path,
)
```

**问题**: `seedance_video_editing` 的第一个参数是 `api_key`，但这里没有传入，会导致 TypeError。

**建议**: 补充 `api_key` 参数。

---

## 4. 🟡 中等问题 (Medium)

### 4.1 `execute_plan` 异常时返回类型不一致

**文件**: `univa_agent.py:285-288`

```python
except Exception as e:
    error_msg = f"step {idx+1} execution failed: {str(e)}"
    logger.error(error_msg)
    return error_msg  # 返回 str!
```

**问题**: 正常情况下 `execute_plan` 返回 `Dict[int, Any]`，但异常时返回 `str`。虽然 `inject_execution_results` 中有 guard，但类型不一致增加了维护成本。

**建议**: 统一返回 Dict：
```python
return {-1: {'success': 'False', 'message': error_msg, 'output_path': None}}
```

---

### 4.2 `sequential_image_gen` 提前 return

**文件**: `mcp_tools/image_gen.py:161-172`

```python
for item in output_images:
    _time = datetime.now().strftime(...)
    ...
    download_image(item, save_path=image_save_path)
    output_paths.append(image_save_path)
    return ToolResponse(...)  # ← 只处理第一张图就返回了！
```

**问题**: `return` 在 `for` 循环内部，导致只下载和保存了第一张生成的图像，后续图像全部被丢弃。`images_num` 参数实际上无效。

**建议**: 将 `return` 移到循环外部。

---

### 4.3 冗余的双重成功检查

**文件**: `mcp_tools/video_gen.py` 多处

```python
if return_dict.get("success"):        # 第一层检查
    if return_dict['success']:         # 第二层检查（完全冗余）
        video_segment_list.append(...)
```

出现在:
- `entity2video` (line 301-303)
- `image2video_gen` (line 347-348)
- `frame2frame_video_gen` (line 429-430)

**建议**: 删除冗余的内层检查。

---

### 4.4 `query_llm.py` 导入路径不一致

**文件**: `utils/query_llm.py:9`

```python
from utils.text_process import extract_dict  # 无前缀
```

但在同文件的其他地方:
```python
from univa.config.config import config  # 有 univa. 前缀
```

**问题**: 混用相对导入和绝对导入，取决于 `sys.path` 和 CWD。在 MCP 子进程中运行可能因路径不同而 `ModuleNotFoundError`。

**建议**: 全部统一为 `univa.xxx` 形式的绝对导入。

---

### 4.5 废弃的 `datetime.utcnow()` 使用

**文件**: `auth/auth_service.py` 多处

```python
code_info.last_used = datetime.utcnow()  # line 113
code_info.created_at = datetime.utcnow()  # line 152
```

**问题**: `datetime.utcnow()` 在 Python 3.12+ 中已被废弃，返回的是 naive datetime（不含时区），与 `fromisoformat` 解析出的 aware datetime 混用时可能引发比较错误。

**建议**: 替换为 `datetime.now(datetime.UTC)`。

---

### 4.6 Ark SDK 客户端 API Key 缓存逻辑可疑

**文件**: `utils/Seedance_api.py:19-32`

```python
def _get_client(api_key: str) -> Ark:
    global client
    if getattr(client, '_api_key', None) != api_key:
        client = Ark(base_url="https://ark.cn-beijing.volces.com/api/v3")
    return client
```

**问题**:
1. Ark SDK v5+ 不暴露 `_api_key` 属性，`getattr(client, '_api_key', None)` 永远返回 `None`
2. 新创建的 `client` 没有设置 `api_key`（只传了 `base_url`），导致所有 API 调用都使用未认证的客户端
3. 实际上是靠 `_get_client` 返回的 client 没有正确设置 key，但 Ark SDK 的 methods 调用时又需要 api_key... 这取决于 SDK 版本的具体行为

**建议**: 检查 Ark SDK 文档确认认证方式，确保 API Key 被正确设置。可能需要：
```python
client = Ark(
    base_url="https://ark.cn-beijing.volces.com/api/v3",
    api_key=api_key,
)
```

---

### 4.7 临时文件未清理

**文件**: `utils/video_process.py`

- `merge_videos` (line 78): 创建 `concat_list.txt`，清理代码在 line 260 被注释掉
- `video_editing.py` `long_video_edit` (line 1068): 同样创建 `concat_list.txt` 未清理

**建议**: 使用 `tempfile.NamedTemporaryFile` 或 `try/finally` 确保清理。

---

### 4.8 `swap_object_tool` 函数签名错误

**文件**: `mcp_tools/video_editing.py:42-82`

```python
def swap_object_tool(
    prompt: str,
    video: str,
    image: str,
    label: str
) -> dict:
    ...
    mode: str = "label,salientbboxtrack",    # 这些是类型注解，不是参数默认值！
    base_seed: int = None,
    frame_num: int = 81,
    ...
```

**问题**: `mode`, `base_seed`, `frame_num` 等变量写在函数体开头且带有类型注解，实际上是**模块级别的类型注解变量**而非函数参数。这些变量的值（如 `base_seed = None`, `frame_num = 81`）在函数体内硬编码，无法从外部配置，且语法上容易误解。

**建议**: 将这些变量改为函数参数（带默认值），或明确写成配置字典。

---

### 4.9 `vision2text_gen` 使用 `type` 作为参数名

**文件**: `mcp_tools/video_understanding.py:36`

```python
def vision2text_gen(prompt: str, multimodal_path: str, type: str) -> dict:
```

**问题**: `type` 是 Python 内置函数名，虽然语法上合法，但会遮蔽内置函数，且 IDE 会给出警告。

**建议**: 改为 `media_type` 或 `input_type`。

---

## 5. 🔵 低危/建议 (Low/Suggestions)

### 5.1 中英文注释混用

整个项目中英文注释混用，建议统一为一种语言（推荐中文，因为团队成员为中文使用者，且注释中已大量使用中文）。

### 5.2 `__pycache__` 目录未加入 `.gitignore`

所有 `__pycache__/` 目录和 `.pyc` 文件出现在项目目录中。应添加 `.gitignore`：
```
__pycache__/
*.pyc
*.pyo
```

### 5.3 `results/` 目录包含生成产物

`results/` 目录中包含大量历史生成的 `.mp4` 和 `.png` 文件，不应纳入版本控制。建议添加 `.gitignore` 或将输出目录移到项目外。

### 5.4 `concat_list.txt` 残留文件

`univa/concat_list.txt` 是某次运行的临时产物，应删除并加入 `.gitignore`。

### 5.5 Prompt 文件缺少版本管理

`prompts/` 目录下的 21 个 `.txt` 文件没有版本标记或变更记录，当 Prompt 被多次修改后难以追溯效果变化的原因。建议在文件头部添加版本号和修改日期注释。

### 5.6 缺少单元测试

整个项目没有任何测试文件。建议至少为核心模块添加测试：
- `univa_agent.py` 的 `extract_plan_from_content` / `extract_json`
- `auth/auth_service.py` 的 CRUD 操作
- `utils/video_process.py` 的视频处理函数

### 5.7 日志级别硬编码

多处使用 `logging.basicConfig(level=logging.INFO)` 硬编码日志级别，建议通过环境变量控制。

**文件**: `univa_agent.py:28`, `univa_server.py:32`, `utils/Seedance_api.py:10`

### 5.8 `save_service` 配置未使用

**文件**: `config/mcp_tools_config/config.yaml:64-69`

```yaml
save_service:
  base_output_path: "../Results/video"
  naming_pattern: "{timestamp}_{file_type}_{description}_{index:03d}"
  cleanup_policy:
    max_age_days: 30
    max_size_gb: 100
```

**问题**: 该配置定义了结果清理策略（30 天 / 100GB），但代码中未找到实际使用该配置的逻辑。生成的结果文件会无限累积，最终占满磁盘。

**建议**: 实现定期清理任务，或至少添加一个 CronJob 脚本。

---

## 6. ⚠️ 功能缺失与依赖分析

本章节梳理当前项目**运行所需的全部外部依赖**，区分哪些已就绪、哪些缺失，以及每种缺失导致的功能后果。

---

### 6.1 依赖全景图

```
┌──────────────────────────────────────────────────────────────────┐
│                        UniVA 系统依赖图                           │
├──────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌─────────────┐   ┌──────────────┐   ┌──────────────────────┐  │
│  │ LLM API Key │   │ ARK API Key  │   │ AIZEX API Key        │  │
│  │(Plan + Act) │   │(视频/图像/音频)│   │(图片上传外链)        │  │
│  │  ❌ 缺失     │   │  ❌ 缺失      │   │  ❌ 泄露需重置        │  │
│  └──────┬──────┘   └──────┬───────┘   └──────────┬───────────┘  │
│         │                 │                      │               │
│         ▼                 ▼                      ▼               │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │                  UniVA Core (FastAPI)                     │   │
│  │  Plan Agent ──→ Act Agent ──→ MCP Tools                  │   │
│  └──────────────────────────────────────────────────────────┘   │
│                              │                                   │
│         ┌────────────────────┼────────────────────┐              │
│         ▼                    ▼                    ▼              │
│  ┌──────────────┐   ┌──────────────┐   ┌──────────────┐        │
│  │ 云端 API 工具 │   │ 本地模型工具  │   │  系统依赖     │        │
│  │ (Seedance等) │   │ (VACE等)     │   │ (ffmpeg等)   │        │
│  │  ✅ 仅需 Key  │   │  ❌ 模型缺失  │   │  ⚠️ 部分缺失  │        │
│  └──────────────┘   └──────────────┘   └──────────────┘        │
│                                                                  │
└──────────────────────────────────────────────────────────────────┘
```

---

### 6.2 本地模型依赖（3个 — 全部缺失）

以下模型需要下载并部署到本地 GPU 服务器，当前配置中路径均为空字符串。

#### 6.2.1 Wan2.1-VACE-1.3B（视频编辑模型）

| 项目 | 详情 |
|------|------|
| **配置键** | `video_editing.model_path`（yaml）+ `VIDEO_EDIT_MODEL_PATH`（.env） |
| **当前状态** | `""`（空字符串）— **未部署** |
| **额外依赖** | VACE 代码仓库，路径 `../../model/VACE`（相对于 `univa/`），需包含 `vace/vace_preproccess.py` 和 `vace/vace_wan_inference.py` |
| **GPU 要求** | NVIDIA GPU，建议 ≥16GB 显存 |

**受影响的 MCP 工具（6个）：**

| 工具 | 注册状态 | 有云端 Fallback? | 缺失后果 |
|------|---------|-----------------|----------|
| `depth_modify` | ✅ 已注册 | ✅ 有（`seedance_video_editing`） | Fallback 到云端 API，但云端 `ark_api` 也为空，双重失败 |
| `style_transfer` | ✅ 已注册 | ✅ 有 | 同上 |
| `pose_reference` | ✅ 已注册 | ✅ 有 | 同上 |
| `repainting` | ✅ 已注册 | ✅ 有 | 同上 |
| `swap_object_tool` | ❌ 已注释 | ❌ 无 | 仅 VACE 本地模式，彻底不可用 |
| `recolor` | ❌ 已注释 | ❌ 无 | 仅 VACE 本地模式，彻底不可用 |
| `long_video_edit` | ❌ 已注释 | ❌ 无 | 依赖上述 6 个工具，不可用 |

**失败链路分析（以 `depth_modify` 为例）：**
```
用户请求 → Act Agent → depth_modify(prompt, video)
  → model = config["depth_modify"] = "vace"
  → 进入 VACE 分支
  → subprocess.run(["python", "vace/vace_preproccess.py", ...], cwd=VACE_HOME)
  → VACE_HOME = "../../model/VACE" (目录不存在)
  → FileNotFoundError / subprocess.CalledProcessError
  → 返回 {'success': False, 'error': '...'}
```

---

#### 6.2.2 Sa2VA-4B（视频引用分割模型）

| 项目 | 详情 |
|------|------|
| **配置键** | `video_tracking.sa2va_model_path`（yaml）+ `VIDEO_TRACK_SA2VA_PATH`（.env） |
| **当前状态** | `""`（空字符串）— **未部署** |
| **模型来源** | HuggingFace: `ByteDance/Sa2VA-4B` |
| **GPU 要求** | NVIDIA GPU，建议 ≥24GB 显存（bfloat16 加载） |

**受影响的 MCP 工具（1个）：**

| 工具 | 注册状态 | 有云端 Fallback? | 缺失后果 |
|------|---------|-----------------|----------|
| `video_referring_segmentation` | ✅ 已注册 | ❌ 无 | **彻底不可用** |

**失败链路分析：**
```
用户请求 → Act Agent → video_referring_segmentation(prompt, video_path)
  → path = config["sa2va_model_path"] = ""
  → AutoModel.from_pretrained("", ...)
  → HuggingFace Hub 尝试下载或找本地路径 ""
  → OSError / HFValidationError: "path '' is not a valid model identifier"
  → 返回 {'success': False, 'error': '...'}
  → GPU 显存未清理（参见 #3.2）
```

**注意：** 该模型**每次调用都重新加载**（在函数内部 `from_pretrained`），加载时间可能长达 1-2 分钟，且每次占用大量显存。即使模型部署到位，这也是一个严重的性能问题——建议改为常驻内存的单例服务模式。

---

#### 6.2.3 SAM 2.1（视频全量分割模型）

| 项目 | 详情 |
|------|------|
| **配置键** | `video_tracking.sam_model_path`（yaml）+ `VIDEO_TRACK_SAM_PATH`（.env） |
| **当前状态** | `""`（空字符串）— **未部署** |
| **影响范围** | `video_all_segmentation` 函数 |

**受影响函数分析：**
- `video_all_segmentation` 已被 `# @mcp.tool()` 注释掉（`video_tracking.py:137-138`），**不作为 MCP 工具对外暴露**
- 但函数体内代码仍引用该模型路径：`model = SAM(config["sam_model_path"])`
- **结论**：影响较小，该功能本就不在对外 API 中

---

### 6.3 云端 API Key 依赖（3个 — 全部缺失/异常）

#### 6.3.1 LLM API Key（核心链路 — 缺失则整个系统瘫痪）

| 项目 | 详情 |
|------|------|
| **配置键** | `llm.openai_api_key`（yaml）+ `LLM_OPENAI_API_KEY`（.env） |
| **当前状态** | `""`（空字符串）— **未配置** |
| **调用方** | Plan Agent（`univa_agent.py:91-99`）、Act Agent（`univa_agent.py:234-263`）、所有 LLM 辅助函数（`query_llm.py`） |

**后果严重等级：🔴 致命**

这是**系统核心链路**——Plan Agent 和 Act Agent 都依赖 LLM 来生成执行计划和执行工具调用。如果 Key 缺失：

1. Plan Agent 无法生成执行计划 → `generate_plan()` 失败 → 整个任务无法开始
2. Act Agent 无法执行工具调用 → `execute_step()` 失败 → 所有 MCP 工具无法被调用
3. `query_llm.py` 中所有辅助函数（`audio_prompt_gen`, `speech_prompt_gen`, `storyboard_generate`, `refine_gen_prompt` 等）全部失败
4. 视频生成链路中的 storyboard 生成（`storyvideo_gen`）依赖 `storyboard_generate` → LLM 不可用 → 无法生成故事板 → 整个 storyvideo 功能不可用

**结论**：LLM API Key 是系统启动的**硬性前置条件**，没有它系统等于空壳。

---

#### 6.3.2 ARK API Key（火山引擎 — 缺失则所有生成功能瘫痪）

| 项目 | 详情 |
|------|------|
| **配置键** | `video_gen.ark_api` / `image_gen.ark_api` / `video_editing.ark_api` / `audio_gen.ark_api`（yaml，4处均空） + `ARK_API_KEY`（.env） |
| **当前状态** | `""`（空字符串）— **未配置** |
| **依赖服务** | 火山引擎 Ark（豆包 Seedance/Seedream） |

**受影响工具（覆盖全部生成类功能）：**

| 模块 | 工具 | 受影响 |
|------|------|--------|
| `video_gen` | `text2video_gen`, `image2video_gen`, `storyvideo_gen`, `entity2video`, `video_extension`, `frame2frame_video_gen` | ❌ 全部不可用 |
| `image_gen` | `text2image_generate`, `image2image_generate`, `sequential_image_gen` | ❌ 全部不可用 |
| `audio_gen` | `generate_audio_for_video_tool`, `generate_speech` | ❌ 全部不可用 |
| `video_editing` | `depth_modify`, `style_transfer`, `pose_reference`, `repainting` | ❌ 云端 fallback 也失败 |

**结论**：即便 LLM Key 可用、Plan/Act Agent 正常生成计划，执行阶段的工具调用将全部因 API Key 缺失而失败。

---

#### 6.3.3 AIZEX API Key（图片上传外链 — 已泄露）

| 项目 | 详情 |
|------|------|
| **文件** | `utils/image_upload.py:16` |
| **当前状态** | Bearer Token 硬编码在源码中 — **已泄露，需立即重置** |
| **影响范围** | `image_upload()` 函数（当前似乎未被 MCP 工具主动调用，但代码存在） |

**后果说明**：
- 当前该函数未被任何 MCP 工具主动 import 调用（搜索未被 `mcp_tools/` 引用）
- 但 Token 已硬编码暴露，任何拿到源码的人可滥用该 Token
- **建议**：立即在 AIZEX 后台重置 Token，并改为环境变量注入

---

### 6.4 系统级依赖

| 依赖 | 必需性 | 当前状态 | 缺失后果 |
|------|--------|---------|----------|
| **ffmpeg** | 🔴 必需 | 有 fallback（`imageio-ffmpeg`） | `merge_videos`、`split_video_by_windows`、`long_video_edit` 均依赖 ffmpeg。无 ffmpeg 时视频拼接/剪辑完全不可用 |
| **VACE 代码仓库** | 🟠 条件必需 | ❌ 目录 `../../model/VACE` 不一定存在 | 所有 VACE 类视频编辑工具的 subprocess 调用会失败 |
| **CUDA Toolkit** | 🟠 条件必需 | ⚠️ 取决于 GPU 是否存在 | Sa2VA 和 VACE 模型需要 CUDA |
| **decord** | 🔴 必需 | ⚠️ pip 依赖 | 视频帧读取核心库，缺失则所有视频理解/追踪功能崩溃 |
| **librosa** | 🟡 条件必需 | ⚠️ pip 依赖 | `speech_process.py` 中音频拉伸功能依赖 |
| **moviepy** | 🟡 条件必需 | ⚠️ pip 依赖 | `speech_process.py` 中音视频合成功能依赖 |
| **imageio + imageio-ffmpeg** | 🟡 条件必需 | ⚠️ pip 依赖 | `stitch_frames_to_video` 视频帧拼接依赖 |

---

### 6.5 已注释/未启用的功能

以下功能代码已编写完毕但因被注释掉 `@mcp.tool()` 装饰器而**不对外可用**：

| 文件 | 函数 | 代码行 | 功能描述 | 未启用原因（推测） |
|------|------|--------|---------|-------------------|
| `video_editing.py` | `swap_object_tool` | L42-208 | 视频对象替换（VACE） | VACE 模型未部署，无法使用 |
| `video_editing.py` | `recolor` | L336-450 | 视频重新着色（VACE） | 同上 |
| `video_editing.py` | `long_video_edit` | L845-1116 | 长视频智能编辑 | 依赖上述所有 VACE 工具 |
| `video_tracking.py` | `video_all_segmentation` | L137-165 | 视频全景分割（SAM 2.1） | SAM 模型未部署 |

---

### 6.6 备用 API 方案完全未接入

**文件**：`utils/wavespeed_api.py`（~1073 行代码）

| 函数 | 功能 | 当前引用状态 |
|------|------|-------------|
| `text_to_image_generate` | 文生图（flux-kontext） | ❌ 所有 mcp_tools 中 import 被注释 |
| `image_to_image_generate` | 图生图 | ❌ 同上 |
| `text_to_video_generate` | 文生视频（seedance-v1） | ❌ 同上 |
| `image_to_video_generate` | 图生视频（seedance-v1） | ❌ 同上 |
| `frame_to_frame_video` | 首尾帧视频 | ❌ 同上 |
| `audio_gen` | 音频生成（mmaudio-v2） | ❌ 同上 |
| `speech_gen` | 语音合成（minimax） | ❌ 同上 |
| `vace_api` | VACE 云端 API | ❌ 同上 |
| `runway_video_editing` | Runway 视频编辑 | ❌ 同上 |
| `seedream_v4_edit` | Seedream V4 编辑 | ❌ 同上 |
| `seedream_v4_sequential_edit` | Seedream 序列编辑 | ❌ 同上 |
| `hailuo_i2v_pro` | 海螺图生视频 | ❌ 同上 |

**问题**：
1. 该文件中的 12 个函数全部存在与 Seedance_api.py 相同的**无限轮询无超时**问题
2. 作为备选 API 方案完全未接入，属于**死代码**
3. 如果将来要启用 WaveSpeed 作为备选方案，需要先修复超时问题、统一返回格式

---

### 6.7 StoryVideo 音频融合功能未实现

**文件**：`mcp_tools/video_gen.py:173-193`

```python
# 这个函数没有做音频生成的融合？而且为了保证一致性一般音频生成要
# 在视频完整后进行吧，这里暂时没看出他们的实现逻辑是什么。
# TODO: 5.audio integration
```

**问题**：`storyvideo_gen` 工具的流程中，第 5 步"音频集成"整个被注释掉，最终的合并视频是无音频的。注释中明确指出开发者自己也未想清楚实现逻辑。

**影响**：`storyvideo_gen` 生成的视频没有声音（无背景音效、无旁白）。

---

### 6.8 功能可用性总结矩阵

| 功能模块 | 可用性 | 阻断因素 |
|---------|--------|---------|
| **Plan Agent（计划生成）** | ❌ 不可用 | LLM API Key 未配置 |
| **Act Agent（计划执行）** | ❌ 不可用 | LLM API Key 未配置 |
| **Text2Video（文生视频）** | ❌ 不可用 | ARK API Key 未配置 |
| **Image2Video（图生视频）** | ❌ 不可用 | ARK API Key 未配置 |
| **StoryVideo（故事视频）** | ❌ 不可用 | LLM + ARK Key 均未配置，且无音频 |
| **Video Extension（视频续写）** | ❌ 不可用 | 依赖 image2video → ARK Key |
| **Frame2Frame（首尾帧视频）** | ❌ 不可用 | ARK API Key 未配置 |
| **Merge Videos（视频拼接）** | ⚠️ 部分可用 | 不依赖外部 API，但需要 ffmpeg |
| **Text2Image（文生图）** | ❌ 不可用 | ARK API Key 未配置 |
| **Image2Image（图生图）** | ❌ 不可用 | ARK API Key 未配置 |
| **Sequential Image（序列图像）** | ❌ 不可用 | ARK API Key 未配置 |
| **Vision2Text（视频/图像理解）** | ❌ 不可用 | 依赖 `multimodal_query` → LLM API Key |
| **Video Referring Seg（分割）** | ❌ 不可用 | Sa2VA-4B 模型未部署 |
| **Depth Modify（深度编辑）** | ❌ 不可用 | VACE 模型未部署 + ARK fallback 也缺 Key |
| **Style Transfer（风格迁移）** | ❌ 不可用 | 同上 |
| **Pose Reference（姿态参考）** | ❌ 不可用 | 同上 |
| **Repainting（局部重绘）** | ❌ 不可用 | 同上 |
| **Audio for Video（视频配音频）** | ❌ 不可用 | ARK API Key 未配置 |
| **TTS（文字转语音）** | ❌ 不可用 | ARK API Key 未配置 |
| **Auth System（认证）** | ✅ 可用 | 不依赖外部服务 |
| **Admin API（管理接口）** | ✅ 可用 | 不依赖外部服务 |
| **Health Check** | ✅ 可用 | 不依赖外部服务 |

> **总结**：当前状态下，**仅有认证系统和健康检查端点可用**。所有核心功能（视频生成、编辑、理解、追踪）均因 API Key 或模型缺失而无法工作。

---

## 7. 总结与优先级建议

| 优先级 | 数量 | 关键项 |
|--------|------|--------|
| 🔴 Critical | 5 | API Token 泄露、eval() RCE、CORS 全开放、Admin 认证绕过、全局 CWD 修改 |
| 🟠 High | 6 | 轮询无超时、GPU 显存泄漏、CUDA 设备硬编码、单例并发安全、重复代码、api_key 缺失 |
| 🟡 Medium | 9 | 返回类型不一致、提前 return、冗余检查、导入路径、datetime 废弃、SDK Key 缓存、临时文件、函数签名、参数命名 |
| 🔵 Low | 8 | 注释混用、pycache gitignore、产物管理、Prompt 版本、缺少测试、日志硬编码、清理策略未实现 |
| ⚠️ 功能缺失 | 3 模型 + 3 Key | 2 个本地模型未部署 + 1 个模型路径未用 + VACE 仓库缺失 + LLM/ARK/AIZEX Key |

### 建议修复顺序

1. **立即修复** (本周内): #2.2 eval() RCE、#2.1 Token 泄露、#2.3 CORS 配置、#2.5 os.chdir()
2. **尽快修复** (本月内): #3.1 轮询超时、#3.2 GPU 清理、#3.6 api_key 缺失、#4.2 提前 return、#4.6 SDK Key
3. **功能恢复** (按顺序):
   - 配置 LLM API Key → 恢复 Plan/Act Agent 核心链路
   - 配置 ARK API Key → 恢复云端生成功能（视频/图像/音频/TTS）
   - 部署 Sa2VA-4B 模型 → 恢复视频引用分割
   - 部署 VACE 模型 + 代码仓库 → 恢复本地视频编辑
   - 取消注释已完成的 VACE 工具（`swap_object_tool`、`recolor`、`long_video_edit`）
4. **技术债务**: Low 级别问题可作为日常优化持续改进
