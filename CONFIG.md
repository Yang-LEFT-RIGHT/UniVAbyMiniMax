# UniVA — Configuration Guide (配置指南)

## 目录结构

```
Video Agent new/                  # <-- 项目根目录 (建议用此名称)
├── UniVA/                        # UniVA 主项目
│   ├── .env                      # ★ 主要配置文件 (API Key + 模型路径)
│   ├── setup.bat                 # 首次安装脚本
│   ├── run_agent.bat             # 启动交互式 Agent
│   ├── run_server.bat            # 启动 HTTP API 服务器
│   ├── univa/                    # Python 包
│   │   ├── univa_agent.py        # 交互式 Agent 入口
│   │   ├── univa_server.py       # HTTP 服务器入口
│   │   ├── config/
│   │   │   ├── mcp_configs.json  # MCP 服务注册表
│   │   │   └── mcp_tools_config/
│   │   │       └── config.yaml   # MCP 工具配置 (路径相对于 univa/)
│   │   ├── mcp_tools/            # MCP 工具实现 (视频编辑/生成/跟踪等)
│   │   ├── utils/                # 工具函数
│   │   └── prompts/              # LLM 提示词模板
│   ├── Temp/                     # 临时文件 (自动创建)
│   └── Results/                  # 输出结果 (自动创建)
└── model/                        # 本地模型
    ├── Wan2.1-VACE-1.3B/         # ★ VACE 视频编辑模型 (7.1GB)
    └── VACE/                     # ★ VACE 代码仓库
```

---

## 一、必须配置 (Required)

### 1. API Keys — 编辑 `.env` 文件

打开 `UniVA/.env`，填入以下内容：

```ini
# ★ 必填: DeepSeek API Key（官方 API，不经过中转）
# 获取地址: https://platform.deepseek.com/api_keys
# 只需填这一个 Key —— Plan Agent、Act Agent，以及所有内部 LLM 调用
# （提示词优化、分镜生成、画质检查、偏差检测等）都用它。
DEEPSEEK_API_KEY=sk-your-real-deepseek-key-here

# ★ 必填: AutoDL 中转 Token（图像 + 视频生成都走它，一个 Token 通用）
# 获取地址: https://autodl.art/large-model/tokens （分组选「大模型」）
# 注意: 直接填 Token 原文，不要加 "Bearer " 前缀
AUTODL_API_KEY=your-autodl-token-here
AUTODL_AUTH_STYLE=raw

# 图像后端: doubao = AutoDL 中转的 doubao-seedream-5-0-flash
IMAGE_PROVIDER=doubao
DOUBAO_IMAGE_MODEL=doubao-seedream-5-0-flash
AUTODL_IMAGE_BASE=https://www.autodl.art/api/v1

# 视频后端: MiniMax-H3，经 AutoDL 按 MiniMax 原生路径转发
VIDEO_PROVIDER=autodl
VIDEO_BASE_URL=https://www.autodl.art/api/v1/minimax

# 独立配音(TTS)关闭: AutoDL 只转发视频接口，不转发 MiniMax 语音接口。
# 注意: H3 生成的视频自带音轨，不受此开关影响。
TTS_ENABLED=false
```

**两个生成后端的实际调用端点**（均已实测通过）：

| 能力 | 端点 | 模型 |
|------|------|------|
| 文生图 / 图生图 | `POST https://www.autodl.art/api/v1/images/generations` | `doubao-seedream-5-0-flash` |
| 视频（T2VA/I2VA/FL2VA/参考视频） | `POST https://www.autodl.art/api/v1/minimax/v2/video_generation` → `GET .../v2/query/video_generation/{task_id}` | `MiniMax-H3` |

**注意:**
- 文本 LLM 默认使用 **DeepSeek V4.1 Flash**（官方模型 ID 就是 `deepseek-flash`），
  经 OpenAI 兼容端点 `https://api.deepseek.com`。Plan/Act Agent 会自动复用
  `DEEPSEEK_API_KEY`，`PLAN_MODEL_API_KEY` / `ACT_MODEL_API_KEY` 留空即可。
- 想切回 MiniMax 官方直连：设 `IMAGE_PROVIDER=minimax`、
  `VIDEO_BASE_URL=https://api.minimaxi.com`，并把 `MINIMAX_API_KEY` 填回真实 Key。
- 想恢复独立配音：把 `VIDEO_BASE_URL` 指回 `https://api.minimaxi.com` 并设
  `TTS_ENABLED=true`（TTS 无法经 AutoDL 转发，实测其语音/文件接口返回 404）。
- DeepSeek V4.1 Flash 的**思考模式默认开启**，而推理 token 与正文共享
  `max_tokens` 预算；预算太小时会返回空内容。本项目对 JSON 抽取类短调用
  默认设 `DEEPSEEK_THINKING=disabled` 规避该问题（代码里还有一次自动重试兜底）。
- 自检命令：`cd UniVA/univa && python probe_autodl.py`（加 `--no-video` 可跳过视频）。
- 计费参考：生图 ¥0.108/次；H3 视频 768P ¥0.45/秒、2K ¥0.72/秒（会员价），
  输入视频按同时长同分辨率另行计费，输入图片 5 张内免费。

---

### 2. 本地模型路径 — 编辑 `.env` 文件

```ini
# ★ VACE 视频编辑模型 (已部署，修改为你的实际路径)
VIDEO_EDIT_MODEL_PATH=D:/PKU/Work/Video Agent new/model/Wan2.1-VACE-1.3B
```

---

## 二、可选模型部署 (Optional)

以下模型用于增强功能，**不部署不影响核心视频生成**：

| 模型 | 用途 | MCP 工具 | 大小 (约) |
|------|------|----------|-----------|
| Qwen2.5-VL-32B-Instruct | 视频/图像理解 (VLM) | video_understanding | 64 GB |
| BGE-VL-large | 视频检索 | video_understanding | 2 GB |
| Sa2VA-4B | 视频引用分割 | video_tracking | 8 GB |
| SAM 2.1 | 视频全量分割 | video_tracking | 1 GB |

如需部署，下载模型后在 `.env` 中设置对应路径：
```ini
VIDEO_UNDERSTAND_MODEL_PATH=/your/path/to/Qwen2.5-VL-32B-Instruct
VIDEO_RETRIEVER_MODEL_PATH=/your/path/to/BGE-VL-large
VIDEO_TRACK_SA2VA_PATH=/your/path/to/Sa2VA-4B
VIDEO_TRACK_SAM_PATH=/your/path/to/sam2.1_t.pt
```

不部署时这些工具会返回错误信息，不会影响其他功能。

---

## 三、迁移项目文件夹

当你把项目文件夹移动到另一台机器或重命名时：

### 步骤

**1. 重命名文件夹** (例如 `Video Agent - 副本` → `Video Agent new`)

**2. 修改 `.env` 中的绝对路径:**
```ini
VIDEO_EDIT_MODEL_PATH=D:/PKU/Work/Video Agent new/model/Wan2.1-VACE-1.3B
# 以及其他你部署的模型路径...
```

**3. 重新安装 Python 包:**
```bash
cd "D:/PKU/Work/Video Agent new/UniVA"
pip uninstall univa -y
pip install -e .
```

**4. 删除缓存配置 (如存在):**
```bash
rm -f ~/.config/univa/config.toml
```

> **说明:** 除模型路径外，代码中所有路径已改为相对路径，迁移时无需修改代码。

---

## 四、运行方式

### 方式一: 交互式 Agent (终端对话)

```bash
# Windows — 双击运行
run_agent.bat

# 或命令行
set PYTHONUTF8=1
cd UniVA
python -m univa.univa_agent
```

启动后在终端直接输入需求，例如:
```
User: Generate a 5-second video of a cat walking in a garden with warm sunlight.
```

### 方式二: HTTP API 服务器 (程序化调用)

```bash
# Windows — 双击运行
run_server.bat

# 或命令行
set PYTHONUTF8=1
cd UniVA
python -m univa.univa_server
```

启动后用 HTTP 请求调用:
```bash
curl -X POST http://localhost:8000/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Generate a video of a dog playing in the park"}'
```

返回 SSE 流式事件: `todo_progress` → `tool_start` → `tool_end` → `finish`

---

## 五、所有需要配置的地方一览

| 文件 | 配置项 | 类型 | 说明 |
|------|--------|------|------|
| `.env` | `DEEPSEEK_API_KEY` | **必填** | DeepSeek API Key (Plan/Act Agent + 全部内部 LLM 调用，官方直连) |
| `.env` | `AUTODL_API_KEY` | **必填** | AutoDL 中转 Token (图像 doubao + 视频 H3，一个 Token 通用) |
| `.env` | `IMAGE_PROVIDER` | 可选 | 图像后端：`doubao` (默认，AutoDL) 或 `minimax` (image-01) |
| `.env` | `DOUBAO_IMAGE_MODEL` | 可选 | 图像模型 ID (默认 `doubao-seedream-5-0-flash`) |
| `.env` | `AUTODL_IMAGE_BASE` | 可选 | 图像端点前缀 (默认 `https://www.autodl.art/api/v1`) |
| `.env` | `VIDEO_BASE_URL` | 可选 | 视频端点前缀 (默认 `https://www.autodl.art/api/v1/minimax`) |
| `.env` | `VIDEO_PROVIDER` | 可选 | 视频后端：`autodl` (默认) 或 `minimax` |
| `.env` | `VIDEO_RESOLUTION` | 可选 | H3 输出分辨率：`768p` (默认) 或 `2k` (贵 60%) |
| `.env` | `H3_USE_REFERENCE_VIDEO` | 可选 | 是否把上一段视频当参考视频传入 (默认 `false`，中转不支持且成本翻倍) |
| `.env` | `TTS_ENABLED` | 可选 | 独立配音开关 (当前 `false`；H3 自带音轨不受影响) |
| `.env` | `MINIMAX_API_KEY` | 可选 | 仅当切回 MiniMax 官方直连或恢复 TTS 时需要 |
| `.env` | `PLAN_MODEL_API_KEY` | 可选 | Plan Agent 专用 Key，留空则回退到 `DEEPSEEK_API_KEY` |
| `.env` | `ACT_MODEL_API_KEY` | 可选 | Act Agent 专用 Key，留空则回退到 `DEEPSEEK_API_KEY` |
| `.env` | `DEEPSEEK_MODEL` | 可选 | DeepSeek 模型 ID (默认 `deepseek-flash`) |
| `.env` | `DEEPSEEK_THINKING` | 可选 | `disabled` 关闭思考模式 (默认)，留空用服务端默认 |
| `.env` | `LLM_PROVIDER` | 可选 | 内部 LLM 提供方：`deepseek` (默认) 或 `minimax` |
| `.env` | `ARK_API_KEY` | 可选 | 火山引擎 API Key (遗留，仅旧 TTS 路径) |
| `.env` | `VIDEO_EDIT_MODEL_PATH` | **必填** | VACE 模型绝对路径 |
| `.env` | `VIDEO_UNDERSTAND_MODEL_PATH` | 可选 | Qwen2.5-VL 模型路径 |
| `.env` | `VIDEO_RETRIEVER_MODEL_PATH` | 可选 | BGE-VL 模型路径 |
| `.env` | `VIDEO_TRACK_SA2VA_PATH` | 可选 | Sa2VA 模型路径 |
| `.env` | `VIDEO_TRACK_SAM_PATH` | 可选 | SAM2.1 模型路径 |
| `.env` | `PLAN_MODEL_ID` | 可选 | Plan 模型名 (默认 MiniMax-M3) |
| `.env` | `ACT_MODEL_ID` | 可选 | Act 模型名 (默认 MiniMax-M3) |

> **重要:** `.env` 是唯一需要修改的配置文件。`config.yaml` 和 `mcp_configs.json` 中的相对路径由代码自动从 `.env` 覆盖，无需手动编辑。

---

## 六、首次安装

```bash
# 1. 克隆/解压项目到目标位置
# 2. 进入项目目录
cd "D:/PKU/Work/Video Agent new/UniVA"

# 3. 运行安装脚本 (Windows — 双击)
setup.bat

# 或手动执行:
pip install -e .
pip install "volcengine-python-sdk[ark]"

# 4. 编辑 .env 填入 API Key

# 5. 确保 VACE 模型已下载
cd ../model/Wan2.1-VACE-1.3B
git lfs pull

# 6. 启动!
run_agent.bat
```

---

## 七、故障排查

| 问题 | 解决方案 |
|------|----------|
| `ModuleNotFoundError: No module named 'univa'` | 运行 `pip install -e .` |
| `ModuleNotFoundError: No module named 'volcenginesdkarkruntime'` | 运行 `pip install "volcengine-python-sdk[ark]"` |
| 路径显示乱码 | 确保设置了 `PYTHONUTF8=1` 或使用 `.bat` 脚本启动 |
| VACE 模型找不到 | 检查 `.env` 中 `VIDEO_EDIT_MODEL_PATH` 路径是否正确 |
| ARK API 调用失败 | 检查 `.env` 中 `ARK_API_KEY` 是否正确 |
| 视频理解/跟踪工具报错 | 模型未部署，正常现象。部署对应模型后即可使用 |
| 短剧模式打印 emoji 报 `UnicodeEncodeError` | 设置 `PYTHONUTF8=1`，或用随附的 `.bat` 启动（代码已做兜底，旧环境仍建议设置） |

---

## 八、短剧生成模式

启动 `python -m univa.univa_agent` 后先选模式：`1` 许愿式生成（原行为）、`2` 短剧生成。

### 目录约定

```
univa/results/Drama/<项目名>/
├── script.txt              用户剧本（只允许一个 txt）
├── project.json / project_log.txt
├── info/                   bible / characters / props / episodes（均为 JSON）
├── characters/ props/      共用人物、物品库（jpg + 同名 txt 说明）
├── scenes/                 共用场景库 + 每集流程图 flow_<ep>.jpg
└── episodes/epNN/          plot.json / refs/ / shots/ / final/ / log.txt
```

### 流程

命名 → 放入剧本并回车 → 解析全局一致性要求 → 规划剧集与共用场景 →
选择集数范围 → 逐集：解析/复用资源 → 详细剧情 → 分镜 → 场景流程图 →
逐镜头生成 → 硬切合并。

「从原有项目开始」会先显示每集已生成状态，再让你选要补的集数。

> **关于时长**：每集**成片 60–120 秒**，但 H3 单次只有 **4–15 秒**。
> **切几个镜头、每个镜头几秒，由模型按叙事节奏自行决定**；程序只强制两条：
> 每镜 4–15 秒、总时长落在目标 ±15%（越界会带着实际秒数重问一次，仍越界才按比例缩放，
> 不会增删镜头）。生成是串行的，单镜头约 2.5–3 分钟，因此一集实际等待约 20–40 分钟
> ——**等待时间 ≠ 成片时长**。

### 相关环境变量

| 变量 | 默认 | 说明 |
|------|------|------|
| `DRAMA_DRY_RUN` | `false` | `true` 时用占位图/纯色片段，零成本验证目录与链路 |
| `STORY_FLOWCHART` | `true` | 许愿式是否生成场景流程图（短剧模式恒定开启） |
| `VIDEO_RESOLUTION` | `768p` | `2k` 则按 2K 生成（成本 +60%） |
| `DRAMA_BEAUTY_LEVEL` | `high` | 全局人物外形水准：`high` 高颜值 / `plain` 普通 / `ugly` 丑化；单个角色可在 `info/characters.json` 用 `beauty` 覆盖 |
| `DRAMA_BODY_PROPORTION` | `7.5-8 头身` | 全局头身比，写进人物三视图与每个镜头提示词 |
| `DRAMA_REFERENCE_MODE` | `first_video` | 后续镜头参考首镜视频与其尾帧；可选 `prev_frame` / `off` |
| `DRAMA_SHOT_RETRIES` | `2` | 单个镜头失败后的自动重试次数（0–4） |

### 外形标准优先级

```
角色 characters.json 的 beauty
  → 项目 info/bible.json 的 beauty_level
    → 环境变量 DRAMA_BEAUTY_LEVEL
      → 内置默认 high
```

头身比同理：`bible.body_proportion → DRAMA_BODY_PROPORTION → 7.5–8 头身`。
旧项目在「从原有项目开始」时会自动补齐这两项（`upgrade_library`），
即使不补，提示词端也会按上面的顺序兜底。

### 自测（不花钱）

```bash
cd UniVA
python _drama_selftest.py      # 结构 / 复用 / 流程图 / 合并
python _drama_wizard_test.py   # 交互向导
python _drama_resume_test.py   # 续做已有项目
```
