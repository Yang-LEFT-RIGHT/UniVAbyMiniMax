# UniVA 图像生成与文件夹管理问题修复方案

## 问题概览

从日志中诊断出 **2 大类问题**，共涉及 **4 个具体 bug**：

***

## 问题一：图像生成失败（2 个 bug）

### Bug 1.1 — 火山引擎模型未开通（服务侧配置问题）

**错误信息**：

```
Error code: 404 - ModelNotOpen
Your account 2100838977 has not activated the model doubao-seedream-5-0-260128.
Please activate the model service in the Ark Console.
```

**根因**：火山引擎 Ark 账号 `2100838977` 未在控制台开通 `doubao-seedream-5-0-260128`（Seedream 5.0）模型服务。API 返回 404，`Seedance_api.py` 中 `text_to_image_generate()` 返回 `None`。

**涉及文件**：`UniVA\univa\utils\Seedance_api.py` 第 65-67 行

```python
except Exception as e:
    logger.error(f"Error in text_to_image_generate: {e}")
    return None  # ← API 失败返回 None
```

**修复方案**：

1. **立即解决**：登录 [火山引擎 Ark 控制台](https://console.volcengine.com/ark)，为账号 `2100838977` 开通 `doubao-seedream-5-0-260128` 模型服务。
2. **增强错误提示**（代码改进）：在 `Seedance_api.py` 中解析 404 错误的 `ModelNotOpen` 码，返回更明确的错误信息：

```python
# Seedance_api.py — text_to_image_generate 改进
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
```

***

### Bug 1.2 — `image_url` 为 `None` 时仍调用 `download_image`（核心代码 bug）

**错误信息**：

```
INFO:mcp_tools.image_gen:Image URL: None
WARNING  Could not run function text2image_generate(...): Invalid URL 'None': No scheme supplied.
ERROR    requests.exceptions.MissingSchema: Invalid URL 'None': No scheme supplied.
```

**根因**：`image_gen.py` 中 `text2image_generate` 和 `image2image_generate` 两个 MCP 工具函数存在 **3 个防御性编码缺失**：

| 问题                         | 位置                   | 说明                                                                                      |
| -------------------------- | -------------------- | --------------------------------------------------------------------------------------- |
| 未检查 `image_url` 是否为 `None` | `image_gen.py:59-64` | API 失败返回 `None` 后直接传给 `download_image()`                                                |
| 未检查模型分支是否匹配                | `image_gen.py:57`    | 仅有 `if model=="doubao-seedream-5-0-260128"` 分支，不匹配时 `image_url` / `image_save_path` 未定义 |
| 始终返回 `success=True`        | `image_gen.py:67-71` | 即使下载失败、图片未生成，也返回成功                                                                      |

**涉及文件**：

| 文件                                   | 行号      | 问题                             |
| ------------------------------------ | ------- | ------------------------------ |
| `UniVA\univa\mcp_tools\image_gen.py` | 57-71   | `text2image_generate` 无错误处理    |
| `UniVA\univa\mcp_tools\image_gen.py` | 108-122 | `image2image_generate` 同样无错误处理 |
| `UniVA\univa\utils\image_process.py` | 20      | `download_image` 未校验 URL 有效性   |

**修复方案**：

#### A. 修复 `image_gen.py` — `text2image_generate`（第 30-71 行）

```python
@mcp.tool()
def text2image_generate(prompt: str) -> ToolResponse:
    model = image_gen_config.get("text_to_image")

    if model == "doubao-seedream-5-0-260128":
        api_key = image_gen_config.get("ark_api")
        if not api_key:
            return ToolResponse(
                success=False,
                message="ARK_API_KEY not configured. Please set it in .env file."
            )

        image_url = text_to_image_generate(api_key, prompt)

        # ✅ 新增：检查 API 是否返回有效 URL
        if not image_url:
            return ToolResponse(
                success=False,
                message=(
                    f"Image generation API returned no URL. "
                    f"Possible causes: (1) Model '{model}' not activated in Ark Console, "
                    f"(2) API key invalid, (3) Network error. "
                    f"Check logs for details."
                )
            )

        _time = datetime.now().strftime("%m%d%H%M%S")
        image_save_path = os.path.join(
            get_output_dir("image"),
            f"{_time}_{prompt[:30].replace(' ', '_')}.jpg"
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

    # ✅ 新增：处理未知模型的情况
    else:
        return ToolResponse(
            success=False,
            message=f"Unsupported text-to-image model: '{model}'. "
                    f"Supported models: doubao-seedream-5-0-260128"
        )
```

#### B. 同样修复 `image2image_generate`（第 77-122 行）

同上模式：增加 `image_url` 非空检查 + 下载异常捕获 + 未知模型分支。

#### C. 增强 `image_process.py` — `download_image`（第 8-28 行）

```python
def download_image(image_url, save_path="temp.jpg"):
    # ✅ 新增：URL 有效性前置校验
    if not image_url:
        raise ValueError("image_url is None or empty — cannot download.")

    if not isinstance(image_url, str) or not image_url.startswith(("http://", "https://")):
        raise ValueError(
            f"Invalid image URL: '{image_url}'. "
            f"URL must start with http:// or https://"
        )

    # 确保保存目录存在
    save_dir = os.path.dirname(save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    response = requests.get(image_url, stream=True)
    response.raise_for_status()

    with open(save_path, 'wb') as out_file:
        shutil.copyfileobj(response.raw, out_file)
```

***

## 问题二：输出文件夹管理 — 所有内容塞入 `test_interactive_session_001`

**现象**：所有生成内容全部存入 `results/test_interactive_session_001/` 目录下，不同任务未有效隔离。

**根因**：`univa_agent.py` 第 2344 行，交互式 CLI 模式中 **session\_id 被硬编码**：

```python
# univa_agent.py 第 2344 行
session_id = "test_interactive_session_001"
```

**完整调用链分析**：

```
main() [line 2344]
  └─ session_id = "test_interactive_session_001"   ← 硬编码，永不变化

execute_task(session_id, ...) [line 2114-2116]
  └─ os.environ["UNIVA_SESSION_ID"] = session_id
  └─ os.environ["UNIVA_TASK_ID"] = datetime.now().strftime("%Y%m%d_%H%M%S")  ← ✅ 每次正确生成

get_output_dir("image") [base.py line 91-106]
  └─ target = results / {session_id} / {task_id} / image
  └─ 结果：results/test_interactive_session_001/20260723_210000/image/
```

**问题本质**：

| 层级           | 当前行为                                              | 期望行为                                     |
| ------------ | ------------------------------------------------- | ---------------------------------------- |
| `session_id` | 硬编码 `"test_interactive_session_001"`              | 每次启动自动生成唯一 ID，或允许用户指定                    |
| `task_id`    | ✅ 每次任务自动生成时间戳                                     | 保持不变                                     |
| 目录结构         | `results/test_interactive_session_001/{task_id}/` | `results/{session_id}/{task_id}/` ✅ 结构正确 |

由于 `task_id` 已正确使用时间戳，**同一 session 内的不同任务其实是分目录存放的**。问题在于：如果多次启动 CLI 交互模式，所有启动的 session 都叫 `test_interactive_session_001`，导致不同运行批次的内容混在一起。

**涉及文件**：

| 文件                              | 行号     | 说明                                  |
| ------------------------------- | ------ | ----------------------------------- |
| `UniVA\univa\univa_agent.py`    | 2344   | session\_id 硬编码                     |
| `UniVA\univa\mcp_tools\base.py` | 91-106 | `get_output_dir` 使用 env var（本身逻辑正确） |

**修复方案**：

#### 方案一：自动生成 session\_id（推荐）

```python
# univa_agent.py main() 函数中，替换第 2344 行
from datetime import datetime

# 旧代码：
# session_id = "test_interactive_session_001"

# 新代码：自动生成唯一 session_id
session_id = f"interactive_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
print(f"📁 Session ID: {session_id}")
print(f"📁 Output directory: results/{session_id}/")
```

示例输出目录：`results/interactive_20260723_210500/20260723_210510/image/`

#### 方案二：允许用户自定义 session 名称

```python
# univa_agent.py main() 函数中
import sys

# 支持命令行参数指定 session 名称
if len(sys.argv) > 1:
    session_id = sys.argv[1]
else:
    session_id = f"interactive_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

print(f"📁 Session ID: {session_id}")
print(f"📁 Output: results/{session_id}/")
```

使用方式：`python univa_agent.py my_animation_project`

#### 方案三：每次任务启动时提示用户输入

```python
session_name = input("Session name (press Enter for auto-generated): ").strip()
if session_name:
    session_id = f"{session_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
else:
    session_id = f"interactive_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
```

***

## 附加发现：日志中的第三个错误

```
ERROR:__main__:Step 1 exception: 'str' object has no attribute 'get' (attempt 1)
```

这是 Bug 1.2 的**级联错误**。当 `text2image_generate` 因 `MissingSchema` 异常崩溃后，上层 ActAgent 收到的返回值是一个错误字符串而非 dict，后续代码尝试 `.get()` 时再次报错。**修复 Bug 1.2 后此错误自动消失。**

***

## 修复优先级 & 修改清单

| 优先级   | 文件                       | 修改内容                                                                       | 工作量  |
| ----- | ------------------------ | -------------------------------------------------------------------------- | ---- |
| 🔴 P0 | Ark 控制台                  | 开通 `doubao-seedream-5-0-260128` 模型                                         | 1 分钟 |
| 🔴 P0 | `mcp_tools/image_gen.py` | `text2image_generate` 和 `image2image_generate` 增加 None 检查 + 异常处理 + else 分支 | 20 行 |
| 🟡 P1 | `utils/image_process.py` | `download_image` 增加 URL 有效性前置校验 + 自动创建目录                                   | 10 行 |
| 🟡 P1 | `utils/Seedance_api.py`  | `ModelNotOpen` 错误码解析 + 友好提示                                                | 5 行  |
| 🟢 P2 | `univa_agent.py`         | 第 2344 行：动态生成 session\_id                                                  | 1 行  |

***

## 目录结构改进后示意

```
results/
├── interactive_20260723_210500/        # ← 第 1 次启动的 session
│   ├── 20260723_210510/                # ← 任务 1
│   │   └── image/
│   │       ├── 0723210510_主角参考图.jpg
│   │       └── 0723210520_场景图.jpg
│   └── 20260723_211000/                # ← 任务 2
│       └── image/
│           └── 0723211015_修改后的场景.jpg
├── interactive_20260724_093000/        # ← 第 2 次启动的 session
│   └── 20260724_093015/
│       └── image/
│           └── ...
└── web_api_20260724_150000/            # ← Web API 的 session
    └── ...
```

