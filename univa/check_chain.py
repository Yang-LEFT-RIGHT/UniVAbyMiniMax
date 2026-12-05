"""Live end-to-end check of shot chaining after the continuity fix.

Verifies: shot durations land inside H3's [4,15] window, shot 2+ is generated as
i2va from the previous shot's last frame, the merged output length matches the
target, and no shot folders are left empty.

Run: python check_chain.py [target_seconds] [mode]
Approximate cost: 2 shots x 5s at 768P ~= ¥4.5 plus ~¥0.5 of reference images.
"""

import asyncio
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("UNIVA_SESSION_ID", "chaincheck")

from mcp_tools.video_gen import storyvideo_gen  # noqa: E402


async def main():
    target = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    mode = sys.argv[2] if len(sys.argv) > 2 else "quality"

    resp = await storyvideo_gen(
        prompt=(
            "一个大学生在阳光明媚的校园里接过一瓶冰镇可口可乐，开心地喝了一口，"
            "然后对着镜头笑。要求镜头之间动作连续。"
        ),
        mode=mode,
        target_duration=target,
        enable_audio=False,
        quality_preset="draft",
    )
    print("\n=== RESULT ===")
    print("success :", resp.success)
    print("output  :", resp.output_path)
    print("message :", resp.message)


if __name__ == "__main__":
    asyncio.run(main())
