"""Live end-to-end check of storyvideo_gen after the relay fixes.

Exercises: Phase 3 image refs (token fix), shot generation without reference
video, partial-failure reporting, and submit-error surfacing.
Approximate cost: ~¥5 (draft preset, 2 shots, audio off).
"""

import asyncio
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("UNIVA_SESSION_ID", "fixcheck")

from mcp_tools.video_gen import storyvideo_gen  # noqa: E402


async def main():
    resp = await storyvideo_gen(
        prompt="一个大学生在阳光明媚的校园里喝冰镇可乐，开心地笑。只要两个镜头。",
        mode="quality",
        target_duration=8,
        enable_audio=False,
        quality_preset="draft",
    )
    print("\n=== RESULT ===")
    print("success:", resp.success)
    print("output :", resp.output_path)
    print("message:", resp.message)


if __name__ == "__main__":
    asyncio.run(main())
