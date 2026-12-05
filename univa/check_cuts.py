"""Validate the cut-driven design end to end (15s ad, planner-chosen lengths).

Expected log signature:
  * shots keep varied durations (not a uniform 5s)
  * no "exact chain"/"keyframe" lines -> every shot is an independent cut
  * merge uses hard cuts (transitions all 0.0)
  * the shot prompt carries the "no background music" direction
"""

import asyncio
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("UNIVA_SESSION_ID", "cutscheck")

from mcp_tools.video_gen import storyvideo_gen  # noqa: E402


async def main():
    resp = await storyvideo_gen(
        prompt=(
            "15秒可口可乐校园广告：阳光校园里，男生递给女生一瓶冰镇可乐，"
            "两人碰瓶大笑，最后是可乐瓶在蓝天下的特写。需要人物对白，不要背景音乐。"
        ),
        mode="quality",
        target_duration=15,
        enable_audio=False,
        quality_preset="draft",
    )
    print("\n=== RESULT ===")
    print("success:", resp.success)
    print("output :", resp.output_path)
    print("message:", resp.message)


if __name__ == "__main__":
    asyncio.run(main())
