import asyncio, os, sys
sys.path.insert(0, os.getcwd())
os.environ.setdefault("UNIVA_SESSION_ID", "onertake")
from mcp_tools.video_gen import storyvideo_gen

async def main():
    r = await storyvideo_gen(
        prompt="一个大学生在阳光明媚的校园里接过一瓶冰镇可口可乐，喝一口，然后对着镜头笑。",
        mode="quality", target_duration=8, enable_audio=False,
        quality_preset="draft", single_take=True)
    print("\n=== RESULT ===")
    print("success:", r.success); print("output :", r.output_path); print("message:", r.message)

asyncio.run(main())
