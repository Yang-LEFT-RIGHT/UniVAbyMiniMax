"""One-shot connectivity self-check for the AutoDL relay backends.

Run from the ``univa/`` directory:

    python probe_autodl.py            # image checks + a 4s/768P video check
    python probe_autodl.py --no-video # image checks only (cheaper)

It exercises exactly the code paths the MCP tools use, so a PASS here means the
tools' backends are wired correctly. Approximate cost of a full run:
two doubao images (~¥0.22) plus one 4s 768P H3 clip (~¥1.80).
"""

import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import requests

from utils.env_utils import env_flag, env_or_dotenv
from utils import H3_api

OUT_DIR = os.path.join(HERE, "_probe_out")
os.makedirs(OUT_DIR, exist_ok=True)

results = []


def check(label, ok, detail=""):
    results.append((label, ok, detail))
    print(("PASS  " if ok else "FAIL  ") + label + (f"  [{detail}]" if detail else ""))


def main():
    skip_video = "--no-video" in sys.argv

    # ── 0. Configuration ──────────────────────────────────────────────
    image_key = env_or_dotenv("AUTODL_API_KEY") or env_or_dotenv("IMAGE_API_KEY")
    provider = env_or_dotenv("IMAGE_PROVIDER", "minimax")
    video_base = H3_api.BASE_URL
    print(f"IMAGE_PROVIDER       = {provider}")
    print(f"AUTODL_IMAGE_BASE    = {env_or_dotenv('AUTODL_IMAGE_BASE')}")
    print(f"VIDEO_BASE_URL       = {video_base}")
    print(f"TTS_ENABLED          = {env_flag('TTS_ENABLED', True)}")
    print(f"AUTODL_API_KEY set   = {bool(image_key)} (len={len(image_key)})")
    print()

    if not image_key:
        check("AutoDL token present", False, "AUTODL_API_KEY missing in UniVA/.env")
        return

    api_key = image_key

    # ── 1. Text-to-image (doubao) ────────────────────────────────────
    t0 = time.time()
    url = H3_api.text_to_image_generate(
        api_key, "a single red cube on a plain white background, studio lighting",
        size="1024x1024",
    )
    check("text2image (doubao)", bool(url), f"{time.time() - t0:.1f}s")
    if not url:
        print("   reason:", H3_api.get_last_image_error())
        return

    # ── 2. Download it locally (also produces the i2i reference) ─────
    local_ref = os.path.join(OUT_DIR, "ref.jpg")
    try:
        resp = requests.get(url, timeout=120)
        resp.raise_for_status()
        with open(local_ref, "wb") as f:
            f.write(resp.content)
        check("download image", os.path.getsize(local_ref) > 0,
              f"{os.path.getsize(local_ref)} bytes")
    except Exception as e:
        check("download image", False, str(e))
        return

    # ── 3. Image-to-image with a LOCAL file (exercises base64 path) ──
    t0 = time.time()
    i2i_url = H3_api.image_to_image_generate(
        api_key, "make the cube bright blue, same composition", local_ref,
        size="1024x1024",
    )
    check("image2image (local file -> base64)", bool(i2i_url),
          f"{time.time() - t0:.1f}s")
    if not i2i_url:
        print("   reason:", H3_api.get_last_image_error())

    # ── 4. Storyboard-style 2K size (legacy pixel preset) ────────────
    t0 = time.time()
    big_url = H3_api.text_to_image_generate(
        api_key, "character turnaround sheet, front side back view, neutral pose",
        size="2048x2048",
    )
    check("text2image (legacy 2048x2048 size)", bool(big_url),
          f"{time.time() - t0:.1f}s")
    if not big_url:
        print("   reason:", H3_api.get_last_image_error())

    # ── 5. TTS must be disabled, not silently broken ─────────────────
    tts = H3_api.minimax_tts_generate(api_key, text="probe")
    check("TTS disabled guard", tts.get("success") is False
          and "disabled" in str(tts.get("error", "")).lower(),
          str(tts.get("error"))[:90])

    # ── 6. H3 video through the relay ────────────────────────────────
    if skip_video:
        print("\n(skipping video check)")
    else:
        t0 = time.time()
        out = os.path.join(OUT_DIR, "h3_probe.mp4")
        res = H3_api.text_to_video_generate(
            api_key,
            "A red cube slowly rotating on a white studio table, soft shadow.",
            save_path=out,
            duration=4,
            resolution="768p",
            ratio="16:9",
        )
        ok = bool(res.get("success")) and os.path.exists(out) and os.path.getsize(out) > 0
        check("H3 text2video (autodl relay)", ok,
              f"{time.time() - t0:.1f}s, {os.path.getsize(out) if os.path.exists(out) else 0} bytes")
        if not ok:
            print("   error:", res.get("error"))

    # ── summary ─────────────────────────────────────────────────────
    passed = sum(1 for _, ok, _ in results if ok)
    print(f"\n{passed}/{len(results)} checks passed"
          f"  (artifacts in {OUT_DIR})")
    sys.exit(0 if passed == len(results) else 1)


if __name__ == "__main__":
    main()
