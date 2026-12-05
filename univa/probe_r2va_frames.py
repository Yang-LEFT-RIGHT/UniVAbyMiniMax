"""Probe: can H3 r2va honour prompt-designated first/last frames?

Feeds two visually distinct reference images (red cube, blue sphere) and asks the
model, in the prompt, to start exactly on image 1 and end on image 2. Then
measures how close the produced first/last frames are to each source image.

If this works, storyvideo_gen can pass character sheets *and* the previous shot's
last frame in one call — no tradeoff between consistency and continuity.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import cv2
import numpy as np

from utils import H3_api
from utils.env_utils import env_or_dotenv

OUT = os.path.join(HERE, "_probe_out")
os.makedirs(OUT, exist_ok=True)

CUBE = os.path.join(OUT, "ref.jpg")        # red cube
SPHERE = os.path.join(OUT, "wm_off.jpg")   # blue sphere
TARGET = os.path.join(OUT, "r2va_frames.mp4")

PROMPT = (
    "A single continuous studio shot on a seamless white background.\n"
    "START: the clip must begin on exactly the first reference image — one "
    "matte red cube centred on white, studio lighting.\n"
    "END: by the final frame the scene must have become exactly the second "
    "reference image — one glossy blue sphere centred on white.\n"
    "The transformation happens gradually across the clip. Camera locked, no "
    "cuts, no text, no extra objects."
)


def first_frame(path):
    cap = cv2.VideoCapture(path)
    ok, frame = cap.read()
    cap.release()
    return frame


def last_frame(path):
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, n - 1))
    ok, frame = cap.read()
    cap.release()
    return frame


def diff(a, b):
    if a is None or b is None:
        return float("nan")
    if a.shape != b.shape:
        b = cv2.resize(b, (a.shape[1], a.shape[0]))
    return float(np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32))))


def load_image(p):
    return cv2.imread(p)


def main():
    key = env_or_dotenv("AUTODL_API_KEY")
    result = H3_api.multimodal_reference_video_generate(
        api_key=key,
        prompt=PROMPT,
        reference_images=[CUBE, SPHERE],
        reference_videos=None,
        save_path=TARGET,
        duration=4,
        resolution="768P",
        ratio="16:9",
    )
    print("success:", result.get("success"))
    print("error  :", result.get("error"))
    if not result.get("success"):
        return

    cube, sphere = load_image(CUBE), load_image(SPHERE)
    f0, f1 = first_frame(TARGET), last_frame(TARGET)

    d_start_cube = diff(f0, cube)
    d_start_sphere = diff(f0, sphere)
    d_end_sphere = diff(f1, sphere)
    d_end_cube = diff(f1, cube)

    print(f"\nfirst frame  vs CUBE   : {d_start_cube:6.2f}")
    print(f"first frame  vs SPHERE : {d_start_sphere:6.2f}")
    print(f"last  frame  vs SPHERE : {d_end_sphere:6.2f}")
    print(f"last  frame  vs CUBE   : {d_end_cube:6.2f}")
    print("\nVERDICT:",
          "prompt-designated first/last frame WORKS"
          if (d_start_cube < d_start_sphere and d_end_sphere < d_end_cube)
          else "prompt-designated first/last frame did NOT take effect")


if __name__ == "__main__":
    main()
