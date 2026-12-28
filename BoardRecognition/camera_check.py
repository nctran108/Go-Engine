"""
Camera alignment helper: see the camera, line the EMPTY board up, and watch the grid detector at work.

    cd BoardRecognition
    python camera_check.py                      # camera 0
    python camera_check.py --camera 1           # another camera
    python camera_check.py --dshow              # Windows: DirectShow backend (fixes slow start / black frames)
    python camera_check.py --width 1280 --height 720

Keys (the window must be focused):
    s        save the current frame to data/realtime_debug/  (send it to me if detection fails)
    Esc / q  quit

What you see:
    white rectangle   keep the whole board INSIDE it
    dots              the intersections the detector found: GREEN = good, ORANGE = found but sticks out of the picture
    top-left text     the status and what to do about it
When the status is green ("GRID OK") you can start  python realtime.py --camera 0
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

import image_processing

GRID = 19
DETECT_WIDTH = 800        # detection runs on a smaller copy of the frame: faster, and the grid is still found
MARGIN = 0.04             # the white guide rectangle: this fraction of the picture is kept free on every side


def analyse(frame, detect_width=DETECT_WIDTH):
    """One frame -> (status, points, bright, advice).

    status: "ok" | "outside" | "none"
    points: (19, 19, 2) in FULL-frame pixels, or None
    advice: a short sentence telling you what to change
    """
    h, w = frame.shape[:2]
    scale = min(1.0, detect_width / w)
    small = cv2.resize(frame, (int(w * scale), int(h * scale))) if scale < 1.0 else frame
    try:
        _, size, points, _, bright = image_processing.findGrid(small)
    except RuntimeError:
        return "none", None, False, ("No 19 x 19 grid found: show the WHOLE empty board, add light, avoid glare, "
                                     "keep the camera still and the board flat.")
    if size != (GRID, GRID):
        return "none", None, False, "Found a %d x %d grid, expected 19 x 19: is the whole board in view?" % size
    points = points / scale
    advice = outsideAdvice(points, frame.shape)
    if advice:
        return "outside", points, bright, advice
    return "ok", points, bright, "GRID OK - you can start realtime.py"


def outsideAdvice(points, shape, margin=10):
    """Which sides of the picture does the grid stick out of? '' when it is fully inside."""
    h, w = shape[:2]
    x, y = points[..., 0], points[..., 1]
    sides = []
    if x.min() < margin:
        sides.append("left")
    if x.max() > w - 1 - margin:
        sides.append("right")
    if y.min() < margin:
        sides.append("top")
    if y.max() > h - 1 - margin:
        sides.append("bottom")
    if not sides:
        return ""
    return "Board sticks out at the %s: move the camera back or shift the board." % " and ".join(sides)


def draw(frame, status, points, advice):
    out = frame.copy()
    h, w = out.shape[:2]
    mx, my = int(w * MARGIN), int(h * MARGIN)
    cv2.rectangle(out, (mx, my), (w - mx, h - my), (255, 255, 255), 2)
    colour = {"ok": (0, 200, 0), "outside": (0, 140, 255), "none": (0, 0, 255)}[status]
    if points is not None:
        for p in points.reshape(-1, 2):
            x, y = int(round(p[0])), int(round(p[1]))
            if 0 <= x < w and 0 <= y < h:
                cv2.circle(out, (x, y), max(3, w // 300), colour, -1)
    bar_h = 34 + 30 * (len(advice) // 70 + 1)
    cv2.rectangle(out, (0, 0), (w, bar_h), (0, 0, 0), -1)
    cv2.putText(out, {"ok": "GRID OK", "outside": "GRID PARTLY OUTSIDE", "none": "NO GRID"}[status],
                (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, colour, 2)
    for i in range(0, len(advice), 70):
        cv2.putText(out, advice[i:i + 70], (12, 58 + 28 * (i // 70)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return out


def snapshotPath():
    folder = Path(__file__).resolve().parent / "data" / "realtime_debug"
    folder.mkdir(parents=True, exist_ok=True)
    return folder / time.strftime("snapshot_%Y%m%d_%H%M%S.png")


def run(cap, show=True, every=5, max_frames=None):
    """Preview loop. Returns the last (status, advice) so a test can look at it."""
    last = ("none", None, False, "waiting for the first detection ...")
    n = 0
    while max_frames is None or n < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if n % every == 0:
            last = analyse(frame)
        n += 1
        if show:
            cv2.imshow("camera check - s: save, Esc: quit", draw(frame, last[0], last[1], last[3]))
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord("s"):
                path = snapshotPath()
                cv2.imwrite(str(path), frame)
                print("saved", path)
    if show:
        cv2.destroyAllWindows()
    return last[0], last[3]


def openCamera(index, width=None, height=None, dshow=False):
    source = int(index) if str(index).isdigit() else index
    cap = cv2.VideoCapture(source, cv2.CAP_DSHOW) if (dshow and isinstance(source, int)) else cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError("cannot open camera %s (try another index with --camera 1, or add --dshow on Windows)" % index)
    if width:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    if height:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    print("camera opened, frame size: %d x %d" % (cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    return cap


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", default="0", help="camera index (0, 1, ...) or a video file")
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--height", type=int, default=None)
    ap.add_argument("--dshow", action="store_true", help="Windows: use the DirectShow backend")
    args = ap.parse_args(argv)
    try:
        cap = openCamera(args.camera, args.width, args.height, args.dshow)
    except RuntimeError as err:
        print(err)
        sys.exit(1)
    try:
        run(cap)
    finally:
        cap.release()


if __name__ == "__main__":
    main()
