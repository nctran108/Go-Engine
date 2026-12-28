"""
Play against the Go agent on a REAL board.

    cd BoardRecognition
    python realtime.py                      # camera 0, you play black, random bot
    python realtime.py --camera 1 --human white --bot ../ac_v1.hdf5 --agent-type ac
    python realtime.py --camera some_video.mp4 --headless     # a recorded video, no window

Keys (window must be focused):   Esc quit   p pass   r resign

Order of things:
    SETUP   empty board in view -> find the grid ONCE, keep it, remember what every point looks like empty
    HUMAN   you put a stone down -> MoveDetector confirms it -> engine validates it -> agent answers
    AGENT   the agent's move is printed ("D4"); you place that stone for it; the camera confirms it

All the game decisions live in stones/gameloop.py (testable without a camera). This file only deals with
the camera, the window and the keys.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # repo root, for `go`
from go.gotypes import Player

import image_processing
from stones.detect import StoneRecognition, PRESETS, EMPTY, BLACK, WHITE
from stones.gameloop import RealtimeGame, loadBot, AGENT_TYPES

GRID = 19


def detectGrid(frame):
    """One frame -> (points, bright_lines) or None when the grid is not found / not 19 x 19.

    Works for dark lines on light wood AND light (gold) lines on dark wood (image_processing.findGrid).
    """
    try:
        _, (cols, rows), points, _, bright = image_processing.findGrid(frame)
    except RuntimeError:
        return None
    if (cols, rows) != (GRID, GRID):
        return None
    return points, bright


def gridInsideFrame(points, shape, margin=10):
    """True when every intersection (and a little room around it) lies inside the picture."""
    h, w = shape[:2]
    return bool((points[..., 0] >= margin).all() and (points[..., 0] <= w - 1 - margin).all()
                and (points[..., 1] >= margin).all() and (points[..., 1] <= h - 1 - margin).all())


def saveSetupDebug(frame, points, note):
    """Draw what the detector found (if anything) on the last frame -> data/realtime_debug/setup_debug.png."""
    out = frame.copy()
    if points is not None:
        h, w = out.shape[:2]
        for p in points.reshape(-1, 2):
            x, y = int(round(p[0])), int(round(p[1]))
            inside = 0 <= x < w and 0 <= y < h
            if inside:
                cv2.circle(out, (x, y), 4, (0, 0, 255), -1)
    cv2.putText(out, note, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    folder = Path(__file__).resolve().parent / "data" / "realtime_debug"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "setup_debug.png"
    cv2.imwrite(str(path), out)
    return path


def setup(camera, frames=15, min_good=5):
    """Read frames of the EMPTY board, lock the grid, return (points, empty_frames, bright_lines).

    The grid is the median over the frames that gave a 19 x 19 grid (steadier than one frame).
    `empty_frames` are kept so StoneRecognition.calibrate() can learn what every point looks like empty.
    """
    good_points, good_frames, polarity = [], [], []
    none_found = outside = read = 0
    last_frame, last_points = None, None
    for _ in range(frames):
        ok, frame = camera.read()
        if not ok:
            break
        read += 1
        last_frame = frame
        found = detectGrid(frame)
        if found is None:
            none_found += 1
        elif not gridInsideFrame(found[0], frame.shape):
            outside += 1                      # a 19 x 19 grid, but part of it is outside the picture: wrong or cut off
            last_points = found[0]
        else:
            good_points.append(found[0])
            good_frames.append(frame)
            polarity.append(found[1])
    if read == 0:
        raise RuntimeError("setup: the camera gave no frames")
    if len(good_points) < min_good:
        path = saveSetupDebug(last_frame, last_points,
                              "no grid: %d  grid outside picture: %d  of %d frames" % (none_found, outside, read))
        raise RuntimeError(
            "setup: usable 19 x 19 grid in only %d of %d frames (no grid found: %d, grid partly OUTSIDE the picture: %d).\n"
            "Is the whole EMPTY board in view, with all four edges inside the picture, and well lit?\n"
            "Look at %s to see what the detector saw." % (len(good_points), read, none_found, outside, path))
    bright = sum(polarity) > len(polarity) / 2          # majority vote: light lines on dark wood?
    return np.median(np.array(good_points), axis=0), good_frames, bright


def gridScore(frame, points, bright=False):
    """How much line pixel sits half-way between neighbouring intersections (where the grid lines run)."""
    mask = image_processing.PreProcessImage(bright_lines=bright).process(frame)
    mask = cv2.dilate(mask, np.ones((5, 5), np.uint8))           # forgive a 1-2 pixel wobble
    mids = np.concatenate([((points[:, :-1] + points[:, 1:]) / 2).reshape(-1, 2),
                           ((points[:-1] + points[1:]) / 2).reshape(-1, 2)])
    xs = np.clip(np.round(mids[:, 0]).astype(int), 0, mask.shape[1] - 1)
    ys = np.clip(np.round(mids[:, 1]).astype(int), 0, mask.shape[0] - 1)
    return float((mask[ys, xs] > 0).mean())


def gridStillAligned(frame, points, baseline, bright=False, keep=0.6):
    """False when the camera or the board moved: the line score fell below `keep` x the score at setup."""
    return gridScore(frame, points, bright) >= keep * baseline


def drawOverlay(frame, points, expected, lines):
    out = frame.copy()
    for r in range(points.shape[0]):
        for c in range(points.shape[1]):
            centre = (int(round(points[r, c, 0])), int(round(points[r, c, 1])))
            if expected[r, c] == EMPTY:
                cv2.circle(out, centre, 2, (160, 160, 160), -1)
            else:
                cv2.circle(out, centre, 9, (0, 200, 0) if expected[r, c] == BLACK else (0, 200, 255), 2)
    for i, text in enumerate(lines[-3:]):
        cv2.putText(out, text, (12, 28 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    return out


def run(cap, bot, human=Player.black, headless=False, check_every=15, max_frames=None, stones=None):
    """The camera loop. Returns the RealtimeGame so a test can look at the final position.

    `stones` is a StoneRecognition; default = the "gold_on_dark" board numbers (see stones/detect.py PRESETS)."""
    print("SETUP: keep the EMPTY board in view ...")
    points, empty_frames, bright = setup(cap)
    stones = stones or StoneRecognition()
    stones.calibrate(empty_frames, points)
    baseline = float(np.mean([gridScore(f, points, bright) for f in empty_frames[:3]]))
    game = RealtimeGame(bot, human=human)
    log = ["grid locked, you play " + human.name]
    print(log[0])

    n = 0
    while max_frames is None or n < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        n += 1
        if n % check_every == 0 and not gridStillAligned(frame, points, baseline, bright):
            log.append("camera or board moved - grid not aligned, press Esc and restart")
            print(log[-1])
        events = game.step(stones.process(frame, points))
        for e in events:
            print(e)
        log += events
        if not headless:
            cv2.imshow("go", drawOverlay(frame, points, game.expected(), log))
            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break
            if key == ord("p"):
                for e in game.humanPass():
                    print(e); log.append(e)
            if key == ord("r"):
                for e in game.humanResign():
                    print(e); log.append(e)
    if not headless:
        cv2.destroyAllWindows()
    return game


def openCamera(source):
    cap = cv2.VideoCapture(int(source) if str(source).isdigit() else source)
    if not cap.isOpened():
        raise RuntimeError("cannot open camera/video: %s" % source)
    # Auto exposure changes brightness when a hand enters the frame. If your camera allows it, fix it:
    #   cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1); cap.set(cv2.CAP_PROP_EXPOSURE, <value>)
    return cap


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", default="0", help="camera index or a video file")
    ap.add_argument("--human", choices=["black", "white"], default="black")
    ap.add_argument("--bot", default=None, help=".hdf5 agent file (default: random legal moves)")
    ap.add_argument("--agent-type", choices=AGENT_TYPES, default="prediction",
                    help="how the .hdf5 was made: ac_v1.hdf5 is 'ac' (default: prediction, as play_local.py)")
    ap.add_argument("--preset", choices=sorted(PRESETS), default="gold_on_dark",
                    help="thresholds for your board (see PRESETS in stones/detect.py)")
    ap.add_argument("--headless", action="store_true", help="no window (for videos / tests)")
    args = ap.parse_args(argv)
    cap = openCamera(args.camera)
    try:
        run(cap, loadBot(args.bot, args.agent_type), Player.black if args.human == "black" else Player.white, args.headless,
            stones=StoneRecognition(**PRESETS[args.preset]))
    except RuntimeError as err:                 # setup problems: print the explanation, not a traceback
        print("\n" + str(err))
        sys.exit(1)
    finally:
        cap.release()


if __name__ == "__main__":
    main()
