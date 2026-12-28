"""
Play against the Go agent on a REAL board.

    cd BoardRecognition
    python realtime.py                      # camera 0, you play black, random bot
    python realtime.py --camera 1 --human white --bot ../ac_v1.hdf5 --agent-type ac
    python realtime.py --agent-type alphago            # the AlphaGo agent, networks from ../models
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
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # repo root, for `go`
from go.gotypes import Player

import image_processing
from stones.detect import StoneRecognition, PRESETS, EMPTY, BLACK, WHITE
from stones.gameloop import RealtimeGame, loadBot, AGENT_TYPES, AGENT_WAIT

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


def warmUp(camera, min_frames=10, max_frames=120, tol=0.01):
    """Read and throw away frames while the camera settles (auto exposure / white balance move the brightness
    for the first second or two). Stops when the mean brightness of the last 8 frames varies by less than `tol`."""
    means = []
    for _ in range(max_frames):
        ok, frame = camera.read()
        if not ok:
            break
        means.append(float(frame.mean()))
        if len(means) >= max(min_frames, 8):
            last = means[-8:]
            if (max(last) - min(last)) < tol * max(np.mean(last), 1.0):
                break
    return len(means)


def frameDrift(ref, frame):
    """How did `frame` change against the reference frame? -> (dx, dy, brightness_ratio, confidence)

    dx, dy : image shift in pixels (phase correlation; about 0 when the camera and board did not move)
    brightness_ratio : mean brightness now / then (about 1.0 when the light and exposure did not change)
    """
    scale = 320.0 / ref.shape[1]
    small = lambda im: cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), None, fx=scale, fy=scale).astype(np.float32)
    a, b = small(ref), small(frame)
    (dx, dy), conf = cv2.phaseCorrelate(a, b)
    return dx / scale, dy / scale, float(b.mean() / max(a.mean(), 1e-6)), float(conf)


def driftMessage(ref, frame):
    dx, dy, ratio, conf = frameDrift(ref, frame)
    parts = []
    if abs(dx) > 3 or abs(dy) > 3:
        parts.append("the image shifted by dx=%.0f dy=%.0f px (camera or board moved)" % (dx, dy))
    if abs(ratio - 1) > 0.08:
        parts.append("brightness is x%.2f compared with setup (light or auto-exposure changed)" % ratio)
    if not parts:
        parts.append("no clear shift (dx=%.0f dy=%.0f) and brightness x%.2f - a hand or an object over the board?" % (dx, dy, ratio))
    return "; ".join(parts)


def setup(camera, frames=15, min_good=5):
    """Read frames of the EMPTY board, lock the grid, return (points, empty_frames, bright_lines).

    The grid is the median over the frames that gave a 19 x 19 grid (steadier than one frame).
    `empty_frames` are kept so StoneRecognition.calibrate() can learn what every point looks like empty.
    """
    warmUp(camera)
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
    points = np.median(np.array(good_points), axis=0)
    empty = np.median(np.array(good_frames), axis=0).astype(np.uint8)       # less camera noise
    return image_processing.snapToLines(empty, points, bright), good_frames, bright


def topView(frame, points, cell=32, header=90, footer=36):
    """The board seen from straight above -> (picture, points in that picture).

    Only for the SCREEN: stones are still read from the camera frame. Row 0 (the far side) stays on top.
    """
    rows, cols = points.shape[:2]
    # (1) where every intersection should be in a flat picture, with one cell of margin around the grid
    r, c = np.mgrid[0:rows, 0:cols]
    flat = np.dstack([(c + 1) * cell, (r + 1) * cell]).astype(np.float32)
    # (2) the perspective transform that moves the camera's points there (fitted on all 361, not just 4)
    H, _ = cv2.findHomography(points.reshape(-1, 2), flat.reshape(-1, 2))
    board = cv2.warpPerspective(frame, H, ((cols + 1) * cell, (rows + 1) * cell))
    # (3) black bars above and below for the messages
    out = cv2.copyMakeBorder(board, header, footer, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    return out, flat + (0, header)


def drawCovered(frame, points, covered, text):
    """Red circle on every point that still has something on it."""
    out = frame.copy()
    for p in points[covered]:
        cv2.circle(out, (int(round(p[0])), int(round(p[1]))), 8, (0, 0, 255), 2)
    cv2.putText(out, text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    return out


def waitForClearBoard(camera, headless=False, clear_frames=10, give_up=150, view="top"):
    """Before the first game: wait until no stone (or hand) is on the board. False when the user pressed Esc.

    There is no grid and no empty-board photo yet, so every frame is checked on its own. If no grid
    can be found for `give_up` frames, return anyway: setup() then explains what is wrong.
    """
    clear = lost = 0
    told = None
    while clear < clear_frames and lost < give_up:
        ok, frame = camera.read()
        if not ok:
            break
        found = detectGrid(frame)
        if found is None:                                   # many stones or a hand can hide the grid
            lost, clear = lost + 1, 0
            points, covered = np.zeros((1, 1, 2)), np.zeros((1, 1), bool)
            message = "looking for the board: take all stones off"
        else:
            lost = 0
            points = image_processing.snapToLines(frame, *found)
            covered = image_processing.coveredPoints(frame, points, found[1])
            count = int(covered.sum())
            clear = 0 if count else clear + 1
            message = "take off all stones (%d point(s) still covered)" % count if count else "board is clear ..."
        if message != told:
            print("  " + message)
            told = message
        if not headless:
            picture, at = topView(frame, points) if view == "top" and found is not None else (frame, points)
            cv2.imshow("go - s: save snapshot, Esc: quit", drawCovered(picture, at, covered, message))
            if cv2.waitKey(1) & 0xFF == 27:
                return False
    return True


class FrameSmoother:
    """Running average of the camera frames: grain (sensor noise in dim light) cancels out, the board stays.

    weight = share of the newest frame. 0.4 means a new stone is 90 % "there" after 5 frames.
    """
    def __init__(self, weight=0.4):
        self.weight, self.mean = weight, None

    def add(self, frame):
        if self.mean is None or self.mean.shape != frame.shape:
            self.mean = frame.astype(np.float32)
        else:
            cv2.accumulateWeighted(frame, self.mean, self.weight)
        return cv2.convertScaleAbs(self.mean)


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


def explainMany(observed, expected, features, stones):
    """Where are the differing points and which rule flagged them? (shown when there are too many to be a move)"""
    differ = np.argwhere(observed != expected)
    rows, cols = differ[:, 0], differ[:, 1]
    text = "they are in rows %d-%d, cols %d-%d (labelled black %d, white %d)" % (
        rows.min(), rows.max(), cols.min(), cols.max(),
        int((observed[rows, cols] == BLACK).sum()), int((observed[rows, cols] == WHITE).sum()))
    if features is not None and stones is not None:
        ratio, chroma = features[..., 0].ravel(), features[..., 1].ravel()
        text += "; board-wide: %d too dark (ratio<%.2f), %d too bright (ratio>%.2f), %d colour change (chroma>%.2f), median ratio %.2f" % (
            int((ratio < stones.t_ref_black).sum()), stones.t_ref_black, int((ratio > stones.t_ref_bright).sum()), stones.t_ref_bright,
            int((chroma > stones.t_ref_chroma).sum()), stones.t_ref_chroma, float(np.median(ratio)))
    return text


def diagnose(observed, expected, detector, features=None, stones=None):
    """One sentence that says why no move was reported yet, or None when everything matches.

    observed / expected : (rows, cols) boards. detector : the MoveDetector. features : (rows, cols, 2) ratio, chroma.
    """
    differ = np.argwhere(observed != expected)
    if len(differ) == 0:
        return None
    names = {BLACK: "black", WHITE: "white", EMPTY: "empty"}
    if len(differ) > detector.max_changes:
        return ("%d points differ from the expected board (limit %d): a hand in view, the camera moved, or the "
                "light changed - the frame is ignored as 'not a move'. %s"
                % (len(differ), detector.max_changes, explainMany(observed, expected, features, stones)))
    new = [(int(r), int(c)) for r, c in differ if expected[r, c] == EMPTY and observed[r, c] != EMPTY]
    if not new and all(observed[r, c] == EMPTY for r, c in differ):
        return ("cannot see %d stone(s) that should be there, at (row, col) %s - your next move still counts"
                % (len(differ), [tuple(map(int, d)) for d in differ]))
    if len(new) != 1:
        return "%d point(s) differ but not exactly one NEW stone: %s" % (len(differ), [tuple(map(int, d)) for d in differ])
    r, c = new[0]
    text = "seeing a %s stone at row %d col %d; waiting for it to stay %d frames (now %d)" % (
        names[int(observed[r, c])], r, c, detector.stable_frames,
        detector.count if detector.candidate and detector.candidate[:2] == (r, c) else 0)
    if features is not None:
        text += " [ratio %.2f chroma %.2f]" % (features[r, c, 0], features[r, c, 1])
    return text


def drawOverlay(frame, points, expected, lines, observed=None, status=None):
    out = frame.copy()
    if observed is not None:                                  # what the camera reads: filled dots
        for r, c in np.argwhere(observed != EMPTY):
            centre = (int(round(points[r, c, 0])), int(round(points[r, c, 1])))
            cv2.circle(out, centre, 6, (255, 80, 0) if observed[r, c] == BLACK else (255, 0, 255), -1)
    for r in range(points.shape[0]):
        for c in range(points.shape[1]):
            centre = (int(round(points[r, c, 0])), int(round(points[r, c, 1])))
            if expected[r, c] == EMPTY:
                cv2.circle(out, centre, 2, (160, 160, 160), -1)
            else:
                cv2.circle(out, centre, 9, (0, 200, 0) if expected[r, c] == BLACK else (0, 200, 255), 2)
    for i, text in enumerate(lines[-3:]):
        cv2.putText(out, text, (12, 28 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    if status:
        cv2.putText(out, status, (12, out.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    return out


def saveSnapshot(frame, points, observed, features):
    """Frame with the points drawn + a text file with the numbers of every point the detector calls a stone,
    and of the 5 points that changed most. Send both to whoever debugs it."""
    folder = Path(__file__).resolve().parent / "data" / "realtime_debug"
    folder.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    cv2.imwrite(str(folder / ("live_%s.png" % stamp)), frame)
    cv2.imwrite(str(folder / ("live_%s_overlay.png" % stamp)), drawOverlay(frame, points, observed, [], observed))
    ratio, chroma = features[..., 0], features[..., 1]
    change = np.abs(np.log(np.clip(ratio, 1e-3, None))) + chroma
    lines = ["point (row, col): label, ratio, chroma   (label 0 empty, 1 black, 2 white)"]
    for idx in np.argsort(change.ravel())[::-1][:12]:
        r, c = divmod(int(idx), observed.shape[1])
        lines.append("(%2d, %2d): %d  ratio %.2f  chroma %.2f" % (r, c, observed[r, c], ratio[r, c], chroma[r, c]))
    lines.append("median ratio %.2f, 95th percentile chroma %.2f" % (np.median(ratio), np.percentile(chroma, 95)))
    (folder / ("live_%s.txt" % stamp)).write_text("\n".join(lines) + "\n")
    return folder / ("live_%s.png" % stamp)


def run(cap, bot, human=Player.black, headless=False, check_every=15, max_frames=None, stones=None, diag_every=30, view="top"):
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
    smoother = FrameSmoother()
    cleared = []                                    # frames of a cleared board after a game has ended
    evidence = [0]                                  # snapshots saved so far (shared: two sets in total)

    def saveEvidence(frame, observed):
        if evidence[0] >= 2:
            return
        evidence[0] += 1
        print("  saved", saveSnapshot(frame, points, observed, stones.features_),
              "- send me the live_*.png / _overlay.png / .txt files and empty_reference_*.png")
        cv2.imwrite(str(Path(__file__).resolve().parent / "data" / "realtime_debug" / ("empty_reference_%d.png" % evidence[0])),
                    empty_frames[-1])

    while max_frames is None or n < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        n += 1
        frame = smoother.add(frame)                 # everything below sees the less noisy picture
        if n % check_every == 0 and not gridStillAligned(frame, points, baseline, bright):
            why = driftMessage(empty_frames[-1], frame)
            log.append("grid not aligned: " + why)
            if evidence[0] < 3 or n % (check_every * 10) == 0:  # do not flood the terminal
                print(log[-1])
            saveEvidence(frame, stones.process(frame, points))
        if game.game.is_over():                     # next game: wait until every stone is off the board
            covered = image_processing.coveredPoints(frame, points, bright)
            cleared = [] if covered.any() else cleared + [frame]
            if len(cleared) >= 15:
                stones.calibrate(cleared, points)   # the light may have changed since the last game
                game = RealtimeGame(bot, human=human)
                cleared = []
                log.append("NEW GAME - you play " + human.name)
                print(log[-1])
            elif not headless:
                message = "game over - take off all stones (%d left), Esc quits" % covered.sum()
                picture, at = topView(frame, points) if view == "top" else (frame, points)
                cv2.imshow("go - s: save snapshot, Esc: quit", drawCovered(picture, at, covered, message))
                if cv2.waitKey(1) & 0xFF == 27:
                    break
            continue
        observed = stones.process(frame, points)
        events = game.step(observed)
        for e in events:
            print(e)
        log += events
        expected = game.expected()
        if game.phase == AGENT_WAIT:                            # the engine is ahead of the board: that is expected
            r, c, _ = game.pending
            note = "waiting for the agent's stone: place it at row %d col %d (the dot with the ring)" % (r, c)
        else:
            note = diagnose(observed, expected, game.detector, getattr(stones, "features_", None), stones)
        if note and not events and n % diag_every == 0:         # why nothing was reported (throttled)
            print("  [info] " + note)
            if "differ from the expected board" in note:
                saveEvidence(frame, observed)
        status = "stones seen: black %d white %d | differs from expected: %d (limit %d)" % (
            int((observed == BLACK).sum()), int((observed == WHITE).sum()),
            int((observed != expected).sum()), game.detector.max_changes)
        if not headless:
            picture, at = topView(frame, points) if view == "top" else (frame, points)
            cv2.imshow("go - s: save snapshot, Esc: quit", drawOverlay(picture, at, expected, log, observed, status))
            key = cv2.waitKey(1) & 0xFF
            if key == ord("s"):
                print("saved", saveSnapshot(frame, points, observed, stones.features_))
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


def openCamera(source, width=1280, height=720):
    live = str(source).isdigit()
    cap = cv2.VideoCapture(int(source) if live else source)
    if not cap.isOpened():
        raise RuntimeError("cannot open camera/video: %s" % source)
    if live:                                        # more pixels per cell = more to judge a stone by
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)    # (a camera that cannot do it keeps its own size)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        print("camera frame size: %d x %d" % (cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    # Auto exposure changes brightness when a hand enters the frame. If your camera allows it, fix it:
    #   cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1); cap.set(cv2.CAP_PROP_EXPOSURE, <value>)
    return cap


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", default="0", help="camera index or a video file")
    ap.add_argument("--width", type=int, default=1280, help="camera picture width to ask for")
    ap.add_argument("--height", type=int, default=720, help="camera picture height to ask for")
    ap.add_argument("--human", choices=["black", "white"], default="black")
    ap.add_argument("--bot", default=None, help=".hdf5 agent file (default: random legal moves); for alphago: the models folder")
    ap.add_argument("--agent-type", choices=AGENT_TYPES, default="prediction",
                    help="how the .hdf5 was made: ac_v1.hdf5 is 'ac' (default: prediction, as play_local.py)")
    ap.add_argument("--simulations", type=int, default=100,
                    help="alphago only: tree search size, more = stronger and slower")
    ap.add_argument("--preset", choices=sorted(PRESETS), default="gold_on_dark",
                    help="thresholds for your board (see PRESETS in stones/detect.py)")
    ap.add_argument("--view", choices=["top", "camera"], default="top",
                    help="show the board from above (default) or as the camera sees it")
    ap.add_argument("--headless", action="store_true", help="no window (for videos / tests)")
    args = ap.parse_args(argv)
    try:
        bot = loadBot(args.bot, args.agent_type, args.simulations)     # load first: fails before the camera opens
    except RuntimeError as err:
        print(err)
        sys.exit(1)
    cap = openCamera(args.camera, args.width, args.height)
    try:
        warmUp(cap)
        if not waitForClearBoard(cap, args.headless, view=args.view):   # stones left over from last time
            return
        run(cap, bot, Player.black if args.human == "black" else Player.white, args.headless,
            stones=StoneRecognition(**PRESETS[args.preset]), view=args.view)
    except RuntimeError as err:                 # setup problems: print the explanation, not a traceback
        print("\n" + str(err))
        sys.exit(1)
    finally:
        cap.release()


if __name__ == "__main__":
    main()
