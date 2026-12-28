"""Real photos of the user's gold-on-dark board: data/empty.png (empty) and data/stones.png (9 stones).

The two shots were taken from different positions and in different light, so this checks the whole chain:
grid detection with light lines, the empty-board reference, colour-cast cancellation and the stone rule.
Run:  cd BoardRecognition && python -m pytest tests -q
"""
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
sys.path.insert(0, os.path.join(HERE, ".."))

cv2 = pytest.importorskip("cv2")
import image_processing
from go.goboard import Move
from go.gotypes import Player
import realtime
from stones.detect import StoneRecognition, PRESETS, EMPTY, BLACK, WHITE


def load(name):
    img = cv2.imread(os.path.join(DATA, name))
    if img is None:
        pytest.skip("missing " + name)
    return img


def truth_board():
    t = json.load(open(os.path.join(DATA, "ground_truth", "stones.json")))
    board = np.zeros((19, 19), int)
    for r, c in t["black"]:
        board[r, c] = BLACK
    for r, c in t["white"]:
        board[r, c] = WHITE
    return board


def test_grid_found_with_light_lines():
    for name in ("empty.png", "stones.png"):
        _, size, points, _, bright = image_processing.findGrid(load(name))
        assert size == (19, 19) and bright and points.shape == (19, 19, 2)


def test_truth_file_sits_on_the_stones():
    """Guards the 0-based counting: every stone in the file must be dark/bright, every other point must not."""
    img, truth = load("stones.png"), truth_board()
    points = image_processing.findGrid(img)[2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(float)
    at = lambda r, c: gray[int(round(points[r, c, 1])), int(round(points[r, c, 0]))]
    assert all(at(r, c) < 70 for r, c in np.argwhere(truth == BLACK))
    assert all(at(r, c) > 140 for r, c in np.argwhere(truth == WHITE))


def test_stones_against_ground_truth_with_empty_reference():
    empty, stones = load("empty.png"), load("stones.png")
    p_empty = image_processing.findGrid(empty)[2]
    p_stones = image_processing.findGrid(stones)[2]
    rec = StoneRecognition()                     # default numbers = gold_on_dark preset
    rec.calibrate(empty, p_empty)
    board = rec.process(stones, p_stones)
    truth = truth_board()
    wrong = np.argwhere(board != truth)
    assert len(wrong) == 0, "wrong points (row, col): %s" % wrong.tolist()
    assert (board == EMPTY).sum() == 361 - 9


def test_survives_a_colour_and_brightness_change():
    empty, stones = load("empty.png"), load("stones.png")
    p_empty = image_processing.findGrid(empty)[2]
    p_stones = image_processing.findGrid(stones)[2]
    rec = StoneRecognition()
    rec.calibrate(empty, p_empty)
    for gain in ((0.7, 0.7, 0.7), (1.3, 1.3, 1.3), (0.85, 1.0, 1.15), (1.15, 1.0, 0.85)):   # B, G, R
        shifted = np.clip(stones.astype(float) * np.array(gain), 0, 255).astype(np.uint8)
        assert (rec.process(shifted, p_stones) != truth_board()).sum() == 0, gain


class FakeCam:
    def __init__(self, frame, n=40):          # the first ~10 are used by warmUp()
        self.frames = [frame] * n

    def read(self):
        return (True, self.frames.pop()) if self.frames else (False, None)


def test_setup_locks_the_grid_on_the_empty_frame():
    import realtime
    points, frames, bright = realtime.setup(FakeCam(load("empty.png")))
    assert points.shape == (19, 19, 2) and bright and len(frames) >= 5
    assert realtime.gridInsideFrame(points, frames[0].shape)


def test_setup_explains_a_board_that_is_cut_off(tmp_path):
    """Board partly outside the picture (bottom rows cropped away): setup must fail with a clear message."""
    import realtime
    cut = load("empty.png")[:560].copy()          # the grid continues below row 560
    with pytest.raises(RuntimeError) as err:
        realtime.setup(FakeCam(cut))
    assert "setup_debug.png" in str(err.value) and ("OUTSIDE" in str(err.value) or "no grid found" in str(err.value))


def test_setup_rejects_a_grid_that_sticks_out_of_the_picture(monkeypatch):
    """The reported crash: a 19 x 19 grid was found but some intersections lie outside the frame."""
    import realtime
    empty = load("empty.png")
    good = image_processing.findGrid(empty)[2]
    bad = good.copy()
    bad[18, :, 1] += 400                         # bottom row pushed below the picture (height 900)
    monkeypatch.setattr(realtime, "detectGrid", lambda frame: (bad, True))
    with pytest.raises(RuntimeError) as err:
        realtime.setup(FakeCam(empty))
    assert "partly OUTSIDE the picture: 15" in str(err.value)


def test_findgrid_survives_a_partial_view_that_gives_degenerate_corners():
    """Regression: this crop of the empty board (part of the board in view) crashed with
    numpy.linalg.LinAlgError: Singular matrix. A bad frame must give RuntimeError ("not found"), not a crash."""
    crop = load("empty.png")[27:27 + 499, 228:228 + 1168]
    try:
        image_processing.findGrid(crop)
    except RuntimeError:
        pass


def test_findgrid_treats_a_detector_crash_as_not_found(monkeypatch):
    def boom(self, image, mask):
        raise np.linalg.LinAlgError("Singular matrix")
    monkeypatch.setattr(image_processing.BoardRecognition, "process", boom)
    with pytest.raises(RuntimeError):
        image_processing.findGrid(load("empty.png"))


def test_setup_skips_frames_where_the_detector_crashes_and_explains(monkeypatch):
    import realtime
    def boom(self, image, mask):
        raise np.linalg.LinAlgError("Singular matrix")
    monkeypatch.setattr(image_processing.BoardRecognition, "process", boom)
    with pytest.raises(RuntimeError) as err:
        realtime.setup(FakeCam(load("empty.png")))
    assert "no grid found: 15" in str(err.value)


def test_diagnose_explains_why_nothing_was_reported():
    import realtime
    from stones.tracker import MoveDetector
    det = MoveDetector()
    expected = np.zeros((19, 19), int)
    assert realtime.diagnose(expected, expected, det) is None
    one = expected.copy(); one[3, 3] = WHITE
    assert "white stone at row 3 col 3" in realtime.diagnose(one, expected, det)
    many = expected.copy(); many[:3, :3] = BLACK
    assert "hand in view" in realtime.diagnose(many, expected, det)


def test_live_loop_says_why_a_frame_with_many_stones_is_not_a_move(capsys):
    """stones.png has 9 stones at once: far more than max_changes, so no move may be accepted
    (it looks like a hand / camera bump) - and the terminal must say so instead of staying silent."""
    import realtime
    from go.gotypes import Player

    class Bot:
        def select_move(self, game_state):
            raise AssertionError("the bot must not be asked: no human move was accepted")

    empty, stones = load("empty.png"), load("stones.png")
    cam = FakeCam(empty, 0)
    cam.frames = [stones] * 40 + [empty] * 20          # read from the end: 20 empty frames for setup, then stones
    game = realtime.run(cam, Bot(), Player.black, headless=True, diag_every=5)
    out = capsys.readouterr().out
    assert (game.expected() != EMPTY).sum() == 0
    assert "[info]" in out and "points differ from the expected board" in out and "HUMAN plays" not in out


def test_frame_drift_tells_a_shift_from_a_brightness_change():
    import realtime
    ref = load("empty.png")
    dx, dy, ratio, _ = realtime.frameDrift(ref, np.roll(ref, 24, axis=1))
    assert abs(dx - 24) < 4 and abs(dy) < 4 and abs(ratio - 1) < 0.03
    dx, dy, ratio, _ = realtime.frameDrift(ref, (ref * 0.6).astype(np.uint8))
    assert abs(dx) < 3 and abs(dy) < 3 and 0.55 < ratio < 0.65
    assert "shifted" in realtime.driftMessage(ref, np.roll(ref, 24, axis=1))
    assert "brightness" in realtime.driftMessage(ref, (ref * 0.6).astype(np.uint8))


def test_live_loop_explains_and_saves_evidence_when_the_view_moves(capsys, monkeypatch, tmp_path):
    import realtime
    from go.gotypes import Player
    saved = []
    monkeypatch.setattr(realtime, "saveSnapshot", lambda *a: saved.append(1) or tmp_path / "live_x.png")
    monkeypatch.setattr(cv2, "imwrite", lambda *a, **k: True)

    class Bot:
        def select_move(self, game_state):
            raise AssertionError("no move expected")

    empty = load("empty.png")
    cam = FakeCam(empty, 0)
    cam.frames = [np.roll(empty, 30, axis=1)] * 40 + [empty] * 40       # setup sees the empty board, then the view shifts
    realtime.run(cam, Bot(), Player.black, headless=True, check_every=5)
    out = capsys.readouterr().out
    assert "grid not aligned" in out and "image shifted" in out and len(saved) == 2


def test_warmup_waits_for_the_brightness_to_settle():
    import realtime
    empty = load("empty.png")
    dark = (empty * 0.5).astype(np.uint8)
    cam = FakeCam(empty, 0)
    ramp = [dark] * 5 + [(empty * (0.5 + 0.05 * i)).astype(np.uint8) for i in range(10)]   # opening: dark, then brighter
    cam.frames = list(reversed(ramp + [empty] * 30))
    used = realtime.warmUp(cam)
    assert used >= 17            # not before the ramp has finished and 8 steady frames passed
    assert len(cam.frames) == 45 - used


def test_diagnose_says_where_and_why_many_points_differ():
    import realtime
    from stones.tracker import MoveDetector
    stones_rec = StoneRecognition()
    expected = np.zeros((19, 19), int)
    observed = expected.copy(); observed[4:9, 2:10] = BLACK
    feats = np.ones((19, 19, 2)); feats[4:9, 2:10, 0] = 0.3; feats[..., 1] = 0.05
    text = realtime.diagnose(observed, expected, MoveDetector(), feats, stones_rec)
    assert "40 points differ" in text and "rows 4-8, cols 2-9" in text and "40 too dark" in text


def test_live_loop_saves_evidence_when_many_points_differ(capsys, monkeypatch, tmp_path):
    import realtime
    from go.gotypes import Player
    saved = []
    monkeypatch.setattr(realtime, "saveSnapshot", lambda *a: saved.append(1) or tmp_path / "live_x.png")
    monkeypatch.setattr(cv2, "imwrite", lambda *a, **k: True)

    class Bot:
        def select_move(self, game_state):
            raise AssertionError("no move expected")

    empty, stones = load("empty.png"), load("stones.png")
    cam = FakeCam(empty, 0)
    cam.frames = [stones] * 60 + [empty] * 40
    realtime.run(cam, Bot(), Player.black, headless=True, diag_every=5)
    assert len(saved) == 2


def test_snap_moves_a_shifted_grid_back_onto_the_lines():
    img = np.full((520, 520, 3), 30, np.uint8)
    true = np.array([[[40 + 24 * c, 40 + 24 * r] for c in range(19)] for r in range(19)], np.float32)
    for line in list(true) + list(true.transpose(1, 0, 2)):
        cv2.polylines(img, [line.astype(int)], False, (120, 200, 220), 2)
    snapped = image_processing.snapToLines(img, true + (4, -3), bright=True)
    assert np.linalg.norm(snapped - true, axis=-1).max() < 1.5


def test_a_shiny_black_stone_far_from_the_camera_is_black():
    stones = StoneRecognition(**PRESETS["gold_on_dark"])
    ratio = np.array([0.75, 0.75, 1.0])       # measured: missed stone, shadow on bare wood, empty wood
    chroma = np.array([0.51, 0.20, 0.10])
    assert stones.classifyChange(ratio, chroma).tolist() == [BLACK, EMPTY, EMPTY]


def test_stones_on_the_board_are_noticed_without_an_empty_photo():
    img = cv2.imread(os.path.join(os.path.dirname(__file__), "..", "data", "webcam", "empty.png"))
    points, bright = realtime.detectGrid(img)
    points = image_processing.snapToLines(img, points, bright)
    assert not image_processing.coveredPoints(img, points, bright).any()
    for point, colour in (((3, 3), (235, 235, 235)), ((15, 15), (25, 25, 25))):
        x, y = points[point].astype(int)
        cv2.ellipse(img, (int(x), int(y)), (9, 6), 0, 0, 360, colour, -1)
    covered = image_processing.coveredPoints(img, points, bright)
    assert covered[3, 3] and covered[15, 15] and covered.sum() == 2


def test_the_game_waits_until_the_board_is_cleared(capsys):
    empty = cv2.imread(os.path.join(os.path.dirname(__file__), "..", "data", "webcam", "empty.png"))
    points, _ = realtime.detectGrid(empty)
    full = empty.copy()
    x, y = points[15, 3].astype(int)
    cv2.ellipse(full, (int(x), int(y)), (9, 6), 0, 0, 360, (25, 25, 25), -1)
    frames = [full] * 5 + [empty] * 10

    class Camera:
        def read(self):
            return (True, frames.pop(0)) if frames else (False, None)

    assert realtime.waitForClearBoard(Camera(), headless=True)
    out = capsys.readouterr().out
    assert out.index("take off all stones") < out.index("board is clear")
    assert not frames                        # it needed all ten clear frames


def test_a_new_game_starts_after_game_over_once_the_board_is_clear(capsys):
    empty = cv2.imread(os.path.join(os.path.dirname(__file__), "..", "data", "webcam", "empty.png"))

    class Camera:
        def __init__(self):
            self.left = 60

        def read(self):
            self.left -= 1
            return (self.left >= 0), empty.copy()

    class Passes:                            # the human (white) never moves; the agent passes, then we resign
        def select_move(self, game_state):
            return Move.resign()

    realtime.run(Camera(), Passes(), Player.white, headless=True)
    assert "NEW GAME" in capsys.readouterr().out


def test_top_view_puts_the_grid_square():
    img = cv2.imread(os.path.join(os.path.dirname(__file__), "..", "data", "webcam", "empty.png"))
    points, bright = realtime.detectGrid(img)
    points = image_processing.snapToLines(img, points, bright)
    picture, flat = realtime.topView(img, points)
    assert np.allclose(np.diff(flat[..., 0], axis=1), 32) and np.allclose(np.diff(flat[..., 1], axis=0), 32)
    # the lines really are there: every crossing of the flat picture still shows them
    assert not image_processing.coveredPoints(picture, flat.astype(np.float32), bright).any()
