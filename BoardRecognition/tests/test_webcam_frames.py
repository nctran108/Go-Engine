"""The user's real webcam (640 x 480, dim light, gold lines on dark maroon wood, a bed behind the board).

data/webcam/empty.png            the empty board as the camera saw it
data/webcam/black_stone_patch.png  28 x 28 crop around a black stone at point (row 15, col 15), cut from a live frame

Findings these tests guard (from the user's debug files):
  * a black stone reads ratio 0.48-0.55, chroma 0.44-0.55 -> the old rule (ratio < 0.5 or chroma > 0.75) missed it
  * an arm over the board reads as ~80-120 bright "white stones" -> the frame must be ignored, not turned into moves
"""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "webcam")
sys.path.insert(0, os.path.join(HERE, ".."))

cv2 = pytest.importorskip("cv2")
import realtime
import image_processing
from go.gotypes import Player
from stones.detect import StoneRecognition, PRESETS, EMPTY, BLACK, WHITE

STONE_XY = (480, 304)            # point (15, 15) of this camera view


def frames():
    empty = cv2.imread(os.path.join(DATA, "empty.png"))
    patch = cv2.imread(os.path.join(DATA, "black_stone_patch.png"))
    if empty is None or patch is None:
        pytest.skip("webcam frames missing")
    x, y = STONE_XY
    stone = empty.copy()
    stone[y - 14:y + 14, x - 14:x + 14] = patch
    hand = stone.copy()
    cv2.ellipse(hand, (250, 190), (150, 60), 20, 0, 360, (150, 175, 235), -1)    # skin: much brighter than the wood
    return empty, stone, hand


class Cam:
    def __init__(self, seq):
        self.f = list(seq)[::-1]

    def read(self):
        return (True, self.f.pop()) if self.f else (False, None)


class Bot:
    def select_move(self, game_state):
        from go.goboard import Move
        from go.gotypes import Point
        return Move.play(Point(10, 10))


def test_grid_found_on_the_webcam_frame():
    empty, _, _ = frames()
    _, size, points, _, bright = image_processing.findGrid(empty)
    assert size == (19, 19) and bright
    assert np.allclose(points[15, 15], STONE_XY, atol=3)


def test_black_stone_is_read_as_black_with_the_default_numbers():
    empty, stone, _ = frames()
    points = image_processing.findGrid(empty)[2]
    rec = StoneRecognition()
    rec.calibrate([empty] * 5, points)
    board = rec.process(stone, points)
    assert board[15, 15] == BLACK and (board != EMPTY).sum() == 1


def test_dim_black_rule_numbers():
    rec = StoneRecognition()
    labels = rec.classifyChange(np.array([0.55, 0.48, 0.55, 0.80, 1.00, 3.3]),
                                np.array([0.55, 0.44, 0.20, 0.36, 0.05, 0.30]))
    assert list(labels) == [BLACK, BLACK, EMPTY, EMPTY, EMPTY, WHITE]      # dark+colour-changed = stone; a shadow (chroma 0.2) is not
    off = StoneRecognition(t_ref_dark=0.0).classifyChange(np.array([0.55]), np.array([0.55]))
    assert off[0] == EMPTY                                                  # t_ref_dark = 0 switches the rule off
    assert PRESETS["light_wood"]["t_ref_dark"] == 0.0


def test_hand_is_ignored_then_the_stone_is_accepted(capsys):
    empty, stone, hand = frames()
    game = realtime.run(Cam([empty] * 40 + [hand] * 20 + [stone] * 30), Bot(), Player.black, headless=True, diag_every=10)
    out = capsys.readouterr().out
    assert "points differ from the expected board" in out          # the hand was noticed and ignored
    assert out.index("HUMAN plays Q4") > out.index("points differ")  # ... and only afterwards the stone was accepted
    assert "AGENT plays K10" in out
    assert (game.expected() == BLACK).sum() == 1


def test_waiting_for_the_agents_stone_is_explained(capsys):
    empty, stone, _ = frames()
    realtime.run(Cam([empty] * 40 + [stone] * 40), Bot(), Player.black, headless=True, diag_every=10)
    out = capsys.readouterr().out
    assert "waiting for the agent's stone: place it at row 9 col 9" in out and "not exactly one NEW stone" not in out
