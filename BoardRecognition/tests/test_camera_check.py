"""camera_check.py: the alignment helper (no camera needed; real frames from data/)."""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
cv2 = pytest.importorskip("cv2")
import camera_check as cc


def load(name):
    img = cv2.imread(os.path.join(HERE, "..", "data", name))
    if img is None:
        pytest.skip("missing " + name)
    return img


def test_full_board_is_ok():
    status, points, bright, advice = cc.analyse(load("empty.png"))
    assert status == "ok" and points.shape == (19, 19, 2) and bright and "OK" in advice


def test_cut_off_board_is_not_ok():
    assert cc.analyse(load("empty.png")[:560])[0] != "ok"


def test_blank_picture_gives_none():
    assert cc.analyse(np.full((480, 640, 3), 120, np.uint8))[0] == "none"


def test_outside_advice_names_the_sides():
    pts = np.zeros((19, 19, 2)); pts[..., 0] = np.linspace(-20, 500, 19); pts[..., 1] = np.linspace(5, 700, 19)[:, None]
    advice = cc.outsideAdvice(pts, (480, 640, 3))
    assert "left" in advice and "top" in advice and "bottom" in advice and "right" not in advice
    assert cc.outsideAdvice(np.full((19, 19, 2), 200.0), (480, 640, 3)) == ""


def test_run_loop_without_a_window():
    img = load("empty.png")
    class Cam:
        n = 0
        def read(self):
            self.n += 1
            return (True, img) if self.n <= 6 else (False, None)
    assert cc.run(Cam(), show=False, every=2)[0] == "ok"
