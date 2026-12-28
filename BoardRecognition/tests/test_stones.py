"""Run:  cd BoardRecognition && python -m pytest tests -q      (pip install pytest)

These tests are skipped until you implement the methods / fill in data/ground_truth/11.json.
"""
import json
import numpy as np
import pytest

from stones.detect import StoneRecognition, PRESETS, EMPTY, BLACK, WHITE


def synthetic_board(rows=5, cols=5, spacing=40, stones=True):
    """A tiny fake photo: wood-coloured background, one black and one white disc. No camera needed."""
    import cv2
    img = np.full((rows * spacing + spacing, cols * spacing + spacing, 3), (90, 140, 190), np.uint8)  # wood (BGR)
    pts = np.array([[[spacing + c * spacing, spacing + r * spacing] for c in range(cols)] for r in range(rows)], np.float32)
    if stones:
        cv2.circle(img, tuple(pts[1, 1].astype(int)), 16, (20, 20, 20), -1)      # black stone at (1, 1)
        cv2.circle(img, tuple(pts[3, 2].astype(int)), 16, (235, 235, 235), -1)   # white stone at (3, 2)
    return img, pts


def test_spacing_is_about_the_grid_step():
    img, pts = synthetic_board()
    try:
        s = StoneRecognition().spacing(pts)
    except NotImplementedError:
        pytest.skip("spacing() not implemented yet")
    assert s.shape == pts.shape[:2]
    assert np.allclose(s, 40, atol=1)


def test_synthetic_board():
    img, pts = synthetic_board()
    try:
        board = StoneRecognition().process(img, pts)
    except NotImplementedError:
        pytest.skip("process() not implemented yet")
    assert board[1, 1] == BLACK
    assert board[3, 2] == WHITE
    assert (board == EMPTY).sum() == board.size - 2


def test_synthetic_board_with_empty_reference():
    """Same board, but calibrate() first on the EMPTY board: every point is compared with its own empty value."""
    empty, pts = synthetic_board(stones=False)
    img, _ = synthetic_board()
    rec = StoneRecognition(**PRESETS["light_wood"])      # tan wood: the white disc is about as bright as the wood
    rec.calibrate(empty, pts)
    board = rec.process(img, pts)
    assert board[1, 1] == BLACK
    assert board[3, 2] == WHITE
    assert (board == EMPTY).sum() == board.size - 2


def test_real_photo_against_ground_truth():
    pytest.importorskip("cv2")
    truth = json.load(open("data/ground_truth/11.json"))
    if not truth["black"] and not truth["white"]:
        pytest.skip("fill in data/ground_truth/11.json first")
    pytest.skip("TODO: run the full pipeline on data/11.png and compare with `truth` (see run_stones.py)")
