"""Pictures for stone detection (finished helpers, so you can SEE your results while you work)."""
import os
import cv2
import numpy as np
from .detect import EMPTY, BLACK, WHITE

# BGR colours used to mark what the code decided (chosen to stand out on both stones and wood)
COLORS = {EMPTY: (160, 160, 160), BLACK: (0, 0, 255), WHITE: (0, 200, 0)}
OUT_DIR = "./data/stones_debug"


def drawBoard(image, points, board, truth=None, name="stones.png"):
    """Draw one dot per intersection coloured by the decision: red = black, green = white, grey = empty.
    If `truth` (same shape as board) is given, wrong answers get a big yellow ring."""
    out = image.copy()
    rows, cols = board.shape
    for r in range(rows):
        for c in range(cols):
            p = tuple(points[r, c].astype(int))
            cv2.circle(out, p, 7 if board[r, c] == EMPTY else 11, COLORS[int(board[r, c])], -1, cv2.LINE_AA)
            if truth is not None and truth[r, c] != board[r, c]:
                cv2.circle(out, p, 20, (0, 255, 255), 3, cv2.LINE_AA)
    os.makedirs(OUT_DIR, exist_ok=True)
    cv2.imwrite(os.path.join(OUT_DIR, name), out)
    return out


def drawPatches(image, points, radius, name="patches.png"):
    """Show the sampling circles. Use this FIRST to check that the circles sit on the stones/intersections.
    `radius` = array (rows, cols) from StoneRecognition.spacing(...) * patch_ratio."""
    out = image.copy()
    rows, cols = points.shape[:2]
    for r in range(rows):
        for c in range(cols):
            cv2.circle(out, tuple(points[r, c].astype(int)), max(1, int(radius[r, c])), (255, 0, 255), 1, cv2.LINE_AA)
    os.makedirs(OUT_DIR, exist_ok=True)
    cv2.imwrite(os.path.join(OUT_DIR, name), out)
    return out
