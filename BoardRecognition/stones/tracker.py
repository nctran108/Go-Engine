"""
Real-time move detection: watch the camera, notice WHEN a player puts down ONE new stone,
and say WHERE. YOU WRITE the TODO bodies.

Key idea: do not re-read the whole board from scratch every frame. The engine already KNOWS
the position (GameState). So per frame we only ask:  "did exactly one new stone appear on an
empty intersection, and is it stable?"  That is much easier than a perfect 361-point classification,
and it is far more robust (hands, shadows and reflections cause flicker, not new stones).

Data flow (see NOTES.md, section "Real-time"):

    frame -> (locked grid) -> StoneRecognition.process -> observed (rows, cols) of EMPTY/BLACK/WHITE
          -> MoveDetector.update(observed, expected) -> a Point, or None
          -> engine: GameState.is_valid_move / apply_move
"""
import numpy as np
from .detect import EMPTY, BLACK, WHITE

import sys
from pathlib import Path

# repo root = two folders above this file (stones/ -> BoardRecognition/ -> Go-Engine/)
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from go.gotypes import Point, Player


def visionToEngine(r, c, rows=19):
    """Vision index (row 0 = TOP of the photo, col 0 = LEFT) -> engine Point(row, col), 1-indexed, row 1 = BOTTOM.

    CHECK this with your camera: if you view the board from the other side, rows/cols flip.
    The engine/GTP convention is in go/gtp/board.py (columns A..T without I, row 1 = bottom line).
    """
    return (rows - r, c + 1)
    raise NotImplementedError("TODO: return (rows - r, c + 1)  - then test it against a known stone")


def engineToVision(row, col, rows=19):
    """Inverse of visionToEngine (needed to show 'play here' hints and to check the AI's move)."""
    return (rows - row, col - 1)
    raise NotImplementedError("TODO")


def boardFromEngine(game_state, rows=19, cols=19):
    """Engine board -> (rows, cols) array of EMPTY/BLACK/WHITE in VISION coordinates (the 'expected' board).

    Hint: game_state.board.get(Point(row, col)) returns Player.black / Player.white / None.
    """
    out = np.zeros((rows, cols), int)
    for r in range(rows):
        for c in range(cols):
            er, ec = visionToEngine(r, c, rows)
            p = game_state.board.get(Point(er, ec))
            out[r, c] = BLACK if p == Player.black else WHITE if p == Player.white else EMPTY
    return out
    raise NotImplementedError("TODO")


class MoveDetector:
    def __init__(self, stable_frames=8, max_changes=3, max_misses=3):
        # A new stone must be seen at the SAME point for this many frames in a row before we believe it.
        # At 15 fps, 8 frames ~ half a second. Fixes flicker and a hand passing over the board.
        self.stable_frames = stable_frames
        # If more than this many intersections differ from expected, it is a hand / camera bump / lighting
        # change, NOT a move -> ignore the frame (or ask the user to resync).
        self.max_changes = max_changes
        self.candidate = None    # (row, col, colour) we are currently counting frames for
        self.count = 0
        # A dim stone can drop out of a frame or two; only forget it after more misses than this.
        self.max_misses = max_misses
        self.misses = 0

    def diff(self, observed, expected):
        """Intersections where the camera sees a stone that the engine does not have.

        Only look at: expected == EMPTY and observed in (BLACK, WHITE).
        Ignore 'stone missing' on purpose: captured stones are removed by hand later, and a stone
        hidden by a hand must not count as a capture.
        Returns a list of (row, col, colour).
        """
        rr, cc = np.nonzero((expected == EMPTY) & (observed != EMPTY))      # new stones only
        return [(int(r), int(c), int(observed[r, c])) for r, c in zip(rr, cc)]
        raise NotImplementedError("TODO")

    def update(self, observed, expected):
        """Call once per frame. Returns (row, col, colour) when a new stone is CONFIRMED, else None.

        Steps:
          (1) changes = self.diff(...)
          (2) too many changes?  -> hand/bump: reset candidate, return None
          (3) exactly one change? same as self.candidate -> count += 1, else start counting that one
          (4) zero changes?      -> reset candidate
          (5) count >= stable_frames -> return it (and reset so it is reported only once)
        Think about: what if two stones appear (a capture move plus a hand)? what if it is the WRONG colour?
        """
        disturbed = int((observed != expected).sum())                       # ANY mismatch: new, missing, wrong colour
        if disturbed > self.max_changes:                                    # (2) hand / bump
            self.candidate, self.count = None, 0; return None
        changes = self.diff(observed, expected)                             # (1)
        if not changes and self.candidate and self.misses < self.max_misses:  # (4) flicker: wait
            self.misses += 1; return None
        if len(changes) != 1:                                               # (4) none, or ambiguous
            self.candidate, self.count = None, 0; return None
        self.misses = 0
        if changes[0] == self.candidate: self.count += 1                    # (3) same one again
        else: self.candidate, self.count = changes[0], 1                    #     a different one
        if self.count >= self.stable_frames:                                # (5) confirmed
            move = self.candidate; self.candidate, self.count = None, 0; return move
        return None
        raise NotImplementedError("TODO")
