"""
Play against the Go agent on a REAL board. Skeleton - YOU wire it up, one TODO at a time.

    cd BoardRecognition   (run from the repo root so `go` imports work:  PYTHONPATH=.. python realtime.py)

Loop:
    SETUP   empty board in view -> find corners/grid ONCE and keep them (do not re-detect every frame)
    HUMAN   wait for MoveDetector to confirm a stone -> engine.apply_move
    AGENT   engine picks a move -> show/say it ("D4") -> the human places the agent's stone for it
            -> the camera confirms the stone is at the right point -> continue
Things to decide: who plays black? what if the camera sees the wrong move? how does the human pass / resign?
"""
import cv2
import numpy as np

import image_processing
from stones.detect import StoneRecognition
from stones.tracker import MoveDetector, visionToEngine, boardFromEngine

# from go.goboard import GameState, Move
# from go.gotypes import Player, Point
# from go.agent.predict import load_prediction_agent     # same agent play_local.py uses


def setup(camera):
    """Grab frames of the EMPTY board and lock the grid.

    Returns (points, M): intersections in photo pixels (rows, cols, 2) and the perspective matrix.
    TODO: read a frame, run PreProcessImage + BoardRecognition.process (as board.py does), keep the result.
    Idea: average the result over several frames, and ask the user to confirm the picture.
    """
    raise NotImplementedError("TODO setup")


def gridStillAligned(frame, points):
    """Detect a bumped camera / moved board (otherwise every later answer is wrong).

    Idea: check that the stored grid lines still sit on dark line pixels in the current mask.
    """
    raise NotImplementedError("TODO (later)")


def main(camera_index=0):
    cap = cv2.VideoCapture(camera_index)
    # Fix exposure / white balance if the camera allows it - auto exposure changes brightness when a hand
    # enters the frame and breaks every brightness threshold:
    #   cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1); cap.set(cv2.CAP_PROP_EXPOSURE, ...)
    points, M = setup(cap)

    stones = StoneRecognition()
    detector = MoveDetector()
    # game = GameState.new_game(19); bot = load_prediction_agent(...)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        # observed = stones.process(frame, points)
        # expected = boardFromEngine(game, ...)
        # new = detector.update(observed, expected)
        # if new is human's turn and confirmed: validate with game.is_valid_move(...), then game = game.apply_move(...)
        # if it is the agent's turn: move = bot.select_move(game); print it; wait for the camera to confirm it
        cv2.imshow("go", frame)
        if cv2.waitKey(1) == 27:      # Esc
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
