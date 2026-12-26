"""Run the whole thing: photo -> grid (existing code) -> stones (your code).

    cd BoardRecognition
    python run_stones.py                 # uses ./data/11.png
    python run_stones.py my_photo.png

Pictures are saved in ./data/stones_debug/ . Compare with data/ground_truth/<name>.json if it is filled in.
"""
import json
import os
import sys
import cv2
import numpy as np

import image_processing
from stones.detect import StoneRecognition, printBoard, EMPTY, BLACK, WHITE
from stones import visualize


def loadTruth(path, size):
    """Read data/ground_truth/<image name>.json -> (rows, cols) array, or None if it is not filled in."""
    name = os.path.splitext(os.path.basename(path))[0]
    f = os.path.join("data", "ground_truth", name + ".json")
    if not os.path.exists(f):
        return None
    d = json.load(open(f))
    if not d.get("black") and not d.get("white"):
        return None                      # template not filled in yet
    truth = np.zeros((size[1], size[0]), dtype=int)
    for r, c in d.get("black", []):
        truth[r, c] = BLACK
    for r, c in d.get("white", []):
        truth[r, c] = WHITE
    return truth


def main(path="./data/11.png"):
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)

    # --- existing, working part: grid ---
    mask = image_processing.PreProcessImage().process(image)
    corners, size, points = image_processing.BoardRecognition().process(image, mask)

    # --- YOUR part: stones ---
    stones = StoneRecognition()
    board = stones.process(image, points)
    printBoard(board)

    truth = loadTruth(path, size)
    visualize.drawBoard(image, points, board, truth)
    if truth is not None:
        wrong = int((truth != board).sum())
        print(f"{wrong} wrong out of {board.size} intersections")
    print("picture: ./data/stones_debug/stones.png")


if __name__ == "__main__":
    main(*sys.argv[1:])
