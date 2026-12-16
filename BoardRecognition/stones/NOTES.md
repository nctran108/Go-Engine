# Stone detection - notes

Picture of the idea: `data/explain/F0_stone_pipeline.png`

## Pipeline (what your code should do)

```
photo + points (19x19x2, from BoardRecognition.intersections())
   |
   |  1. spacing()      local cell size at each point        (perspective: far cells are smaller)
   |  2. samplePatch()  small circle around the point        (radius = 0.35 x cell size)
   |  3. features()     patch -> numbers (brightness, colour, spread ...)
   |  4. classify()     numbers of ALL points -> EMPTY / BLACK / WHITE
   v
board (19x19 of 0/1/2)  ->  printBoard()  /  visualize.drawBoard()  /  later: SGF -> the Go engine
```

## Work plan

1. Fill in `data/ground_truth/11.json` by hand (look at `data/result/detected grid.png`).
   Without an answer key you cannot tell whether a change made things better.
2. `spacing()` -> run `python -m pytest tests -q`, then check with `visualize.drawPatches`.
3. `samplePatch()` and `features()` -> print the numbers for one known black / white / empty point.
4. `classify()` -> start with the simplest thing (thresholds), look at `data/stones_debug/stones.png`.
   Yellow rings = wrong answers (needs the ground truth).
5. Try the second photo (`data/Zrzut ekranu ...png`) - does it still work without changing numbers?

## Things the picture already shows (think about them)

- Black stones are easy (very dark), white stones are bright, but the wood changes brightness across the board.
- The stone does not sit exactly on the intersection in the photo: it is a 3-D ball seen at an angle,
  so it leans away from the camera. A circle exactly on the intersection may only half-cover it.
- Grid lines pass through every EMPTY patch, so "empty" is not uniformly wood-coloured.
- Edge and corner points have fewer neighbours (matters for `spacing()`).

## Reading

Closest to what you are building (classical OpenCV, per-intersection stone classification):
- gbr (skolchin): OpenCV board analyzer, HoughCircles for stones, colour-channel separation - https://github.com/skolchin/gbr
- CamKifu (ArnaudPel): OpenCV + a small Keras network for stone classification - https://github.com/ArnaudPel/CamKifu
- go-vision (nl3v): small OpenCV project that aims to output SGF - https://github.com/nl3v/go-vision

Papers (same family as the SGTM paper you already have):
- Corsolini & Carta, "A New Approach to an Old Problem: The Reconstruction of a Go Game through a Series of Photographs" - https://arxiv.org/abs/1508.03269
- "VideoKifu, or the automatic transcription of a Go game" - https://arxiv.org/abs/1807.01577
- "Moving to VideoKifu: the last steps toward a fully automatic record-keeping of a Go game" - https://arxiv.org/pdf/1701.05419
- Stanford CS231A report, single-image Go board reconstruction (good plain-language overview and related work) - https://web.stanford.edu/class/cs231a/prev_projects_2021/CS231A_Final_Project_Report.pdf

Deep-learning route (only if the classical way is not enough):
- VisualGo: CNN trained on Blender renders, two models (find board, then predict stones) - https://github.com/LuanAdemi/VisualGo
- Roboflow Universe datasets (labelled boards/stones, e.g. "Go Positions") - https://universe.roboflow.com/detect-rhm8j/go-positions-24ul8

Not checked in depth: I only read search summaries, not the repositories or papers themselves.

## Real-time play (the real goal)

```
 camera frame ──► locked grid (found ONCE on the empty board)
              ──► StoneRecognition.process        observed board
              ──► MoveDetector.update(observed, expected-from-engine)
                       │  one NEW stone, same spot, stable for ~8 frames, no hand in view
                       ▼
              engine: is_valid_move? ──► apply_move ──► agent.select_move ──► "play D4" (screen/voice)
                                                         human places the agent's stone ──► camera confirms
```

Design decisions worth reading about / thinking through:
- **Lock the grid once.** Re-detecting corners every frame is slow and jittery. Add a cheap "did the camera move?" check.
- **Compare with the engine's board, not with the previous frame.** The engine is the source of truth.
  Only "new stone on an expected-empty point" matters. Missing stones are ignored (captures, hands).
- **Debounce.** Require the same single change for N frames. A hand over the board = many changes -> ignore.
- **The agent has no arm.** The human puts the agent's stones down too. The camera must confirm the stone
  lands on the point the agent chose, otherwise warn.
- **Coordinates:** vision is 0-indexed, row 0 at the top. Engine is 1-indexed, row 1 at the bottom (GTP style). See `visionToEngine`.
- **Fix the camera:** fixed mount, fixed exposure + white balance, even light, no glare on white stones.
- **Fallback:** a keypress to "resync" (re-read the whole board and compare with the engine) and a manual way to enter a move.

Files: `stones/tracker.py` (MoveDetector + coordinate helpers) and `realtime.py` (the loop). Both are skeletons.
