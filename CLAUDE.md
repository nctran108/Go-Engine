# Go-Engine — Claude Code context

## Go Board Recognition — Session Summary

Summarizes the work done in an earlier Claude chat (Oct 2026)
on the Go board detection part of this repo.

## Project

- Repo: `D:\study\Go-Engine` (GitHub: `nctran108/Go-Engine`, branch `computer-vision`)
- Folder for this work: `BoardRecognition/`
- Goal: from a camera photo, find the Go board's 4 corners, count the grid lines to know the
  board size (9x9 / 13x13 / 19x19), find all intersections, and later recognize black/white stones.
- Reference paper: `BoardRecognition/data/A_Robust_Algorithm_for_Go_Image_Recognition_in_Go_Game.pdf` (SGTM method)
- Test images: `BoardRecognition/data/11.png` (tilted photo, perspective) and
  `BoardRecognition/data/Zrzut ekranu 2020-04-11 o 15.42.14.png` (near top-down). Both are 19x19.

## How the user likes to work

- Learns best from **pictures/diagrams**, not long text. Pair explanations with images.
- Wants **step-by-step comments** in code (numbered steps that match explanation pictures).
- Interested in understanding *why*, not just getting working code.

## Problems in the original code (fixed)

1. `PreProcessImage` used a Laplacian on float64 and then cast with `.astype(np.uint8)` — negative
   values wrapped around, so the edge image was mostly noise.
2. `findFourCorners` used raw `cv2.HoughLinesP`, which returns hundreds of line fragments with
   no grouping, so corners and line counts could not be found reliably.

## Current pipeline (`BoardRecognition/image_processing.py`)

Run: `cd BoardRecognition && python board.py ./data/11.png`
Output: corners, board size (e.g. `19 x 19`), and a 19x19x2 array of intersections.
Debug images are written to `BoardRecognition/data/result/` (`line_mask.png`, `grid_component.png`,
`four corners.png`, `top_down_mask.png`, `detected grid.png`).

### `PreProcessImage.process(image)` -> line mask
1. Grayscale.
2. CLAHE (`clipLimit=2.0`, `tileGridSize=(8,8)`) to even out lighting/shadows.
3. Small Gaussian blur (3x3).
4. `cv2.adaptiveThreshold(MEAN_C, THRESH_BINARY_INV, block=max(15, min(h,w)//40 | 1), C=7)`
   -> dark grid lines become white.

### `BoardRecognition`
- `findGridComponent(mask)` — the grid is ONE connected white piece that encloses many
  similar-sized cells.
  1. `cv2.connectedComponentsWithStats(mask, connectivity=8)`
  2. skip pieces whose bounding box is < 15% of image width or height
  3. cut out the piece: `labels[box] == i`
  4. `cv2.findContours(..., RETR_CCOMP)` -> outer outlines + holes
  5. holes = contours with a parent (`hier[0][k][3] >= 0`)
  6. drop holes with area <= 20 px
  7. need >= 9 holes
  8. `med = median(hole areas)`
  9. score = count of holes with `0.3*med < area < 3*med`
  10. highest score wins -> returned as a mask
  On `11.png`: 1,112 pieces -> 4 big -> grid wins with score 311.
- `findFourCorners(mask)` — rough quad from convex hull + `approxPolyDP` (increase eps until 4 points),
  then for each side take outline points in the middle 90% near that side and fit a line with
  **RANSAC** (`ransacLine`, tol = max(2, 0.4% of diagonal), 300 iters, then `cv2.fitLine` on inliers).
  Corners = intersections of adjacent side lines. This ignores stones sitting on the edge lines.
  `orderCorners` returns tl, tr, br, bl (using min/max of x+y and y-x).
- `boardSize(mask)` — `getPerspectiveTransform` corners -> 900x900 square, `warpPerspective`,
  morphological OPEN with 30px horizontal / vertical bars (keeps only long lines, removes stones),
  then sum rows / columns into profiles and call `countLines`.
- `countLines(profile)` — normalize profile (z-score). For each candidate n in 5..25: ticks at
  `round(i * L/(n-1))`, window `r = max(2, min(0.2*step, L/120))`, `peaks` = max near each tick,
  `gaps` = max between ticks; `score = mean(peaks) - mean(gaps)`. Best n wins.
  The gap term is what rejects harmonics (10 or 7 would otherwise tie with 19 on a 19x19 board).
- `intersections()` — evenly spaced points in the square, mapped back to the photo with the
  inverse perspective transform. Shape `(rows, cols, 2)`.
- `process(image, mask)` -> `(corners, (cols, rows), points)`.

### `utils.py` changes
- New `writeImageWithGrid(image, corners, points, size, name)` (draws quad, lines, intersections).
- `writeImageWithPoints` now accepts plain (x, y) float points.

### Results / testing
- Both real photos -> 19x19, corners on the outer grid lines.
- Synthetic perspective boards (9x9, 13x13, 19x19 with stones on edges and corners) all detected
  correctly. **Not yet tested on a real 9x9 or 13x13 photo.**
- With a strong artificial shadow added, detection fails without CLAHE (5x22 / 12x19) but works
  with CLAHE (19x19).

## SGTM (paper's method) — `BoardRecognition/sgtm.py` (learning file, separate from the pipeline)

- Run: `python sgtm.py` -> pictures per step in `data/result/sgtm/`.
- Uses only "line through 2 points" and "intersection of 2 lines" (homogeneous coordinates,
  cross products; vanishing point gives the direction of grid lines through a point).
- Steps: (2) diagonals -> centre -> midline = line 9; (3) the 1/3 trick: line from Mid_line1[0]
  (1/4 top) to Mid_line[1] (1/2 bottom) crosses line from Corner[3] to Mid_line[0] at exactly
  u = 1/3 -> line 6; (4) midline of 0..6 -> line 3; mirror on the right -> 12, 15; (5) trisect
  each 3-cell strip -> all 19 lines; (7) rotate corners (start at Corner[1]) for horizontal lines;
  (8) 361 intersections.
- Matches `getPerspectiveTransform` grid to < 0.0001 px — same geometry.
- Why the main pipeline does not use SGTM: it **assumes 19x19** (cannot count lines / detect size)
  and the paper finds corners once on an empty board with a fixed camera.
- Note: the paper's step 5 text ("L[0], Corner[1], Corner[2], L[1]") looks like a typo;
  implemented as trisecting each 3-cell strip.

## Teaching pictures (`BoardRecognition/data/explain/`)

- `1_..4_*.png` — CLAHE (histogram, tiles, clip limit, why it matters with shadow test)
- `B0..B5_*.png` — pipeline overview, find grid, corners (RANSAC), flatten, count lines, SGTM vs ours
- `C0, C1_*.png` — SGTM steps and the 1/3 proof
- `D0..D2_*.png` — `connectedComponentsWithStats` explained (outputs, 4 vs 8 connectivity, use on board)
- `E0..E4_*.png` — `findGridComponent` step by step (numbers match code comments (1)-(11))

## Code comments

All functions in `image_processing.py` have numbered step comments; docstrings point to the
matching picture in `data/explain/`. Only comments changed — code verified identical by AST.

## Git state

The work above was committed on `computer-vision` (latest: "updated computer vision part").

## Next steps (not started)

- `PieceRecognition` class is still a stub: classify each intersection as empty / black / white
  (e.g. sample mean brightness in a small circle around each point from `intersections()`,
  compared with the board's wood colour; or k-means on the samples).
- Test on real 9x9 and 13x13 photos, and on live camera frames.
- Optional: restrict `candidate_sizes` to (9, 13, 19) if only standard boards are used.
