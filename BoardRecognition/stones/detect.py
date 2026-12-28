"""
Stone detection: for every intersection, decide EMPTY / BLACK / WHITE.

YOU WRITE THE BODY of every method marked TODO. The structure, the names and the
numbered steps are here so you can fill them in one at a time and run
`python run_stones.py` after each one to SEE what you did (see stones/visualize.py).

Input  : the photo + `points` from BoardRecognition.intersections()  -> shape (rows, cols, 2)
Output : an int array `board` of shape (rows, cols) with values EMPTY / BLACK / WHITE

Suggested order (each step is testable on its own, see NOTES.md for the pipeline picture):
  1. spacing()        how big is one cell at each point?   (needed to size the sampling patch)
  2. samplePatch()    cut a small circle around one point
  3. features()       turn that patch into a few numbers
  4. classify()       numbers -> EMPTY / BLACK / WHITE
  5. process()        loop over all rows x cols, return the board
"""
import numpy as np
import cv2

EMPTY, BLACK, WHITE = 0, 1, 2

# Board-specific numbers for the empty-board reference rule (see StoneRecognition.classifyChange).
# Use as  StoneRecognition(**PRESETS["light_wood"]).  Measured on the photos in data/, not universal:
#   gold_on_dark : data/empty.png + data/stones.png (dark maroon wood, black stones about as bright as the wood)
#   light_wood   : data/Zrzut ekranu ... .png        (tan wood, white stones about as bright as the wood)
PRESETS = {
    "gold_on_dark": dict(t_ref_bright=1.8, t_ref_chroma=0.75, t_ref_split=1.35, t_ref_dark=0.85, t_ref_dark_chroma=0.40),
    "light_wood":   dict(t_ref_bright=1.35, t_ref_chroma=0.12, t_ref_split=0.6, t_ref_dark=0.0),
}
SYMBOLS = {EMPTY: ".", BLACK: "X", WHITE: "O"}   # for printing the board in the terminal


class StoneRecognition:
    def __init__(self, patch_ratio=0.35, t_black=0.2, t_white_gray=0.8, t_white_spread=1.0,
                 t_ref_black=0.5, t_ref_bright=1.8, t_ref_chroma=0.75, t_ref_split=1.35,
                 t_ref_dark=0.85, t_ref_dark_chroma=0.40):
        # Radius of the sampling circle as a fraction of the local cell size.
        # A stone covers about 0.45 of a cell radius-wise, so 0.35 stays INSIDE the stone
        # and does not touch the grid lines or the neighbours. Tune it!
        self.patch_ratio = patch_ratio

        # Things you may want to remember after process() has run (handy for debugging/plots):
        self.board = None        # (rows, cols) ints
        self.features_ = None    # (rows, cols, n_features) floats
        self.wood = None         # typical colour of an empty intersection (reference for "not a stone")

        # threadhold for clisification
        self.t_black = t_black
        self.t_white_gray = t_white_gray
        self.t_white_spread = t_white_spread

        # Empty-board reference (see calibrate()). None -> process() falls back to the old rule.
        self.reference = None    # (rows*cols, 3) mean B, G, R of every point on the EMPTY board
        self.t_ref_black = t_ref_black      # ratio below this      -> BLACK (much darker than empty)
        self.t_ref_bright = t_ref_bright    # ratio above this      -> WHITE (much brighter than empty)
        self.t_ref_chroma = t_ref_chroma    # chroma above this     -> a stone is there (its colour differs from the wood)
        self.t_ref_split = t_ref_split      # ...and then: ratio below this -> BLACK, otherwise WHITE
        # A black stone in dim light (webcam) is only ~2x darker than dark wood: ratio 0.48-0.55, not < 0.5.
        # What still tells it from wood is its COLOUR change (chroma 0.44-0.55; empty wood stays <= 0.36).
        # Far from the camera the board catches more light and a stone shines: ratio up to 0.75 (chroma 0.51).
        # So: "darker than the wood AND colour changed" -> BLACK.  t_ref_dark = 0 switches this rule off.
        self.t_ref_dark = t_ref_dark
        self.t_ref_dark_chroma = t_ref_dark_chroma

    # ------------------------------------------------------------------ step 1
    def spacing(self, points):
        """Local cell size in pixels at EVERY intersection, shape (rows, cols).

        Why not one number for the whole board? Perspective: cells far from the camera are
        smaller than near ones, so the patch radius must change with the point.

        Hint: distance to the neighbour on the right / below, e.g. np.linalg.norm(points[:, 1:] - points[:, :-1], axis=-1).
              Edge points have only one neighbour -> pad or copy the nearest value.
        """
        dh = np.linalg.norm(points[:, 1:] - points[:, :-1], axis=-1) # horizontal diff shape (19, 18)
        dv = np.linalg.norm(points[1:] - points[:-1], axis=-1)      # vertical diff shape (18, 19)

        # fix shape by add pad on both side
        ph = np.pad(dh, ((0, 0), (1, 1)), mode="edge")   # (19, 20): one extra column on each side
        h = (ph[:, :-1] + ph[:, 1:]) / 2                   # (19, 19)

        pv = np.pad(dv, ((1, 1), (0, 0)), mode="edge")   # (20, 19): one extra row on each side
        v = (pv[:-1] + pv[1:]) / 2                        # (19, 19)

        return (h + v) / 2

    # ------------------------------------------------------------------ step 2
    def samplePatch(self, image, center, radius):
        """Pixels (or just their values) inside a circle of `radius` around `center` (x, y).

        Hint: make a black mask with cv2.circle(mask, center, radius, 255, -1),
              then image[mask > 0] gives you only the pixels inside the circle -> shape (N, 3) for colour.
        Careful: points near the photo border -> keep the circle inside the image.
        """
        x = int(round(center[0]))
        y = int(round(center[1]))
        r = int(round(radius))

        # box around circle
        x0 = max(0 , x - r)
        x1 = x + r + 1
        y0 = max(0, y - r)
        y1 = y + r + 1

        # rows are y, columns are x
        crop = image[y0:y1, x0:x1]

        if crop.size == 0:
            mask = np.zeros(image.shape[:2], np.uint8)
            cv2.circle(mask, (x, y), r, 255, -1)
            return image[mask > 0]
        
        mask = np.zeros(crop.shape[:2], np.uint8) # blank mask
        cv2.circle(mask, (x - x0, y - y0), r, 255, -1) # draw a white circle
        return crop[mask > 0] # keep only the pixels under the white part

    # ------------------------------------------------------------------ step 3
    def features(self, patch):
        """Numbers that describe one patch, e.g. a 1-D np.array([...]).

        Ideas to try (pick 1-3, compare on the debug picture):
          - mean brightness (gray)          black stone = dark, white stone = bright
          - mean of each colour channel     white stones can look blue/grey under a warm lamp
          - standard deviation              a stone is smooth, wood grain + a grid line is not
          - brightness relative to self.wood  survives changes in lighting better than a fixed threshold
        """
        if patch.size == 0:
            raise ValueError("empty patch: intersection is outside the photo")
        f = patch.astype(np.float64)
        
        blue = f[:, 0]
        green = f[:, 1]
        red = f[:, 2]
        gray = 0.114*blue + 0.587*green + 0.299*red

        mean_gray = np.mean(gray)
        spread = np.std(gray)
        
        return np.array([mean_gray, spread])
        raise NotImplementedError("TODO step 3: features")

    # ------------------------------------------------------------------ step 4
    def classify(self, features):
        """Decide EMPTY / BLACK / WHITE from the features of ALL points.

        `features` has shape (rows * cols, n_features) - you see the WHOLE board at once,
        so you can compare points with each other instead of using a magic number.

        Options (easy -> harder):
          a) two fixed thresholds on brightness                       (breaks when the light changes)
          b) thresholds relative to the median brightness of the board (most points are empty!)
          c) cv2.kmeans / sklearn KMeans with k = 3                    (what is the cluster order? sort by brightness)
          d) a small classifier trained on hand-labelled data (data/ground_truth/)
        """
        gray = features[:, 0]
        spread = features[:, 1]
        self.wood = np.median(gray)

        # normalise
        g = gray / self.wood
        s = spread / self.wood

        # the black rule
        black = g < self.t_black

        # the white rule
        white = (g > self.t_white_gray) & (s > self.t_white_spread)

        # label
        labels = np.full(len(features), EMPTY)
        labels[black] = BLACK
        labels[white] = WHITE

        return labels
        raise NotImplementedError("TODO step 4: classify")

    # ------------------------------------------------------- empty-board reference
    def meanColours(self, image, points):
        """Mean B, G, R of the sampling patch at every point, shape (rows*cols, 3)."""
        rows, cols = points.shape[:2]
        r = self.spacing(points)
        out = np.zeros((rows, cols, 3))
        for row in range(rows):
            for col in range(cols):
                patch = self.samplePatch(image, points[row, col], r[row, col] * self.patch_ratio)
                if patch.size == 0:
                    raise ValueError("empty patch: intersection (row %d, col %d) at x=%.0f, y=%.0f is outside the photo %s"
                                     % (row, col, points[row, col, 0], points[row, col, 1], image.shape[:2]))
                out[row, col] = patch.astype(np.float64).mean(axis=0)
        return out.reshape(rows * cols, 3)

    def calibrate(self, images, points):
        """Remember what every point looks like on the EMPTY board.

        `images` is one photo or a list of frames of the same empty board (the mean over
        frames removes camera noise). Call it once, when the grid is locked.
        """
        if not isinstance(images, (list, tuple)):
            images = [images]
        if len(images) == 0:
            raise ValueError("calibrate() needs at least one frame")
        self.reference = np.mean([self.meanColours(im, points) for im in images], axis=0)
        return self.reference

    @staticmethod
    def _gray(bgr):
        return 0.114 * bgr[:, 0] + 0.587 * bgr[:, 1] + 0.299 * bgr[:, 2]

    def changeFeatures(self, now):
        """How much did every point change compared with its own empty value?

        ratio  : brightness now / brightness when empty, divided by the median ratio of the
                 whole board (cancels a global light change).
        chroma : change of the colour after dividing out the brightness (a white stone on
                 tan wood has the same brightness but loses its colour).
        """
        ref = self.reference
        eps = 1e-6
        # Cancel a global COLOUR cast (white balance / a different lamp between the empty shot and now):
        # divide every channel by its median change over the whole board. Most points are empty, so the
        # median is the change of the wood. Without this, a colour change makes every point look like a stone.
        now = now / (np.median(now / (ref + eps), axis=0) + eps)
        gray_now, gray_ref = self._gray(now), self._gray(ref)
        ratio = gray_now / (gray_ref + eps)
        ratio = ratio / (np.median(ratio) + eps)
        colour_now = now / (gray_now[:, None] + eps)
        colour_ref = ref / (gray_ref[:, None] + eps)
        chroma = np.linalg.norm(colour_now - colour_ref, axis=1)
        return ratio, chroma

    def classifyChange(self, ratio, chroma):
        """ratio, chroma (length rows*cols) -> labels, same style as classify()."""
        # a stone is there if it is much darker, much brighter, or simply a different colour than the wood
        dim_black = (ratio < self.t_ref_dark) & (chroma > self.t_ref_dark_chroma)
        stone = (ratio < self.t_ref_black) | (ratio > self.t_ref_bright) | (chroma > self.t_ref_chroma) | dim_black
        # its colour: very dark -> black, very bright -> white, in between decided by t_ref_split
        white = stone & (ratio >= self.t_ref_black) & ((ratio > self.t_ref_bright) | (ratio >= self.t_ref_split))
        black = stone & ~white
        labels = np.full(len(ratio), EMPTY)
        labels[black] = BLACK
        labels[white] = WHITE
        return labels

    # ------------------------------------------------------------------ step 5
    def process(self, image, points):
        """Run everything. Returns `board`, shape (rows, cols), values EMPTY/BLACK/WHITE.

        With a reference (calibrate() was called) every point is compared with its own empty
        value. Without one it uses the single-photo rule from classify().
        """
        rows, cols = points.shape[:2]
        if self.reference is not None:
            if self.reference.shape[0] != rows * cols:
                raise ValueError("reference was made for a different grid size")
            now = self.meanColours(image, points)
            ratio, chroma = self.changeFeatures(now)
            self.features_ = np.stack([ratio, chroma], axis=1).reshape(rows, cols, 2)
            self.board = self.classifyChange(ratio, chroma).reshape(rows, cols)
            return self.board

        r = self.spacing(points)
        feats = np.zeros((rows, cols, 2))
        for row in range(rows):
            for col in range(cols):
                patch = self.samplePatch(image, points[row, col], r[row, col] * self.patch_ratio)
                feats[row, col] = self.features(patch)
        self.features_ = feats
        labels = self.classify(feats.reshape(rows * cols, -1))
        self.board = labels.reshape(rows, cols)
        return self.board


def printBoard(board):
    """Print the board in the terminal: X = black, O = white, . = empty."""
    for row in board:
        print(" ".join(SYMBOLS[int(v)] for v in row))
