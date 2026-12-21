from go.encoders.base import Encoder
from go.gotypes import Point, Player
from go.goboard import Move, GameState
import numpy as np

"""
Feature name            num of planes   Description
Stone colour            3               Player stone / opponent stone / empty
Ones                    1               A constant plane filled with 1
Turns since             8               How many turns since a move was played
Liberties               8               Number of liberties of the string on this point
Capture size            8               How many opponent stones would be captured
Self-atari size         8               How many of own stones would be put in atari
Liberties after move    8               Number of liberties after this move is played
Ladder capture          1               Whether a move at this point is a successful ladder capture
Ladder escape           1               Whether a move at this point is a successful ladder escape
Sensibleness            1               Whether a move is legal and does not fill its own eyes
Zeros                   1               A constant plane filled with 0
Player colour           1               (value network only) 1 if black is to play
"""

FEATURE_OFFSETS = {
    "stone_color": 0,
    "ones": 3,
    "turns_since": 4,
    "liberties": 12,
    "capture_size": 20,
    "self_atari_size": 28,
    "liberties_after": 36,
    "ladder_capture": 44,
    "ladder_escape": 45,
    "sensibleness": 46,
    "zeros": 47,
    "current_player_color": 48
}

SIZE = 19
NUM_POINTS = SIZE * SIZE
NEIGHBORS = [[r2 * SIZE + c2 for r2, c2 in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1))
              if 0 <= r2 < SIZE and 0 <= c2 < SIZE]
             for r in range(SIZE) for c in range(SIZE)]
DIAGONALS = [[r2 * SIZE + c2 for r2, c2 in ((r - 1, c - 1), (r - 1, c + 1), (r + 1, c - 1), (r + 1, c + 1))
              if 0 <= r2 < SIZE and 0 <= c2 < SIZE]
             for r in range(SIZE) for c in range(SIZE)]
LADDER_DEPTH = 60
# Captures and recaptures can make the search tree explode, so each reading gets a
# fixed number of moves to try. A reading that runs out is reported as "no ladder".
LADDER_NODES = 300


def offset(feature):
    return FEATURE_OFFSETS[feature]


# Ladder reading works on a plain list (0 empty, 1 side to move, 2 opponent),
# playing and undoing moves in place, which is far cheaper than copying boards.
def _group(board, start):
    color = board[start]
    stones, libs, stack = {start}, set(), [start]
    while stack:
        for n in NEIGHBORS[stack.pop()]:
            if board[n] == 0:
                libs.add(n)
            elif board[n] == color and n not in stones:
                stones.add(n)
                stack.append(n)
    return stones, libs


class _LadderBudgetExceeded(Exception):
    pass


class _Board(list):
    """A scratch board that limits how many moves one ladder reading may try."""
    nodes = LADDER_NODES


def _play(board, point, color):
    """Returns the captured stones, or None if the move is not playable."""
    board.nodes -= 1
    if board.nodes < 0:
        raise _LadderBudgetExceeded
    if board[point] != 0:
        return None
    board[point] = color
    captured = []
    for n in NEIGHBORS[point]:
        if board[n] == 3 - color:
            stones, libs = _group(board, n)
            if not libs:
                for s in stones:
                    board[s] = 0
                captured.extend(stones)
    if not captured and not _group(board, point)[1]:
        board[point] = 0
        return None
    return captured


def _undo(board, point, color, captured):
    board[point] = 0
    for s in captured:
        board[s] = 3 - color


def _escape_moves(board, stones, libs):
    """Extend on a liberty, or capture an attacking string that is in atari."""
    color = board[next(iter(stones))]
    moves = set(libs)
    seen = set()
    for s in stones:
        for n in NEIGHBORS[s]:
            if board[n] == 3 - color and n not in seen:
                attacker, attacker_libs = _group(board, n)
                seen |= attacker
                if len(attacker_libs) == 1:
                    moves |= attacker_libs
    return moves


def _hunter_captures(board, prey, depth):
    """Hunter to move against a string with two liberties."""
    _, libs = _group(board, prey)
    if len(libs) <= 1:
        return True
    if len(libs) > 2 or depth == 0:
        return False
    hunter = 3 - board[prey]
    for move in libs:
        captured = _play(board, move, hunter)
        if captured is None:
            continue
        caught = _prey_is_caught(board, prey, depth - 1)
        _undo(board, move, hunter, captured)
        if caught:
            return True
    return False


def _prey_is_caught(board, prey, depth):
    """Prey to move, right after a hunter move."""
    stones, libs = _group(board, prey)
    if len(libs) >= 2:
        return False
    return not any(_escapes(board, prey, move, depth) for move in _escape_moves(board, stones, libs))


def _escapes(board, prey, move, depth):
    color = board[prey]
    captured = _play(board, move, color)
    if captured is None:
        return False
    _, libs = _group(board, prey)
    escaped = len(libs) >= 3 or (len(libs) == 2 and not _hunter_captures(board, prey, depth))
    _undo(board, move, color, captured)
    return escaped


class AlphaGoEncoder(Encoder):
    def __init__(self, board_size, use_player_plane=False):
        self.board_width, self.board_height = board_size
        assert (self.board_width, self.board_height) == (SIZE, SIZE), 'only 19x19 is supported'
        self.use_player_plane = use_player_plane
        self.num_planes = 48 + use_player_plane

    def name(self):
        return 'alphago'

    def encode(self, game_state: GameState):
        planes = np.zeros((self.num_planes, NUM_POINTS), dtype=np.float32)
        player = game_state.next_player
        board = game_state.board

        color = [0] * NUM_POINTS
        strings = [None] * NUM_POINTS
        for point, string in board._grid.items():
            if string is None:
                continue
            p = (point.row - 1) * SIZE + point.col - 1
            color[p] = 1 if string.color == player else 2
            strings[p] = string

        libs_of = {}  # id(string) -> set of liberty indices

        def liberties(string):
            key = id(string)
            if key not in libs_of:
                libs_of[key] = {(q.row - 1) * SIZE + q.col - 1 for q in string.liberties}
            return libs_of[key]

        def stones(string):
            return {(q.row - 1) * SIZE + q.col - 1 for q in string.stones}

        planes[offset("ones")] = 1
        if self.use_player_plane and player == Player.black:
            planes[offset("current_player_color")] = 1

        ages = board.move_ages.move_ages.ravel()
        for p in range(NUM_POINTS):
            string = strings[p]
            if string is not None:
                planes[offset("stone_color") + color[p] - 1, p] = 1
                if ages[p] >= 0:
                    planes[offset("turns_since") + min(int(ages[p]), 7), p] = 1
                planes[offset("liberties") + min(string.num_liberties, 8) - 1, p] = 1
                continue
            planes[offset("stone_color") + 2, p] = 1
            self._encode_move(game_state, planes, p, color, strings, liberties, stones)

        self._encode_ladders(planes, color, strings, liberties, stones)
        return planes.reshape(self.num_planes, SIZE, SIZE)

    def _encode_move(self, game_state, planes, p, color, strings, liberties, stones):
        """Features of playing on the empty point p."""
        group, libs, captured, own, enemy = {p}, set(), set(), [], []
        for n in NEIGHBORS[p]:
            string = strings[n]
            if string is None:
                libs.add(n)
            elif color[n] == 1:
                if string not in own:
                    own.append(string)
            else:
                if string not in enemy:
                    enemy.append(string)
        for string in own:
            group |= stones(string)
            libs |= liberties(string)
        for string in enemy:
            if liberties(string) == {p}:
                captured |= stones(string)
        libs.discard(p)
        if captured:
            libs.update(q for s in group for q in NEIGHBORS[s] if q in captured)
        if not libs:
            return  # suicide
        if len(captured) == 1 and len(group) == 1 and len(libs) == 1:
            move = Move.play(Point(p // SIZE + 1, p % SIZE + 1))
            if game_state.does_move_violate_ko(game_state.next_player, move):
                return

        planes[offset("capture_size") + min(len(captured), 7), p] = 1
        planes[offset("liberties_after") + min(len(libs), 8) - 1, p] = 1
        if len(libs) == 1:
            planes[offset("self_atari_size") + min(len(group), 8) - 1, p] = 1
        if not self._is_eye(color, p):
            planes[offset("sensibleness"), p] = 1

    @staticmethod
    def _is_eye(color, p):
        if any(color[n] != 1 for n in NEIGHBORS[p]):
            return False
        friendly = sum(color[d] == 1 for d in DIAGONALS[p])
        if len(DIAGONALS[p]) < 4:
            return friendly == len(DIAGONALS[p])
        return friendly >= 3

    def _encode_ladders(self, planes, color, strings, liberties, stones):
        done = set()
        for p in range(NUM_POINTS):
            string = strings[p]
            if string is None or id(string) in done:
                continue
            done.add(id(string))
            libs = liberties(string)
            if color[p] == 2 and len(libs) == 2:
                for move in libs:
                    if self._reads_capture(color, p, move):
                        planes[offset("ladder_capture"), move] = 1
            elif color[p] == 1 and len(libs) == 1:
                for move in _escape_moves(color, stones(string), libs):
                    if self._reads_escape(color, p, move):
                        planes[offset("ladder_escape"), move] = 1

    @staticmethod
    def _reads_capture(color, prey, move):
        board = _Board(color)  # a fresh copy: an aborted reading leaves it dirty
        try:
            if _play(board, move, 1) is None:
                return False
            return len(_group(board, move)[1]) > 1 and _prey_is_caught(board, prey, LADDER_DEPTH)
        except _LadderBudgetExceeded:
            return False

    @staticmethod
    def _reads_escape(color, prey, move):
        try:
            return _escapes(_Board(color), prey, move, LADDER_DEPTH)
        except _LadderBudgetExceeded:
            return False

    def encode_point(self, point):
        return self.board_width * (point.row - 1) + (point.col - 1)

    def decode_point_index(self, index):
        row = index // self.board_width
        col = index % self.board_width
        return Point(row=row + 1, col=col + 1)

    def num_points(self):
        return self.board_width * self.board_height

    def shape(self):
        return self.num_planes, self.board_height, self.board_width


def create(board_size):
    return AlphaGoEncoder(board_size, use_player_plane=False)
