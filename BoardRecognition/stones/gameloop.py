"""
The game logic of real-time play, with NO camera and NO window in it.

    one camera frame (already turned into an `observed` board by StoneRecognition)  ->  RealtimeGame.step()
    ->  a list of short event messages ("HUMAN plays D4", "AGENT plays Q16 - place it", ...)

Keeping it free of cv2 means it can be tested with scripted frames (see tests/test_gameloop.py).

Two phases:
    HUMAN       wait for MoveDetector to confirm ONE new stone, validate it with the engine, apply it,
                let the agent pick its answer.
    AGENT_WAIT  the agent's move is already in the engine; wait until the camera sees the human
                place that stone for it (same colour, same point, for `stable_frames` frames).

Two things the camera cannot tell us are handled with an `ignored` set of points:
    * a CAPTURED stone: the engine removes it, the camera still shows it until someone takes it off
    * a REJECTED stone (illegal / wrong colour): it stays on the board until it is removed
  On such a point `observed` is treated as EMPTY until the camera really sees it empty.
"""
import random
import sys
from pathlib import Path

import numpy as np

# repo root, so `go` imports work (stones/ -> BoardRecognition/ -> Go-Engine/)
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from go.goboard import GameState, Move
from go.gotypes import Player, Point
from go.gtp.board import coords_to_gtp_position
from go.score import compute_game_result

from .detect import EMPTY, BLACK, WHITE
from .tracker import MoveDetector, visionToEngine, engineToVision, boardFromEngine

COLOUR = {Player.black: BLACK, Player.white: WHITE}
HUMAN, AGENT_WAIT = "HUMAN", "AGENT_WAIT"


def _fillsOwnEye(board, point, player):
    """Simple eye test for the fallback bot: every neighbour on the board is the player's own stone."""
    around = [n for n in point.neighbors() if board.is_on_grid(n)]
    return all(board.get(n) == player for n in around)


class RandomBot:
    """Fallback agent: a random legal move that does not fill its own eye. Passes when there is none."""

    def select_move(self, game_state):
        board = game_state.board
        candidates = []
        for r in range(1, board.num_rows + 1):
            for c in range(1, board.num_cols + 1):
                p = Point(r, c)
                if game_state.is_valid_move(Move.play(p)) and not _fillsOwnEye(board, p, game_state.next_player):
                    candidates.append(p)
        return Move.play(random.choice(candidates)) if candidates else Move.pass_turn()


AGENT_TYPES = ("prediction", "ac", "policy", "alphago")
MODELS = Path(__file__).resolve().parents[2] / "models"


def loadAlphaGo(folder=None, simulations=100):
    """AlphaGo = policy network + value network + tree search (go/agent/alphago.py).

    Takes a FOLDER, not one file: sl_policy.h5, value.h5 and (optional) fast_policy.h5.
    Rollouts are off (lambda_value=0, value network only): playing them out in Python is very slow.
    """
    folder = Path(folder or MODELS)
    for name in ("sl_policy.h5", "value.h5"):                     # (1) check before the slow imports
        if not (folder / name).exists():
            raise RuntimeError("AlphaGo needs %s in %s" % (name, folder))

    import h5py
    from go.agent import load_prediction_agent, AlphaGoMCTS
    from go.RL import load_value_agent

    def load(loader, name):
        with h5py.File(folder / name, "r") as f:
            return loader(f, compile=False)

    policy = load(load_prediction_agent, "sl_policy.h5")          # (2) which moves are worth searching
    fast = (load(load_prediction_agent, "fast_policy.h5")         #     only used by rollouts
            if (folder / "fast_policy.h5").exists() else policy)
    value = load(load_value_agent, "value.h5")                    # (3) who is winning
    return AlphaGoMCTS(policy, fast, value, lambda_value=0.0, num_simulations=simulations)


def loadBot(path=None, kind="prediction", simulations=100):
    """"alphago" -> loadAlphaGo (path = models folder). Otherwise: None -> RandomBot. A .hdf5 path -> the trained agent (needs h5py + keras/tensorflow).

    kind must match how the file was made (the files look alike but the models differ):
        prediction  go/agent/predict.py        (play_local.py uses this)
        ac          go/agent/actor_critic.py   (e.g. ac_v1.hdf5: two outputs, policy + value)
        policy      go/agent/policy.py
    """
    if kind not in AGENT_TYPES:
        raise ValueError("agent type must be one of %s, not %r" % (AGENT_TYPES, kind))
    if kind == "alphago":
        return loadAlphaGo(path, simulations)
    if path is None:
        return RandomBot()
    import h5py
    if kind == "ac":
        from go.agent.actor_critic import load_ac_agent as load
    elif kind == "policy":
        from go.agent.policy import load_policy_agent as load
    else:
        from go.agent.predict import load_prediction_agent as load
    with h5py.File(path, "r") as f:
        return load(f)


class RealtimeGame:
    def __init__(self, bot, human=Player.black, stable_frames=8, rows=19, cols=19):
        self.rows, self.cols = rows, cols
        self.game = GameState.new_game(rows)
        self.bot, self.human = bot, human
        self.stable = stable_frames
        self.detector = MoveDetector(stable_frames=stable_frames)
        self.ignored = set()          # (row, col) in vision coordinates, see the module docstring
        self.phase = HUMAN
        self.pending = None           # (row, col, colour) of the stone the human must place for the agent
        self.seen = 0

    # ------------------------------------------------------------------ helpers
    def expected(self):
        """What the engine says the board looks like, in vision coordinates."""
        return boardFromEngine(self.game, self.rows, self.cols)

    def _apply(self, move):
        before = self.expected()
        self.game = self.game.apply_move(move)
        captured = np.argwhere((before != EMPTY) & (self.expected() == EMPTY))
        self.ignored |= {(int(r), int(c)) for r, c in captured}

    def _mask(self, observed):
        obs = observed.copy()
        for (r, c) in list(self.ignored):
            if obs[r, c] == EMPTY:
                self.ignored.discard((r, c))      # removed by hand: stop ignoring
            else:
                obs[r, c] = EMPTY                 # still on the board: pretend it is not
        return obs

    def _finish(self, events):
        if self.game.is_over():
            events.append("GAME OVER: " + str(compute_game_result(self.game)))
            return True
        return False

    def _agentTurn(self, events):
        move = self.bot.select_move(self.game)
        mover = self.game.next_player
        self._apply(move)
        if move.is_play:
            r, c = engineToVision(move.point.row, move.point.col, self.rows)
            self.pending, self.seen, self.phase = (r, c, COLOUR[mover]), 0, AGENT_WAIT
            events.append("AGENT plays %s - place it on the board" % coords_to_gtp_position(move))
        elif move.is_resign:
            events.append("AGENT resigns")
        else:
            events.append("AGENT passes")
        self._finish(events)

    # ------------------------------------------------------------------ one frame
    def step(self, observed):
        """Feed one frame's observed board (rows, cols). Returns a list of event strings."""
        events = []
        if self.game.is_over():
            return events
        obs = self._mask(observed)

        if self.phase == AGENT_WAIT:
            r, c, colour = self.pending
            self.seen = self.seen + 1 if obs[r, c] == colour else 0
            if self.seen >= self.stable:
                self.phase = HUMAN
                events.append("agent stone confirmed")
            return events

        if self.game.next_player != self.human:        # the agent moves first when the human plays white
            self._agentTurn(events)
            return events

        # A stone the camera has lost sight of (dim light, a hand) is never a move: trust the engine there,
        # so those points do not count against the "too many changes" limit.
        expected = self.expected()
        obs = np.where((obs == EMPTY) & (expected != EMPTY), expected, obs)
        new = self.detector.update(obs, expected)
        if new is None:
            return events
        r, c, colour = new
        if colour != COLOUR[self.human]:
            self.ignored.add((r, c))
            events.append("WRONG COLOUR at row %d col %d - take that stone off" % (r, c))
            return events
        move = Move.play(Point(*visionToEngine(r, c, self.rows)))
        if not self.game.is_valid_move(move):
            self.ignored.add((r, c))
            events.append("ILLEGAL move %s - take that stone off" % coords_to_gtp_position(move))
            return events
        self._apply(move)
        events.append("HUMAN plays " + coords_to_gtp_position(move))
        if not self._finish(events):
            self._agentTurn(events)
        return events

    # ------------------------------------------------------------------ moves a stone cannot show
    def humanPass(self):
        if self.phase != HUMAN or self.game.next_player != self.human or self.game.is_over():
            return ["not your turn"]
        events = ["HUMAN passes"]
        self._apply(Move.pass_turn())
        if not self._finish(events):
            self._agentTurn(events)
        return events

    def humanResign(self):
        if self.game.is_over():
            return []
        self._apply(Move.resign())
        return ["HUMAN resigns", "GAME OVER"]
