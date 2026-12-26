"""Plays many games side by side so the GPU gets one big batch per move."""
import sys

import numpy as np
import tensorflow as tf

from go import score
from go.data.alphago_dataset import pack
from go.encoders.alphago import AlphaGoEncoder, offset
from go.goboard import GameState, Move
from go.gotypes import Player

sys.setrecursionlimit(10000)  # territory counting is recursive
MAX_MOVES = 500


def predictor(model):
    spec = tf.TensorSpec((None,) + model.input_shape[1:], tf.float32)
    fn = tf.function(lambda x: model(x, training=False), input_signature=[spec])
    return lambda x: fn(x).numpy()


def sample_move(probs, mask, rng):
    """Sample a sensible point, or None if there is none."""
    p = np.clip(probs.astype(np.float64), 1e-7, None) * mask
    total = p.sum()
    if total == 0:
        return None
    return int(rng.choice(361, p=p / total))


class Game:
    def __init__(self):
        self.state = GameState.new_game(19)
        self.moves = 0

    def play(self, encoder, point):
        move = Move.pass_turn() if point is None else Move.play(encoder.decode_point_index(point))
        self.state = self.state.apply_move(move)
        self.moves += 1

    @property
    def over(self):
        return self.state.is_over() or self.moves >= MAX_MOVES

    def winner(self):
        return score.compute_game_result(self.state).winner


def play_matches(learner, opponent, num_games, rng):
    """Learner takes black in even games and white in odd ones.

    Returns (positions, actions, outcomes) of the learner's moves and its win rate.
    """
    encoder = AlphaGoEncoder((19, 19))
    games = [Game() for _ in range(num_games)]
    colour = [Player.black if i % 2 == 0 else Player.white for i in range(num_games)]
    history = [[] for _ in range(num_games)]

    active = list(range(num_games))
    while active:
        for predict, is_learner in ((learner, True), (opponent, False)):
            turn = [i for i in active
                    if not games[i].over and (games[i].state.next_player == colour[i]) == is_learner]
            if not turn:
                continue
            planes = np.stack([encoder.encode(games[i].state) for i in turn])
            for i, x, probs in zip(turn, planes, predict(planes)):
                point = sample_move(probs, x[offset('sensibleness')].ravel(), rng)
                if is_learner and point is not None:
                    history[i].append((pack(x), point))
                games[i].play(encoder, point)
        active = [i for i in active if not games[i].over]

    positions, actions, outcomes, wins = [], [], [], 0
    for i, game in enumerate(games):
        z = 1 if game.winner() == colour[i] else -1
        wins += z == 1
        for x, action in history[i]:
            positions.append(x)
            actions.append(action)
            outcomes.append(z)
    return (np.stack(positions), np.array(actions), np.array(outcomes, np.float32),
            wins / num_games)


def value_positions(sl_policy, rl_policy, num_games, rng):
    """One position per game, as in the AlphaGo paper, to avoid correlated data.

    SL policy for U-1 moves, one random move, then the RL policy to the end.
    Returns rows of (packed planes, move placeholder, black to play, outcome).
    """
    encoder = AlphaGoEncoder((19, 19))
    games = [Game() for _ in range(num_games)]
    random_at = rng.integers(1, 300, num_games)
    sample = [None] * num_games

    active = list(range(num_games))
    while active:
        planes = np.stack([encoder.encode(games[i].state) for i in active])
        before = np.array([games[i].moves < random_at[i] for i in active])
        probs = np.empty((len(active), 361), np.float32)
        if before.any():
            probs[before] = sl_policy(planes[before])
        if (~before).any():
            probs[~before] = rl_policy(planes[~before])
        for i, x, p in zip(active, planes, probs):
            game = games[i]
            if game.moves == random_at[i] + 1:
                sample[i] = (pack(x), game.state.next_player)
            if game.moves == random_at[i]:
                p = np.ones(361)  # the single uniformly random move
            game.play(encoder, sample_move(p, x[offset('sensibleness')].ravel(), rng))
        active = [i for i in active if not games[i].over]

    rows = []
    for game, picked in zip(games, sample):
        if picked is not None:
            x, player = picked
            rows.append((x, 0, player == Player.black, 1 if game.winner() == player else -1))
    return rows
