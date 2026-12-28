"""Tests for stones/gameloop.py: scripted frames, no camera. Run:  cd BoardRecognition && python -m pytest tests -q"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from go.goboard import Move
from go.gotypes import Player, Point
from stones.detect import EMPTY, BLACK, WHITE
import pytest
from stones.gameloop import RealtimeGame, RandomBot, loadBot
from stones.tracker import engineToVision


class ScriptedBot:
    def __init__(self, points):
        self.points = list(points)

    def select_move(self, game_state):
        return Move.play(Point(*self.points.pop(0)))


def put(world, engine_point, colour):
    world[engineToVision(*engine_point)] = colour


def feed(rg, world, frames):
    events = []
    for _ in range(frames):
        events += rg.step(world)
    return events


def test_normal_exchange():
    rg, w = RealtimeGame(ScriptedBot([(4, 4), (4, 16)])), np.zeros((19, 19), int)
    put(w, (17, 6), BLACK)
    assert feed(rg, w, 10) == ["HUMAN plays F17", "AGENT plays D4 - place it on the board"]
    put(w, (4, 4), WHITE)
    assert feed(rg, w, 10) == ["agent stone confirmed"]
    put(w, (16, 16), BLACK)
    assert feed(rg, w, 10)[0] == "HUMAN plays Q16"
    put(w, (4, 16), WHITE)
    feed(rg, w, 10)
    assert (rg.expected() == w).all()
    assert rg.game.next_player == Player.black


def test_hand_over_the_board_is_ignored():
    rg, w = RealtimeGame(ScriptedBot([])), np.zeros((19, 19), int)
    hand = w.copy()
    hand[6:12, 4:12] = BLACK
    assert feed(rg, hand, 15) == []


def test_wrong_colour_is_reported_once():
    rg, w = RealtimeGame(ScriptedBot([])), np.zeros((19, 19), int)
    put(w, (10, 10), WHITE)                      # black's turn
    events = feed(rg, w, 40)
    assert len(events) == 1 and events[0].startswith("WRONG COLOUR")


def test_illegal_move_is_reported_once():
    # black plays A1 (corner) after white has surrounded it: suicide
    rg = RealtimeGame(ScriptedBot([(1, 2), (2, 1), (10, 10)]))
    w = np.zeros((19, 19), int)
    put(w, (10, 3), BLACK); feed(rg, w, 10); put(w, (1, 2), WHITE); feed(rg, w, 10)
    put(w, (10, 4), BLACK); feed(rg, w, 10); put(w, (2, 1), WHITE); feed(rg, w, 10)
    put(w, (1, 1), BLACK)                         # suicide: no liberties, captures nothing
    events = feed(rg, w, 40)
    assert len(events) == 1 and events[0].startswith("ILLEGAL")


def test_capture_does_not_create_a_false_move():
    # human takes the agent's corner stone; the camera still shows it afterwards
    rg, w = RealtimeGame(ScriptedBot([(1, 1), (10, 10)])), np.zeros((19, 19), int)
    put(w, (1, 2), BLACK); feed(rg, w, 10); put(w, (1, 1), WHITE); feed(rg, w, 10)
    put(w, (2, 1), BLACK)
    assert feed(rg, w, 10)[0] == "HUMAN plays A2"
    corner = engineToVision(1, 1)
    assert rg.expected()[corner] == EMPTY and w[corner] == WHITE and corner in rg.ignored
    put(w, (10, 10), WHITE)
    assert feed(rg, w, 60) == ["agent stone confirmed"]       # nothing else, although the dead stone is still there
    w[corner] = EMPTY
    feed(rg, w, 2)
    assert rg.ignored == set()


def test_agent_moves_first_when_human_is_white():
    rg = RealtimeGame(ScriptedBot([(4, 4)]), human=Player.white)
    events = rg.step(np.zeros((19, 19), int))
    assert events == ["AGENT plays D4 - place it on the board"]


def test_pass_and_resign():
    rg = RealtimeGame(ScriptedBot([]))
    assert rg.humanResign() == ["HUMAN resigns", "GAME OVER"]
    assert rg.step(np.zeros((19, 19), int)) == []


def test_loadbot_without_a_file_is_the_random_bot():
    assert isinstance(loadBot(None), RandomBot)
    assert isinstance(loadBot(None, "ac"), RandomBot)


def test_loadbot_rejects_an_unknown_agent_type():
    with pytest.raises(ValueError):
        loadBot("whatever.hdf5", "nonsense")


def test_alphago_says_which_network_is_missing(tmp_path):
    with pytest.raises(RuntimeError, match="sl_policy.h5"):
        loadBot(str(tmp_path), "alphago")


def test_unseen_old_stones_and_one_flickering_frame_do_not_block_a_move():
    rg = RealtimeGame(ScriptedBot([(16, 16), (10, 10)] + [(17 - i, 4) for i in range(4)]), stable_frames=3)
    world = np.zeros((19, 19), int)
    put(world, (4, 4), BLACK)
    feed(rg, world, 3)
    put(world, (16, 16), WHITE)
    feed(rg, world, 3)
    blind = np.zeros((19, 19), int)          # the camera sees none of the stones already played
    put(blind, (10, 4), BLACK)
    feed(rg, blind, 2)
    feed(rg, np.zeros((19, 19), int), 1)     # the new stone drops out for one frame
    assert "HUMAN plays D10" in feed(rg, blind, 1)
