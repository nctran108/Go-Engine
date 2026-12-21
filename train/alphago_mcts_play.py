"""Step 5: play against it in the terminal.   python train/alphago_mcts_play.py"""
import argparse
import os
import sys

sys.path.append(os.getcwd())

import h5py

from go.agent import load_prediction_agent, AlphaGoMCTS
from go.goboard import GameState, Move
from go.gotypes import Player
from go.RL import load_value_agent
from go.score import compute_game_result
from go.utils import print_board, print_move, point_from_coords


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', default='models')
    ap.add_argument('--simulations', type=int, default=200)
    ap.add_argument('--rollout-weight', type=float, default=0.0,
                    help='0 = value network only (fast), 0.5 = as in AlphaGo (slow in Python)')
    ap.add_argument('--color', choices=['b', 'w'], default='b', help='your colour')
    args = ap.parse_args()

    def load(loader, *names):
        for name in names:
            path = os.path.join(args.models, name)
            if os.path.exists(path):
                print('loading', path)
                with h5py.File(path, 'r') as f:
                    return loader(f, compile=False)
        sys.exit(f'missing {names} in {args.models}')

    # the SL policy gives the search priors: it explores more widely than the RL policy
    policy = load(load_prediction_agent, 'sl_policy.h5')
    fast = load(load_prediction_agent, 'fast_policy.h5', 'sl_policy.h5')
    value = load(load_value_agent, 'value.h5')
    bot = AlphaGoMCTS(policy, fast, value, lambda_value=args.rollout_weight,
                      num_simulations=args.simulations)

    human = Player.black if args.color == 'b' else Player.white
    game = GameState.new_game(19)
    while not game.is_over():
        print_board(game.board)
        if game.next_player == human:
            text = input('your move (e.g. D4, pass, resign): ').strip()
            try:
                if text.lower() == 'pass':
                    move = Move.pass_turn()
                elif text.lower() == 'resign':
                    move = Move.resign()
                else:
                    move = Move.play(point_from_coords(text.upper()))
                    if not game.board.is_on_grid(move.point) or not game.is_valid_move(move):
                        raise ValueError
            except (ValueError, IndexError):
                print('not a legal move')
                continue
        else:
            move = bot.select_move(game)
        print_move(game.next_player, move)
        game = game.apply_move(move)

    print_board(game.board)
    if game.last_move.is_resign:
        print('winner:', game.winner())
    else:
        print('result:', compute_game_result(game))


if __name__ == '__main__':
    main()
