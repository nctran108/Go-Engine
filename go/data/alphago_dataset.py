"""Turns the KGS archives into compact training shards.

A shard is an .npz with one row per position:
  x      bit-packed 48 feature planes
  move   the move that was played (0..360)
  black  1 if black was to play
  z      +1 if the player to move went on to win, -1 if not, 0 if unknown
"""
import glob
import os
import tarfile

import numpy as np

from go.data.parallel_processor import GoDataProcessor
from go.encoders.alphago import AlphaGoEncoder
from go.goboard import Move
from go.gosgf import Sgf_game
from go.gotypes import Player, Point

PLANES = 48
BITS = PLANES * 361
SHARD_SIZE = 32768


def pack(planes):
    return np.packbits(planes[:PLANES].astype(bool).ravel())


def unpack(x):
    """(n, bytes) -> (n, 48, 19, 19) float32"""
    bits = np.unpackbits(x, axis=1, count=BITS)
    return bits.reshape(len(x), PLANES, 19, 19).astype(np.float32)


def save_shard(path, x, move, black, z):
    tmp = path + '.tmp.npz'
    np.savez(tmp, x=np.stack(x), move=np.array(move, np.int16),
             black=np.array(black, np.uint8), z=np.array(z, np.int8))
    os.replace(tmp, path)


def game_positions(sgf_bytes, encoder):
    """Yields (packed planes, move index, black to play, outcome) for one game."""
    sgf = Sgf_game.from_string(sgf_bytes.decode('utf-8', 'replace'))
    if sgf.get_size() != 19 or sgf.get_handicap():
        return
    winner = sgf.get_winner()
    game_state, _ = GoDataProcessor.get_handicap(sgf)
    for node in sgf.main_sequence_iter():
        color, point = node.get_move()
        if color is None:
            continue
        player = Player.black if color == 'b' else Player.white
        if player != game_state.next_player:
            return
        if point is None:
            game_state = game_state.apply_move(Move.pass_turn())
            continue
        move = Move.play(Point(point[0] + 1, point[1] + 1))
        if game_state.board.get(move.point) is not None:
            return
        z = 0 if winner not in ('b', 'w') else (1 if winner == color else -1)
        yield (pack(encoder.encode(game_state)), encoder.encode_point(move.point),
               player == Player.black, z)
        game_state = game_state.apply_move(move)


def process_archive(job):
    archive, out_dir, split, max_games = job
    base = os.path.basename(archive).replace('.tar.gz', '').rstrip('-')
    done = os.path.join(out_dir, f'{split}_{base}.done')
    if os.path.exists(done):
        return base, 0
    encoder = AlphaGoEncoder((19, 19))
    rows, shard, total, games, skipped = [], 0, 0, 0, 0

    def flush():
        nonlocal rows, shard
        if rows:
            save_shard(os.path.join(out_dir, f'{split}_{base}_{shard:03d}.npz'), *zip(*rows))
            rows, shard = [], shard + 1

    with tarfile.open(archive, 'r:gz') as tar:
        for member in tar:
            if not member.name.endswith('.sgf'):
                continue
            if max_games and games >= max_games:
                break
            try:
                positions = list(game_positions(tar.extractfile(member).read(), encoder))
            except (ValueError, KeyError, AssertionError):
                skipped += 1
                continue
            games += 1
            total += len(positions)
            rows.extend(positions)
            if len(rows) >= SHARD_SIZE:
                flush()
    flush()
    with open(done, 'w') as f:
        f.write(f'{games} games, {total} positions, {skipped} unreadable\n')
    return base, total


def shard_files(data_dir, pattern):
    files = sorted(glob.glob(os.path.join(data_dir, f'{pattern}*.npz')))
    return [f for f in files if not f.endswith('.tmp.npz')]
