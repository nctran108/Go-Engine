"""Streams shuffled, augmented batches from shards into TensorFlow."""
import numpy as np
import tensorflow as tf

from go.data.alphago_dataset import unpack


def _symmetry(planes, k):
    """One of the 8 board symmetries, applied to the last two axes."""
    planes = np.rot90(planes, k % 4, axes=(-2, -1))
    return np.flip(planes, axis=-1) if k >= 4 else planes


def _augment(x, move):
    index = np.arange(361).reshape(19, 19)
    edges = np.linspace(0, len(x), 9).astype(int)
    for k in range(8):
        part = slice(edges[k], edges[k + 1])
        x[part] = _symmetry(x[part], k).copy()
        if move is not None:
            new_position = np.argsort(_symmetry(index, k).ravel())
            move[part] = new_position[move[part]]


def batches(files, batch_size, task, augment, seed=0, shards_in_memory=8):
    """task is 'policy' (x, move) or 'value' (x with colour plane, z)."""
    rng = np.random.default_rng(seed)
    while True:
        order = rng.permutation(len(files))
        for start in range(0, len(order), shards_in_memory):
            data = [np.load(files[i]) for i in order[start:start + shards_in_memory]]
            columns = {k: np.concatenate([d[k] for d in data]) for k in ('x', 'move', 'black', 'z')}
            rows = np.arange(len(columns['move']))
            if task == 'value':
                rows = rows[columns['z'] != 0]
            rng.shuffle(rows)
            for i in range(0, len(rows) - batch_size + 1, batch_size):
                pick = rows[i:i + batch_size]
                x = unpack(columns['x'][pick])
                move = columns['move'][pick].astype(np.int64) if task == 'policy' else None
                if augment:
                    _augment(x, move)
                if task == 'policy':
                    yield x, move
                else:
                    colour = np.broadcast_to(columns['black'][pick].astype(np.float32)[:, None, None, None],
                                             (batch_size, 1, 19, 19))
                    yield (np.concatenate([x, colour], axis=1),
                           columns['z'][pick].astype(np.float32)[:, None])


def dataset(files, batch_size, task, augment, seed=0):
    planes = 48 if task == 'policy' else 49
    target = (tf.TensorSpec((batch_size,), tf.int64) if task == 'policy'
              else tf.TensorSpec((batch_size, 1), tf.float32))
    return tf.data.Dataset.from_generator(
        lambda: batches(files, batch_size, task, augment, seed),
        output_signature=(tf.TensorSpec((batch_size, planes, 19, 19), tf.float32), target)
    ).prefetch(4)
