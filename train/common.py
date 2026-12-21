import os
import h5py
import keras
import tensorflow as tf


def setup_gpu():
    gpus = tf.config.list_physical_devices('GPU')
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    if gpus:
        keras.mixed_precision.set_global_policy('mixed_float16')
    print('GPUs:', len(gpus))


def save_agent(agent, path):
    """Write to a temporary file first so Ctrl-C never leaves a broken agent."""
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with h5py.File(path + '.tmp', 'w') as f:
        agent.serialize(f)
    os.replace(path + '.tmp', path)
