"""Step 3: improve the SL policy by self-play (REINFORCE).

  python train/alphago_policy_rl.py                 # starts from models/sl_policy.h5
  python train/alphago_policy_rl.py --resume
"""
import argparse
import os
import sys

sys.path.append(os.getcwd())

import h5py
import keras
import numpy as np
import tensorflow as tf

from go.agent.predict import DeepLearningAgent, load_prediction_agent
from go.data.alphago_dataset import shard_files, unpack
from go.RL.selfplay import play_matches, predictor
from train.common import save_agent, setup_gpu


def load(path):
    with h5py.File(path, 'r') as f:
        return load_prediction_agent(f, compile=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sl', default='models/sl_policy.h5')
    ap.add_argument('--out', default='models')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--iterations', type=int, default=500)
    ap.add_argument('--games', type=int, default=128, help='games per update')
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--batch', type=int, default=512)
    ap.add_argument('--snapshot-every', type=int, default=25, help='iterations between opponent snapshots')
    args = ap.parse_args()

    setup_gpu()
    rng = np.random.default_rng()
    pool_dir = os.path.join(args.out, 'opponents')
    current = os.path.join(args.out, 'rl_policy.h5')
    agent = load(current if args.resume else args.sl)
    model = agent.model
    opponent = load(args.sl)
    learner_predict = predictor(model)
    opponent_predict = predictor(opponent.model)
    if not os.path.exists(os.path.join(pool_dir, '00000.h5')):
        save_agent(opponent, os.path.join(pool_dir, '00000.h5'))
    start = len(os.listdir(pool_dir)) * args.snapshot_every - args.snapshot_every if args.resume else 0

    optimizer = keras.optimizers.SGD(args.lr, clipnorm=1.0)
    if keras.mixed_precision.global_policy().compute_dtype == 'float16':
        optimizer = keras.mixed_precision.LossScaleOptimizer(optimizer)
    optimizer.build(model.trainable_variables)

    @tf.function(reduce_retracing=True)
    def update(x, action, z):
        with tf.GradientTape() as tape:
            probs = model(x, training=True)
            picked = tf.gather(probs, action, batch_dims=1)
            loss = -tf.reduce_mean(z * tf.math.log(picked + 1e-7))
            scaled = optimizer.scale_loss(loss)
        grads = tape.gradient(scaled, model.trainable_variables)
        optimizer.apply(grads, model.trainable_variables)
        return loss

    for iteration in range(start + 1, start + args.iterations + 1):
        snapshot = rng.choice(sorted(f for f in os.listdir(pool_dir) if f.endswith('.h5')))
        opponent.model.set_weights(load(os.path.join(pool_dir, snapshot)).model.get_weights())
        x, actions, z, win_rate = play_matches(learner_predict, opponent_predict, args.games, rng)

        order = rng.permutation(len(actions))
        for i in range(0, len(order), args.batch):
            pick = order[i:i + args.batch]
            update(tf.constant(unpack(x[pick])), tf.constant(actions[pick], tf.int32),
                   tf.constant(z[pick]))

        print(f'iteration {iteration}: opponent {snapshot}, win rate {win_rate:.2f}, '
              f'{len(actions)} moves', flush=True)
        save_agent(DeepLearningAgent(model, agent.encoder), current)
        if iteration % args.snapshot_every == 0:
            save_agent(DeepLearningAgent(model, agent.encoder),
                       os.path.join(pool_dir, f'{iteration:05d}.h5'))


if __name__ == '__main__':
    main()
