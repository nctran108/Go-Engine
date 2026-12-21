"""Step 4: value network.

  python train/alphago_value.py pretrain            # from human game results
  python train/alphago_value.py generate            # self-play positions, one per game
  python train/alphago_value.py finetune            # train on those positions
"""
import argparse
import os
import sys
import time

sys.path.append(os.getcwd())

import h5py
import keras
import numpy as np

from go.data.alphago_dataset import save_shard, shard_files
from go.data.shard_loader import dataset
from go.encoders.alphago_value import AlphaGoValueEncoder
from go.RL.selfplay import predictor, value_positions
from go.agent.predict import load_prediction_agent
from go.RL.value import ValueAgent, load_value_agent
from networks.alphaGo import alphaGoModel
from train.common import save_agent, setup_gpu


def load_policy(path):
    with h5py.File(path, 'r') as f:
        return predictor(load_prediction_agent(f, compile=False).model)


def generate(args):
    rng = np.random.default_rng()
    sl = load_policy(args.sl)
    rl = load_policy(args.rl if os.path.exists(args.rl) else args.sl)
    os.makedirs(args.selfplay_data, exist_ok=True)
    done, rows = 0, []
    while done < args.positions:
        rows += value_positions(sl, rl, args.games, rng)
        print(f'{done + len(rows)}/{args.positions} positions', flush=True)
        if len(rows) >= 4096 or done + len(rows) >= args.positions:
            # every tenth shard is held out for testing
            number = len(shard_files(args.selfplay_data, ''))
            split = 'test' if number % 10 == 0 else 'train'
            save_shard(os.path.join(args.selfplay_data, f'{split}_{time.time_ns()}.npz'), *zip(*rows))
            done, rows = done + len(rows), []


def train(args):
    data_dir = args.data if args.stage == 'pretrain' else args.selfplay_data
    train_files = shard_files(data_dir, 'train')
    test_files = shard_files(data_dir, 'test')
    if not train_files or not test_files:
        sys.exit(f'need train and test shards in {data_dir}')
    path = os.path.join(args.out, 'value.h5')
    encoder = AlphaGoValueEncoder((19, 19))
    if args.stage == 'finetune' or args.resume:
        with h5py.File(path, 'r') as f:
            model = load_value_agent(f, compile=False).model
    else:
        model = alphaGoModel(encoder.shape())
    lr = args.lr or (3e-4 if args.stage == 'pretrain' else 1e-4)
    model.compile(optimizer=keras.optimizers.Adam(lr, clipnorm=1.0), loss='mse')
    agent = ValueAgent(model, encoder)

    class SaveBest(keras.callbacks.Callback):
        best = float('inf')

        def on_epoch_end(self, epoch, logs=None):
            if logs['val_loss'] < self.best:
                self.best = logs['val_loss']
                save_agent(agent, path)

    model.fit(dataset(train_files, args.batch, 'value', augment=True),
              steps_per_epoch=args.steps, epochs=args.epochs,
              validation_data=dataset(test_files, args.batch, 'value', augment=False),
              validation_steps=args.val_steps,
              callbacks=[SaveBest(), keras.callbacks.EarlyStopping(patience=6)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['pretrain', 'generate', 'finetune'])
    ap.add_argument('--data', default='go/data/alphago')
    ap.add_argument('--selfplay-data', default='go/data/alphago_selfplay')
    ap.add_argument('--out', default='models')
    ap.add_argument('--sl', default='models/sl_policy.h5')
    ap.add_argument('--rl', default='models/rl_policy.h5')
    ap.add_argument('--positions', type=int, default=200000)
    ap.add_argument('--games', type=int, default=256, help='parallel games while generating')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--steps', type=int, default=1000)
    ap.add_argument('--val-steps', type=int, default=50)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--lr', type=float, default=0)
    args = ap.parse_args()

    setup_gpu()
    generate(args) if args.stage == 'generate' else train(args)


if __name__ == '__main__':
    main()
