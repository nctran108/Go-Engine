"""Step 2: supervised policy from human games.

  python train/alphago_policy_sl.py              # strong policy
  python train/alphago_policy_sl.py --fast       # small rollout policy
"""
import argparse
import os
import sys

sys.path.append(os.getcwd())

import h5py
import keras

from go.agent.predict import DeepLearningAgent, load_prediction_agent
from go.data.alphago_dataset import shard_files
from go.data.shard_loader import dataset
from go.encoders.alphago import AlphaGoEncoder
from networks.alphaGo import alphaGoModel, fast_policy_model
from train.common import save_agent, setup_gpu


class SaveAgent(keras.callbacks.Callback):
    def __init__(self, agent, last_path, best_path):
        super().__init__()
        self.agent, self.last_path, self.best_path = agent, last_path, best_path
        self.best = float('inf')

    def on_epoch_end(self, epoch, logs=None):
        save_agent(self.agent, self.last_path)
        if logs['val_loss'] < self.best:
            self.best = logs['val_loss']
            save_agent(self.agent, self.best_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='go/data/alphago')
    ap.add_argument('--out', default='models')
    ap.add_argument('--fast', action='store_true')
    ap.add_argument('--resume', action='store_true', help='continue from the last saved agent')
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--steps', type=int, default=2000, help='batches per epoch')
    ap.add_argument('--val-steps', type=int, default=50)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--lr', type=float, default=5e-4)
    args = ap.parse_args()

    setup_gpu()
    os.makedirs(args.out, exist_ok=True)
    train_files = shard_files(args.data, 'train')
    test_files = shard_files(args.data, 'test')
    if not train_files or not test_files:
        sys.exit('no shards found, run train/alphago_prepare_data.py first')

    name = 'fast_policy' if args.fast else 'sl_policy'
    best_path = os.path.join(args.out, name + '.h5')
    last_path = os.path.join(args.out, name + '_last.h5')
    encoder = AlphaGoEncoder((19, 19))
    if args.resume:
        model = load_prediction_agent(h5py.File(last_path, 'r'), compile=False).model
    elif args.fast:
        model = fast_policy_model(encoder.shape())
    else:
        model = alphaGoModel(encoder.shape(), is_policy_net=True)
    model.compile(optimizer=keras.optimizers.Adam(args.lr, clipnorm=1.0),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy', keras.metrics.SparseTopKCategoricalAccuracy(5, name='top5')])

    model.fit(dataset(train_files, args.batch, 'policy', augment=True),
              steps_per_epoch=args.steps, epochs=args.epochs,
              validation_data=dataset(test_files, args.batch, 'policy', augment=False),
              validation_steps=args.val_steps,
              callbacks=[SaveAgent(DeepLearningAgent(model, encoder), last_path, best_path),
                         keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=4, verbose=1),
                         keras.callbacks.CSVLogger(os.path.join(args.out, name + '.csv'),
                                                   append=args.resume)])


if __name__ == '__main__':
    main()
