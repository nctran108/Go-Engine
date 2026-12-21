"""Step 1: encode human games.   python train/alphago_prepare_data.py --games 30000"""
import argparse
import glob
import os
import sys
import zlib
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool

sys.path.append(os.getcwd())
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')  # CPU only work
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

from tqdm import tqdm

from go.data.alphago_dataset import process_archive, shard_files

MAX_RESTARTS = 20


def run(jobs, workers, out_dir):
    """Encodes every archive, starting again if a worker process dies."""
    total, restarts = 0, 0
    with tqdm(total=len(jobs), desc='archives') as bar:
        while jobs:
            unfinished = list(jobs)
            try:
                with ProcessPoolExecutor(workers) as pool:
                    futures = {pool.submit(process_archive, job): job for job in jobs}
                    while futures:
                        done, _ = wait(futures, timeout=10, return_when=FIRST_COMPLETED)
                        for future in done:
                            total += future.result()[1]
                            unfinished.remove(futures.pop(future))
                            bar.update()
                        bar.set_postfix_str(f'{len(shard_files(out_dir, ""))} shards saved')
            except BrokenProcessPool:
                restarts += 1
                if restarts > MAX_RESTARTS:
                    sys.exit('workers keep crashing, check the machine (BIOS, memory, cooling)')
                tqdm.write(f'a worker process crashed, restarting ({restarts}/{MAX_RESTARTS})')
            jobs = unfinished
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=30000, help='approximate number of games, 0 = all')
    ap.add_argument('--raw', default='go/data/raw')
    ap.add_argument('--out', default='go/data/alphago')
    ap.add_argument('--workers', type=int, default=4, help='raise only if the machine is stable under load')
    args = ap.parse_args()

    archives = sorted(glob.glob(os.path.join(args.raw, '*.tar.gz')))
    if not archives:
        sys.exit(f'no KGS archives in {args.raw}')
    os.makedirs(args.out, exist_ok=True)
    per_archive = -(-args.games // len(archives)) if args.games else 0
    # about one archive in twenty is held out for testing
    jobs = [(a, args.out, 'test' if zlib.crc32(os.path.basename(a).encode()) % 20 == 0 else 'train',
             per_archive) for a in archives]
    if all(j[2] == 'train' for j in jobs):
        jobs[-1] = (jobs[-1][0], args.out, 'test', per_archive)

    total = run(jobs, args.workers, args.out)
    print(f'wrote {total} new positions to {args.out}')


if __name__ == '__main__':
    main()
