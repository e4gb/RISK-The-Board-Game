"""Play several self-play games at the same time, one per processor core."""
import multiprocessing
import signal
from contextlib import nullcontext

import numpy as np
import torch

from define_method import self_play


def workers(num_workers):
    """Use with `with`. -> a pool of worker processes, or None if num_workers is 1."""
    if num_workers == 1:
        return nullcontext()
    ignore_ctrl_c = (signal.SIGINT, signal.SIG_IGN)     # the main program handles Ctrl+C and stops the workers
    return multiprocessing.get_context("spawn").Pool(num_workers, initializer=signal.signal, initargs=ignore_ctrl_c)


def play_games(pool, mcts, temperature, random_initial_territories, num_games):
    """-> the examples of `num_games` games, one game at a time, as they finish."""
    if pool is None:
        return (self_play(mcts.env, mcts, temperature, random_initial_territories) for _ in range(num_games))
    seeds = np.random.randint(2**31, size=num_games)
    jobs = [(mcts, temperature, random_initial_territories, int(seed)) for seed in seeds]
    return pool.imap_unordered(_play_one, jobs)


def _play_one(job):
    """One game in a worker. Each game gets its own seed, or workers could play the same game."""
    mcts, temperature, random_initial_territories, seed = job
    torch.set_num_threads(1)                            # one core per worker
    np.random.seed(seed)                                # the move choices
    mcts.env.rng = np.random.default_rng(seed)          # the dice
    return self_play(mcts.env, mcts, temperature, random_initial_territories)
