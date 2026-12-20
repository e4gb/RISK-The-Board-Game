"""Train a network:  python start_training.py [--time MINUTES]

Each iteration plays games, trains on them and saves to `save_path`. Stop with Ctrl+C.
With --time, no new iteration starts after that many minutes; the running one is finished and saved.
Run it again to continue from the last save.
"""
import argparse
import os
import time
from itertools import count

from define_method import MCTS, ReplayBuffer, RiskNeuralNetwork, load, make_optimizer, save, train
from board import classic, four_node
from parallel_cpu import play_games, workers
from risk_engine import Config, Risk

# ---- hyperparameters.md -------------------------------
num_workers = 1                # CPU acceleration. Games played at once (1 = one after another)
save_path = "model.pt"

board_map = four_node()        # board choice, also defines bonus for owning full continent 
start_armies = 4               # per player
deploy_minimum = 1             # base armies given per turn (3 = standard Risk)
army_per_territories_owned = float("inf") # one army per this many territories owned (3 = standard Risk)

max_turns = 10_000  # float("inf")
max_depth = float("inf")
n_amounts = 10

hidden_size = 256
value_hidden_size = 128
troop_scale = 10

num_iterations = 100             # look-aheads per move
c_puct = 1.5
k = 2
alpha = 0.5
temperature = 1.0
random_initial_territories = False

capacity = 1_000_000
num_games = 25                  # games per iteration
num_training_steps = 100
mini_batch_size = 256
regularization = 0.0001
learning_rate = 0.001
beta1 = 0.9
beta2 = 0.999
epsilon = 1e-8
# -----------------------------------------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--time", type=float, default=float("inf"), help="minutes to train for")
    deadline = time.time() + parser.parse_args().time * 60

    env = Risk(board_map, Config(max_turns=max_turns, n_amounts=n_amounts, start_armies=start_armies,
                                  deploy_minimum=deploy_minimum, army_per_territories_owned=army_per_territories_owned))
    state_size = len(RiskNeuralNetwork.encode(env.reset(), troop_scale))
    network = RiskNeuralNetwork(state_size, env.n_actions, hidden_size, value_hidden_size, troop_scale)
    mcts = MCTS(network, env, c_puct, k, alpha, num_iterations, max_depth)
    optimizer = make_optimizer(network, learning_rate, beta1, beta2, epsilon)
    replay_buffer = ReplayBuffer(capacity)

    if os.path.exists(save_path):
        load(save_path, network, optimizer, replay_buffer)
        print(f"Continuing from {save_path} ({len(replay_buffer)} examples)")

    with workers(num_workers) as pool:
        for iteration in count(1):
            started = time.time()
            print(f"Iteration {iteration}: playing {num_games} games ...", flush=True)

            # 1. self-play
            games = play_games(pool, mcts, temperature, random_initial_territories, num_games)
            for number, examples in enumerate(games, 1):
                replay_buffer.add(examples)
                stopped = "  (stopped at max_turns)" if examples[-1][2] is None else ""
                print(f"  game {number}/{num_games}: {len(examples)} moves{stopped}", flush=True)

            # 2. training
            losses = train(network, optimizer, replay_buffer, num_training_steps, mini_batch_size, regularization)

            # 3. save
            save(save_path, network, optimizer, replay_buffer)
            print(f"  loss {losses[-1]:.3f} | saved | {(time.time() - started) / 60:.1f} minutes", flush=True)

            if time.time() >= deadline:
                print("Time is up.")
                break


if __name__ == "__main__":      # the worker processes read this file too, and must not start training themselves
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped. Run again to continue from the last save.")
