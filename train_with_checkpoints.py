"""Train exactly like start_training.py, and also keep every iteration:  python train_with_checkpoints.py [--time MINUTES]

After each iteration this writes model_iter{N}.pt (+ .json) next to `save_path`, with the settings used.
Neither model.pt nor the checkpoints contain the replay buffer, to save disk space. A run that is continued from
model.pt therefore starts with an empty buffer (the network and Adam are kept) and fills it with new games.
start_training.py is not changed: this script runs its main() with its own save and load.
"""
import os

import torch

import checkpoints
import start_training as setup

next_iteration = None           # set at the first save


def save_without_buffer(path, network, optimizer, replay_buffer):
    """Like define_method.save, but the examples are left out."""
    torch.save({"network": network.state_dict(), "optimizer": optimizer.state_dict()}, path + ".part.pt")
    os.replace(path + ".part.pt", path)


def load_without_buffer(path, network, optimizer, replay_buffer):
    """Like define_method.load. A file with no examples gives an empty buffer; an older one with examples keeps them.
    Only load files you saved yourself: loading a file can run code that is inside it."""
    saved = torch.load(path, weights_only=False)
    network.load_state_dict(saved["network"])
    optimizer.load_state_dict(saved["optimizer"])
    replay_buffer.buffer.clear()
    replay_buffer.add(saved.get("examples", []))


def save_and_checkpoint(path, network, optimizer, replay_buffer):
    global next_iteration
    save_without_buffer(path, network, optimizer, replay_buffer)

    directory = os.path.dirname(path)
    if next_iteration is None:
        done = checkpoints.latest_iteration(directory)
        if not done:        # a run that began before there were checkpoints: Adam counts one step per training step
            steps = max((int(s["step"]) for s in optimizer.state_dict()["state"].values()), default=0)
            done = max(steps // setup.num_training_steps - 1, 0)        # this iteration is already trained on
        next_iteration = done + 1
    iteration, next_iteration = next_iteration, next_iteration + 1

    env = setup.Risk(setup.board_map, setup.Config(max_turns=setup.max_turns, n_amounts=setup.n_amounts,
                     start_armies=setup.start_armies, deploy_minimum=setup.deploy_minimum,
                     army_per_territories_owned=setup.army_per_territories_owned))
    meta = checkpoints.make_meta(setup, network, env, iteration)
    checkpoints.save_checkpoint(checkpoints.checkpoint_path(directory, iteration), network, meta)
    print(f"  checkpoint model_iter{iteration}.pt", flush=True)


if __name__ == "__main__":      # the worker processes read this file too, and must not start training themselves
    setup.save = save_and_checkpoint        # main() looks `save` and `load` up in its own module
    setup.load = load_without_buffer
    try:
        setup.main()
    except KeyboardInterrupt:
        print("\nStopped. Run again to continue from the last save.")
