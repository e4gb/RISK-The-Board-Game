"""Numbered checkpoints with a record of the settings that made them.

`model_iter{N}.pt` holds the network weights and a `meta` dictionary; `model_iter{N}.json` is a readable copy of `meta`.
A checkpoint has no optimizer and no replay buffer (it is for playing and comparing, not for continuing training:
`model.pt` does that). It can rebuild its own network and game, so nothing has to be typed in again to use it.
"""
import glob
import json
import os
import re
import subprocess
import time

import torch

import board as boards
from define_method import RiskNeuralNetwork
from risk_engine import Config, Risk

# The settings that define the game. Two checkpoints can only play each other if these are equal.
RULES = ("board_name", "start_armies", "deploy_minimum", "army_per_territories_owned", "max_turns", "n_amounts")


def hyperparameters(setup):
    """Every number, text and flag in the settings block of `setup` (the start_training module), plus the board's name."""
    found = {name: value for name, value in vars(setup).items()
             if name.islower() and not name.startswith("_") and type(value) in (int, float, str, bool)}
    for name in ("four_node", "classic"):                       # the board is an object, so record which one it is
        if getattr(boards, name)().names == setup.board_map.names:
            found["board_name"] = name
    if "board_name" not in found:
        raise ValueError("the board in the settings is not one of board.py's four_node() or classic()")
    return found


def make_meta(setup, network, env, iteration):
    return {"iteration": iteration,
            "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "git_commit": _git_commit(),
            "torch_version": str(torch.__version__),
            "state_size": network.shared[0].in_features,
            "n_actions": env.n_actions,
            "hyperparameters": hyperparameters(setup)}


def _git_commit():
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=here, capture_output=True, text=True, check=True)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=here, capture_output=True, text=True, check=True)
        return commit.stdout.strip() + ("+uncommitted changes" if dirty.stdout.strip() else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def checkpoint_path(directory, iteration):
    return os.path.join(directory, f"model_iter{iteration}.pt")


def latest_iteration(directory):
    """-> the highest N among the model_iter{N}.pt files in `directory`, or 0 if there are none."""
    numbers = [int(m.group(1)) for f in glob.glob(os.path.join(directory, "model_iter*.pt"))
               if (m := re.fullmatch(r"model_iter(\d+)\.pt", os.path.basename(f)))]
    return max(numbers, default=0)


def save_checkpoint(path, network, meta):
    """Written to a second file first, like define_method.save, so a crash cannot leave half a checkpoint."""
    torch.save({"network": network.state_dict(), "meta": meta}, path + ".part")
    os.replace(path + ".part", path)
    with open(os.path.splitext(path)[0] + ".json", "w") as f:
        json.dump(meta, f, indent=2)


def load_checkpoint(path):
    """-> (network, meta). The network is built to the saved size, so it fits the saved weights."""
    saved = torch.load(path, weights_only=True)             # only tensors and plain values: safe to load
    meta = saved["meta"]
    hp = meta["hyperparameters"]
    network = RiskNeuralNetwork(meta["state_size"], meta["n_actions"], hp["hidden_size"], hp["value_hidden_size"], hp["troop_scale"])
    network.load_state_dict(saved["network"])
    network.eval()
    return network, meta


def build_env(meta, seed=None):
    """The game the checkpoint was trained on."""
    hp = meta["hyperparameters"]
    config = Config(max_turns=hp["max_turns"], n_amounts=hp["n_amounts"], start_armies=hp["start_armies"],
                    deploy_minimum=hp["deploy_minimum"], army_per_territories_owned=hp["army_per_territories_owned"])
    return Risk(getattr(boards, hp["board_name"])(), config, seed=seed)
