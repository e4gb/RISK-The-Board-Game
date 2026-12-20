"""Look at the replay buffer saved by training:  python _show_buffer.py [--last N]

Reads `save_path` from start_training.py and changes nothing.
"""
import argparse

import torch

import start_training as setup
from _play_against import describe
from risk_engine import Config, Risk


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--last", type=int, default=5, help="how many of the newest examples to show")
    last = parser.parse_args().last

    env = Risk(setup.board_map, Config(max_turns=setup.max_turns, n_amounts=setup.n_amounts,
                                       start_armies=setup.start_armies, deploy_minimum=setup.deploy_minimum,
                                       army_per_territories_owned=setup.army_per_territories_owned))
    saved = torch.load(setup.save_path, weights_only=False)     # only load your own files: loading can run code
    examples = saved["examples"]                                # [(state, policy, z), ...]
    print(f"{len(examples)} examples in {setup.save_path}")

    for state, policy, z in examples[max(0, len(examples) - last):]:
        print()
        for name, value in vars(state).items():
            print(f"  {name:<12} = {value.tolist() if hasattr(value, 'tolist') else value}")
        print("  policy:", {int(a): round(float(p), 2) for a, p in policy.items() if p > 0})
        print("  z:", z)
        print("  policy explained:")
        for action, probability in sorted(policy.items(), key=lambda item: -item[1]):
            if probability > 0:
                print(f"    {probability:6.1%}  action {int(action):>3}  {env.decode(action)}  {describe(env, state, action)}")


if __name__ == "__main__":
    main()
