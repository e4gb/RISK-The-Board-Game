"""Play against the trained network:  python _play_against.py

The board, rules, network size and search are the ones written in start_training.py. The opponent is loaded from
`save_path`, which is only read: playing does not train it or change it.

    --second          the opponent starts
    --temperature T   0 (default) = the opponent always picks the move its search tried most; higher = more random
"""
import argparse
import os
import sys

import torch

import start_training as setup
from define_method import MCTS, RiskNeuralNetwork
from risk_engine import Config, Phase, Risk

YOU, OPPONENT = 0, 1

USE_COLOR = sys.stdout.isatty() and "NO_COLOR" not in os.environ
GREEN, RED, GREY, BOLD = "32", "31", "90", "1"

PHASE_TEXT = {
    Phase.CLAIM: "Claim a free territory",
    Phase.SETUP: "Place your starting armies",
    Phase.DEPLOY: "Place this turn's new armies",
    Phase.ATTACK: "Attack",
    Phase.OCCUPY: "Move armies into the conquered territory",
    Phase.FORTIFY: "Fortify (move armies once, or end the turn)",
    Phase.FORTIFY_AMOUNT: "Choose how many armies to move",
}


def paint(text, color):
    return f"\033[{color}m{text}\033[0m" if USE_COLOR else text


def who(player):
    return paint("YOU", GREEN) if player == YOU else paint("OPPONENT", RED)


# ------------------------------------------------------------------------------------------------ the board ----
def territory(env, state, node):
    """One territory as a coloured box: its name, owner and armies."""
    name, owner = env.board.names[node], state.owner[node]
    if owner < 0:
        return paint(f"[{name}: free]", GREY)
    label, color = ("YOU", GREEN) if owner == YOU else ("OPP", RED)
    return paint(f"[{name}: {label} {state.troops[node]}]", color)


def line_order(board):
    """-> the nodes from one end to the other if the board is a single line, else None."""
    degrees = [len(neighbours) for neighbours in board.nbrs]
    if max(degrees) > 2 or degrees.count(1) != 2:
        return None
    order, previous = [degrees.index(1)], None
    while True:
        here = order[-1]
        onward = [int(v) for v in board.nbrs[here] if v != previous]
        if not onward:
            return order if len(order) == board.n else None
        order.append(onward[0])
        previous = here


def show_board(env, state):
    board = env.board
    print()
    order = line_order(board)
    if order:
        print("  Map:  " + " --- ".join(territory(env, state, node) for node in order))
        print()
    width = max(len(name) for name in board.names)
    print(paint(f"  {'Territory':<{width}}  Owner     Armies  Borders", BOLD))
    for node, name in enumerate(board.names):
        owner = state.owner[node]
        label, color = [("YOU", GREEN), ("OPPONENT", RED), ("free", GREY)][owner if owner >= 0 else 2]
        borders = ", ".join(board.names[v] for v in board.nbrs[node])
        print(f"  {name:<{width}}  {paint(f'{label:<8}', color)}  {state.troops[node]:>6}  {borders}")
    for nodes, bonus in board.continents:
        print(f"  Bonus +{bonus} for owning all of: {', '.join(board.names[v] for v in nodes)}")


def show_status(env, state):
    turns = f"{state.turn + 1}" if env.cfg.max_turns == float("inf") else f"{state.turn + 1} of {env.cfg.max_turns}"
    print(f"\n  Turn {turns} | {PHASE_TEXT[state.phase]}")
    if state.phase in (Phase.CLAIM, Phase.SETUP):
        print(f"  Starting armies left to place: you {state.setup_left[YOU]}, opponent {state.setup_left[OPPONENT]}")
    elif state.phase == Phase.DEPLOY:
        print(f"  New armies left to place: {state.deploy_left}")
    elif state.phase in (Phase.OCCUPY, Phase.FORTIFY_AMOUNT):
        print(f"  Moving from {env.board.names[state.source]} to {env.board.names[state.destination]}")


# ------------------------------------------------------------------------------------------------ the moves ----
def describe(env, state, action):
    """What `action` does in `state`, in words."""
    names, move = env.board.names, env.decode(action)
    kind = move[0]
    if kind == "place":
        node = move[1]
        if state.phase == Phase.CLAIM:
            return f"Claim {names[node]}"
        return f"Put 1 army on {names[node]} ({state.troops[node]} -> {state.troops[node] + 1})"
    if kind == "attack":
        source, target = move[1], move[2]
        attack_dice, defence_dice = min(3, state.troops[source] - 1), min(2, state.troops[target])
        return (f"Attack {names[target]} ({state.troops[target]} armies) from {names[source]} "
                f"({state.troops[source]} armies), {attack_dice} dice against {defence_dice}")
    if kind == "end_attack":
        return "Stop attacking"
    if kind == "amount":
        armies = env._amounts(state)[move[1]]
        return f"Move {armies} {'army' if armies == 1 else 'armies'} from {names[state.source]} to {names[state.destination]}"
    if kind == "fortify":
        return f"Move armies from {names[move[1]]} to {names[move[2]]} (amount is chosen next)"
    return "End the turn"


def show_outcome(env, before, action, after):
    """What the dice and the move changed."""
    move, names = env.decode(action), env.board.names
    if move[0] != "attack":
        return
    source, target = move[1], move[2]
    if after.owner[target] != before.owner[target]:
        print(paint(f"    {names[target]} was conquered!", BOLD))
    else:
        attacker_lost = before.troops[source] - after.troops[source]
        defender_lost = before.troops[target] - after.troops[target]
        print(f"    Dice: attacker lost {attacker_lost}, defender lost {defender_lost}")


def show_state(state):
    """Every field of the State, as the engine holds it. Node i is element i; player 0 is you."""
    print(paint("\n  State:", BOLD))
    for name, value in vars(state).items():
        if name == "phase":
            value = f"{int(value)} ({Phase(value).name})"
        elif hasattr(value, "tolist"):
            value = value.tolist()
        print(f"    {name:<11} = {value}")


def ask(env, state, network):
    """Show every legal move, with the network's probability for it, and return the one the user picks."""
    actions = env.legal_actions(state)
    policy, value = network.evaluate(state, actions)
    print(paint("\n  Your legal moves, and how likely the network would be to pick each in your place:", BOLD))
    for number, action in enumerate(actions, 1):
        print(f"    {number:>3}. {policy[action]:>6.1%}  {describe(env, state, action)}")
    print(f"  Network's value of this position for you: {value:+.2f} (-1 = loss, +1 = win)")
    while True:
        try:
            answer = input(f"\n  Choose 1-{len(actions)} (q to quit): ").strip().lower()
        except UnicodeDecodeError:      # a stray byte from the keyboard, e.g. half of a non-English character
            answer = ""
        if answer == "q":
            raise KeyboardInterrupt
        if answer.isdecimal() and 1 <= int(answer) <= len(actions):
            return actions[int(answer) - 1]
        print("  That is not one of the numbers in the list.")


# -------------------------------------------------------------------------------------------------- the game ----
def load_opponent(env):
    """-> the network with the weights saved by start_training.py."""
    if not os.path.exists(setup.save_path):
        sys.exit(f"No trained network at {setup.save_path}. Train one first: python start_training.py")
    state_size = len(RiskNeuralNetwork.encode(env.reset(), setup.troop_scale))
    network = RiskNeuralNetwork(state_size, env.n_actions, setup.hidden_size, setup.value_hidden_size,
                                setup.troop_scale)
    saved = torch.load(setup.save_path, weights_only=False)     # only your own file: loading can run code in it
    try:
        network.load_state_dict(saved["network"])
    except RuntimeError:
        sys.exit(f"{setup.save_path} was trained with another board or network size than start_training.py has now.")
    return network.eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--second", action="store_true", help="the opponent starts")
    parser.add_argument("--temperature", type=float, default=0.0, help="0 = strongest, higher = more random")
    args = parser.parse_args()

    torch.set_num_threads(1)
    env = Risk(setup.board_map, Config(max_turns=setup.max_turns, n_amounts=setup.n_amounts,
                                       start_armies=setup.start_armies, deploy_minimum=setup.deploy_minimum,
                                       army_per_territories_owned=setup.army_per_territories_owned))
    mcts = MCTS(load_opponent(env), env, setup.c_puct, setup.k, setup.alpha, setup.num_iterations, setup.max_depth)
    state = env.reset(random_initial_territories=setup.random_initial_territories,
                      starting_player=OPPONENT if args.second else YOU)

    print(f"You are {who(YOU)}, the network from {setup.save_path} is the {who(OPPONENT)}.")
    shown_opponent_header = False
    while not state.done:
        if state.player == YOU:
            shown_opponent_header = False
            print("\n" + "=" * 72)
            show_board(env, state)
            show_status(env, state)
            show_state(state)
            action = ask(env, state, mcts.network)
        else:
            if not shown_opponent_header:
                print("\n" + "-" * 72)
                shown_opponent_header = True
            policy = mcts.search(state, args.temperature)
            action = int(pick(policy))
        text = describe(env, state, action)
        after = env.step(state, action)[0]
        print(f"\n  {who(state.player)}: {paint(text, BOLD)}")
        show_outcome(env, state, action, after)
        state = after

    print("\n" + "=" * 72)
    show_board(env, state)
    if state.winner < 0:
        print(f"\n  No winner: the game reached the limit of {env.cfg.max_turns} turns.")
    else:
        print(paint(f"\n  {'You won!' if state.winner == YOU else 'The opponent won.'}", BOLD))


def pick(policy):
    """One action, picked with the probabilities the search gave."""
    actions = list(policy)
    weights = torch.tensor([policy[a] for a in actions], dtype=torch.float64)
    return actions[int(torch.multinomial(weights, 1))]


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nGame left.")
