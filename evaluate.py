"""Play two agents against each other and report who wins.

    python evaluate.py model_iter5.pt model_iter10.pt --games 100
    python evaluate.py model_iter10.pt random --games 100
    python evaluate.py model_iter10.pt random --lookahead 0          # the network's own policy, no search

An agent is a checkpoint file or the word `random`. Both agents must look ahead the same number of simulations per
move and use the same search settings, or nothing is played and an error says what differs. With no --lookahead,
each checkpoint uses the one it was trained with, so two checkpoints trained with different look-ahead are refused:
pass --lookahead N to set it for both. `random` takes its search settings from the other agent.

Every pair of games swaps who moves first, so --games must be even.
"""
import argparse
import math
from dataclasses import dataclass

import numpy as np

import checkpoints
from define_method import MCTS


class RandomNetwork:
    """Knows nothing: every legal action is equally likely and every position is worth 0. With a look-ahead of 0 an
    agent built on it plays uniformly random moves; with a look-ahead above 0 it is a searcher with no knowledge."""

    def evaluate(self, state, legal_actions):
        if not legal_actions:
            return {}, 0.0
        return {a: 1 / len(legal_actions) for a in legal_actions}, 0.0


class Agent:
    """A network plus how it searches. lookahead = simulations per move; 0 means no search: play the network's policy."""

    def __init__(self, name, network, lookahead, c_puct=1.5, k=2, alpha=0.5, max_depth=math.inf, temperature=0.0):
        if lookahead < 0 or int(lookahead) != lookahead:
            raise ValueError("lookahead must be a whole number, 0 or more")
        self.name, self.network, self.lookahead = name, network, int(lookahead)
        self.c_puct, self.k, self.alpha, self.max_depth, self.temperature = c_puct, k, alpha, max_depth, temperature
        self._mcts = None

    def choose(self, env, state):
        if self.lookahead == 0:
            policy = self._temper(self.network.evaluate(state, env.legal_actions(state))[0])
        else:
            if self._mcts is None or self._mcts.env is not env:
                self._mcts = MCTS(self.network, env, self.c_puct, self.k, self.alpha, self.lookahead, self.max_depth)
            policy = self._mcts.search(state, self.temperature)
        if self.temperature == 0:
            return max(policy, key=policy.get)
        return int(np.random.choice(list(policy), p=list(policy.values())))

    def _temper(self, priors):
        """The search applies the temperature itself; with no search it is applied here."""
        if self.temperature == 0:
            return priors
        powered = {a: p ** (1 / self.temperature) for a, p in priors.items()}
        total = sum(powered.values())
        return {a: p / total for a, p in powered.items()}


def check_comparable(a, b):
    """Raise ValueError unless the two agents search the same way."""
    if a.lookahead != b.lookahead:
        raise ValueError(f"not the same look-ahead: {a.name} looks ahead {a.lookahead} simulations per move, "
                         f"{b.name} {b.lookahead}. Use the same for both (--lookahead N).")
    differences = [f"{field}: {a.name} {getattr(a, field)}, {b.name} {getattr(b, field)}"
                   for field in (("c_puct", "k", "alpha", "max_depth") if a.lookahead else ()) + ("temperature",)
                   if getattr(a, field) != getattr(b, field)]
    if differences:
        raise ValueError("not the same search settings: " + "; ".join(differences))


@dataclass
class Result:
    a_name: str
    b_name: str
    games: int
    a_wins: int = 0
    b_wins: int = 0
    cutoffs: int = 0                # stopped at max_turns, no winner
    a_wins_moving_first: int = 0
    a_games_moving_first: int = 0

    @property
    def a_score(self):              # a win is 1, a cutoff is half
        return (self.a_wins + 0.5 * self.cutoffs) / self.games

    def interval(self, z=1.96):
        """The 95% Wilson interval for a_score (a cutoff counts as half a win, so this is approximate)."""
        n, p = self.games, self.a_score
        centre = (p + z * z / (2 * n)) / (1 + z * z / n)
        half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        return centre - half, centre + half

    def report(self):
        low, high = self.interval()
        first, second = self.a_games_moving_first, self.games - self.a_games_moving_first
        return "\n".join([
            f"{self.a_name}  vs  {self.b_name}   ({self.games} games, sides swapped every game)",
            f"  {self.a_name} wins {self.a_wins}, {self.b_name} wins {self.b_wins}, stopped at max_turns {self.cutoffs}",
            f"  {self.a_name} score {self.a_score:.3f}   95% interval {low:.3f} to {high:.3f}   (0.5 = equal)",
            f"  {self.a_name} won {self.a_wins_moving_first}/{first} moving first, "
            f"{self.a_wins - self.a_wins_moving_first}/{second} moving second"])


def play_game(env, agents, seed, random_initial_territories=False):
    """agents = (the agent that is player 0, the agent that is player 1). -> the winner (0 or 1), or -1 if stopped."""
    np.random.seed(seed)                                        # the moves chosen by sampling
    state = env.reset(seed=seed, random_initial_territories=random_initial_territories)         # seed: the dice
    while not state.done:
        state, _, _ = env.step(state, agents[state.player].choose(env, state))
    return state.winner


def play_match(env, a, b, games, seed=0, random_initial_territories=False, progress=None):
    """Agent `a` against agent `b`. Each pair of games has the same seed and swaps who moves first. -> Result."""
    check_comparable(a, b)
    if games < 2 or games % 2:
        raise ValueError("games must be an even number, so each agent moves first equally often")
    result = Result(a.name, b.name, games)
    for game in range(games):
        a_moves_first = game % 2 == 0
        order = (a, b) if a_moves_first else (b, a)
        winner = play_game(env, order, seed + game // 2, random_initial_territories)
        result.a_games_moving_first += a_moves_first
        if winner < 0:
            result.cutoffs += 1
        elif winner == (0 if a_moves_first else 1):         # by seat, so the same agent may play both sides
            result.a_wins += 1
            result.a_wins_moving_first += a_moves_first
        else:
            result.b_wins += 1
        if progress:
            progress(game + 1, games)
    return result


# ------------------------------------------------------------------------------------------- command line ----
def agent_from_checkpoint(path, args):
    network, meta = checkpoints.load_checkpoint(path)
    hp = meta["hyperparameters"]
    pick = lambda given, saved: saved if given is None else given
    agent = Agent(path, network, pick(args.lookahead, hp["num_iterations"]), pick(args.c_puct, hp["c_puct"]),
                  pick(args.k, hp["k"]), pick(args.alpha, hp["alpha"]), pick(args.max_depth, hp["max_depth"]), args.temperature)
    return agent, meta


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("agent_a", help="a model_iter{N}.pt file, or `random`")
    parser.add_argument("agent_b", help="a model_iter{N}.pt file, or `random`")
    parser.add_argument("--games", type=int, default=100, help="number of games, even (default 100)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.0, help="0 (default): always the most tried move")
    parser.add_argument("--lookahead", type=int, help="simulations per move, for both agents")
    parser.add_argument("--c-puct", type=float, dest="c_puct")
    parser.add_argument("--k", type=float)
    parser.add_argument("--alpha", type=float)
    parser.add_argument("--max-depth", type=float, dest="max_depth")
    parser.add_argument("--random-initial-territories", action="store_true",
                        help="deal the territories randomly instead of claiming them in turn (more varied games)")
    args = parser.parse_args()

    loaded = {role: agent_from_checkpoint(path, args) for role, path in (("a", args.agent_a), ("b", args.agent_b))
              if path != "random"}
    if not loaded:
        parser.error("at least one agent must be a checkpoint, to say which game to play")
    metas = [meta for _, meta in loaded.values()]
    for meta in metas[1:]:
        different = [r for r in checkpoints.RULES if meta["hyperparameters"][r] != metas[0]["hyperparameters"][r]]
        if different:
            raise ValueError(f"the checkpoints were trained on different games (differing: {', '.join(different)})")

    agents = {}
    for role, path in (("a", args.agent_a), ("b", args.agent_b)):
        if role in loaded:
            agents[role] = loaded[role][0]
        else:
            other = loaded["b" if role == "a" else "a"][0]      # `random` searches like the other agent
            agents[role] = Agent("random", RandomNetwork(), other.lookahead, other.c_puct, other.k, other.alpha,
                                 other.max_depth, other.temperature)

    env = checkpoints.build_env(metas[0])
    result = play_match(env, agents["a"], agents["b"], args.games, args.seed, args.random_initial_territories,
                        progress=lambda done, total: print(f"\r  game {done}/{total}", end="", flush=True))
    print("\r" + " " * 30 + "\r" + result.report())


if __name__ == "__main__":
    main()
