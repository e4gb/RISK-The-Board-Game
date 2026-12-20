"""Everything that learns or searches: the network, the training, the replay buffer, Monte Carlo tree search and self-play.
"""
import math
from collections import deque

import numpy as np
import torch
import torch.nn as nn

from risk_engine import Phase


class RiskNeuralNetwork(nn.Module):
    def __init__(self, state_size, num_actions, hidden_size, value_hidden_size, troop_scale):
        super().__init__()
        self.troop_scale = troop_scale

        # Shared representation
        self.shared = nn.Sequential(
            nn.Linear(state_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU()
        )

        # Policy output
        self.policy_head = nn.Linear(hidden_size, num_actions)

        # Value output
        self.value_head = nn.Sequential(
            nn.Linear(hidden_size, value_hidden_size),
            nn.ReLU(),
            nn.Linear(value_hidden_size, 1),
            nn.Tanh()                   # value in [-1, 1]
        )

    def forward(self, states):
        features = self.shared(states)
        return self.policy_head(features), self.value_head(features)

    @staticmethod
    def encode(state, troop_scale):
        """A game State as numbers, seen by the player who is to act (so the first owner column is always "mine")."""
        nodes = np.arange(len(state.owner))
        owner = np.stack([state.owner == state.player, state.owner == 1 - state.player], axis=1)   # mine, theirs
        # the engine keeps source, destination and low after the move is finished, so show them only while they mean something
        moving = state.phase in (Phase.OCCUPY, Phase.FORTIFY_AMOUNT)
        return torch.tensor(np.concatenate([
            owner.ravel(),
            state.troops / troop_scale,
            moving & (nodes == state.source),                  # the move being made, while choosing how many to move
            moving & (nodes == state.destination),
            np.eye(len(Phase))[state.phase],
            np.roll(state.setup_left, -state.player) / troop_scale,
            [state.deploy_left / troop_scale, state.low / 3 if state.phase == Phase.OCCUPY else 0],       # 3: the most attack dice
        ]), dtype=torch.float32)

    @torch.no_grad()
    def evaluate(self, state, legal_actions):
        """-> ({legal action: prior}, value for the player to act). This is what MCTS calls."""
        logits, value = self(self.encode(state, self.troop_scale))
        # masking must happen before softmax: an illegal action at -inf gets probability zero
        mask = torch.zeros_like(logits, dtype=torch.bool)
        mask[legal_actions] = True
        policy = torch.softmax(logits.masked_fill(~mask, float("-inf")), dim=-1)
        return dict(zip(legal_actions, policy[legal_actions].tolist())), value.item()


"""Training the network on mini-batches from the replay buffer, and saving it. """
import os

import torch.nn.functional as F


def make_optimizer(network, learning_rate, beta1, beta2, epsilon):
    """Make it once and keep it between calls to train(): Adam remembers its earlier steps."""
    return torch.optim.Adam(network.parameters(), lr=learning_rate, betas=(beta1, beta2), eps=epsilon)


def loss_of(network, mini_batch, regularization):
    """mini_batch: [(state, pi, z)], where z is None if that game was stopped without a winner."""
    states, pis, zs = zip(*mini_batch)
    logits, values = network(torch.stack([network.encode(s, network.troop_scale) for s in states]))

    # pi as a row over all actions. The search gave a number to every legal action, so its keys are the legal ones.
    target = torch.zeros_like(logits)
    legal = torch.zeros_like(logits, dtype=torch.bool)
    for row, pi in enumerate(pis):
        actions = [int(a) for a in pi]
        legal[row, actions] = True
        target[row, actions] = torch.tensor(list(pi.values()), dtype=target.dtype)

    # Policy loss: every example. Illegal actions are masked before the softmax, then count as zero.
    log_p = F.log_softmax(logits.masked_fill(~legal, float("-inf")), dim=-1).masked_fill(~legal, 0)
    policy_loss = -(target * log_p).sum(dim=-1).mean()

    # Value loss: only use the examples that have a z.
    with_z = [i for i, z in enumerate(zs) if z is not None]
    value_loss = 0.0
    if with_z:
        value_loss = F.mse_loss(values[with_z, 0], torch.tensor([float(zs[i]) for i in with_z]))

    # Regularization: a penalty on large weights.
    penalty = regularization * sum((w ** 2).sum() for w in network.parameters())

    return policy_loss + value_loss + penalty


def train(network, optimizer, replay_buffer, num_training_steps, mini_batch_size, regularization):
    """One mini-batch per training step. -> the loss of every step."""
    losses = []
    for _ in range(num_training_steps):
        loss = loss_of(network, replay_buffer.sample(mini_batch_size), regularization)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses


def save(path, network, optimizer, replay_buffer):
    """Written to a second file first, so a crash while saving leaves the previous save whole."""
    torch.save({"network": network.state_dict(), "optimizer": optimizer.state_dict(),
                "examples": list(replay_buffer.buffer)}, path + ".part.pt")
    os.replace(path + ".part.pt", path)


def load(path, network, optimizer, replay_buffer):
    """Only load files you saved yourself: loading a file can run code that is inside it."""
    saved = torch.load(path, weights_only=False)
    network.load_state_dict(saved["network"])
    optimizer.load_state_dict(saved["optimizer"])
    replay_buffer.buffer.clear()
    replay_buffer.add(saved["examples"])



class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)        # when full, the oldest examples drop out

    def add(self, examples):
        self.buffer.extend(examples)

    def sample(self, mini_batch_size):
        """A random mini-batch, with replacement: an example can come twice in one mini-batch and again in the next."""
        indices = np.random.choice(len(self.buffer), size=mini_batch_size, replace=True)
        return [self.buffer[i] for i in indices]

    def __len__(self):
        return len(self.buffer)



class Edge:
    def __init__(self, prior):
        self.prior = prior
        self.visits = 0
        self.value_sum = 0.0            # seen by the player who chose this action
        self.outcomes = {}              # state.key() -> Node: the dice can lead one action to different states

    @property
    def q(self):
        return self.value_sum / self.visits if self.visits else 0.0



class Node:
    def __init__(self, state, priors, value):
        self.state = state
        self.priors = priors            # {legal action: prior}
        self.value = value              # the network's estimate for state.player
        self.visits = 0
        self.edges = {}                 # action -> Edge



class MCTS:
    def __init__(self, network, env, c_puct, k, alpha, num_iterations, max_depth):
        self.network = network
        self.env = env
        self.c_puct = c_puct
        self.k = k
        self.alpha = alpha
        self.num_iterations = num_iterations
        self.max_depth = max_depth

    def create_node(self, state):
        priors, value = self.network.evaluate(state, self.env.legal_actions(state))
        return Node(state, priors, value)

    def expand(self, node):
        """Progressive widening: the more a node is visited, the more actions it considers, best priors first."""
        wanted = min(len(node.priors), math.ceil(self.k * node.visits ** self.alpha))
        unexpanded = sorted((a for a in node.priors if a not in node.edges), key=node.priors.get, reverse=True)
        for action in unexpanded[:max(0, wanted - len(node.edges))]:
            node.edges[action] = Edge(node.priors[action])

    def select_action(self, node):
        """PUCT: a high value so far, or a high prior that has been tried little."""
        sqrt_visits = math.sqrt(node.visits)

        def score(action):
            edge = node.edges[action]
            return edge.q + self.c_puct * edge.prior * sqrt_visits / (1 + edge.visits)

        return max(node.edges, key=score)

    def simulate(self, root):
        """Walk down the tree until something new: a finished game, an unseen state or the depth limit."""
        node, path = root, []
        while len(path) < self.max_depth:
            self.expand(node)
            action = self.select_action(node)
            edge = node.edges[action]
            path.append((node, edge))
            state, rewards, done = self.env.step(node.state, action)        # rolls the dice

            if done and state.winner >= 0:
                return path, None, rewards[node.state.player], node.state.player
            if done:                        # stopped at max_turns: no winner, so ask the network, as at max_depth
                return path, None, self.network.evaluate(state, [])[1], state.player
            key = state.key()
            if key not in edge.outcomes:
                leaf = edge.outcomes[key] = self.create_node(state)
                return path, leaf, leaf.value, state.player
            node = edge.outcomes[key]
        return path, node, node.value, node.state.player

    def backpropagate(self, path, leaf, value, player):
        """`value` is for `player`; each node on the way up gets it from its own player's side."""
        if leaf:
            leaf.visits += 1
        for node, edge in reversed(path):
            if node.state.player != player:
                value, player = -value, node.state.player
            node.visits += 1
            edge.visits += 1
            edge.value_sum += value

    def search(self, state, temperature):
        """-> {legal action: probability}, from how often the search tried each action."""
        root = self.create_node(state)
        root.visits = 1                 # so that the first expand() adds an action
        for _ in range(self.num_iterations):
            self.backpropagate(*self.simulate(root))

        visits = {a: root.edges[a].visits if a in root.edges else 0 for a in root.priors}
        if temperature == 0:
            best = max(visits, key=visits.get)
            return {a: float(a == best) for a in visits}
        counts = {a: n ** (1.0 / temperature) for a, n in visits.items()}
        total = sum(counts.values())
        return {a: count / total for a, count in counts.items()}



def self_play(env, mcts, temperature, random_initial_territories):
    """Play one game against itself. -> [(state, policy, z)]
    z is the final reward of the player who was to act, or None if the game was stopped without a winner."""
    state, rewards = env.reset(random_initial_territories=random_initial_territories), None
    examples = []
    while not state.done:
        policy = mcts.search(state, temperature)
        examples.append((state, policy))
        action = np.random.choice(list(policy), p=list(policy.values()))
        state, rewards, _ = env.step(state, action)
    return [(s, policy, rewards[s.player] if state.winner >= 0 else None) for s, policy in examples]


