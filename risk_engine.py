"""Risk simulation engine: rules only. (state, action) -> next state. No learning, no search.

    env = Risk(classic(), Config(max_turns=..., n_amounts=..., start_armies=..., deploy_minimum=..., army_per_territories_owned=...))
    s = env.reset(seed=0)
    while not s.done:
        a = random.choice(env.legal_actions(s))      # s.player is the player to act
        s, rewards, done = env.step(s, a)            # rewards: one entry per player
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import numpy as np

from roll_dice import roll_dice



class Phase(IntEnum):
    CLAIM = 0            # blank board: players take turns claiming one unowned territory (gets 1 army)
    SETUP = 1            # players take turns placing their remaining armies on their own territories
    DEPLOY = 2           # start of a turn: place the turn's new armies, one per action
    ATTACK = 3           # roll one dice round along an edge, or end the attack phase
    OCCUPY = 4           # after a conquest: choose how many armies move in
    FORTIFY = 5          # choose (source, destination) among connected own territories, or end the turn
    FORTIFY_AMOUNT = 6   # choose how many armies to move


class Board:
    """Any graph: n nodes (0..n-1), undirected edges, continents = [(nodes, bonus), ...]."""

    def __init__(self, n, edges, continents=(), names=None):
        adj = np.zeros((n, n), bool)
        for u, v in edges:
            if u == v or not (0 <= u < n and 0 <= v < n):
                raise ValueError(f"bad edge {(u, v)}")
            adj[u, v] = adj[v, u] = True
        self.n, self.adj = n, adj
        self.nbrs = [np.flatnonzero(adj[i]) for i in range(n)]
        self.arcs = np.argwhere(adj)                   # directed (source, destination) pairs; arc k = attack action n + k
        self.continents = [(np.array(sorted(nodes), dtype=int), int(bonus)) for nodes, bonus in continents]
        seen = np.concatenate([c for c, _ in self.continents] + [np.empty(0, int)])
        if len(set(seen)) != len(seen) or (len(seen) and (seen.min() < 0 or seen.max() >= n)):
            raise ValueError("continents must be disjoint and within 0..n-1")
        self.names = list(names) if names is not None else [str(i) for i in range(n)]


@dataclass(frozen=True, kw_only=True)
class Config:
    max_turns: int                     # total player-turns; the game is cut off (no winner) after this
    n_amounts: int                     # move-size bins after a conquest / fortify; 3 = min, half, all
    start_armies: int                  # per player (no neutral army)
    deploy_minimum: int                # fewest armies per turn (standard Risk: 3)
    army_per_territories_owned: int    # one army per this many territories owned (standard Risk: 3)

    def __post_init__(self):
        if self.n_amounts < 2:
            raise ValueError("need at least 2 amount bins (min and all)")


@dataclass
class State:
    owner: np.ndarray          # (n,) player id per node
    troops: np.ndarray         # (n,) armies per node (0 only on a just-conquered node awaiting OCCUPY)
    setup_left: np.ndarray     # (2,) armies each player still has to place in SETUP
    player: int                # whose decision it is
    phase: Phase
    deploy_left: int = 0             # armies still to place this turn
    source: int = -1           # pending move: OCCUPY / FORTIFY_AMOUNT
    destination: int = -1
    low: int = 0               # minimum armies for the pending move
    turn: int = 0              # completed player-turns
    done: bool = False
    winner: int = -1           # -1 while running or when cut off by max_turns for no player winners
    start: int = 0             # player who takes the first normal turn (= first to place in SETUP)

    def copy(self) -> "State":
        return State(self.owner.copy(), self.troops.copy(), self.setup_left.copy(), self.player,
                     self.phase, self.deploy_left, self.source, self.destination, self.low, self.turn, self.done, self.winner,
                     self.start)

    def key(self) -> bytes:
        head = np.array([self.player, self.phase, self.deploy_left, self.source, self.destination, self.low, self.turn,
                         self.done, self.winner, self.start], np.int32)
        return head.tobytes() + self.owner.tobytes() + self.troops.tobytes() + self.setup_left.tobytes()


class Risk:
    """Action integers: [0,n) place (CLAIM, SETUP, DEPLOY) | [n,n+E) attack arc | END_ATTACK | n_amounts amount bins | n*n fortify | END_TURN."""

    def __init__(self, board: Board, config: Config, seed: int | None = None):
        self.board, self.cfg = board, config
        self.rng = np.random.default_rng(seed)
        n, E = board.n, len(board.arcs)
        self.ATTACK, self.END_ATTACK = n, n + E
        self.AMOUNT, self.FORTIFY = n + E + 1, n + E + 1 + self.cfg.n_amounts
        self.END_TURN = self.FORTIFY + n * n
        self.n_actions = self.END_TURN + 1

    # ---------------------------------------------------------------- actions ----
    def decode(self, a: int) -> tuple:
        """('place', node) | ('attack', source, destination) | ('end_attack',) | ('amount', bin) | ('fortify', source, destination) | ('end_turn',)"""
        a = int(a)
        if not 0 <= a < self.n_actions:
            raise ValueError(f"action {a} out of range")
        if a < self.ATTACK:
            return ("place", a)
        if a < self.END_ATTACK:
            u, v = self.board.arcs[a - self.ATTACK]
            return ("attack", int(u), int(v))
        if a == self.END_ATTACK:
            return ("end_attack",)
        if a < self.FORTIFY:
            return ("amount", a - self.AMOUNT)
        if a < self.END_TURN:
            return ("fortify", *divmod(a - self.FORTIFY, self.board.n))
        return ("end_turn",)

    def action_mask(self, s: State) -> np.ndarray:
        """Boolean vector over all action integers; True = legal now."""
        m, b, p = np.zeros(self.n_actions, bool), self.board, s.player
        if s.done:
            return m
        if s.phase == Phase.CLAIM:
            m[:b.n] = s.owner < 0
        elif s.phase in (Phase.SETUP, Phase.DEPLOY):
            m[:b.n] = s.owner == p
        elif s.phase == Phase.ATTACK:
            u, v = b.arcs[:, 0], b.arcs[:, 1]
            m[self.ATTACK:self.END_ATTACK] = (s.owner[u] == p) & (s.troops[u] >= 2) & (s.owner[v] != p)
            m[self.END_ATTACK] = True
        elif s.phase == Phase.OCCUPY:
            m[self.AMOUNT:self.FORTIFY] = self._amount_valid(s)
        elif s.phase == Phase.FORTIFY:
            comp = self._components(s, p)
            can_send = (s.owner == p) & (s.troops >= 2)
            ok = (comp[:, None] == comp[None, :]) & (comp[:, None] >= 0) & can_send[:, None]
            np.fill_diagonal(ok, False)
            m[self.FORTIFY:self.END_TURN] = ok.ravel()
            m[self.END_TURN] = True
        elif s.phase == Phase.FORTIFY_AMOUNT:
            m[self.AMOUNT:self.FORTIFY] = self._amount_valid(s)
        return m

    def legal_actions(self, s: State) -> list[int]:
        return np.flatnonzero(self.action_mask(s)).tolist()

    def _amounts(self, s: State) -> list[int]:
        """Number of armies each amount bin moves from s.source to s.destination (phases OCCUPY and FORTIFY_AMOUNT).

        The bins are evenly spaced from low (bin 0) to high (last bin), rounded down:
            high = armies on source - 1       (one army always stays behind)
            low = dice rolled in the attack   (OCCUPY; lowered to high if source has fewer)
            low = 1                           (FORTIFY_AMOUNT)
        Example: low=1, high=13, 5 bins -> [1, 4, 7, 10, 13]
        """
        high = s.troops[s.source] - 1
        low = min(s.low, high) if s.phase == Phase.OCCUPY else 1
        last = self.cfg.n_amounts - 1
        return [low + (high - low) * i // last for i in range(self.cfg.n_amounts)]

    def _amount_valid(self, s: State) -> list[bool]:
        """Which amount bins are legal. A bin is excluded (False) if
            - it would move less than 1 army (source has nothing to spare), or
            - an earlier bin already moves the same number of armies.
        Example: low=1, high=4, 5 bins -> amounts [1, 1, 2, 3, 4] -> [True, False, True, True, True]
        """
        amounts = self._amounts(s)
        valid = []
        for i, armies in enumerate(amounts):
            moves_something = armies >= 1
            is_duplicate = armies in amounts[:i]
            valid.append(moves_something and not is_duplicate)
        return valid

    def _components(self, s: State, p: int) -> np.ndarray:
        """Connected-component id over p's own territories (-1 for nodes p does not own)."""
        comp, cid = np.full(self.board.n, -1), 0
        for r in np.flatnonzero(s.owner == p):
            if comp[r] >= 0:
                continue
            comp[r], stack = cid, [r]
            while stack:
                for v in self.board.nbrs[stack.pop()]:
                    if comp[v] < 0 and s.owner[v] == p:
                        comp[v] = cid
                        stack.append(v)
            cid += 1
        return comp

    # ------------------------------------------------------------------ rules ----
    def armies_to_deploy(self, s: State, p: int) -> int:
        """max(deploy_minimum, territories // army_per_territories_owned) + bonus of every continent p fully owns."""
        t = int((s.owner == p).sum())
        return max(self.cfg.deploy_minimum, t // self.cfg.army_per_territories_owned) + sum(bonus for nodes, bonus in self.board.continents if (s.owner[nodes] == p).all())

    def rewards(self, s: State) -> np.ndarray:
        """Per player: winner +1, loser -1; all zeros while running or when cut off."""
        r = np.zeros(2)
        if s.done and s.winner >= 0:
            r[:] = -1.0
            r[s.winner] = 1.0
        return r

    # ------------------------------------------------------------------ reset ----
    def reset(self, seed: int | None = None, random_initial_territories: bool = False, starting_player: int = 0) -> State:
        """Blank board, nobody owns anything. `starting_player` makes the first move and takes the first turn.
        random_initial_territories=False: players claim territories one at a time (CLAIM), then place the rest of their armies (SETUP).
        random_initial_territories=True:  the claim is dealt randomly (1 army each); players still place the rest in SETUP."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        n = self.board.n
        armies = self.cfg.start_armies
        if starting_player not in (0, 1):
            raise ValueError("starting_player must be 0 or 1")
        if n < 2 or armies < (n + 1) // 2:
            raise ValueError("need n >= 2 and enough start_armies to claim half of the board")
        s = State(np.full(n, -1, np.int16), np.zeros(n, np.int32), np.full(2, armies, np.int32),
                  starting_player, Phase.CLAIM, start=starting_player)
        if random_initial_territories:
            s.owner[self.rng.permutation(n)] = np.arange(n) % 2       # dealt in turn: 0, 1, 0, 1, ...
            s.troops[:] = 1
            s.setup_left -= np.bincount(s.owner, minlength=2).astype(np.int32)
            s.player = 1 - starting_player                # so the starting player places first
            self._advance_setup(s)
        return s

    def position(self, owner, troops, player: int = 0) -> State:
        """Start from a given position: `owner`, `troops` arrays of length n (troops >= 1); the game begins with
        `player`'s DEPLOY phase. For tests and curricula."""
        n = self.board.n
        owner, troops = np.asarray(owner, np.int16), np.asarray(troops, np.int32)
        if owner.shape != (n,) or troops.shape != (n,) or owner.min() < 0 or owner.max() > 1 or troops.min() < 1:
            raise ValueError("owner/troops must have length n, owners 0 or 1, troops >= 1")
        if not (owner == player).any():
            raise ValueError("starting player owns no territory")
        s = State(owner, troops, np.zeros(2, np.int32), player, Phase.DEPLOY, start=player)
        self._begin_game(s)
        if (owner == player).all():
            s.done, s.winner = True, int(player)
        return s

    # ------------------------------------------------------------------- step ----
    def step(self, s: State, action: int, rng: np.random.Generator | None = None):
        """Apply a legal action to `s` (left untouched). Returns (next_state, rewards, done)."""
        action = int(action)
        if not (0 <= action < self.n_actions and self.action_mask(s)[action]):
            raise ValueError(f"illegal action {action} {self.decode(action) if 0 <= action < self.n_actions else ''}"
                             f" in phase {Phase(s.phase).name}")
        rng, s, act = rng or self.rng, s.copy(), self.decode(action)
        kind = act[0]
        if kind == "place" and s.phase in (Phase.CLAIM, Phase.SETUP):
            p = s.player
            if s.phase == Phase.CLAIM:
                s.owner[act[1]], s.troops[act[1]] = p, 1
            else:
                s.troops[act[1]] += 1
            s.setup_left[p] -= 1
            if s.phase == Phase.CLAIM and (s.owner < 0).any():
                s.player = 1 - p
            else:
                self._advance_setup(s)
        elif kind == "place":
            s.troops[act[1]] += 1
            s.deploy_left -= 1
            if s.deploy_left == 0:
                s.phase = Phase.ATTACK
        elif kind == "attack":
            self._attack(s, act[1], act[2], rng)
        elif kind == "end_attack":
            s.phase = Phase.FORTIFY
        elif kind == "fortify":
            s.source, s.destination, s.phase = act[1], act[2], Phase.FORTIFY_AMOUNT
        elif kind == "amount":
            k = self._amounts(s)[act[1]]
            s.troops[s.source] -= k
            s.troops[s.destination] += k
            s.source, s.destination, s.low = -1, -1, 0          # the move is finished
            if s.phase == Phase.OCCUPY:
                s.phase = Phase.ATTACK
            else:
                self._end_turn(s)
        else:
            self._end_turn(s)
        return s, self.rewards(s), s.done

    def _attack(self, s: State, u: int, v: int, rng) -> None:
        """One dice round: attacker uses min(3, troops-1) dice, defender min(2, troops); highest vs highest,
        second vs second, ties go to the defender. The outcome is one random number: see roll_dice.py."""
        a_dice, d_dice = min(3, int(s.troops[u]) - 1), min(2, int(s.troops[v]))
        k = min(a_dice, d_dice)
        a_loss = roll_dice(a_dice, d_dice, rng)
        s.troops[u] -= a_loss
        s.troops[v] -= k - a_loss
        if s.troops[v] > 0:
            return
        p = s.player                                      # conquest
        s.owner[v] = p
        s.source, s.destination, s.low = u, v, a_dice                  # must move in at least the dice rolled
        if (s.owner == p).all():                           # the opponent is gone: move in the minimum and finish
            k = min(a_dice, int(s.troops[u]) - 1)
            s.troops[u] -= k
            s.troops[v] = k
            s.done, s.winner = True, p
        else:
            s.phase = Phase.OCCUPY

    def _advance_setup(self, s: State) -> None:
        """After a placement: the other player places next if they have armies left, else the same one; then the game starts."""
        s.phase = Phase.SETUP
        if s.setup_left[1 - s.player] > 0:
            s.player = 1 - s.player
        elif s.setup_left[s.player] == 0:
            self._begin_game(s)

    def _begin_game(self, s: State) -> None:
        s.player, s.phase, s.deploy_left = s.start, Phase.DEPLOY, self.armies_to_deploy(s, s.start)

    def _end_turn(self, s: State) -> None:
        s.turn += 1
        if s.turn >= self.cfg.max_turns:
            s.done = True
            return
        s.player = 1 - s.player
        s.phase, s.deploy_left = Phase.DEPLOY, self.armies_to_deploy(s, s.player)
