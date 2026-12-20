# Hyperparameters

| Name | What it limits |
|---|---|
| `max_turns` (`Config`) | Turns in a **real** game. A game stopped here has no winner. |
| `max_depth` (`MCTS`) | Actions one look-ahead goes forward **in the search's imagination**. |


## Game (`risk_engine.Config`)

| Name | What it does |
|---|---|
| `n_amounts` | How many move sizes can be chosen when moving troops (at least 2; 3 = fewest, half, all). |
| `board_map` | The board the game is played on (from `board.py`), e.g. `classic()` or `four_node()`. |
| `start_armies` | Armies each player places before the first turn. |
| `deploy_minimum` | Fewest new armies a player gets at the start of a turn (3 = standard Risk). |
| `army_per_territories_owned` | One new army per this many territories owned, rounded down (3 = standard Risk). |

## Network (`RiskNeuralNetwork`)

| Name | What it does |
|---|---|
| `hidden_size` | Width of the two shared layers. |
| `value_hidden_size` | Width of the layer before the value output. |
| `troop_scale` | Troop counts are divided by this before the network sees them (smaller values better for neural network). |

Network layers are hyperparameters.

Changing network layers need to restart training.

## Search and self-play (`MCTS`, `self_play`)

| Name | What it does |
|---|---|
| `num_iterations` | Look-aheads per decision. |
| `c_puct` | How much to exploit prior network versus what simulation showed has high rewards. |
| `k`, `alpha` | A position visited N times considers up to k * N^alpha moves. |
| `temperature` | How random the move choice is: 0 = always the most tried, higher = more random. |
| `random_initial_territories` | Whether territories are dealt randomly at the start (`True`) or picked by the players (`False`). |

## Replay buffer (`ReplayBuffer`)

| Name | What it does |
|---|---|
| `capacity` | How many examples are kept; the oldest drop out. |

## Iteration (`start_training.py`)

| Name | What it does |
|---|---|
| `num_games` | Games of self-play before each round of training. |
| `num_training_steps` | Gradient steps in each round of training, one mini-batch each. |
| `num_workers` | Games played at the same time. 1 = one after another. Faster speed for good CPUs. |

## Training (`define_method.py`)

| Name | What it does |
|---|---|
| `mini_batch_size` | Random examples in one mini-batch (sampled with replacement). |
| `regularization` | Strength of the penalty on large weights. |
| `learning_rate` | Adam: size of each step. |
| `beta1` | Adam: how much of the earlier direction it keeps. |
| `beta2` | Adam: how long it remembers how large the slopes were. |
| `epsilon` | Adam: a tiny number that prevents division by zero. |
