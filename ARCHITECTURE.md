# Architecture Reference

Deep technical reference for the alpha-zero-general framework internals: training pipeline, MCTS algorithm, and evaluation system.

---

## 1. Training Pipeline Overview

```
┌─────────────────────────────────────────────────────┐
│                  Training Iteration                  │
│                                                      │
│  1. Self-Play (Coach.executeEpisode)                 │
│     ├─ For each episode:                             │
│     │   ├─ MCTS.getActionProb(board, temp)           │
│     │   ├─ Sample action from probabilities          │
│     │   ├─ Store (board, pi, player) as example      │
│     │   └─ Repeat until game ends                    │
│     └─ Assign outcome v to all examples              │
│                                                      │
│  2. Neural Network Training                          │
│     └─ Train on accumulated (board, pi, v) examples  │
│                                                      │
│  3. Arena Evaluation                                 │
│     ├─ Pit new model vs previous best                │
│     ├─ If win rate >= updateThreshold (0.55):        │
│     │   └─ Accept new model as best                  │
│     └─ Else: reject, keep previous model             │
│                                                      │
│  4. Checkpoint                                       │
│     └─ Save model + training examples                │
└─────────────────────────────────────────────────────┘
```

Data flows through the system as `(canonicalBoard, π, v)` tuples, where `π` is the MCTS-refined policy vector and `v ∈ {-1, +1}` is the game outcome from the perspective of the player who made the move.

---

## 2. Coach — Training Orchestration

**Source:** `Coach.py`

### Class: `Coach`

**Constructor:** `Coach(game, nnet, args)` [[1:Coach.py:147-155]]

| Attribute | Description |
|---|---|
| `game` | Game instance implementing the `Game` interface |
| `nnet` | Current neural network being trained |
| `pnet` | Previous-best network (competitor), instantiated as `nnet.__class__(game)` |
| `args` | Configuration `dotdict` (see Section 7) |
| `mcts` | MCTS instance bound to `nnet` |
| `trainExamplesHistory` | List of deques, one per iteration, capped at `numItersForTrainExamplesHistory` |
| `skipFirstSelfPlay` | Boolean, set `True` when loading existing training examples |

### Method: `executeEpisode()` [[2:Coach.py:157-191]]

Plays one complete self-play game and returns training examples.

```
executeEpisode():
    board = game.getInitBoard()
    curPlayer = 1
    episodeStep = 0
    trainExamples = []

    loop:
        episodeStep += 1
        canonicalBoard = game.getCanonicalForm(board, curPlayer)
        temp = 1 if episodeStep < tempThreshold else 0

        pi = mcts.getActionProb(canonicalBoard, temp)
        symmetries = game.getSymmetries(canonicalBoard, pi)
        for (b, p) in symmetries:
            trainExamples.append([b, curPlayer, p, None])

        action = random_choice(pi)
        board, curPlayer = game.getNextState(board, curPlayer, action)
        r = game.getGameEnded(board, curPlayer)

        if r != 0:
            return [(x[0], x[2], r * ((-1)^(x[1] != curPlayer)))
                    for x in trainExamples]
```

- **Temperature:** `temp=1` for the first `tempThreshold` moves (exploration), `temp=0` thereafter (exploitation).
- **Symmetries:** Each position is augmented via `game.getSymmetries()` before storage. For Othello, this yields 8 variants (4 rotations × 2 flips).
- **Value assignment:** After the game ends with result `r`, each example gets value `r * ((-1)^(x[1] != curPlayer))` — positive if the player who made that move eventually won, negative otherwise.

### Method: `learn(start_iter=1)` [[3:Coach.py:193-283]]

Main training loop running `numIters` iterations.

Each iteration:

1. **Self-play:** Runs `numEps` episodes via `multiprocess_selfplay()`. The network is moved to CPU before spawning workers, and each worker places it on a distinct GPU.
2. **History management:** Appends new examples to `trainExamplesHistory`. If the history exceeds `numItersForTrainExamplesHistory` entries, the oldest is removed.
3. **Backup:** Saves training examples to disk as `checkpoint_{i-1}.pth.tar.examples`.
4. **Shuffle:** Flattens all history entries into a single list and shuffles.
5. **Checkpoint current model:** Saves as `coach_temp.pth.tar`, loads into `pnet`.
6. **Train:** Calls `nnet.train(trainExamples)`.
7. **Arena evaluation:** Plays `arenaCompare` games between new (`nmcts`) and previous (`pmcts`) models, both using `temp=0`.
8. **Accept/reject:** If `nwins / (pwins + nwins) >= updateThreshold`, accept the new model and save as `checkpoint_{i}.pth.tar` and `best.pth.tar`. Otherwise, reload `coach_temp.pth.tar`.
9. **Random baseline:** Separately pits the current model (via `NaiveSearch`, no MCTS) against `RandomPlayer` for monitoring.
10. **W&B logging:** Logs iteration number, arena win/loss/draw/invalid counts and win rates for both comparisons.

### Multiprocessing Self-Play [[4:Coach.py:25-136]]

`multiprocess_selfplay(game, nnet, args, num_episodes)` spawns one process per GPU via `multiprocessing.Process` with `spawn` start method.

```
Orchestration:
    manager = multiprocessing.Manager()
    result_queue = manager.Queue()
    lock = manager.Lock()
    counter = manager.Value('i', 0)      # shared episode counter

    for each GPU:
        spawn selfplay_worker(game, nnet, args, queue, lock, counter, total, gpu_id)

    collect results from queue until num_episodes gathered
    join all processes
```

**`selfplay_worker`** [[5:Coach.py:25-85]]:
- Initializes a unique random seed per worker: `(time_ms + device_id) % 2^32`
- Moves the network to its assigned GPU: `cuda:{device_id}`
- Loops: acquires lock, increments shared counter, creates a fresh `MCTS` instance, plays one episode, puts results on the queue
- Each worker has completely independent MCTS state (no shared tree)

### Checkpoint Management

| File | Purpose |
|---|---|
| `coach_temp.pth.tar` | Current model snapshot before training (used for rejection rollback) |
| `best.pth.tar` | Best accepted model |
| `checkpoint_{i}.pth.tar` | Model at iteration `i` (only written on acceptance) |
| `checkpoint_{i}.pth.tar.examples` | Pickled `trainExamplesHistory` at iteration `i` |

`saveTrainExamples(iteration)` [[6:Coach.py:289-295]] writes the full `trainExamplesHistory` list using `pickle.Pickler`.

`loadTrainExamples(modelFile)` [[7:Coach.py:297-312]] loads from `{modelFile}.examples` if it exists.

`get_latest_checkpoint(checkpoint_dir)` (`utils.py`) scans for `checkpoint_*.pth.tar` files and returns the one with the highest iteration number via regex extraction.

---

## 3. SupervisedCoach

**Source:** `SupervisedCoach.py`

Alternative to self-play: trains from pre-collected datasets instead of generating data through MCTS.

### Class: `SupervisedCoach(game, nnet, args)`

| Attribute | Description |
|---|---|
| `game` | Game instance |
| `nnet` | Network to train |
| `pnet` | Previous network for comparison (instantiated as `nnet.__class__(game)`) |
| `args` | Config with `dataset_path`, `noise_dataset_path`, `subset_ratio`, `noise_ratio` |

### Dataset Loading and Preprocessing

`load_dataset(dataset_path)`: Loads a `.pt` file via `torch.load`. Returns a list of `(board_sequence, action_sequence)` tuples — full game trajectories.

`preprocess_dataset(dataset)`: Converts trajectories into individual training examples:
1. Removes the terminal board state from each trajectory
2. Splits into black moves (even indices) and white moves (odd indices)
3. Applies `getCanonicalForm` to normalize perspective
4. Optional augmentation via `game.getSymmetries()` when `args.augment=True` — applies to each board–action pair individually with one-hot encoded actions
5. Returns a `TensorDataset` of `(board_tensor, one_hot_action_tensor)`

### Noise Injection

When `args.noise_ratio > 0.0`:
- Loads a separate noise dataset from `args.noise_dataset_path`
- Randomly samples `noise_ratio` fraction of examples from the noise dataset
- Concatenates with the (potentially subsetted) clean dataset
- `subset_ratio` is automatically set to `1 - noise_ratio`

### Training Loop: `learn(start_iter=1)`

Iterates over `args.epochs`:

1. Saves current model as `temp.pth.tar`, loads into `pnet`
2. Trains `nnet` on the DataLoader for one epoch
3. **Arena vs previous:** Pits new model against previous using `NaiveSearch` (direct policy output, no MCTS). Uses `argmax` for action selection.
4. **Arena vs random:** Pits new model against `RandomPlayer`
5. Saves checkpoint as `checkpoint_{epoch}.pth.tar` (always saves, no accept/reject gate)
6. Logs to W&B: epoch loss, arena results for both comparisons

### NaiveSearch

`NaiveSearch(game, nnet, args)` — simplified alternative to MCTS used by SupervisedCoach for arena evaluation. `getActionProb(canonicalBoard)` runs a single forward pass, masks invalid moves, and renormalizes. Falls back to uniform over valid moves if all probabilities are masked to zero.

---

## 4. MCTS — Monte Carlo Tree Search

**Source:** `MCTS.py`

### Class: `MCTS`

**Constructor:** `MCTS(game, nnet, args)` [[8:MCTS.py:11-27]]

Tree state is stored in dictionaries keyed by `s = game.stringRepresentation(board)`:

| Dictionary | Key | Value |
|---|---|---|
| `Qsa` | `(s, a)` | Q-value (expected reward) for state-action pair |
| `Nsa` | `(s, a)` | Visit count for state-action pair |
| `Ns` | `s` | Total visit count for state |
| `Ps` | `s` | Prior policy vector from neural network |
| `Es` | `s` | Cached `game.getGameEnded()` result |
| `Vs` | `s` | Cached valid moves vector |

All dictionaries start empty. The tree grows incrementally as `search()` expands leaf nodes.

### Method: `getActionProb(canonicalBoard, temp=1)` [[9:MCTS.py:28-53]]

```
getActionProb(canonicalBoard, temp=1):
    for i in range(numMCTSSims):
        search(canonicalBoard)

    s = stringRepresentation(canonicalBoard)
    counts = [Nsa[(s, a)] if (s, a) in Nsa else 0
              for a in range(actionSize)]

    if temp == 0:
        bestAs = argwhere(counts == max(counts))
        bestA = random_choice(bestAs)       # tie-breaking
        probs = one_hot(bestA)
        return probs

    counts = [x^(1/temp) for x in counts]
    probs = counts / sum(counts)
    return probs
```

- Runs `numMCTSSims` simulations from the root, then derives action probabilities from visit counts.
- `temp=0`: deterministic — one-hot on the most-visited action (ties broken randomly).
- `temp>0`: proportional — `prob(a) ∝ N(s,a)^(1/temp)`.

### Method: `search(canonicalBoard)` — Core PUCT Algorithm [[10:MCTS.py:55-136]]

```
search(canonicalBoard):
    s = stringRepresentation(canonicalBoard)

    # ── Terminal node ──
    if s not in Es:
        Es[s] = game.getGameEnded(canonicalBoard, 1)
    if Es[s] != 0:
        return -Es[s]

    # ── Leaf node (first visit) — neural network evaluation ──
    if s not in Ps:
        Ps[s], v = nnet.predict(canonicalBoard)
        valids = game.getValidMoves(canonicalBoard, 1)
        Ps[s] = Ps[s] * valids                  # mask invalid moves
        sum_Ps = sum(Ps[s])
        if sum_Ps > 0:
            Ps[s] /= sum_Ps                     # renormalize
        else:
            log.error("All valid moves were masked, doing a workaround.")
            Ps[s] = Ps[s] + valids               # fallback: uniform over valid
            Ps[s] /= sum(Ps[s])
        Vs[s] = valids
        Ns[s] = 0
        return -v

    # ── Internal node — select action with highest UCB ──
    valids = Vs[s]
    cur_best = -inf
    best_act = -1

    for a in range(actionSize):
        if valids[a]:
            if (s, a) in Qsa:
                u = Qsa[(s,a)] + cpuct * Ps[s][a] * sqrt(Ns[s]) / (1 + Nsa[(s,a)])
            else:
                u = cpuct * Ps[s][a] * sqrt(Ns[s] + EPS)    # Q = 0 for unvisited
            if u > cur_best:
                cur_best = u
                best_act = a

    a = best_act
    next_s, next_player = game.getNextState(canonicalBoard, 1, a)
    next_s = game.getCanonicalForm(next_s, next_player)

    v = search(next_s)                           # recurse

    # ── Backpropagate ──
    if (s, a) in Qsa:
        Qsa[(s,a)] = (Nsa[(s,a)] * Qsa[(s,a)] + v) / (Nsa[(s,a)] + 1)
        Nsa[(s,a)] += 1
    else:
        Qsa[(s,a)] = v
        Nsa[(s,a)] = 1

    Ns[s] += 1
    return -v                                    # negate for opponent
```

**PUCT formula:**

```
UCB(s, a) = Q(s, a) + c_puct · P(s, a) · √N(s) / (1 + N(s, a))
```

For unvisited actions where `Q(s,a)` is undefined:

```
UCB(s, a) = c_puct · P(s, a) · √(N(s) + ε)
```

| Symbol | Meaning |
|---|---|
| `Q(s, a)` | Mean action-value, updated as running average |
| `P(s, a)` | Prior probability from neural network |
| `N(s)` | Total visits to state `s` |
| `N(s, a)` | Visits to edge `(s, a)` |
| `c_puct` | Exploration constant (default `1`), balances exploration vs exploitation |
| `ε` | `1e-8`, prevents division by zero |

**Key details:**
- Values are negated at each return (`return -v`) because the value for one player is the negative for the opponent in a zero-sum game.
- The search always calls `game.getGameEnded(board, 1)` and `game.getValidMoves(board, 1)` because canonical form normalizes the board to player 1's perspective.
- If the neural network assigns zero probability to all valid moves (policy sum = 0), falls back to a uniform distribution over valid moves and logs an error.
- Q-values are updated via incremental mean: `Q ← (N·Q + v) / (N + 1)`.

---

## 5. Arena — Model Evaluation

**Source:** `Arena.py`

### Class: `Arena`

**Constructor:** `Arena(player1, player2, game, display=None)` [[11:Arena.py:8-31]]

Players are **functions** with signature `action = player(canonical_board)`. In practice, these are lambdas wrapping MCTS or NaiveSearch:
```python
lambda x: np.argmax(mcts.getActionProb(x, temp=0))
```

### Method: `playGame(verbose=False)` [[12:Arena.py:33-86]]

Executes one full game episode:

```
playGame():
    players = [player2, None, player1]    # indexed by curPlayer+1
    curPlayer = 1
    board = game.getInitBoard()

    call startGame() on each player if method exists

    while game.getGameEnded(board, curPlayer) == 0:
        action = players[curPlayer+1](game.getCanonicalForm(board, curPlayer))
        valids = game.getValidMoves(canonical_board, 1)

        if valids[action] == 0:
            log.error("invalid move")
            return -100                   # invalid move sentinel

        if opponent has notify():
            opponent.notify(board, action)

        board, curPlayer = game.getNextState(board, curPlayer, action)

    call endGame() on each player if method exists
    return curPlayer * game.getGameEnded(board, curPlayer)
```

- **Move validation:** Checks every action against `getValidMoves`. Returns `-100` for invalid moves (used as a sentinel in `playGames`).
- **Lifecycle hooks:** Calls `startGame()` / `endGame()` on players that implement them.
- **Opponent notification:** Calls `notify(board, action)` on the opponent if the method exists (used by GTP players for external engine communication).
- **Return value:** `1` if player1 wins, `-1` if player2 wins, or a small non-zero draw value from the game.

### Method: `playGames(num, verbose=False)` [[13:Arena.py:88-122]]

Plays `num` total games with fair scheduling:

```
playGames(num):
    half = num / 2
    # First half: player1 starts
    for half games: record result

    swap(player1, player2)

    # Second half: player2 starts (now in player1 slot)
    for half games: record result (with swapped perspective)

    return (oneWon, twoWon, draws, invalids)
```

Returns a 4-tuple. The `invalids` count tracks games aborted due to illegal move attempts (the `-100` sentinel).

---

## 6. Neural Network Architecture Pattern

Reference implementation: `othello/pytorch/OthelloNNet.py` (PyTorch) and `othello/keras/OthelloNNet.py` (Keras).

### Dual-Head CNN Architecture

```
Input: board (board_x × board_y)
  → Reshape to (1, board_x, board_y)               # single channel
  → Conv2d(1 → C, 3×3, padding=same)  → BN → ReLU
  → Conv2d(C → C, 3×3, padding=same)  → BN → ReLU
  → Conv2d(C → C, 3×3, padding=valid) → BN → ReLU  # spatial: (board_x-2, board_y-2)
  → Conv2d(C → C, 3×3, padding=valid) → BN → ReLU  # spatial: (board_x-4, board_y-4)
  → Flatten                                          # C × (board_x-4) × (board_y-4)
  → Dense(1024) → BN → ReLU → Dropout(p)
  → Dense(512)  → BN → ReLU → Dropout(p)
  ┬
  ├─ Policy head: Dense(action_size) → log_softmax   # π (PyTorch)
  │                Dense(action_size) → softmax       # π (Keras)
  └─ Value head:  Dense(1) → tanh                    # v ∈ [-1, 1]
```

For an 8×8 Othello board with `C=512`, the flatten layer produces `512 × 4 × 4 = 8192` features.

### Supervised Variant

`OthelloNNetSupervised` omits the value head — policy-only architecture for supervised learning from demonstrations. Same convolutional backbone, single `log_softmax` output.

### Loss Functions

**RL training** (`NNetWrapper`):

```
L = L_π + L_v + λ · L_KL

L_π  = -Σ(target_π · log_π) / batch_size       # cross-entropy
L_v  = Σ(target_v - v)² / batch_size            # MSE
L_KL = mean(Σ exp(log_π) · (log_π - log_π_ref)) # KL divergence vs frozen reference
```

The KL term penalizes divergence from a frozen reference policy (`ref_nnet`), weighted by `kl_coef`. The reference policy is loaded from checkpoint and its parameters are frozen (`requires_grad = False`).

**Supervised training** (`NNetWrapperSupervised`):

```
L = -Σ(target_action · log_π) / batch_size      # cross-entropy only
```

**Keras variant:**
```python
model.compile(loss=['categorical_crossentropy', 'mean_squared_error'], optimizer=Adam(lr))
```

### NNet Wrapper Methods

| Method | Description |
|---|---|
| `train(examples)` | Shuffles, batches, trains for `args.epochs`. Randomly samples `batch_size` examples per step. |
| `predict(board)` | Forward pass on single board. Returns `(π, v)` as numpy arrays. Applies `exp()` to convert log-softmax back to probabilities. |
| `save_checkpoint(folder, filename, iteration)` | Saves `state_dict`, `ref_state_dict`, and `iteration` number. |
| `load_checkpoint(folder, filename)` | Loads model weights. Falls back to copying policy weights into reference if `ref_state_dict` is missing. Returns iteration number. |

### Default Hyperparameters

| Parameter | Default | Description |
|---|---|---|
| `lr` | `0.001` | Adam learning rate |
| `dropout` | `0.3` | Dropout probability |
| `epochs` | `10` | Training epochs per iteration |
| `batch_size` | `64` | Mini-batch size (RL wrapper), `512` (supervised) |
| `num_channels` | `512` | Convolutional filter count |
| `kl_coef` | `0.0` | KL divergence penalty weight (RL only) |

---

## 7. Configuration Reference

All arguments defined in `main.py` with their defaults.

### Training

| Argument | Default | Description |
|---|---|---|
| `--numIters` | `1000` | Total training iterations |
| `--numEps` | `200` | Self-play episodes per iteration |
| `--maxlenOfQueue` | `200000` | Max training examples retained in memory (per-iteration deque limit) |
| `--numItersForTrainExamplesHistory` | `10` | Number of past iterations of examples to keep in history |
| `--epochs` | `10` | Neural network training epochs per iteration |
| `--batch_size` | `512` | Training batch size |
| `--seed` | `42` | Random seed for reproducibility (numpy, torch, python random) |

### MCTS

| Argument | Default | Description |
|---|---|---|
| `--numMCTSSims` | `200` | MCTS simulations per move decision |
| `--cpuct` | `1` | PUCT exploration constant — higher values favor exploration |
| `--tempThreshold` | `15` | Move number at which temperature switches from 1 (exploration) to 0 (exploitation) |

### Evaluation

| Argument | Default | Description |
|---|---|---|
| `--arenaCompare` | `40` | Total arena games per evaluation (half with each player starting) |
| `--updateThreshold` | `0.55` | Win rate threshold to accept new model: `nwins / (pwins + nwins) >= threshold` |

### Supervised Learning

| Argument | Default | Description |
|---|---|---|
| `--supervised` | `False` | Enable supervised learning mode (uses `SupervisedCoach`) |
| `--dataset_path` | `./othello_trajectories.pt` | Path to pre-collected training dataset |
| `--augment` | `False` | Enable data augmentation via `game.getSymmetries()` |
| `--subset_ratio` | `1.0` | Fraction of training data to use (0.0–1.0) |
| `--noise_ratio` | `0.0` | Fraction of noisy data to inject (auto-sets `subset_ratio = 1 - noise_ratio`) |
| `--kl_coef` | `0.0` | KL divergence coefficient for RL training |

### Infrastructure

| Argument | Default | Description |
|---|---|---|
| `--checkpoint` | `./checkpoints/` | Base checkpoint directory (experiment name is appended) |
| `--checkpoint_folder` | `""` | Explicit checkpoint folder for loading |
| `--checkpoint_filename` | `""` | Explicit checkpoint filename for loading |
| `--load_model` | `False` | Set automatically when a checkpoint is found |
| `--project_name` | `alpha-zero-othello` | W&B project name |
| `--experiment_name` | `default` | W&B experiment name (also used as checkpoint subdirectory) |

---

## 8. Game Interface

**Source:** `Game.py`

All games must subclass `Game` and implement these methods:

| Method | Signature | Returns |
|---|---|---|
| `getInitBoard` | `()` | Initial board state (numpy array) |
| `getBoardSize` | `()` | `(x, y)` or `(d, x, y)` dimensions tuple |
| `getActionSize` | `()` | Integer, total number of possible actions |
| `getNextState` | `(board, player, action)` | `(nextBoard, nextPlayer)` where `nextPlayer = -player` |
| `getValidMoves` | `(board, player)` | Binary vector of length `actionSize` |
| `getGameEnded` | `(board, player)` | `0` if not ended, `1` if player won, `-1` if lost, small value for draw |
| `getCanonicalForm` | `(board, player)` | Board from player 1's perspective |
| `getSymmetries` | `(board, pi)` | List of `(board, pi)` symmetric variants |
| `stringRepresentation` | `(board)` | Hashable string for MCTS dictionary keys |

Canonical form implementations vary by game:
- **Othello, Connect4:** `return board * player` (multiply by ±1)
- **Dots and Boxes:** Swaps player scores when `player == -1`
- **Tafl:** Identity (asymmetric rules make inversion invalid)
- **RTS:** `board[:,:,P_NAME_IDX] *= player` (flip player channel only)

---

## 9. Key Design Decisions

**Why negate values in MCTS?** In a two-player zero-sum game, one player's gain is the other's loss. The recursive `search()` alternates perspectives via `getCanonicalForm`, so the returned value must be negated at each level: `return -v`. A position worth +0.8 to the current player is worth -0.8 to the opponent.

**Why canonical form?** The neural network always sees the board from the perspective of "the current player" (mapped to player 1). This halves the effective state space — the network learns a single policy/value function rather than separate ones per player. MCTS always calls `getGameEnded(board, 1)` and `getValidMoves(board, 1)` because the board is already canonical.

**Why separate Board logic?** Game rules live in a `Board` class (e.g., `OthelloLogic.Board`) while the AlphaZero interface lives in the `Game` subclass (e.g., `OthelloGame`). This separation allows testing rules independently, reusing board logic across different frameworks, and keeping the `Game` adapter thin.

**Why Arena for model selection?** Prevents catastrophic forgetting. A new model must demonstrably outperform the previous best in head-to-head play before being accepted. If training produces a worse model (which can happen due to overfitting or unlucky gradient steps), the old model is retained. The threshold (`updateThreshold = 0.55`) requires a clear margin, not just parity.

**Temperature schedule.** High temperature (`temp=1`) in early moves encourages exploration of diverse openings, building a richer training set. Zero temperature (`temp=0`) in later moves ensures strong play, producing cleaner value signals. The switch point (`tempThreshold = 15`) is tuned per game.

**Multi-GPU self-play.** Each worker process gets its own MCTS tree and its own copy of the neural network on a separate GPU. No shared state between workers — coordination is limited to a shared counter with a lock for work-stealing. This avoids synchronization overhead at the cost of duplicated memory.

**KL divergence regularization.** The RL training wrapper optionally penalizes the current policy's divergence from a frozen reference policy. This stabilizes training by preventing the policy from drifting too far in a single iteration — analogous to PPO's clipping mechanism but applied via an explicit KL term.
