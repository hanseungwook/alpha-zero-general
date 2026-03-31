# Games Catalog & Developer Guide

## Adding a New Game

To add a new game, implement two interfaces: `Game` (game rules) and `NeuralNet` (neural network wrapper). Then organize them into a directory following the conventions below.

### Game Interface

Subclass `Game` from `Game.py`. All 9 methods must be implemented.

```python
class Game():
    def getInitBoard(self):
        """
        Returns:
            startBoard: numpy array representing the initial board state
        """

    def getBoardSize(self):
        """
        Returns:
            (x, y): tuple of board dimensions, or (x, y, z) for 3D games
        """

    def getActionSize(self):
        """
        Returns:
            actionSize: int — total number of possible actions (including pass)
        """

    def getNextState(self, board, player, action):
        """
        Input:
            board:  current board (numpy array)
            player: current player (1 or -1)
            action: action index (int)
        Returns:
            (nextBoard, nextPlayer): nextPlayer should be -player
        """

    def getValidMoves(self, board, player):
        """
        Input:
            board:  current board
            player: current player (1 or -1)
        Returns:
            validMoves: binary numpy array of length getActionSize(), 1=valid 0=invalid
        """

    def getGameEnded(self, board, player):
        """
        Input:
            board:  current board
            player: current player (1 or -1)
        Returns:
            r: 0 if game has not ended
               1 if player won
              -1 if player lost
               small non-zero value (1e-4) for draw
        """

    def getCanonicalForm(self, board, player):
        """
        Input:
            board:  current board
            player: current player (1 or -1)
        Returns:
            canonicalBoard: board from the current player's perspective,
                            independent of which player they are
        """

    def getSymmetries(self, board, pi):
        """
        Input:
            board: current board
            pi:    policy vector of size getActionSize()
        Returns:
            symmForms: list of (board, pi) tuples — symmetrical forms for
                       training data augmentation
        """

    def stringRepresentation(self, board):
        """
        Input:
            board: current board
        Returns:
            boardString: hashable string representation, used by MCTS for caching
        """
```

### NeuralNet Interface

Subclass `NeuralNet` from `NeuralNet.py`. The network always operates on canonical board forms.

```python
class NeuralNet():
    def __init__(self, game):
        """Initialize network architecture using game.getBoardSize() and game.getActionSize()."""

    def train(self, examples):
        """
        Input:
            examples: list of (board, pi, v) tuples where board is canonical,
                      pi is the MCTS policy vector, v is the board value in [-1, 1]
        """

    def predict(self, board):
        """
        Input:
            board: canonical board (numpy array)
        Returns:
            (pi, v): policy vector (numpy array of length game.getActionSize())
                     and value scalar (float in [-1, 1])
        """

    def save_checkpoint(self, folder, filename):
        """Save network parameters to folder/filename."""

    def load_checkpoint(self, folder, filename):
        """Load network parameters from folder/filename."""
```

### Directory Structure

For a new game called `mygame`:

```
mygame/
├── __init__.py
├── MyGameGame.py        # Game subclass
├── MyGameLogic.py       # Board class with rules/move logic
├── MyGamePlayers.py     # Human, Random, Greedy players (optional)
├── keras/
│   ├── __init__.py
│   ├── NNet.py          # NNetWrapper(NeuralNet) class
│   └── MyGameNNet.py    # Keras model definition
└── pytorch/
    ├── __init__.py
    ├── NNet.py          # NNetWrapper(NeuralNet) class
    └── MyGameNNet.py    # PyTorch model definition
```

### Key Conventions

- **Board logic separation**: Keep rules in a `Logic.py` file with a `Board` class. The `Game` class wraps it, converting between numpy arrays and Board objects.
- **Player values**: `1` for player 1, `-1` for player 2.
- **NNet wrapper naming**: The wrapper class must be named `NNetWrapper`.
- **Action encoding**: Typically a flattened index into the board (`row * n + col`) plus one extra index for the pass action.
- **Canonical form**: Ensures the neural network always sees the board from the current player's perspective. For symmetric games this is simply `player * board`.
- **Symmetries**: Return board rotations/reflections paired with correspondingly transformed policy vectors, used for training data augmentation.

### Common Patterns

1. **Board copies** — Always use `np.copy(board)` in `getNextState` to avoid mutating the input state:
   ```python
   def getNextState(self, board, player, action):
       b = Board(self.n)
       b.pieces = np.copy(board)
       ...
   ```

2. **Pass action** — Typically the last action index. For an n×n board, the pass action is index `n*n`:
   ```python
   def getActionSize(self):
       return self.n * self.n + 1  # board positions + pass
   ```

3. **Draw value** — Use `1e-4` (small non-zero), not `0`. Zero means "game not ended":
   ```python
   if b.has_legal_moves():
       return 0       # game continues
   return 1e-4        # draw
   ```

4. **Canonical form for symmetric games** — Multiply the board by the player value:
   ```python
   def getCanonicalForm(self, board, player):
       return player * board
   ```

5. **8-fold symmetry** (4 rotations × 2 reflections) — The standard pattern for square boards:
   ```python
   def getSymmetries(self, board, pi):
       assert len(pi) == self.n ** 2 + 1
       pi_board = np.reshape(pi[:-1], (self.n, self.n))
       l = []
       for i in range(1, 5):
           for j in [True, False]:
               newB = np.rot90(board, i)
               newPi = np.rot90(pi_board, i)
               if j:
                   newB = np.fliplr(newB)
                   newPi = np.fliplr(newPi)
               l += [(newB, list(newPi.ravel()) + [pi[-1]])]
       return l
   ```

6. **String representation** — The simplest approach for numpy boards:
   ```python
   def stringRepresentation(self, board):
       return board.tostring()
   ```

### Neural Net Architecture Pattern (Keras)

The Othello Keras network illustrates the standard architecture used across games:

```
Input(board_x, board_y)
  → Reshape to (board_x, board_y, 1)
  → Conv2D(num_channels, 3×3, same, batch_norm, relu)   ×2
  → Conv2D(num_channels, 3×3, valid, batch_norm, relu)   ×2
  → Flatten
  → Dense(1024, batch_norm, relu, dropout)
  → Dense(512, batch_norm, relu, dropout)
  → policy head: Dense(action_size, softmax)
  → value head:  Dense(1, tanh)
```

The wrapper class `NNetWrapper` in `NNet.py` handles training via `model.fit()`, prediction via `model.predict()`, and checkpoints via `model.save_weights()` / `model.load_weights()`.

---

## Game Catalog

| Game | Board | Actions | Symmetries | Frameworks |
|------|-------|---------|------------|------------|
| [Othello](#othello) | n×n (default 6) | n²+1 | 8 | PyTorch, Keras |
| [TicTacToe](#tictactoe) | 3×3 | 10 | 8 | Keras |
| [TicTacToe 3D](#tictactoe-3d) | n×n×n | n³+1 | 8 | Keras |
| [Connect4](#connect4) | 6×7 | 7 (columns) | 2 | Keras |
| [Gobang](#gobang-gomoku) | n×n (default 15) | n²+1 | 8 | Keras |
| [Tafl](#tafl) | n×n (varies) | n⁴ | 1 (none) | PyTorch, Keras |
| [Santorini](#santorini) | (2, 5, 5) | 128 | 8 | Keras |
| [Dots and Boxes](#dots-and-boxes) | (2n+1, n+1) | 2(n+1)n+1 | 8 | Keras |
| [RTS](#rts-real-time-strategy) | (n, n, 6) | n²×31+1 | 8 | Keras |

---

### Othello

| | |
|---|---|
| **Files** | `othello/OthelloGame.py`, `othello/OthelloLogic.py` |
| **Board** | n×n numpy array (default n=6) |
| **Actions** | n²+1 — n² board positions + 1 pass |
| **Rules** | Place pieces to flip opponent's pieces along lines. Win by having more pieces when neither player can move. |
| **Canonical form** | `player * board` |
| **Symmetries** | 8 (4 rotations × 2 reflections) |
| **Frameworks** | PyTorch (`othello/pytorch/`), Keras (`othello/keras/`) |
| **Players** | `RandomPlayer`, `HumanOthelloPlayer`, `GreedyOthelloPlayer`, `GTPOthelloPlayer` |

**Neural net architecture** (Keras, `othello/keras/OthelloNNet.py`): 4 Conv2D layers (3×3 kernels, 512 channels, batch norm) → 2 FC layers (1024, 512 with dropout 0.3) → policy head (softmax over n²+1) + value head (tanh).

**Special features**:
- GTP (Go Text Protocol) support via `GTPOthelloPlayer` for playing against external Othello engines — see `othello/README.md`.
- PyTorch wrapper includes supervised learning support (`NNetWrapperSupervised`) and KL-divergence regularization against a reference policy.
- Pretrained 6×6 PyTorch model available in `pretrained_models/othello/pytorch/`.

---

### TicTacToe

| | |
|---|---|
| **Files** | `tictactoe/TicTacToeGame.py`, `tictactoe/TicTacToeLogic.py` |
| **Board** | 3×3 numpy array |
| **Actions** | 10 — 9 board positions + 1 pass |
| **Rules** | Place pieces on empty squares. First to get 3 in a row (horizontal, vertical, or diagonal) wins. |
| **Canonical form** | `player * board` |
| **Symmetries** | 8 (4 rotations × 2 reflections) |
| **Frameworks** | Keras (`tictactoe/keras/`) |
| **Players** | `RandomPlayer`, `HumanTicTacToePlayer` |

**Notes**: The simplest game implementation. Good starting point for understanding the framework — the `TicTacToeGame.py` and `TicTacToeLogic.py` files are referenced in docstrings as example implementations.

---

### TicTacToe 3D

| | |
|---|---|
| **Files** | `tictactoe_3d/TicTacToeGame.py`, `tictactoe_3d/TicTacToeLogic.py` |
| **Board** | n×n×n 3D numpy array |
| **Actions** | n³+1 |
| **Rules** | Place pieces in a 3D cube. Get n in a row along any axis or diagonal to win. |
| **Canonical form** | `player * board` |
| **Symmetries** | 8 (flips via `fliplr`/`flipud` combinations) |
| **Frameworks** | Keras (`tictactoe_3d/keras/`) |
| **Players** | `RandomPlayer`, `HumanTicTacToePlayer` |

**Notes**:
- Also known as Qubic.
- `getBoardSize()` returns a 3-tuple `(n, n, n)`.
- The board is reshaped to `(n², n)` for 2D convolutions in the neural network.
- Action encoding maps via `np.arange(n³).reshape(n, n, n)` — each 3D coordinate maps to a flat index.

---

### Connect4

| | |
|---|---|
| **Files** | `connect4/Connect4Game.py`, `connect4/Connect4Logic.py` |
| **Board** | height×width numpy array (default 6×7) |
| **Actions** | `width` — one action per column (pieces drop to the lowest empty row) |
| **Rules** | Drop pieces into columns. Connect 4 in a row (horizontal, vertical, or diagonal) to win. |
| **Canonical form** | `player * board` |
| **Symmetries** | 2 (original + left-right mirror) |
| **Frameworks** | Keras (`connect4/keras/`) |
| **Players** | `RandomPlayer`, `HumanConnect4Player`, `OneStepLookaheadConnect4Player` |

**Special features**:
- Configurable `height`, `width`, and `win_length` parameters.
- Uses a `WinState` namedtuple (`is_ended`, `winner`) for game-over detection.
- No pass action — action size equals `width` (only columns, not board positions).
- `Board` class uses a `with_np_pieces()` factory method to create copies with shared configuration.
- Has dedicated tests in `connect4/test_connect4.py`.

---

### Gobang (Gomoku)

| | |
|---|---|
| **Files** | `gobang/GobangGame.py`, `gobang/GobangLogic.py` |
| **Board** | n×n numpy array (default n=15) |
| **Actions** | n²+1 |
| **Rules** | Place stones on empty intersections. Get `n_in_row` (default 5) in a row to win. |
| **Canonical form** | `player * board` |
| **Symmetries** | 8 (4 rotations × 2 reflections) |
| **Frameworks** | Keras (`gobang/keras/`) |
| **Players** | `RandomPlayer`, `HumanGobangPlayer`, `GreedyGobangPlayer` |

**Notes**:
- Configurable board size `n` and win condition `n_in_row` (constructor: `GobangGame(n=15, nir=5)`).
- `getGameEnded` checks all four directions (horizontal, vertical, two diagonals) at every position for a run of `n_in_row` same-colored pieces.
- Returns the raw piece value (`board[w][h]`, which is `1` or `-1`) directly as the win result, rather than checking against the player argument.

---

### Tafl

| | |
|---|---|
| **Files** | `tafl/TaflGame.py`, `tafl/TaflLogic.py`, `tafl/GameVariants.py`, `tafl/Digits.py` |
| **Board** | n×n (size depends on variant) |
| **Actions** | n⁴ — encodes (src_x, src_y, dest_x, dest_y) as base-n digits |
| **Rules** | Asymmetric — attackers (−1) try to surround the king, defenders (+1) try to escape the king to a corner. Pieces move like rooks. Capture by sandwiching. |
| **Canonical form** | Returns a board copy **without** inverting — the game is asymmetric so each side has different rules and objectives |
| **Symmetries** | None used (returns `[(board, pi)]` — symmetry code is commented out due to asymmetry) |
| **Frameworks** | PyTorch (`tafl/pytorch/`), Keras (`tafl/keras/`) |
| **Players** | `RandomTaflPlayer`, `HumanTaflPlayer`, `GreedyTaflPlayer` |

**Variants** (defined in `tafl/GameVariants.py`):

| Variant | Board Size | Description |
|---------|-----------|-------------|
| Brandubh | 7×7 | Irish tafl |
| ArdRi | 7×7 | Irish variant |
| Tablut | 9×9 | Sámi tafl |
| Tawlbwrdd | 11×11 | Welsh tafl |
| Hnefatafl | 11×11 | Norse tafl |
| AleaEvangelii | 19×19 | Anglo-Saxon tafl |

**Special features**:
- Piece types: regular attackers (`-1`), regular defenders (`+1`), King (`2`), special squares (`10` = corner, `12` = occupied corner, `20` = throne, `22` = occupied throne).
- Action encoding uses `int2base(action, n, 4)` from `tafl/Digits.py` to convert a flat action index into 4 base-n digits representing source and destination coordinates.
- `getInitBoard()` returns a `Board` object (not a numpy array), unlike other games.
- `getValidMoves` ignores the passed-in `player` parameter and reads the current player from the board state itself via `board.getPlayerToMove()`.
- Has its own `mainTafl.py` and `pitTafl.py` entry points.

---

### Santorini

| | |
|---|---|
| **Files** | `santorini/SantoriniGame.py`, `santorini/SantoriniLogic.py` |
| **Board** | (2, 5, 5) numpy array — plane 0 = piece locations, plane 1 = building heights |
| **Actions** | 128 — 2 pieces × 8 move directions × 8 build directions |
| **Rules** | Each turn: select a piece → move it to an adjacent square (can climb up at most 1 level) → build on a square adjacent to the new position. Win by moving onto height 3. |
| **Canonical form** | Multiplies plane 0 (pieces) by `player`, leaves plane 1 (buildings) unchanged |
| **Symmetries** | 8 (4 rotations × 2 reflections, applied to both board planes) |
| **Frameworks** | Keras (`santorini/keras/`) |
| **Players** | `RandomPlayer`, `HumanSantoriniPlayer`, `GreedySantoriniPlayer` |

**Special features**:
- Multi-step actions: each turn encodes a move + build as a single atomic action.
- Action encoding: `piece_index * 64 + move_direction * 8 + build_direction`. Directions use an 8-element list of (dx, dy) offsets.
- Piece values: `+1`/`+2` for player 1's two pieces, `-1`/`-2` for player 2's two pieces.
- Building heights range from 0 to 4 (height 4 = dome, impassable).
- Win condition: a piece reaches height 3 after moving. Also wins if the opponent has no legal moves.
- `getGameEnded` assumes the given `player` is about to move (not the standard "player 1" convention used by `Arena.py`).
- Has a `getRandomBoardSymmetry` utility for random augmentation outside of the standard symmetry pipeline.
- No `__init__.py` — not importable as a package by default.

---

### Dots and Boxes

| | |
|---|---|
| **Files** | `dotsandboxes/DotsAndBoxesGame.py`, `dotsandboxes/DotsAndBoxesLogic.py` |
| **Board** | (2n+1, n+1) numpy array — encodes horizontal lines, vertical lines, and scores |
| **Actions** | 2(n+1)n + 1 — horizontal edges + vertical edges + pass |
| **Rules** | Draw lines between adjacent dots on a grid. Completing a box scores a point and grants another turn (via pass mechanic). Player with more boxes wins. |
| **Canonical form** | Swaps the two score values when `player == -1` |
| **Symmetries** | 8 (rotations + reflections, applied separately to horizontal and vertical line sub-grids) |
| **Frameworks** | Keras (`dotsandboxes/keras/`) |
| **Players** | `RandomPlayer`, `GreedyRandomPlayer`, `HumanDotsAndBoxesPlayer` |

**Special features**:
- Score tracking is embedded in the board array: `board[0][-1]` = player 1 score, `board[1][-1]` = player 2 score.
- Pass mechanic: when a player completes a box, the pass flag (`board[2][-1]`) enables a consecutive turn. The pass action resets this flag.
- Tie-breaking: if scores are equal at game end, the current player loses (`return -1 * player`).
- Has a `DotsAndBoxesServer.py` for serving the game to a JavaScript frontend — see `dotsandboxes/README.md`.
- Dedicated entry points: `main-dotsandboxes.py` and `pit-dotsandboxes.py`.

---

### RTS (Real-Time Strategy)

| | |
|---|---|
| **Files** | `rts/RTSGame.py`, `rts/src/Board.py`, `rts/src/config.py`, `rts/src/config_class.py`, `rts/src/encoders.py` |
| **Board** | (n, n, 6) numpy array — 6 encoders per tile (default n=8) |
| **Actions** | n² × 31 + 1 — 31 action types per tile + 1 pass |
| **Rules** | Two players control units on a grid. Gather resources, build structures, produce military units, and destroy the opponent. |
| **Canonical form** | Multiplies the player-name channel (`[:, :, 0]`) by `player`, leaves other channels unchanged |
| **Symmetries** | 8 (4 rotations × 2 reflections) |
| **Frameworks** | Keras (`rts/keras/`) |
| **Players** | `RandomPlayer`, `HumanRTSPlayer`, `GreedyRTSPlayer` |

**Board encoding** — 6 channels per tile:

| Index | Channel | Description |
|-------|---------|-------------|
| 0 | `P_NAME_IDX` | Player ownership (1, −1, or 0) |
| 1 | `A_TYPE_IDX` | Actor type (1=Gold, 2=Worker, 3=Barracks, 4=Rifle Infantry, 5=Town Hall) |
| 2 | `HEALTH_IDX` | Unit health |
| 3 | `CARRY_IDX` | Carrying resources (0 or 1) |
| 4 | `MONEY_IDX` | Player's gold (same for all tiles owned by player) |
| 5 | `TIME_IDX` | Remaining time / game tick counter |

**31 action types**: idle, 4 movement directions, mine/return resources, 4 attack directions, 4× spawn (NPC, Rifle Infantry, Barracks, Town Hall in 4 directions), 4 heal directions.

**Special features**:
- Most complex game implementation. Originally a diploma thesis project.
- Two encoder modes: `NumericEncoder` (6 channels, raw integers) and `OneHotEncoder` (30 channels, binary expansion).
- Per-player configuration: each player can have different timeouts, enabled actions, score functions, and encoder types.
- Dynamic board configuration via `setInitBoard()` — can be updated at runtime (used by Unreal Engine integration).
- Visualization via pygame (`rts/visualization/rts_pygame.py`) and Unreal Engine 4 bridge (`rts/visualization/rts_ue4.py`).
- Game end conditions include timeout, annihilation (opponent has <2 non-Gold units), and stalemate (no valid moves).
- Uses `0.001` for draws instead of the `1e-4` convention used by other games.
- Has its own `rts/learn.py` and `rts/pit.py` entry points.
- Configuration examples and experiment results are documented in `rts/src/config_class.py`.
