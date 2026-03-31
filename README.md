# AlphaZero General

A flexible, game-agnostic framework for training AlphaZero-style agents via self-play reinforcement learning.

Based on the [Mastering the Game of Go without Human Knowledge](https://www.nature.com/articles/nature24270) (Silver et al., 2017) paper.

---

## Overview

AlphaZero General is a modular framework where **any two-player, turn-based game** can be plugged in and trained from scratch through pure self-play — no human game knowledge required beyond the rules.

The core training loop follows the AlphaGo Zero paradigm:

1. **Self-play** — the current best model plays against itself, guided by Monte Carlo Tree Search (MCTS with PUCT), to generate training data
2. **Train** — a neural network is trained on the collected `(board, policy, value)` examples
3. **Evaluate** — the newly trained model is pitted against the previous best in an Arena; it is accepted only if it exceeds a win-rate threshold
4. **Repeat** — the cycle continues, with each iteration producing a stronger player

The framework supports both **PyTorch** and **Keras** neural network backends, and ships with implementations for 9 games: Othello, TicTacToe, TicTacToe 3D, Connect4, Gobang, Tafl, Santorini, Dots and Boxes, and RTS.

## Project Structure

```
alpha-zero-general/
├── main.py                # Training entry point (CLI)
├── Coach.py               # Self-play training orchestration
├── MCTS.py                # Monte Carlo Tree Search (PUCT)
├── Arena.py               # Agent vs agent evaluation
├── Game.py                # Base game interface
├── NeuralNet.py           # Base neural network interface
├── SupervisedCoach.py     # Supervised learning alternative
├── pit.py                 # Pit two agents against each other
├── pit_rl_supervised.py   # Compare RL vs supervised models
├── utils.py               # Utilities (AverageMeter, dotdict)
├── othello/               # Othello (PyTorch + Keras)
├── tictactoe/             # TicTacToe (Keras)
├── tictactoe_3d/          # 3D TicTacToe (Keras)
├── connect4/              # Connect4 (Keras)
├── gobang/                # Gobang/Gomoku (Keras)
├── tafl/                  # Tafl variants (PyTorch + Keras)
├── santorini/             # Santorini (Keras)
├── dotsandboxes/          # Dots and Boxes (Keras)
├── rts/                   # Real-Time Strategy (Keras)
├── pretrained_models/     # Saved model checkpoints
└── docker/                # Docker setup files
```

## Quick Start

### Option A: Conda (recommended)

```bash
conda env create -f environment.yml
conda activate az1
python main.py
```

The conda environment provides Python 3.10, PyTorch 2.4.1, TensorFlow 2.9, and CUDA 11.8.

### Option B: Docker

```bash
bash setup_env.sh pytorch 8888 8097
```

This launches an nvidia-docker container with Jupyter on port `8888` and Visdom on port `8097`. Train inside the container:

```bash
docker exec -ti pytorch_notebook python main.py
```

## Training

`main.py` is the central entry point. It initializes the game and neural network, creates a `Coach`, and runs the self-play training loop.

### CLI Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--numIters` | int | 1000 | Number of training iterations |
| `--numEps` | int | 200 | Self-play episodes per iteration |
| `--numMCTSSims` | int | 200 | MCTS simulations per move |
| `--cpuct` | float | 1.0 | PUCT exploration constant |
| `--tempThreshold` | int | 15 | Step after which move selection becomes greedy (temp → 0) |
| `--arenaCompare` | int | 40 | Number of arena games for model comparison |
| `--updateThreshold` | float | 0.55 | Win rate required to accept new model |
| `--maxlenOfQueue` | int | 200000 | Max training examples retained in history |
| `--numItersForTrainExamplesHistory` | int | 10 | Number of past iterations to keep in training buffer |
| `--supervised` | flag | false | Enable supervised learning mode |
| `--checkpoint` | str | `./checkpoints/` | Checkpoint output directory |
| `--checkpoint_folder` / `--checkpoint_filename` | str | — | Resume from a specific checkpoint |
| `--seed` | int | 42 | Random seed for reproducibility |
| `--batch_size` | int | 512 | Training batch size |
| `--epochs` | int | 10 | Training epochs per iteration |
| `--augment` | flag | false | Enable data augmentation via symmetries |
| `--project_name` | str | `alpha-zero-othello` | Weights & Biases project name |
| `--experiment_name` | str | `default` | Weights & Biases run name |

### Example

```bash
python main.py --numIters 100 --numEps 50 --numMCTSSims 25
```

By default, `main.py` trains Othello on an 8×8 board using PyTorch. Individual game directories contain their own `main*.py` scripts with game-specific defaults (e.g., `tafl/mainTafl.py`, `dotsandboxes/main-dotsandboxes.py`).

## Pitting Agents

`pit.py` lets you play against a trained model or pit any two agents against each other — human, random, greedy, or neural network with MCTS:

```bash
python pit.py
```

The script loads a pretrained Othello model and sets up an Arena match. Edit the file to switch between human-vs-CPU and CPU-vs-CPU modes, or change the game/model.

Use `pit_rl_supervised.py` to compare RL-trained models against supervised-learning models.

## Supported Games

| Game | Board | Actions | Framework | Notes |
|------|-------|---------|-----------|-------|
| Othello | n×n (default 6) | n²+1 | PyTorch, Keras | Canonical example, GTP support |
| TicTacToe | 3×3 | 10 | Keras | Simplest example |
| TicTacToe 3D | n×n×n | n³+1 | Keras | 3D cube variant |
| Connect4 | 6×7 | 7 | Keras | Configurable dimensions |
| Gobang | 15×15 | 226 | Keras | 5-in-a-row |
| Tafl | varies | n⁴ | PyTorch, Keras | 6 historical variants |
| Santorini | 5×5 (2 planes) | 128 | Keras | Move+build actions |
| Dots and Boxes | (2n+1)×(n+1) | 2(n+1)n+1 | Keras | JS deployment available |
| RTS | varies | complex | Keras | Multi-unit strategy |

## Weights & Biases Integration

Training automatically logs to [Weights & Biases](https://wandb.ai/) for experiment tracking. Metrics include arena win rates against both the previous model and a random baseline, tracked per iteration. Configure with `--project_name` and `--experiment_name`.

## Contributing

To add a new game:

1. Subclass `Game` in `Game.py` — implement `getInitBoard`, `getBoardSize`, `getActionSize`, `getNextState`, `getValidMoves`, `getGameEnded`, `getCanonicalForm`, `getSymmetries`, and `stringRepresentation`
2. Subclass `NeuralNet` in `NeuralNet.py` — implement `train`, `predict`, `save_checkpoint`, and `load_checkpoint`
3. See `othello/OthelloGame.py` and `othello/pytorch/NNet.py` as reference implementations

For a detailed breakdown of the framework internals, see [ARCHITECTURE.md](ARCHITECTURE.md). For a guide to implementing new games, see [GAMES.md](GAMES.md).

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

## Acknowledgments

- [Mastering the Game of Go without Human Knowledge](https://www.nature.com/articles/nature24270) — Silver et al., DeepMind, 2017
- [alpha-zero-general](https://github.com/suragnair/alpha-zero-general) — original framework by Surag Nair, with core design by Shantanu Thakoor and Megha Jhunjhunwala
- Game implementations contributed by Shantanu Kumar (Keras/TF for Othello), Evgeny Tyurin (TicTacToe), MBoss (Gobang), Jernej Habjan (RTS), Adam Lawson (3D TicTacToe), Carlos Aguayo (Dots and Boxes), Robert Ronan (Santorini), and Plamen Totev (GTP support for Othello)
