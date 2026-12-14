# Data Composition and Conservative Regularization in Offline Reinforcement Learning

**Author:** MA BENTENG

This project studies how expert, mixed, and random datasets interact with conservative regularization in a simplified warehouse navigation simulation. It compares offline Double DQN (`alpha = 0`) with Conservative Q-Learning (`alpha = 0.1`) in `PointmassMedium-v0`.

## Repository contents

This source-only release contains the Python modules, three experiment scripts, and dependency instructions. Training datasets, model checkpoints, evaluation logs, result figures, and the final report are not bundled.

| Location | Purpose |
| --- | --- |
| `RL_project/agents/` | Agent classes and the original offline training utilities |
| `RL_project/critics/` | Q-learning and CQL loss implementations |
| `RL_project/envs/pointmass/` | Navigation environment, movement noise, rewards, and termination rules |
| `RL_project/infrastructure/` | Network configuration, PyTorch helpers, buffers, logging, and training utilities |
| `RL_project/policies/` | Policy classes |
| `RL_project/scripts/` | Original CQL training entry point |
| `tools/compat_patch.py` | Compatibility changes for the environment and original training utilities |
| `tools/prepare_datasets.py` | Exact-size dataset generation, mixture construction, and validation |
| `tools/fixed_experiments.py` | Paired comparisons, fixed-data training, evaluation, and output saving |
| `requirements.txt` | Direct dependencies and suggested version ranges |

Keep the `RL_project` package name, its internal directory structure, and both dataset/training scripts' filenames unchanged. The training script imports `prepare_datasets.py` from the same `tools` directory. No `setup.py` installation is required for the commands below.

## Installation

Python 3.12 in an isolated environment is a suggested starting point. From the repository root, install the dependencies:

```bash
python -m pip install -r requirements.txt
```

The requirements describe direct dependencies and suggested bounds; they are not a recovered lockfile for the original Colab environment. This renamed release and the proposed dependency combination have not been revalidated end to end. The fixed experiment runner selects CPU execution. Vessl AI and a GPU are not required by this runner.

`tensorboardX` is included for the original logging module. Standard-library modules such as `argparse`, `csv`, `hashlib`, `json`, and `pathlib` do not need separate installation. PyTorch installation options depend on the platform; consult the [official installation guide](https://pytorch.org/get-started/locally/) if needed.

## Experiment design

The observation is a normalized two-dimensional position. There are five discrete actions, sparse goal rewards, stochastic movement, and a 150-step episode limit. The goal and start positions are fixed.

| Setting | Value |
| --- | --- |
| Training dataset size | 20,000 transitions per dataset |
| Expert dataset | 20,000 expert transitions |
| Mixed dataset | 10,000 expert and 10,000 random transitions |
| Random dataset | 20,000 random transitions |
| Training seeds | 1, 2, 3 |
| CQL regularization weights | 0 and 0.1 |
| Training matrix | 3 datasets x 2 weights x 3 seeds = 18 runs |
| Gradient updates | 50,000 per run |
| Q-network | 2 inputs, two hidden layers of 64 units, 5 outputs |
| Optimizer and learning rate | Adam, 0.001 |
| Batch size | 256 |
| Discount factor | 0.95 |
| Target-network copies | After updates 1, 301, 601, and so on |
| Evaluation | 100 greedy episodes at initialization and every 5,000 updates |

Each dataset/seed pair shares the same data, initial online and target weights, minibatch sampling seed, and evaluation seeds across the two regularization weights. Evaluation trajectories are excluded from training. Final metrics include success rate, mean episode steps including 150-step failures, and mean steps among successful episodes. Cross-run summaries use the mean and sample standard deviation across three training seeds.

## Run the workflow

Run every command from the directory containing `README.md`, `requirements.txt`, `RL_project/`, and `tools/`. Here, `--project .` means that directory, not the `RL_project/` package directory. The following commands create new data and experiment outputs; they do not recover lost files.

### 1 Apply the compatibility patch

```bash
python tools/compat_patch.py --project .
```

The supplied source package is unpatched. This step adjusts NumPy, environment wrappers, rendering, logging, and checkpoint handling. It backs up modified files and records their hashes while preserving the CQL objective. Apply it before dataset generation. A second invocation verifies an unchanged patched copy; editing patched files can invalidate that verification.

### 2 Generate the nine fixed datasets

```bash
python tools/prepare_datasets.py --project . --output datasets_v1 --size 20000 --seeds 1 2 3
```

This creates expert, mixed, and random NPZ files for each seed, plus `dataset_summary.csv` and `dataset_manifest.json`. Existing matching data are reused. To check existing files without generating new ones:

```bash
python tools/prepare_datasets.py --project . --output datasets_v1 --verify-only
```

### 3 Check paired settings without training

```bash
python tools/fixed_experiments.py --project . --data-dir datasets_v1 --output formal_runs_v1 --audit-pairs
```

The expected final message is `PAIRING AUDIT PASSED: 9/9 pairs. No model was trained.`

### 4 Train one formal experiment

```bash
python tools/fixed_experiments.py --project . --data-dir datasets_v1 --output formal_runs_v1 --dataset expert --alpha 0.1 --seed 1
```

### 5 Run the full matrix

```bash
python tools/fixed_experiments.py --project . --data-dir datasets_v1 --output formal_runs_v1 --all
```

This audits the pairs and runs all 18 conditions. Matching completed runs are skipped. Incomplete runs are preserved in renamed folders and restarted from initialization; the runner does not resume training from an intermediate checkpoint. Use a new output directory after intentional configuration or source changes.

Completed runs save `run_config.json`, `metrics.jsonl`, `final_evaluation.csv`, `final_model.pt`, `final_trajectory.npz`, `final_trajectory.png`, and `completed.json`. These generated files are not included in this source-only upload. Dataset caches and completed runs include hashes, so source or environment changes may make old files fail consistency checks.

## Availability and verification status

The original experiments were completed before the source files were renamed and comments were cleaned up. Original run artifacts were subsequently lost; retained numerical summaries and figures were used for the accompanying report. The current renamed source release has not been rerun end to end. This repository documents the implementation and the intended execution workflow, rather than claiming an independently verified reproduction of those original results. A new execution must record its own dependency versions, data fingerprints, and results.

## References

1. Kumar, A., Zhou, A., Tucker, G., and Levine, S. (2020). *Conservative Q-Learning for Offline Reinforcement Learning*. NeurIPS. https://arxiv.org/abs/2006.04779
2. van Hasselt, H., Guez, A., and Silver, D. (2016). *Deep Reinforcement Learning with Double Q-Learning*. AAAI. https://arxiv.org/abs/1509.06461
