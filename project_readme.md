# Data Composition and Conservative Regularization in Offline RL

A controlled simulation study investigating how historical dataset composition (`expert`, `mixed`, `random`) and Conservative Q-Learning (CQL) regularization interact to affect task completion and path efficiency in a simplified warehouse navigation environment (`PointmassMedium-v0`).

## Repository Structure

```text
├── RL_project/                 # Core offline RL package
│   ├── agents/                 # Offline DQN / CQL agent implementation
│   ├── critics/                # Q-network & CQL loss objective
│   ├── envs/                   # Pointmass maze navigation environment
│   ├── infrastructure/         # Replay buffer, logger, and PyTorch utilities
│   ├── policies/               # Argmax & exploratory sampling policies
│   └── scripts/                # Training entry point (run_cql.py)
└── tools/                      # Reproducible experiment & dataset pipeline
    ├── compat_patch.py         # Environment & dependency compatibility patch
    ├── prepare_datasets.py     # Deterministic offline dataset generator
    └── fixed_experiments.py    # Paired audit & 18-run experiment runner
```

## Setup

Install the required Python dependencies and apply the environment compatibility patch:

```bash
pip install torch gymnasium numpy scipy networkx matplotlib tensorboardX tqdm
python tools/compat_patch.py --project .
```

## Reproducing Experiments

1. **Generate Fixed Offline Datasets** (20,000 transitions per dataset across 3 seeds):
   ```bash
   python tools/prepare_datasets.py \
       --project . \
       --output datasets_v1 \
       --size 20000 \
       --seeds 1 2 3
   ```

2. **Run the Full 18-Run Experiment Matrix** (`3 datasets × 2 alpha values × 3 seeds`, 50,000 gradient updates each):
   ```bash
   python tools/fixed_experiments.py \
       --project . \
       --data-dir datasets_v1 \
       --output formal_runs_v1 \
       --all
   ```

## Summary of Results

Evaluated over 100 episodes per run (reported as `mean ± SD` across 3 training seeds):

| Dataset (20k transitions) | CQL $\alpha$ | Success Rate | Mean Episode Steps |
| :--- | :---: | :---: | :---: |
| **Expert** (100% expert) | `0.0` | 0.00% ± 0.00% | 150.00 ± 0.00 |
| **Expert** (100% expert) | `0.1` | 98.67% ± 0.58% | 71.88 ± 5.52 |
| **Mixed** (50% expert / 50% random) | `0.0` | 100.00% ± 0.00% | 26.69 ± 3.96 |
| **Mixed** (50% expert / 50% random) | `0.1` | 99.33% ± 0.58% | 68.02 ± 2.90 |
| **Random** (100% random) | `0.0` | 100.00% ± 0.00% | 23.78 ± 2.92 |
| **Random** (100% random) | `0.1` | 100.00% ± 0.00% | 23.20 ± 0.51 |

## Key Findings

- **Narrow-coverage data requires conservatism:** Without CQL ($\alpha=0.0$), training on pure expert trajectories collapses due to out-of-distribution (OOD) Q-value overestimation; adding CQL ($\alpha=0.1$) stabilizes performance at ~98.7% success.
- **Stability vs. efficiency trade-off:** On mixed data, CQL eliminates mid-training variance while keeping trajectories close to the conservative expert behavior (~68 steps vs. ~27 steps).
- **High state-action coverage mitigates OOD error:** Uniform random exploration densely covers the $6 \times 6$ warehouse layout, allowing both $\alpha=0.0$ and $\alpha=0.1$ to achieve 100% success and discover shorter paths (~23 steps) than the heuristic demonstrator.