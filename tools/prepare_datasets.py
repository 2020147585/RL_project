from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import importlib.metadata
import json
import platform
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

FORMAT = "fixed-offline-data-v1"
FIELDS = (
    "observations", "actions", "rewards", "next_observations", "terminals",
    "timeouts", "episode_id", "episode_step", "source_kind", "source_index",
)
DATASETS = ("expert", "mixed", "random")


def child_seed(seed, purpose):
    return int(np.random.SeedSequence([seed, purpose]).generate_state(1)[0])


def fingerprint(data):
    digest = hashlib.sha256()
    for key in FIELDS:
        array = np.ascontiguousarray(data[key])
        digest.update(key.encode())
        digest.update(array.dtype.str.encode())
        digest.update(json.dumps(list(array.shape)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def validate(data, metadata, kind, seed, size, environment_hash):
    expected = {"format": FORMAT, "dataset": kind, "seed": seed,
                "size": size, "environment_sha256": environment_hash}
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f"Cache mismatch for {kind} seed {seed}: {key}. Use a different output directory.")
    for key in FIELDS:
        if len(data[key]) != size:
            raise ValueError(f"Incorrect row count in {kind}/{key}")
    for key in ("observations", "next_observations"):
        values = data[key]
        if values.shape != (size, 2) or not np.isfinite(values).all():
            raise ValueError(f"Invalid observations in {kind}/{key}")
        if not ((values >= 0) & (values <= 1)).all():
            raise ValueError("Expected normalized positions in [0, 1]")
    actions = data["actions"]
    if actions.shape != (size,) or actions.dtype.kind not in "iu" or not ((actions >= 0) & (actions < 5)).all():
        raise ValueError("Invalid discrete actions")
    if not np.isin(data["rewards"], [0.0, 1.0]).all():
        raise ValueError("Expected sparse 0/1 rewards")
    if not np.array_equal(data["rewards"], data["terminals"].astype(np.float32)):
        raise ValueError("Goal reward and termination disagree")
    if data["terminals"].dtype != np.bool_ or data["timeouts"].dtype != np.bool_:
        raise ValueError("Termination and timeout masks must be Boolean")
    expert_count = int((data["source_kind"] == 1).sum())
    random_count = int((data["source_kind"] == 0).sum())
    expected_expert = {"expert": size, "mixed": size // 2, "random": 0}[kind]
    if expert_count != expected_expert or random_count != size - expected_expert:
        raise ValueError("Dataset composition is incorrect")
    if not ((data["source_index"] >= 0) & (data["source_index"] < size)).all():
        raise ValueError("Source row indices are out of range")
    source_ids = np.stack([data["source_kind"], data["source_index"]], axis=1)
    if len(np.unique(source_ids, axis=0)) != size:
        raise ValueError("The dataset contains duplicated source transition IDs")
    if metadata.get("data_sha256") != fingerprint(data):
        raise ValueError("Cached data fingerprint has changed; refusing to overwrite it")


def read_cache(path, kind, seed, size, environment_hash):
    with np.load(path, allow_pickle=False) as archive:
        data = {key: archive[key].copy() for key in FIELDS}
        metadata = json.loads(str(archive["metadata_json"].item()))
    validate(data, metadata, kind, seed, size, environment_hash)
    print(f"Verified cache: {path.name}", flush=True)
    return data, metadata


def save_cache(path, data, metadata):
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
    metadata = dict(metadata, data_sha256=fingerprint(data))
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **data,
                            metadata_json=np.array(json.dumps(metadata, sort_keys=True)))
    temporary.replace(path)
    print(f"Saved: {path.name} ({len(data['actions']):,} transitions)", flush=True)
    return metadata


def collect(Pointmass, kind, seed, size, environment_hash):
    movement_seed = child_seed(seed, 101 if kind == "expert" else 202)
    action_seed = child_seed(seed, 303)
    random_actions = np.random.default_rng(action_seed)
    env = Pointmass(difficulty=1, dense_reward=False)
    env.save_trajectories = False
    observation, _ = env.reset(seed=movement_seed)
    data = {
        "observations": np.empty((size, 2), dtype=np.float32),
        "next_observations": np.empty((size, 2), dtype=np.float32),
        "actions": np.empty(size, dtype=np.int64),
        "rewards": np.empty(size, dtype=np.float32),
        "terminals": np.empty(size, dtype=np.bool_),
        "timeouts": np.empty(size, dtype=np.bool_),
        "episode_id": np.empty(size, dtype=np.int64),
        "episode_step": np.empty(size, dtype=np.int32),
        "source_kind": np.full(size, 1 if kind == "expert" else 0, dtype=np.uint8),
        "source_index": np.arange(size, dtype=np.int64),
    }
    episode, step = 0, 0
    for row in tqdm(range(size), desc=f"{kind} seed={seed}", mininterval=1.0):
        action = (int(env.get_optimal_action(observation)) if kind == "expert"
                  else int(random_actions.integers(env.action_space.n)))
        next_observation, reward, terminated, truncated, _ = env.step(action)
        data["observations"][row] = observation
        data["actions"][row] = action
        data["rewards"][row] = reward
        data["next_observations"][row] = next_observation
        data["terminals"][row] = terminated
        data["timeouts"][row] = truncated
        data["episode_id"][row] = episode
        data["episode_step"][row] = step
        if terminated or truncated:
            observation, _ = env.reset()
            episode += 1
            step = 0
        else:
            observation = next_observation
            step += 1
    metadata = {
        "format": FORMAT, "dataset": kind, "seed": seed, "size": size,
        "environment": "PointmassMedium-v0", "environment_sha256": environment_hash,
        "grid_shape": list(env.walls.shape), "movement_noise_std": float(env.action_noise),
        "max_episode_steps": int(env.max_episode_steps),
        "fixed_start": env.fixed_start.tolist(), "fixed_goal": env.fixed_goal.tolist(),
        "goal_tolerance": float(env.epsilon), "movement_seed": movement_seed,
        "random_action_seed": action_seed if kind == "random" else None,
        "collector": "environment path heuristic" if kind == "expert" else "uniform random actions",
        "source_kind_definition": {"0": "random", "1": "expert"},
        "terminal_semantics": "true goal termination only; time limits stored separately in timeouts",
        "last_collection_episode_incomplete": not bool(data["terminals"][-1] or data["timeouts"][-1]),
    }
    env.close()
    env.plt.close(env.fig)
    return data, metadata


def make_mixed(expert, random, expert_meta, random_meta, seed, size):
    rng = np.random.default_rng(child_seed(seed, 404))
    expert_rows = rng.choice(size, size // 2, replace=False)
    random_rows = rng.choice(size, size // 2, replace=False)
    order = rng.permutation(size)
    data = {key: np.concatenate([expert[key][expert_rows], random[key][random_rows]], axis=0)[order]
            for key in FIELDS}
    metadata = {
        "format": FORMAT, "dataset": "mixed", "seed": seed, "size": size,
        "environment": expert_meta["environment"],
        "environment_sha256": expert_meta["environment_sha256"],
        "grid_shape": expert_meta["grid_shape"],
        "mixture_seed": child_seed(seed, 404),
        "source_data_sha256": {"expert": expert_meta["data_sha256"], "random": random_meta["data_sha256"]},
        "construction": "sample 50 percent of transitions without replacement from each fixed source pool, then shuffle",
        "terminal_semantics": expert_meta["terminal_semantics"],
    }
    return data, metadata


def verify_alignment(mixed, expert, random):
    for source_kind, source in [(1, expert), (0, random)]:
        mask = mixed["source_kind"] == source_kind
        indices = mixed["source_index"][mask]
        for key in FIELDS:
            if not np.array_equal(mixed[key][mask], source[key][indices]):
                raise ValueError(f"Mixed rows do not match the stored source pool: {key}")


def summary_row(data, metadata, filename):
    grid = np.array(metadata["grid_shape"], dtype=np.int64)
    cells = np.minimum((data["observations"] * grid).astype(np.int64), grid - 1)
    cell_actions = np.column_stack([cells, data["actions"]])
    return {
        "dataset": metadata["dataset"], "seed": metadata["seed"],
        "transitions": len(data["actions"]),
        "expert_transitions": int((data["source_kind"] == 1).sum()),
        "random_transitions": int((data["source_kind"] == 0).sum()),
        "rewarded_transitions": int((data["rewards"] == 1).sum()),
        "visited_grid_cells": len(np.unique(cells, axis=0)),
        "visited_grid_cell_action_pairs": len(np.unique(cell_actions, axis=0)),
        "file": filename, "data_sha256": metadata["data_sha256"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size", type=int, default=20000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.size < 2 or args.size % 2:
        parser.error("--size must be a positive even number of at least 2")
    if len(set(args.seeds)) != len(args.seeds) or any(seed < 0 for seed in args.seeds):
        parser.error("Seeds must be unique nonnegative integers")
    project = args.project.expanduser().resolve()
    output = args.output.expanduser().resolve()
    env_source = project / "RL_project/envs/pointmass/pointmass.py"
    if not env_source.exists():
        parser.error("The project does not contain Pointmass")
    if "self.save_trajectories" not in env_source.read_text(encoding="utf-8"):
        parser.error("Apply the compatibility patch before preparing datasets")
    environment_hash = hashlib.sha256(env_source.read_bytes()).hexdigest()
    print("Preparing fixed offline datasets. No policy training is performed.", flush=True)
    print("Project:", project, flush=True)
    print("Output:", output, flush=True)
    print("Seeds:", args.seeds, "Transitions per dataset:", args.size, flush=True)
    output.mkdir(parents=True, exist_ok=True)
    Pointmass = None
    if not args.verify_only:
        sys.path.insert(0, str(project))
        Pointmass = importlib.import_module("RL_project.envs.pointmass.pointmass").Pointmass
    rows = []
    for seed in args.seeds:
        pools = {}
        metadata = {}
        for kind in ("expert", "random"):
            path = output / f"{kind}_seed_{seed}.npz"
            if path.exists():
                pools[kind], metadata[kind] = read_cache(path, kind, seed, args.size, environment_hash)
            elif args.verify_only:
                raise FileNotFoundError(path)
            else:
                pools[kind], metadata[kind] = collect(Pointmass, kind, seed, args.size, environment_hash)
                metadata[kind] = save_cache(path, pools[kind], metadata[kind])
                validate(pools[kind], metadata[kind], kind, seed, args.size, environment_hash)
        path = output / f"mixed_seed_{seed}.npz"
        if path.exists():
            pools["mixed"], metadata["mixed"] = read_cache(path, "mixed", seed, args.size, environment_hash)
        elif args.verify_only:
            raise FileNotFoundError(path)
        else:
            pools["mixed"], metadata["mixed"] = make_mixed(
                pools["expert"], pools["random"], metadata["expert"], metadata["random"], seed, args.size)
            metadata["mixed"] = save_cache(path, pools["mixed"], metadata["mixed"])
            validate(pools["mixed"], metadata["mixed"], "mixed", seed, args.size, environment_hash)
        verify_alignment(pools["mixed"], pools["expert"], pools["random"])
        for kind in DATASETS:
            row = summary_row(pools[kind], metadata[kind], f"{kind}_seed_{seed}.npz")
            rows.append(row)
            print(f"{kind:6s} seed={seed} N={row['transitions']} expert={row['expert_transitions']} "
                  f"random={row['random_transitions']} rewarded={row['rewarded_transitions']} "
                  f"cell-actions={row['visited_grid_cell_action_pairs']}", flush=True)
    if not args.verify_only:
        with (output / "dataset_summary.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        versions = {"python": platform.python_version()}
        for package in ["numpy", "gymnasium", "networkx", "scipy", "matplotlib"]:
            versions[package] = importlib.metadata.version(package)
        manifest = {"format": FORMAT, "seeds": args.seeds, "size": args.size,
                    "environment_sha256": environment_hash, "versions": versions, "datasets": rows,
                    "coverage_definition": "floor normalized position into the simulator's original grid cells; count unique cell-action pairs",
                    "note": "Rewarded transition counts describe the training data, not learned-policy performance."}
        (output / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"SUCCESS: verified {len(rows)} datasets with exactly {args.size:,} transitions each.", flush=True)
    print("The same NPZ file must be reused for both CQL weights within each seed.", flush=True)


if __name__ == "__main__":
    main()