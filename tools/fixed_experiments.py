from __future__ import annotations

import argparse
import copy
import csv
from datetime import datetime, timezone
import hashlib
import importlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import random
import sys
import time

import numpy as np
import torch
from tqdm import tqdm

from prepare_datasets import child_seed, read_cache

VERSION = "fixed-cql-v1"
DATASETS = ("expert", "mixed", "random")
ALPHAS = (0.0, 0.1)
SEEDS = (1, 2, 3)
SIZE = 20000


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def weights_hash(network):
    digest = hashlib.sha256()
    for key, value in sorted(network.state_dict().items()):
        array = value.detach().cpu().contiguous().numpy()
        digest.update(key.encode()); digest.update(array.dtype.str.encode())
        digest.update(str(array.shape).encode()); digest.update(array.tobytes())
    return digest.hexdigest()


def evaluation_seeds(seed, count):
    values = [int(np.random.SeedSequence([seed, 606, i]).generate_state(1)[0]) for i in range(count)]
    if len(set(values)) != count:
        raise RuntimeError("Evaluation seed collision")
    return values


def write_json(path, data):
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def project_modules(project):
    sys.path.insert(0, str(project))
    critic_class = importlib.import_module("RL_project.critics.cql_critic").CQLCritic
    utility = importlib.import_module("RL_project.infrastructure.pytorch_util")
    config = importlib.import_module("RL_project.infrastructure.dqn_utils").get_env_kwargs
    pointmass = importlib.import_module("RL_project.envs.pointmass.pointmass").Pointmass
    return critic_class, utility, config, pointmass


def initialize(modules, alpha, seed):
    critic_class, utility, get_config, _ = modules
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    utility.init_gpu(use_gpu=False)
    parameters = get_config("PointmassMedium-v0")
    parameters.update(env_name="PointmassMedium-v0", ob_dim=2, ac_dim=5,
                      double_q=True, cql_alpha=float(alpha))
    critic = critic_class(parameters, parameters["optimizer_spec"])
    rng = np.random.default_rng(child_seed(seed, 505))
    saved_state = copy.deepcopy(rng.bit_generator.state)
    first_batch = rng.choice(SIZE, size=256, replace=False)
    rng.bit_generator.state = saved_state
    audit = {
        "initial_online_sha256": weights_hash(critic.q_net),
        "initial_target_sha256": weights_hash(critic.q_net_target),
        "minibatch_seed": child_seed(seed, 505),
        "first_256_minibatch_indices_sha256": hashlib.sha256(first_batch.tobytes()).hexdigest(),
    }
    return critic, parameters, rng, audit


def load_dataset(args, dataset, seed, environment_hash):
    return read_cache(args.data_dir / f"{dataset}_seed_{seed}.npz",
                      dataset, seed, SIZE, environment_hash)


def audit_pairs(args, modules, environment_hash):
    records = []
    print("Auditing 9 dataset/seed pairs. No training is performed.", flush=True)
    for dataset in DATASETS:
        for seed in SEEDS:
            signatures = []
            for alpha in ALPHAS:
                _, metadata = load_dataset(args, dataset, seed, environment_hash)
                critic, _, _, signature = initialize(modules, alpha, seed)
                signature.update(data_sha256=metadata["data_sha256"],
                                 evaluation_seeds_sha256=json_hash(evaluation_seeds(seed, args.eval_episodes)))
                signatures.append(signature)
                del critic
            if signatures[0] != signatures[1]:
                raise AssertionError(f"Pairing failed for {dataset}, seed={seed}")
            record = {"dataset": dataset, "seed": seed, "alpha_values": list(ALPHAS),
                      "dataset_size": SIZE, "passed": True, **signatures[0]}
            records.append(record)
            print(f"PASS {dataset:6s} seed={seed}: identical data, online/target weights, "
                  "minibatch seed and evaluation seeds", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "pairing_audit.json", {
        "runner_version": VERSION, "passed": True, "pairs_checked": len(records),
        "evaluation_episodes": args.eval_episodes, "pairs": records,
    })
    print("PAIRING AUDIT PASSED: 9/9 pairs. No model was trained.", flush=True)


def evaluate(critic, env, seeds):
    np_state = np.random.get_state(); py_state = random.getstate()
    torch_state = torch.get_rng_state()
    online_mode = critic.q_net.training
    target_mode = critic.q_net_target.training
    before = (weights_hash(critic.q_net), weights_hash(critic.q_net_target))
    critic.q_net.eval(); critic.q_net_target.eval()
    records, first_path = [], None
    try:
        with torch.inference_mode():
            for episode, seed in enumerate(seeds):
                observation, _ = env.reset(seed=seed)
                path = [observation.copy()]
                total_reward, terminated, truncated = 0.0, False, False
                for step in range(1, env.max_episode_steps + 1):
                    action = int(critic.qa_values(observation[None]).argmax(axis=1)[0])
                    observation, reward, terminated, truncated, _ = env.step(action)
                    total_reward += float(reward)
                    path.append(observation.copy())
                    if terminated or truncated:
                        break
                success = bool(terminated)
                if not math.isclose(total_reward, float(success)):
                    raise AssertionError("Unexpected reward/termination relation")
                if not success and step != 150:
                    raise AssertionError("Unsuccessful evaluation must count all 150 steps")
                records.append({"episode": episode, "evaluation_seed": seed,
                                "success": int(success), "steps": step, "return": total_reward})
                if episode == 0:
                    first_path = np.asarray(path, dtype=np.float64)
    finally:
        np.random.set_state(np_state); random.setstate(py_state)
        torch.set_rng_state(torch_state)
        critic.q_net.train(online_mode); critic.q_net_target.train(target_mode)
    after = (weights_hash(critic.q_net), weights_hash(critic.q_net_target))
    if before != after:
        raise AssertionError("Evaluation modified network parameters")
    successful_steps = [record["steps"] for record in records if record["success"]]
    stats = {
        "n_eval_episodes": len(records),
        "success_rate": float(np.mean([r["success"] for r in records])),
        "mean_episode_steps": float(np.mean([r["steps"] for r in records])),
        "mean_success_steps": float(np.mean(successful_steps)) if successful_steps else None,
        "episode_return_std": float(np.std([r["return"] for r in records])),
    }
    return stats, records, first_path


def save_trajectory(env, path, destination, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    figure, axis = plt.subplots(figsize=(6.4, 4.8))
    height, width = env.walls.shape
    for row, column in zip(*np.where(env.walls)):
        axis.add_patch(Rectangle((row / height, column / width), 1 / height, 1 / width,
                                 facecolor="0.5", edgecolor="none"))
    axis.plot(path[:, 0], path[:, 1], "o-", color="#5269bd", markersize=3, alpha=.5)
    axis.scatter(*path[0], marker="+", s=130, color="red", label="start")
    axis.scatter(*path[-1], marker="+", s=130, color="darkgreen", label="end")
    axis.scatter(*env.goal, marker="*", s=170, color="green", label="goal")
    axis.set(xlim=(0, 1), ylim=(0, 1), xticks=[], yticks=[], title=title)
    axis.set_aspect("equal"); axis.legend(loc="upper left")
    figure.tight_layout(); figure.savefig(destination, dpi=160); plt.close(figure)


def versions():
    result = {"python": platform.python_version()}
    for package in ["torch", "numpy", "gymnasium", "scipy", "networkx", "matplotlib", "tqdm"]:
        result[package] = importlib.metadata.version(package)
    return result


def source_hashes(args):
    files = {
        "cql_critic.py": args.project / "RL_project/critics/cql_critic.py",
        "dqn_utils.py": args.project / "RL_project/infrastructure/dqn_utils.py",
        "pytorch_util.py": args.project / "RL_project/infrastructure/pytorch_util.py",
        "pointmass.py": args.project / "RL_project/envs/pointmass/pointmass.py",
        "fixed_runner.py": Path(__file__).resolve(),
        "dataset_builder.py": Path(__file__).resolve().with_name("prepare_datasets.py"),
    }
    return {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in files.items()}


def train_one(args, modules, environment_hash, dataset, alpha, seed):
    data, metadata = load_dataset(args, dataset, seed, environment_hash)
    critic, parameters, rng, audit = initialize(modules, alpha, seed)
    seeds = evaluation_seeds(seed, args.eval_episodes)
    formal = args.updates == 50000 and args.eval_episodes == 100 and args.eval_every == 5000 and args.batch_size == 256
    config = {
        "runner_version": VERSION, "dataset": dataset, "alpha": float(alpha), "seed": seed,
        "dataset_size": SIZE, "data_sha256": metadata["data_sha256"],
        "updates": args.updates, "batch_size": args.batch_size,
        "eval_every": args.eval_every, "eval_episodes": args.eval_episodes,
        "evaluation_seeds": seeds, "evaluation_seeds_sha256": json_hash(seeds),
        "gamma": parameters["gamma"], "target_update_frequency": parameters["target_update_freq"],
        "target_update_rule": "copy after updates 1, 301, 601, ... as in the supplied CQLAgent",
        "network_layers": [2, 64, 64, 5], "double_dqn_target": True,
        "learning_rate": critic.optimizer.param_groups[0]["lr"],
        "minibatch_sampling": "uniform without replacement within each batch; dedicated seeded NumPy Generator",
        "time_limit_bootstrap": "only true goal termination masks the TD target; timeouts are not terminal",
        "device": "cpu", "cpu_threads": args.cpu_threads,
        "is_formal_run": formal, "versions": versions(), "source_sha256": source_hashes(args), **audit,
    }
    identity = json_hash(config)
    label = f"{dataset}_alpha_{str(float(alpha)).replace('.', 'p')}_seed_{seed}"
    if not formal:
        label = f"diagnostic_{label}_u{args.updates}_e{args.eval_episodes}_k{args.eval_every}"
    directory = args.output / label
    done_path = directory / "completed.json"
    if done_path.exists():
        completed = json.loads(done_path.read_text(encoding="utf-8"))
        if completed["run_identity"] != identity:
            raise RuntimeError(f"Completed run configuration differs: {directory}. Choose a new output directory.")
        for filename in ["final_model.pt", "final_evaluation.csv", "final_trajectory.png", "metrics.jsonl", "run_config.json"]:
            if not (directory / filename).is_file():
                raise RuntimeError(f"Completed run is missing {filename}")
        print("SKIP verified completed run:", directory, flush=True)
        return completed
    if directory.exists():
        archived = directory.with_name(directory.name + "_incomplete_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
        directory.rename(archived)
        print("Preserved incomplete run:", archived, flush=True)
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "run_config.json", dict(config, run_identity=identity))
    print(f"START {label}; data={metadata['data_sha256'][:12]}; output={directory}", flush=True)
    pointmass = modules[3]
    env = pointmass(difficulty=1, dense_reward=False)
    env.save_trajectories = False
    latest_loss = {}
    start = time.monotonic()
    try:
        def log_evaluation(update):
            stats, episodes, path = evaluate(critic, env, seeds)
            record = {"gradient_updates": update, **stats, **latest_loss,
                      "elapsed_seconds": time.monotonic() - start}
            with (directory / "metrics.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, allow_nan=False) + "\n")
            print(f"EVAL update={update} success={stats['success_rate']:.3f} "
                  f"mean_steps={stats['mean_episode_steps']:.3f} episodes={len(episodes)}", flush=True)
            return stats, episodes, path
        log_evaluation(0)
        for update in tqdm(range(1, args.updates + 1), desc=label, mininterval=2.0):
            indices = rng.choice(SIZE, size=args.batch_size, replace=False)
            losses = critic.update(data["observations"][indices], data["actions"][indices],
                                   data["next_observations"][indices], data["rewards"][indices],
                                   data["terminals"][indices])
            if (update - 1) % parameters["target_update_freq"] == 0:
                critic.update_target_network()
            latest_loss = {"total_loss": float(losses["Training Loss"]),
                           "cql_penalty": float(losses["CQL Loss"]),
                           "data_q_mean": float(losses["Data q-values"])}
            if not all(math.isfinite(value) for value in latest_loss.values()):
                raise FloatingPointError(f"Non-finite training values at update {update}")
            if update % args.eval_every == 0 or update == args.updates:
                final_stats, episodes, path = log_evaluation(update)
        if not all(torch.isfinite(value).all().item() for value in critic.q_net.state_dict().values()):
            raise FloatingPointError("Final network contains non-finite parameters")
        with (directory / "final_evaluation.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(episodes[0])); writer.writeheader(); writer.writerows(episodes)
        np.savez_compressed(directory / "final_trajectory.npz", observations=path,
                            evaluation_seed=np.array(seeds[0]), goal=env.goal)
        save_trajectory(env, path, directory / "final_trajectory.png",
                        f"{dataset} | alpha={alpha} | seed={seed} | evaluation episode 0")
        torch.save({"format_version": 2, "gradient_updates": args.updates,
                    "q_network": critic.q_net.state_dict(), "target_q_network": critic.q_net_target.state_dict(),
                    "optimizer": critic.optimizer.state_dict(), "scheduler": critic.learning_rate_scheduler.state_dict(),
                    "minibatch_rng_json": json.dumps(rng.bit_generator.state),
                    "torch_rng_state": torch.get_rng_state(), "config": config,
                    "run_identity": identity}, directory / "final_model.pt")
        completed = {"runner_version": VERSION, "run_identity": identity,
                     "dataset": dataset, "alpha": float(alpha), "seed": seed,
                     "gradient_updates": args.updates, "is_formal_run": formal,
                     "dataset_size": SIZE, "data_sha256": metadata["data_sha256"],
                     "evaluation_seeds_sha256": config["evaluation_seeds_sha256"],
                     "initial_online_sha256": audit["initial_online_sha256"],
                     "initial_target_sha256": audit["initial_target_sha256"],
                     **final_stats, "elapsed_seconds": time.monotonic() - start}
        write_json(done_path, completed)
        print("COMPLETED", json.dumps(completed, allow_nan=False), flush=True)
        return completed
    finally:
        env.close(); env.plt.close(env.fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", choices=DATASETS, default="expert")
    parser.add_argument("--alpha", type=float, choices=ALPHAS, default=.1)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--updates", type=int, default=50000)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--eval-every", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--cpu-threads", type=int, default=1)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--audit-pairs", action="store_true")
    mode.add_argument("--all", action="store_true", help="Run the full 18-run matrix; skip matching completed runs")
    args = parser.parse_args()
    if min(args.updates, args.eval_episodes, args.eval_every, args.batch_size, args.cpu_threads) < 1 or args.batch_size > SIZE or args.seed < 0:
        parser.error("Counts must be positive, batch size <= 20000, and seed nonnegative")
    args.project = args.project.expanduser().resolve(); args.data_dir = args.data_dir.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    source = args.project / "RL_project/envs/pointmass/pointmass.py"
    if not source.exists():
        parser.error("Missing project environment")
    environment_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    torch.set_num_threads(args.cpu_threads)
    torch.use_deterministic_algorithms(True)
    modules = project_modules(args.project)
    if args.audit_pairs:
        audit_pairs(args, modules, environment_hash)
    elif args.all:
        audit_pairs(args, modules, environment_hash)
        results = []
        for dataset in DATASETS:
            for alpha in ALPHAS:
                for seed in SEEDS:
                    results.append(train_one(args, modules, environment_hash, dataset, alpha, seed))
        write_json(args.output / "all_run_results.json", results)
        print("ALL RUNS COMPLETED:", len(results), flush=True)
    else:
        train_one(args, modules, environment_hash, args.dataset, args.alpha, args.seed)


if __name__ == "__main__":
    main()