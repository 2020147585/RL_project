from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

VERSION = "baseline-compat-v1"


def replace_once(source, old, new, label):
    count = source.count(old)
    if count != 1:
        raise ValueError(f"{label}: expected one original block, found {count}. No files changed.")
    return source.replace(old, new, 1)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def build_changes(project):
    changed = {}
    trainer_path = "RL_project/infrastructure/rl_trainer.py"
    trainer = (project / trainer_path).read_text(encoding="utf-8")
    trainer = replace_once(trainer, "import pdb\n", "import pdb\nimport json\n", "trainer imports")
    start = trainer.index("        if 'env_wrappers' in self.params:\n")
    end = trainer.index("        self.params['ep_len'] = self.params['ep_len'] or self.env.spec.max_episode_steps\n", start)
    trainer = trainer[:start] + '''        self.env = ReturnWrapper(
            wrappers.RecordEpisodeStatistics(self.env, buffer_length=1000)
        )
        self.eval_env = ReturnWrapper(
            wrappers.RecordEpisodeStatistics(self.eval_env, buffer_length=1000)
        )
        self.env.get_optimal_action = self.env.unwrapped.get_optimal_action
        self.env.unwrapped.save_trajectories = False
        self.eval_env.unwrapped.save_trajectories = False
        self.env.action_space.seed(seed)
        self.eval_env.action_space.seed(seed + 1)
        self.mean_episode_reward = float("nan")
        self.best_mean_episode_reward = -float("inf")

''' + trainer[end:]
    trainer = replace_once(
        trainer,
        "        if not ('pointmass' in self.params['env_name']):",
        "        if 'pointmass' in self.params['env_name'].lower():",
        "Pointmass logging detection",
    )
    trainer = replace_once(
        trainer,
        "            if itr % print_period == 0:\n                print(\"\\nTraining agent...\")\n            all_logs = self.train_agent()\n",
        "            if itr == n_iter - 1:\n                self.logmetrics = True\n\n"
        "            if itr % print_period == 0:\n                print(\"\\nTraining agent...\")\n            all_logs = self.train_agent()\n",
        "final evaluation",
    )
    boundary = "    def collect_training_trajectories(self, itr, initial_expertdata, collect_policy, num_transitions_to_sample, save_expert_data_to_disk=False):\n"
    trainer = replace_once(
        trainer,
        boundary,
        '''        self.agent.save(os.path.join(self.params['logdir'], 'final_model.pt'))
        self.logger.flush()
        self.logger._summ_writer.close()
        self.env.close()
        self.eval_env.close()
        print("Training completed. Results:", self.params['logdir'])

    def collect_training_trajectories(self, itr, initial_expertdata, collect_policy, num_transitions_to_sample, save_expert_data_to_disk=False):
''',
        "final model save",
    )
    trainer = replace_once(
        trainer,
        "        logs['Buffer size'] = self.agent.replay_buffer.obs.shape[0]\n",
        '''        logs['Buffer size'] = self.agent.replay_buffer.obs.shape[0]
        logs['GradientUpdates'] = self.agent.num_param_updates
        self.eval_env.unwrapped.plot_trajectory()
        serializable = {key: float(value) for key, value in logs.items()}
        metrics_path = os.path.join(self.params['logdir'], 'metrics.jsonl')
        with open(metrics_path, 'a', encoding='utf-8') as stream:
            stream.write(json.dumps(serializable) + '\\n')
''',
        "machine-readable metrics",
    )
    changed[trainer_path] = trainer

    env_path = "RL_project/envs/pointmass/pointmass.py"
    env = (project / env_path).read_text(encoding="utf-8")
    env = replace_once(
        env,
        'class Pointmass(gym.Env):\n\n    def __init__(self,\n',
        'class Pointmass(gym.Env):\n\n    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}\n\n    def __init__(self,\n',
        "environment metadata",
    )
    env = replace_once(env, "        self.num_runs = 0\n", "        self.save_trajectories = False\n        self.num_runs = 0\n", "trajectory switch")
    env = replace_once(env, "        if seed:\n", "        if seed is not None:\n", "seed zero")
    env = replace_once(env, "        if len(self.obs_vec) > 0:\n", "        if self.save_trajectories and len(self.obs_vec) > 0:\n", "automatic plotting")
    env = replace_once(env, "dtype=np.float)", "dtype=float)", "NumPy float alias")
    env = replace_once(
        env,
        "            img = np.frombuffer(self.fig.canvas.tostring_rgb(), dtype=np.uint8)\n"
        "            img = img.reshape(self.fig.canvas.get_width_height()[::-1] + (3,))\n",
        "            canvas = self.plt.gcf().canvas\n"
        "            canvas.draw()\n"
        "            img = np.asarray(canvas.buffer_rgba())[:, :, :3].copy()\n",
        "Matplotlib RGB rendering",
    )
    changed[env_path] = env

    agent_path = "RL_project/agents/cql_agent.py"
    agent = (project / agent_path).read_text(encoding="utf-8")
    agent = replace_once(agent, "import numpy as np\n", "import numpy as np\nimport torch\n", "checkpoint import")
    if "    def save(" in agent:
        raise ValueError("CQLAgent already defines save; refusing to overwrite it.")
    agent += '''
    def save(self, path):
        torch.save({
            'format_version': 1,
            'q_network': self.critic.q_net.state_dict(),
            'target_q_network': self.critic.q_net_target.state_dict(),
            'optimizer': self.critic.optimizer.state_dict(),
            'scheduler': self.critic.learning_rate_scheduler.state_dict(),
            'gradient_updates': self.num_param_updates,
            'cql_alpha': float(self.critic.cql_alpha),
            'gamma': float(self.critic.gamma),
        }, path)
'''
    changed[agent_path] = agent

    runner_path = "RL_project/scripts/run_cql.py"
    runner = (project / runner_path).read_text(encoding="utf-8")
    runner = replace_once(runner, "import time\n", "import time\nimport json\nimport platform\nimport importlib.metadata\nimport torch\n", "runner imports")
    runner = replace_once(
        runner,
        "    parser.add_argument('--save_params', action='store_true')\n",
        "    parser.add_argument('--save_params', action='store_true')\n"
        "    parser.add_argument('--num_timesteps', type=int, default=50000)\n"
        "    parser.add_argument('--cpu_threads', type=int, default=1)\n",
        "runtime options",
    )
    runner = replace_once(
        runner,
        "    params['num_timesteps'] = 50000\n",
        "    if params['num_timesteps'] < 1:\n        parser.error('--num_timesteps must be positive')\n"
        "    if params['cpu_threads'] < 1:\n        parser.error('--cpu_threads must be positive')\n"
        "    torch.set_num_threads(params['cpu_threads'])\n",
        "configurable update count",
    )
    runner = replace_once(
        runner,
        "    trainer = Q_Trainer(params)\n",
        '''    versions = {'python': platform.python_version()}
    for package in ['torch', 'gymnasium', 'numpy', 'scipy', 'networkx',
                    'matplotlib', 'tensorboardX', 'tqdm']:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    with open(os.path.join(logdir, 'run_config.json'), 'w', encoding='utf-8') as stream:
        simple_params = {key: value for key, value in params.items()
                         if isinstance(value, (str, int, float, bool, type(None)))}
        json.dump({'parameters': simple_params, 'versions': versions,
                   'patch': 'baseline-compat-v1'}, stream, indent=2)

    trainer = Q_Trainer(params)
''',
        "run configuration record",
    )
    changed[runner_path] = runner
    return changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, required=True)
    args = parser.parse_args()
    project = args.project.expanduser().resolve()
    marker = project / '.compat_v1.json'
    if marker.exists():
        manifest = json.loads(marker.read_text(encoding='utf-8'))
        for relative, expected in manifest['patched_sha256'].items():
            if digest((project / relative).read_bytes()) != expected:
                raise RuntimeError(f'{relative} changed after patching. Preserve your edits; do not repatch.')
        print('Compatibility patch is already installed and verified.')
        return
    critic = project / 'RL_project/critics/cql_critic.py'
    if not critic.exists() or 'loss = dqn_loss + self.cql_alpha * cql_loss' not in critic.read_text(encoding='utf-8'):
        raise RuntimeError('Expected the completed CQL implementation, not an unfilled template.')
    critic_digest = digest(critic.read_bytes())
    changes = build_changes(project)
    for relative, source in changes.items():
        ast.parse(source, filename=relative)
    backup = project / '.compat_backups' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    originals = {}
    for relative in changes:
        original = (project / relative).read_bytes()
        originals[relative] = digest(original)
        destination = backup / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(original)
    patched = {}
    for relative, source in changes.items():
        path = project / relative
        path.write_text(source, encoding='utf-8')
        patched[relative] = digest(path.read_bytes())
        print('Updated:', relative)
    if digest(critic.read_bytes()) != critic_digest:
        raise RuntimeError('Unexpected modification of the CQL objective.')
    manifest = {'version': VERSION, 'backup_directory': str(backup),
                'original_sha256': originals, 'patched_sha256': patched,
                'unchanged_cql_critic_sha256': critic_digest}
    marker.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print('Original files backed up to:', backup)
    print('CQL objective file verified unchanged.')
    print('Compatibility patch installed successfully.')


if __name__ == '__main__':
    main()