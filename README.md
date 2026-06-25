# Whole Body Tracking

[![IsaacSim](https://img.shields.io/badge/IsaacSim-4.5.0-silver.svg)](https://docs.omniverse.nvidia.com/isaacsim/latest/overview.html)
[![Isaac Lab](https://img.shields.io/badge/IsaacLab-2.1.0-silver)](https://isaac-sim.github.io/IsaacLab)
[![Python](https://img.shields.io/badge/python-3.10-blue.svg)](https://docs.python.org/3/whatsnew/3.10.html)
[![Linux platform](https://img.shields.io/badge/platform-linux--64-orange.svg)](https://releases.ubuntu.com/20.04/)
[![License](https://img.shields.io/badge/license-MIT-yellow.svg)](https://opensource.org/license/mit)

## Overview

This is a versatile humanoid control framework that provides highly dynamic motion tracking with state-of-the-art motion quality on real-world deployment and steerable test-time control with guided diffusion-based controllers.

This repo covers three RL tasks:

- **Motion tracking** — full-body reference-motion tracking on the Unitree G1 and SMPL humanoid, trained with DeepMimic-style rewards from `.npz` motion clips (RSL-RL PPO).
- **Velocity-command locomotion** — command-conditioned walking/turning on the full-body G1, conditioned on `(vx, vy, ω_z)` velocity commands (RSL-RL PPO).
- **AMP velocity locomotion** — human-like, command-conditioned locomotion on the G1 using Adversarial Motion Priors (AMP). A task reward enforces velocity tracking; a style reward from a discriminator trained on curated human walk/run clips enforces natural gait (skrl AMP).

For sim-to-sim and sim-to-real deployment, refer to [motion_tracking_controller](https://github.com/HybridRobotics/motion_tracking_controller).

> **Alternative implementation:** This is also reproduced in [mjlab](https://github.com/mujocolab/mjlab), an Isaac Lab-style manager API powered by MuJoCo-Warp. See the implementation [here](https://github.com/mujocolab/mjlab/blob/main/src/mjlab/tasks/tracking/tracking_env_cfg.py).

---

## Installation

**1. Install Isaac Lab v2.1.0** following the [installation guide](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html). Conda installation is recommended.

**2. Clone this repository** outside the `IsaacLab` directory:

```bash
# SSH
git clone git@github.com:HybridRobotics/whole_body_tracking.git

# HTTPS
git clone https://github.com/HybridRobotics/whole_body_tracking.git
```

**3. Download robot description files:**

```bash
cd whole_body_tracking
curl -L -o unitree_description.tar.gz \
  https://storage.googleapis.com/qiayuanl_robot_descriptions/unitree_description.tar.gz && \
tar -xzf unitree_description.tar.gz \
  -C source/whole_body_tracking/whole_body_tracking/assets/ && \
rm unitree_description.tar.gz
```

**4. Install the package:**

```bash
python -m pip install -e source/whole_body_tracking
```

**5. Install skrl** (required only for the AMP locomotion task):

```bash
pip install "skrl>=1.4.3"
```

---

## Motion Datasets

### Tracking task

Reference motions must be retargeted to the G1 skeleton and stored in generalized coordinates (`.csv` format). Supported sources:

| Dataset | Source |
|---|---|
| LAFAN1 (Unitree-retargeted) | [HuggingFace](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset) |
| Sidekick motions | [KungfuBot](https://kungfu-bot.github.io/) |
| Cristiano Ronaldo celebration | [ASAP](https://github.com/LeCAR-Lab/ASAP) |
| Balance motions | [HuB](https://hub-robot.github.io/) |

### AMP locomotion task

The AMP discriminator requires **curated, per-class locomotion clips** in `.npz` format. Place them under:

```
whole_body_tracking/assets/amp_locomotion/
```

Each clip should represent a single locomotion class:

| Class | Description |
|---|---|
| Walk Forward | Steady forward walk |
| Walk Backward | Steady backward walk |
| Strafe Left / Right | Lateral stepping |
| Turn Left / Right | Turn-in-place or arc turn |
| Run | High forward speed (upper end of `vx` command range) |

**Do not** include non-locomotion clips (dance, fight, fall/recovery, impaired gait, idle/postural motions). The discriminator treats every clip in the manifest as valid human motion — contaminated data produces unnatural gaits.

Convert retargeted `.csv` files to `.npz` with `scripts/csv_to_npz.py` (same pipeline as the tracking task), then place the output clips in `assets/amp_locomotion/`.

**NPZ schema** (required keys):

```
dof_names, body_names
dof_positions, dof_velocities
body_positions, body_rotations          # wxyz quaternions
body_linear_velocities, body_angular_velocities
fps
```

---

## Workflow — Motion Tracking

### Step 1 — Convert CSV to NPZ

Convert a retargeted `.csv` motion file into a `.npz` file with full kinematic information (body poses, velocities, accelerations) via forward kinematics in Isaac Sim:

```bash
python scripts/csv_to_npz.py \
  --input_file path/to/motion.csv \
  --input_fps 30 \
  --output_name my_motion \
  --headless
```

The processed file is saved to `/tmp/my_motion.npz`. Use `--frame_range START END` to extract a specific frame window (1-indexed, both inclusive).

> If `/tmp` is not writable, edit lines 319 and 326 in `csv_to_npz.py` to point to a writable directory.

### Step 2 — Replay Motion

Verify the converted motion by replaying it in Isaac Sim:

```bash
python scripts/replay_npz.py \
  --motion_file path/to/motion.npz \
  --headless
```

### Step 3 — Train Tracking Policy

Train a motion-tracking policy with RSL-RL PPO:

```bash
python scripts/rsl_rl/train.py \
  --task Tracking-Flat-G1-v0 \
  --motion_file path/to/motion.npz \
  --headless
```

Pass multiple motion files to train on several clips simultaneously:

```bash
python scripts/rsl_rl/train.py \
  --task Tracking-Flat-G1-v0 \
  --motion_file clip1.npz clip2.npz clip3.npz \
  --headless
```

**Optional training arguments:**

| Argument | Description |
|---|---|
| `--num_envs N` | Number of parallel environments (default: from config) |
| `--max_iterations N` | Number of training iterations |
| `--seed N` | Random seed |
| `--logger {tensorboard,neptune}` | Logging backend |
| `--log_project_name NAME` | Project name for neptune |
| `--run_name NAME` | Name tag for this run |
| `--resume` | Resume from a previous checkpoint |
| `--load_run NAME` | Subdirectory of the log folder to resume from |
| `--checkpoint NAME` | Specific checkpoint filename to load |

Checkpoints are saved under `logs/rsl_rl/<experiment_name>/<timestamp>/`.

### Step 4 — Evaluate Tracking Policy

```bash
python scripts/rsl_rl/play.py \
  --task Tracking-Flat-G1-v0 \
  --motion_file path/to/motion.npz \
  --num_envs 2
```

The script automatically finds the latest checkpoint under `logs/rsl_rl/<experiment_name>/`. Use `--load_run` and `--checkpoint` to select a specific one. If no `--motion_file` is given, the script falls back to the path saved in the checkpoint's `params/env.yaml`.

To record a video:

```bash
python scripts/rsl_rl/play.py \
  --task Tracking-Flat-G1-v0 \
  --motion_file path/to/motion.npz \
  --num_envs 2 \
  --video --video_length 200
```

---

## Workflow — Velocity-Command Locomotion (RSL-RL)

The `Velocity-Flat-G1-v0` task trains the full-body G1 to follow runtime velocity commands `(vx, vy, ω_z)` with heading control. No motion file is required.

### Train

```bash
python scripts/rsl_rl/train.py \
  --task Velocity-Flat-G1-v0 \
  --headless
```

### Evaluate

```bash
python scripts/rsl_rl/play.py \
  --task Velocity-Flat-G1-v0 \
  --num_envs 16
```

---

## Workflow — AMP Velocity Locomotion (skrl)

The `Velocity-AMP-Flat-G1-v0` task combines velocity-command tracking with an AMP style reward learned from curated human locomotion clips. The policy learns to follow `(vx, vy, ω_z)` commands while moving like the reference data.

**Command envelope:** `vx ∈ [-1, 1]`, `vy ∈ [-0.5, 0.5]`, `ω_z ∈ [-1, 1]` m/s and rad/s.

### Step 1 — Prepare motion clips

1. Retarget human locomotion data to the G1 skeleton (`.csv`).
2. Convert each clip to `.npz` with `scripts/csv_to_npz.py`.
3. Place cleaned, per-class clips in `assets/amp_locomotion/` (or any directory you pass to `--motion_manifest`).

Optional: use a JSON manifest for explicit clip lists and per-clip sampling weights:

```json
{
  "clips": [
    {"path": "assets/amp_locomotion/walk_fwd_01.npz", "weight": 1.0},
    {"path": "assets/amp_locomotion/walk_back_01.npz", "weight": 1.0},
    {"path": "assets/amp_locomotion/run_01.npz", "weight": 1.0}
  ]
}
```

### Step 2 — Train (staged curriculum)

Training is split into four stages. Use `--stage` to set command ranges and task/style reward weights:

| Stage | Command range | `w_task` / `w_style` | Purpose |
|---|---|---|---|
| 0 | Narrow (`vx, vy, ω_z` ≈ ±0.5) | 0.3 / 0.7 | Learn human-like posture and gait at low speed |
| 1 | Full | 0.5 / 0.5 | Expand to full command envelope |
| 2 | Full + push ramp | 0.5 / 0.5 | Ramp domain randomisation |
| 3 | Full (Run regime) | 0.6 / 0.4 | Emphasise command tracking at high speed |

**Stage 0** (start here):

```bash
python scripts/skrl/train.py \
  --task Velocity-AMP-Flat-G1-v0 \
  --stage 0 \
  --motion_manifest assets/amp_locomotion/ \
  --headless
```

**Stage 1+** (resume from previous checkpoint):

```bash
python scripts/skrl/train.py \
  --task Velocity-AMP-Flat-G1-v0 \
  --stage 1 \
  --motion_manifest assets/amp_locomotion/ \
  --checkpoint logs/skrl/g1_amp_velocity/<run>/checkpoints/agent_xxxxx.pt \
  --headless
```

**Optional training arguments:**

| Argument | Description |
|---|---|
| `--motion_manifest PATH [PATH ...]` | One or more `.npz` files, a directory of `.npz` files, or a single `.json` manifest (**required**) |
| `--stage {0,1,2,3}` | Training stage (default: 1) |
| `--num_envs N` | Number of parallel environments |
| `--max_iterations N` | Override total training timesteps |
| `--seed N` | Random seed (`-1` for random) |
| `--checkpoint PATH` | Resume from checkpoint |
| `--video` | Record training videos |

Checkpoints are saved under `logs/skrl/g1_amp_velocity/<timestamp>/`.

> **Note:** Pass `--motion_manifest` with an explicit allow-list of locomotion clips. Do **not** point it at a mixed folder containing dance, fight, fall, or impaired-gait data.

### Step 3 — Evaluate

```bash
python scripts/skrl/play.py \
  --task Velocity-AMP-Flat-G1-Play-v0 \
  --checkpoint logs/skrl/g1_amp_velocity/<run>/checkpoints/agent_xxxxx.pt \
  --motion_manifest assets/amp_locomotion/ \
  --num_envs 16
```

The play script exports `policy.onnx` to `<checkpoint_dir>/exported/`. If `--motion_manifest` is omitted, it is recovered from the saved `params/env.yaml`.

To record a video:

```bash
python scripts/skrl/play.py \
  --task Velocity-AMP-Flat-G1-Play-v0 \
  --checkpoint logs/skrl/g1_amp_velocity/<run>/checkpoints/agent_xxxxx.pt \
  --motion_manifest assets/amp_locomotion/ \
  --video --video_length 400
```

---

## Registered Environments

| Task ID | Robot | Backend | Description |
|---|---|---|---|
| `Tracking-Flat-G1-v0` | Unitree G1 | RSL-RL | Full state motion tracking |
| `Tracking-Flat-G1-Wo-State-Estimation-v0` | Unitree G1 | RSL-RL | Without state estimation (for deployment) |
| `Tracking-Flat-G1-Low-Freq-v0` | Unitree G1 | RSL-RL | Low-frequency control (50 Hz → 25 Hz) |
| `Tracking-Flat-Walk-Humanoid-v0` | SMPL Humanoid | RSL-RL | Walk forward |
| `Tracking-Flat-WalkBack-Humanoid-v0` | SMPL Humanoid | RSL-RL | Walk backward |
| `Tracking-Flat-WalkBox-Humanoid-v0` | SMPL Humanoid | RSL-RL | Walk with box carry |
| `Velocity-Flat-G1-v0` | Unitree G1 | RSL-RL | Velocity-command locomotion (heuristic rewards) |
| `Velocity-AMP-Flat-G1-v0` | Unitree G1 | skrl AMP | Human-like AMP velocity locomotion (training) |
| `Velocity-AMP-Flat-G1-Play-v0` | Unitree G1 | skrl AMP | AMP velocity locomotion (evaluation) |

---

## Code Structure

```
whole_body_tracking/
├── assets/                          # Motion data (git-ignored; place clips here)
│   └── amp_locomotion/              # Curated per-class NPZ clips for AMP
├── scripts/
│   ├── csv_to_npz.py                # CSV → NPZ motion preprocessing
│   ├── replay_npz.py                # Visualize a motion NPZ in Isaac Sim
│   ├── rsl_rl/
│   │   ├── cli_args.py              # Shared CLI argument definitions
│   │   ├── train.py                 # RSL-RL PPO training entry point
│   │   └── play.py                  # RSL-RL policy evaluation entry point
│   └── skrl/
│       ├── cli_args.py              # AMP motion-manifest CLI helpers
│       ├── train.py                 # skrl AMP training entry point
│       └── play.py                  # skrl AMP evaluation entry point
│
└── source/whole_body_tracking/whole_body_tracking/
    ├── robots/
    │   ├── g1.py                    # G1 ArticulationCfg and action scales
    │   ├── smpl.py                  # SMPL humanoid config
    │   └── actuator.py              # Actuator models
    ├── tasks/
    │   ├── tracking/                # Motion-tracking task
    │   │   ├── tracking_env_cfg.py  # Base MDP hyperparameters
    │   │   ├── config/
    │   │   │   ├── g1/              # G1 env configs + PPO cfg + Gym registration
    │   │   │   └── humanoid/        # Humanoid env configs + PPO cfg + Gym registration
    │   │   └── mdp/
    │   │       ├── commands.py      # Reference motion loading, adaptive sampling
    │   │       ├── rewards.py       # DeepMimic reward functions
    │   │       ├── events.py        # Domain randomization
    │   │       ├── observations.py  # Observation terms
    │   │       └── terminations.py  # Early termination conditions
    │   └── locomotion/              # Velocity-command locomotion tasks
    │       ├── velocity_env_cfg.py  # Base MDP (vanilla locomotion)
    │       ├── amp_env_cfg.py       # AMP MDP config (revised rewards + curriculum)
    │       ├── amp_env.py           # LocomotionAmpEnv (ManagerBasedRLEnv + AMP plumbing)
    │       ├── mdp/
    │       │   ├── __init__.py      # Re-exports isaaclab + isaaclab_tasks MDP terms
    │       │   ├── motion_loader.py # Multi-clip AMP motion loader + mirror augmentation
    │       │   └── curriculums.py   # Command-range widening + push ramp terms
    │       └── config/
    │           └── g1/
    │               ├── flat_env_cfg.py       # G1 vanilla locomotion config
    │               ├── amp_env_cfg.py      # G1 AMP locomotion config
    │               ├── __init__.py           # Gym registration (all locomotion envs)
    │               └── agents/
    │                   ├── rsl_rl_ppo_cfg.py # RSL-RL PPO runner config
    │                   └── skrl_amp_cfg.yaml # skrl AMP agent + discriminator config
    └── utils/
        ├── exporter.py              # ONNX policy export utilities
        └── my_on_policy_runner.py   # Thin RSL-RL runner subclass
```

---

## AMP Technical Summary

| Component | Value |
|---|---|
| Policy observation | 99-dim: base vel (6) + gravity (3) + commands (3) + joint pos/vel (58) + last action (29) |
| AMP observation (discriminator) | 166-dim: 2 frames × 83-dim per frame (dof pos/vel, root height/orientation/vel, 4 key-body positions) |
| Action space | 29-dim joint position targets (all G1 DOF) |
| Task reward | Velocity tracking + orientation/regularisation penalties (manager reward) |
| Style reward | AMP discriminator score on motion transitions |
| Reward mix (Stage 1) | `r = 0.5 · r_task + 0.5 · r_style` |
| Discriminator | MLP [1024, 512] ReLU, gradient penalty 5.0 |
| Reference State Init | 50% of resets sampled from motion clips |
