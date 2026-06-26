# Humanoid Whole-Body Motion Control

[![IsaacSim](https://img.shields.io/badge/IsaacSim-4.5.0-silver.svg)](https://docs.omniverse.nvidia.com/isaacsim/latest/overview.html)
[![Isaac Lab](https://img.shields.io/badge/IsaacLab-2.1.0-silver)](https://isaac-sim.github.io/IsaacLab)
[![Python](https://img.shields.io/badge/python-3.10-blue.svg)](https://docs.python.org/3/whatsnew/3.10.html)
[![Linux platform](https://img.shields.io/badge/platform-linux--64-orange.svg)](https://releases.ubuntu.com/20.04/)
[![License](https://img.shields.io/badge/license-MIT-yellow.svg)](https://opensource.org/license/mit)

## Overview

This repository is an Isaac Lab extension for full-body humanoid control, covering three reinforcement learning tasks of increasing sophistication — from pure motion imitation to command-conditioned locomotion with learned human motion priors.

**Three RL tasks are provided:**

- **Motion Tracking** — full-body reference-motion tracking on the Unitree G1 and SMPL humanoid. A DeepMimic-style reward tracks per-frame joint positions, velocities, body poses, and end-effector positions from curated `.npz` motion clips. Trained with RSL-RL PPO (actor-critic, 4096 envs).

- **Velocity-Command Locomotion** — command-conditioned walking, turning, and strafing on the full-body G1. The policy receives an `(vx, vy, ω_z)` velocity command and is rewarded for tracking it while maintaining a natural upright posture. No motion reference is required. Trained with RSL-RL PPO.

- **Hierarchical AMP Velocity Locomotion** — the primary contribution of this repository. A **two-level hierarchical controller** combines a frozen pre-trained tracking policy (low level) with a trained high-level AMP actor (high level):

  - The **high-level actor** (64-dim output, trained with skrl AMP) receives the 99-dim locomotion observation and emits a *reference frame*: an anchor pose offset, anchor orientation, joint-position residuals, and reference joint velocities.
  - A **frozen rsl_rl tracking policy** (low level, weights fixed at stage 0) receives the decoded 160-dim reference and outputs 29 joint-position targets that drive the physics.
  - A **conditional AMP discriminator** (MLP [1024, 512], 172-dim input) scores on-policy motion transitions against curated human walk/run/stop clips. Each AMP observation is augmented with a 3-dim velocity context `(vx, vy, ω_z)` so the discriminator asks *"is this motion natural **at this speed**?"*, not merely *"is this motion natural?"*
  - A **four-stage curriculum** progressively widens command ranges, ramps domain randomisation, and rebalances task/style reward weights.

The design separates *what motion to produce* (high-level AMP actor, trained here) from *how to execute low-level joint torques* (frozen tracker, trained separately), which stabilises training and dramatically reduces the effective action space for the AMP agent.

For sim-to-sim and sim-to-real deployment, refer to [motion_tracking_controller](https://github.com/HybridRobotics/motion_tracking_controller).

> **Alternative implementation:** Also reproduced in [mjlab](https://github.com/mujocolab/mjlab), an Isaac Lab-style manager API powered by MuJoCo-Warp. See the tracking environment [here](https://github.com/mujocolab/mjlab/blob/main/src/mjlab/tasks/tracking/tracking_env_cfg.py).

---

## Installation

**1. Install Isaac Lab v2.1.0** following the [official installation guide](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html). Conda installation is recommended.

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

Reference motions must be retargeted to the G1 or SMPL skeleton and stored in generalised coordinates (`.csv` format). Supported sources:

| Dataset | Source |
|---|---|
| LAFAN1 (Unitree-retargeted) | [HuggingFace](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset) |
| Sidekick motions | [KungfuBot](https://kungfu-bot.github.io/) |
| Cristiano Ronaldo celebration | [ASAP](https://github.com/LeCAR-Lab/ASAP) |
| Balance motions | [HuB](https://hub-robot.github.io/) |

### AMP locomotion task

The AMP discriminator requires **curated, per-class locomotion clips** in `.npz` format. Organise them into three sub-folders:

```
assets/amp_locomotion/
├── stop/     # Standing / near-stationary  (‖v‖ ≤ 0.2 m/s)
├── walk/     # Moderate speed              (0.2 < ‖v‖ < 1.4 m/s) — fwd, back, strafe, turn
└── run/      # High speed                  (‖v‖ ≥ 1.4 m/s)
```

The folder structure is a recommendation only — the loader accepts a flat list of `.npz` paths or a JSON manifest. What matters is **clip purity**: each clip should represent a single speed class because the discriminator learns to condition on the clip's own pelvis velocity rather than a class label.

| Class | Speed range | Description |
|---|---|---|
| Stop | ‖v‖ ≤ 0.2 m/s | Standing / near-stationary |
| Walk | 0.2 < ‖v‖ < 1.4 m/s | Forward walk, backward walk, strafe, turn |
| Run | ‖v‖ ≥ 1.4 m/s | High forward speed |

> **Do not** include non-locomotion clips (dance, fight, fall/recovery, impaired gait). The discriminator treats every clip in the manifest as valid human motion — contaminated data produces unnatural gaits.

Convert retargeted `.csv` files to `.npz` with `scripts/csv_to_npz.py`, then place them in `assets/amp_locomotion/`.

**NPZ schema** (required keys):

```
dof_names, body_names
dof_positions, dof_velocities
body_positions, body_rotations          # wxyz quaternions
body_linear_velocities, body_angular_velocities
fps
```

Clips produced by `scripts/csv_to_npz.py` (tracking-task schema with `joint_pos`, `joint_vel`, etc.) are also accepted — the loader normalises both schemas automatically.

---

## Workflow — Motion Tracking

### Step 1 — Convert CSV to NPZ

Convert a retargeted `.csv` motion file into a `.npz` archive with full kinematic information (body poses, velocities, accelerations) computed via forward kinematics in Isaac Sim:

```bash
python scripts/csv_to_npz.py \
  --input_file path/to/motion.csv \
  --input_fps 30 \
  --output_name my_motion \
  --headless
```

The output is saved to `/tmp/my_motion.npz`. Use `--frame_range START END` (1-indexed, both inclusive) to extract a specific frame window.

> If `/tmp` is not writable, edit lines 319 and 326 in `csv_to_npz.py` to point to a writable directory.

### Step 2 — Replay Motion

Verify the converted motion by replaying it in Isaac Sim:

```bash
python scripts/replay_npz.py \
  --motion_file path/to/motion.npz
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
| `--max_iterations N` | Total training iterations |
| `--seed N` | Random seed |
| `--logger {tensorboard,neptune}` | Logging backend |
| `--log_project_name NAME` | Neptune project name |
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

The script auto-discovers the latest checkpoint under `logs/rsl_rl/<experiment_name>/`. Use `--load_run` and `--checkpoint` to select a specific one. If no `--motion_file` is given, the script falls back to the path saved in the checkpoint's `params/env.yaml`.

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

The `Velocity-Flat-G1-v0` task trains the full-body G1 to follow runtime velocity commands `(vx, vy, ω_z)` with heading control. No motion file is required. The policy is penalised for vertical base velocity, tilted orientation, action rate, joint limit violations, undesired contacts, and foot sliding.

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

## Workflow — Hierarchical AMP Velocity Locomotion (skrl)

The `Velocity-AMP-Flat-G1-v0` task is the main contribution of this repository. It trains a **high-level AMP actor** on top of a **frozen tracking policy** using Adversarial Motion Priors (AMP). The high-level actor learns to issue reference frames — joint residuals, velocities, and anchor poses — that the frozen low-level tracker translates into physically-valid joint targets.

**Full command envelope:** `vx ∈ [−1, 2] m/s`, `vy ∈ [−0.5, 0.5] m/s`, `ω_z ∈ [−1.5, 1.5] rad/s`

**Simulation parameters:**
- Physics dt: 0.005 s; control decimation: 4 → **control dt = 0.020 s (50 Hz)**
- Episode length: 20 s → **1000 steps maximum per episode**
- Parallel environments: **4096**

### Step 1 — Prepare the Frozen Tracking Policy

Train a motion-tracking policy (see Workflow — Motion Tracking above) on representative walk, run, and sprint clips. Export or copy the best checkpoint to:

```
policy/tracking/walk_run_sprint.pt
```

This checkpoint is loaded as the **frozen low-level tracker** and its weights are never updated during AMP training.

### Step 2 — Prepare Motion Clips

1. Retarget human locomotion data to the G1 skeleton (`.csv`).
2. Convert each clip to `.npz` with `scripts/csv_to_npz.py`.
3. Place clips under `assets/amp_locomotion/` organised by speed class:
   - `stop/` — standing / near-stationary clips
   - `walk/` — moderate-speed clips (forward, backward, strafe, turn)
   - `run/` — high-speed clips

Optional: use a JSON manifest for explicit clip lists and per-clip sampling weights:

```json
{
  "clips": [
    {"path": "assets/amp_locomotion/stop/idle_01.npz",      "weight": 1.0},
    {"path": "assets/amp_locomotion/walk/walk_fwd_01.npz",  "weight": 1.0},
    {"path": "assets/amp_locomotion/walk/walk_back_01.npz", "weight": 1.0},
    {"path": "assets/amp_locomotion/run/run_01.npz",        "weight": 1.0}
  ]
}
```

Sampling probability is proportional to clip duration × weight, so longer or higher-priority clips are drawn more often. Mirror augmentation (`amp_mirror_augmentation: True`) doubles the effective dataset by reflecting every clip across the sagittal plane.

### Step 3 — Train (staged curriculum)

Training is divided into four stages. Use `--stage` to set command ranges, task/style reward weights, and curriculum parameters. Each stage resumes from the previous stage's best checkpoint.

| Stage | `vx` range (m/s) | `vy` range (m/s) | `ω_z` range (rad/s) | `w_task` / `w_style` | Purpose |
|---|---|---|---|---|---|
| 0 | [−0.5, 0.5] | [−0.3, 0.3] | [−0.5, 0.5] | 0.7 / 0.3 | Bootstrap from frozen tracker; learn upright posture at low speed with strong style pressure |
| 1 | [−1.0, 2.0] | [−0.5, 0.5] | [−1.5, 1.5] | 0.6 / 0.4 | Expand to full command envelope; command-range widening curriculum over 3000 steps |
| 2 | [−1.0, 2.0] | [−0.3, 0.3] | [−1.5, 1.5] | 0.6 / 0.4 | Ramp push disturbances (±0.5 m/s by step 2000); narrow lateral range to improve vy tracking |
| 3 | [−1.0, 2.0] | [−0.5, 0.5] | [−1.5, 1.5] | 0.55 / 0.45 | Restore full command envelope; mature policy with balanced tracking and style |

> **Note on stage 2 lateral narrowing:** `vy ∈ [±0.5]` gives `E[|vy|] = 0.25 m/s` — the absolute error settles around 53% of that at stage 1. Narrowing to `[±0.3]` gives `E[|vy|] = 0.15 m/s`, raising the relative error to ~77% and forcing the optimiser to genuinely improve lateral tracking rather than tolerating a large absolute error at a wide range.

**Stage 0** (start here, no checkpoint needed):

```bash
python scripts/skrl/train.py \
  --task Velocity-AMP-Flat-G1-v0 \
  --stage 0 \
  --motion_manifest assets/amp_locomotion/ \
  --tracking_checkpoint policy/tracking/walk_run_sprint.pt \
  --headless
```

**Stage 1+** (resume from previous stage):

```bash
python scripts/skrl/train.py \
  --task Velocity-AMP-Flat-G1-v0 \
  --stage 1 \
  --motion_manifest assets/amp_locomotion/ \
  --tracking_checkpoint policy/tracking/walk_run_sprint.pt \
  --checkpoint logs/skrl/g1_amp_velocity/<stage0_run>/checkpoints/best_agent.pt \
  --headless
```

**Stage 2** (domain randomisation ramp):

```bash
python scripts/skrl/train.py \
  --task Velocity-AMP-Flat-G1-v0 \
  --stage 2 \
  --motion_manifest assets/amp_locomotion/ \
  --tracking_checkpoint policy/tracking/walk_run_sprint.pt \
  --checkpoint logs/skrl/g1_amp_velocity/<stage1_run>/checkpoints/best_agent.pt \
  --headless
```

**Stage 3** (full run regime):

```bash
python scripts/skrl/train.py \
  --task Velocity-AMP-Flat-G1-v0 \
  --stage 3 \
  --motion_manifest assets/amp_locomotion/ \
  --tracking_checkpoint policy/tracking/walk_run_sprint.pt \
  --checkpoint logs/skrl/g1_amp_velocity/<stage2_run>/checkpoints/best_agent.pt \
  --headless
```

**Stage 3 readiness checklist** (check TensorBoard before transitioning):
- `Episode / Total timesteps (mean)` > 930 (93% of max 1000-step episode)
- `Info / vel_err_x` < 0.15 m/s
- `Info / vel_err_y` < 0.09 m/s
- `Episode / Total timesteps (min)` stable (plateau, not declining)

**Optional training arguments:**

| Argument | Description |
|---|---|
| `--motion_manifest PATH [PATH ...]` | One or more `.npz` files, a directory, or a `.json` manifest (**required**) |
| `--tracking_checkpoint PATH` | Path to the frozen tracking policy `.pt` file (**required**) |
| `--stage {0,1,2,3}` | Training stage (default: 1) |
| `--num_envs N` | Number of parallel environments |
| `--max_iterations N` | Override total training timesteps |
| `--seed N` | Random seed (`-1` for a random seed) |
| `--checkpoint PATH` | Resume from checkpoint |
| `--video` | Record training videos |

Checkpoints are saved under `logs/skrl/g1_amp_velocity/<timestamp>_amp_stage<N>/`.

### Step 4 — Evaluate

**Auto-discover the most recent run:**

```bash
python scripts/skrl/play.py \
  --task Velocity-AMP-Flat-G1-Play-v0 \
  --num_envs 16
```

**Specific run folder** (uses the latest checkpoint inside):

```bash
python scripts/skrl/play.py \
  --task Velocity-AMP-Flat-G1-Play-v0 \
  --checkpoint logs/skrl/g1_amp_velocity/<run>/ \
  --num_envs 16
```

**Exact checkpoint file:**

```bash
python scripts/skrl/play.py \
  --task Velocity-AMP-Flat-G1-Play-v0 \
  --checkpoint logs/skrl/g1_amp_velocity/<run>/checkpoints/best_agent.pt \
  --num_envs 16
```

The play script exports `policy.onnx` to `<run>/exported/`. Pass `--motion_manifest` to enable Reference State Init (RSI) resets from motion clips; omit it to run with random velocity commands and default-pose resets.

To record a video:

```bash
python scripts/skrl/play.py \
  --task Velocity-AMP-Flat-G1-Play-v0 \
  --video --video_length 400
```

---

## Registered Environments

| Task ID | Robot | RL Backend | Description |
|---|---|---|---|
| `Tracking-Flat-G1-v0` | Unitree G1 | RSL-RL PPO | Full-state motion tracking |
| `Tracking-Flat-G1-Wo-State-Estimation-v0` | Unitree G1 | RSL-RL PPO | Motion tracking without state estimation (deployment variant) |
| `Tracking-Flat-G1-Low-Freq-v0` | Unitree G1 | RSL-RL PPO | Motion tracking at 25 Hz (half control frequency) |
| `Tracking-Flat-Walk-Humanoid-v0` | SMPL Humanoid | RSL-RL PPO | Walk-forward tracking |
| `Tracking-Flat-WalkBack-Humanoid-v0` | SMPL Humanoid | RSL-RL PPO | Walk-backward tracking |
| `Tracking-Flat-WalkBox-Humanoid-v0` | SMPL Humanoid | RSL-RL PPO | Walk with box carry |
| `Velocity-Flat-G1-v0` | Unitree G1 | RSL-RL PPO | Velocity-command locomotion (heuristic rewards, no motion prior) |
| `Velocity-AMP-Flat-G1-v0` | Unitree G1 | skrl AMP | Hierarchical AMP velocity locomotion (training) |
| `Velocity-AMP-Flat-G1-Play-v0` | Unitree G1 | skrl AMP | Hierarchical AMP velocity locomotion (evaluation, no curriculum) |

---

## Code Structure

```
whole_body_tracking/
├── assets/                              # Motion data (git-ignored; place clips here)
│   └── amp_locomotion/
│       ├── stop/                        # Standing / near-stationary NPZ clips
│       ├── walk/                        # Moderate-speed NPZ clips
│       └── run/                         # High-speed NPZ clips
│
├── policy/
│   └── tracking/
│       └── walk_run_sprint.pt           # Frozen low-level tracker checkpoint (user-supplied)
│
├── scripts/
│   ├── csv_to_npz.py                    # CSV → NPZ motion preprocessing (forward kinematics)
│   ├── replay_npz.py                    # Visualise a motion NPZ in Isaac Sim
│   ├── rsl_rl/
│   │   ├── cli_args.py                  # Shared CLI argument definitions (RSL-RL)
│   │   ├── train.py                     # RSL-RL PPO training entry point
│   │   └── play.py                      # RSL-RL policy evaluation & ONNX export
│   └── skrl/
│       ├── cli_args.py                  # AMP motion-manifest CLI helpers
│       ├── train.py                     # skrl AMP training entry point (4-stage curriculum)
│       └── play.py                      # skrl AMP evaluation & ONNX export
│
└── source/whole_body_tracking/whole_body_tracking/
    ├── robots/
    │   ├── g1.py                        # G1 ArticulationCfg, actuator PD gains, action scales
    │   ├── smpl.py                      # SMPL humanoid config
    │   └── actuator.py                  # Actuator models
    ├── tasks/
    │   ├── tracking/                    # Motion-tracking task (DeepMimic-style)
    │   │   ├── tracking_env_cfg.py      # MDP: scene, observations, rewards, terminations
    │   │   ├── config/
    │   │   │   ├── g1/                  # G1 env config + RSL-RL PPO cfg + Gym registration
    │   │   │   └── humanoid/            # SMPL humanoid env config + registration
    │   │   └── mdp/
    │   │       ├── commands.py          # MotionCommand: reference motion loading, RSI, adaptive sampling
    │   │       ├── rewards.py           # DeepMimic reward functions (joint pos, vel, pose, ee)
    │   │       ├── events.py            # Domain randomisation events
    │   │       ├── observations.py      # Observation terms (state, reference, error)
    │   │       └── terminations.py      # Early termination (contact, deviation)
    │   └── locomotion/                  # Velocity-command locomotion tasks
    │       ├── velocity_env_cfg.py      # Base MDP: scene, commands, rewards, DR events
    │       ├── amp_env_cfg.py           # AMP MDP: revised rewards, 4-stage curriculum config
    │       ├── amp_env.py               # LocomotionAmpEnv — hierarchical two-level env
    │       │                            #   • Decodes 64-dim HL action → reference frame
    │       │                            #   • Builds 160-dim tracker observation
    │       │                            #   • Runs frozen tracker → 29 joint targets
    │       │                            #   • Maintains rolling 2-frame AMP obs buffer
    │       │                            #   • Implements Reference State Init (RSI, 10%)
    │       ├── frozen_tracker.py        # FrozenTracker: loads rsl_rl checkpoint, eval-only act()
    │       ├── mdp/
    │       │   ├── __init__.py          # Re-exports isaaclab + isaaclab_tasks MDP terms
    │       │   ├── motion_loader.py     # AmpMotionLoader: multi-clip loader with SLERP
    │       │   │                        #   interpolation + sagittal-plane mirror augmentation
    │       │   └── curriculums.py       # widen_velocity_commands + ramp_push_velocity terms
    │       └── config/
    │           └── g1/
    │               ├── flat_env_cfg.py          # G1 vanilla locomotion config
    │               ├── amp_env_cfg.py           # G1 AMP locomotion config (key bodies, RSI)
    │               ├── __init__.py              # Gym registration (all locomotion envs)
    │               └── agents/
    │                   ├── rsl_rl_ppo_cfg.py    # RSL-RL PPO runner config
    │                   └── skrl_amp_cfg.yaml    # skrl AMP agent + discriminator hyperparameters
    └── utils/
        ├── exporter.py                  # ONNX policy export utilities
        ├── skrl_runner.py               # AmpRunner: injects AmpAgentWithRewardLogging
        ├── amp_agent.py                 # AmpAgentWithRewardLogging: logs task/style/combined
        └── my_on_policy_runner.py       # Thin RSL-RL OnPolicyRunner subclass
```

---

## Hierarchical AMP: Technical Reference

### Architecture Overview

```
Velocity command (vx, vy, ωz)
        │
        ▼
┌─────────────────────────────────────────────┐
│         High-Level AMP Actor  (trained)      │
│         MLP [512, 256, 128] ELU             │
│         Input : 99-dim policy obs           │
│         Output: 64-dim reference frame      │
│                 clamped to [−2.5, 2.5]      │
└─────────────────────┬───────────────────────┘
                      │  decode reference frame
                      ▼
        anchor_pos_b (3)  ← action[0:3]  × 0.2 m
        anchor_ori_6d (6) ← action[3:6]  × 0.5 rad (axis-angle → 6D)
        ref_joint_pos(29) ← default_pose + action[6:35] × 0.2 rad
        ref_joint_vel(29) ← action[35:64] × 0.5 rad/s
                      │
                      ▼
┌─────────────────────────────────────────────┐
│    Frozen Tracking Policy  (weights fixed)   │
│    MLP [512, 256, 128] ELU + obs normalizer │
│    Input : 160-dim tracker obs              │
│    Output: 29-dim joint position targets    │
└─────────────────────┬───────────────────────┘
                      │
                      ▼
            Physics (50 Hz, G1 robot)
```

### Observation Spaces

**Policy observation — 99-dim** (actor and critic input):

| Component | Dim | Notes |
|---|---|---|
| `base_lin_vel` | 3 | Body-frame linear velocity (+ uniform noise ±0.1) |
| `base_ang_vel` | 3 | Body-frame angular velocity (+ uniform noise ±0.2) |
| `projected_gravity` | 3 | Gravity direction in body frame (+ uniform noise ±0.05) |
| `velocity_commands` | 3 | `(vx, vy, ω_z)` command |
| `joint_pos` | 29 | Joint positions relative to default pose (+ noise ±0.01 rad) |
| `joint_vel` | 29 | Joint velocities (+ noise ±0.5 rad/s) |
| `last_tracker_action` | 29 | Frozen tracker's previous 29-dim output |
| **Total** | **99** | Critic receives the same but noise-free |

**AMP observation — 172-dim** (discriminator input, 2 consecutive frames × 86-dim per frame):

| Component | Dim per frame | Notes |
|---|---|---|
| `dof_pos` | 29 | All 29 G1 joint positions |
| `dof_vel` | 29 | All 29 G1 joint velocities |
| `root_height` | 1 | Pelvis height above ground |
| `root_tangent + root_normal` | 6 | First two columns of pelvis rotation matrix |
| `root_lin_vel` | 3 | Pelvis world linear velocity |
| `root_ang_vel` | 3 | Pelvis world angular velocity |
| `key_body_pos_rel` | 12 | Root-relative positions of 4 key bodies (wrists × 2, ankles × 2) |
| `context_vel` | 3 | `(vx, vy, ω_z)` — commanded vel (on-policy) or clip's own pelvis vel (reference) |
| **Per frame** | **86** | **× 2 frames = 172-dim total** |

**Tracker observation — 160-dim** (frozen tracker input):

| Component | Dim | Source |
|---|---|---|
| `ref_joint_pos` | 29 | Decoded from HL action[6:35] |
| `ref_joint_vel` | 29 | Decoded from HL action[35:64] |
| `anchor_pos_b` | 3 | Decoded from HL action[0:3] |
| `anchor_ori_6d` | 6 | Decoded from HL action[3:6] (6D rotation) |
| `base_lin_vel` | 3 | Current robot body-frame linear velocity |
| `base_ang_vel` | 3 | Current robot body-frame angular velocity |
| `joint_pos_rel` | 29 | Current joint positions relative to default |
| `joint_vel` | 29 | Current joint velocities |
| `last_tracker_action` | 29 | Tracker's previous output |
| **Total** | **160** | |

### Reward Structure

**Task reward** (manager-based, per timestep):

| Term | Weight | Formula |
|---|---|---|
| `track_lin_vel_xy` | +3.0 | `exp(−‖v_xy − cmd_xy‖² / 0.5²)` |
| `track_ang_vel_z` | +1.0 | `exp(−(ω_z − cmd_z)² / 0.5²)` |
| `lin_vel_z_l2` | −3.0 | `‖vz‖²` |
| `ang_vel_xy_l2` | −0.15 | `‖ω_xy‖²` |
| `flat_orientation_l2` | −1.0 | `‖proj_gravity_xy‖²` |
| `action_rate_l2` | −0.05 | `‖a_t − a_{t−1}‖²` |
| `action_l2` | −0.005 | `‖a_t‖²` |
| `joint_limit` | −1.0 | Soft joint-limit violation penalty |
| `undesired_contacts` | −1.5 | Non-foot body contacts above 1 N threshold |
| `feet_slide` | −0.1 | Foot sliding velocity while in contact |

**Style reward** (AMP discriminator):

```
r_style = −log(max(1 − 1/(1 + exp(−logit)), 1e−4))  × disc_reward_scale
disc_reward_scale = 0.5
```

**Combined reward** (stage-dependent weights applied by skrl AMP agent):

```
r_combined = w_task × r_task + w_style × r_style
```

### AMP Agent Hyperparameters

| Hyperparameter | Value | Notes |
|---|---|---|
| PPO rollouts | 24 steps / env / update | |
| PPO batch size | 24 × 4096 = 98,304 | |
| Mini-batches | 4 → mini-batch = 24,576 | |
| Learning epochs | 5 | |
| Total gradient updates | ~5,000 (250 PPO iters × 20) | |
| Learning rate | 1×10⁻⁴ | KL-adaptive; threshold 0.016 |
| Discount factor γ | 0.99 | |
| GAE λ | 0.95 | |
| PPO ratio clip | 0.2 | |
| Gradient norm clip | 1.0 | |
| Entropy scale | 0.01 | |
| Value loss scale | 2.5 | |
| Discriminator loss scale | 2.5 | |
| Discriminator batch size | 4,096 | |
| AMP replay buffer | 1,000,000 transitions | |
| Motion dataset buffer | 200,000 reference transitions | |
| Discriminator | MLP [1024, 512] ReLU | |
| Disc gradient penalty | 5.0 | |
| Disc logit regularisation | 0.05 | |
| Disc weight decay | 1×10⁻⁴ | |
| Initial policy log-std | −1.6 (σ ≈ 0.20) | 64-dim action space |
| Reference State Init fraction | 10% of resets | Reduced under DR to avoid RSI-induced falls |
| Mirror augmentation | Enabled | Doubles dataset via sagittal-plane reflection |

### G1 Robot Configuration

| Property | Value |
|---|---|
| DOF | 29 (6 hip + 2 knee + 4 ankle + 3 waist + 14 arm) |
| Spawn height | 0.76 m |
| Physics dt | 0.005 s |
| Control dt | 0.020 s (decimation 4) |
| Control frequency | 50 Hz |
| Max episode length | 1,000 steps (20 s) |
| Actuator model | Implicit PD (stiffness from gear-ratio/armature, 10 Hz natural frequency) |
| Self-collisions | Enabled |
| Soft joint-limit factor | 0.9 |

### Domain Randomisation (Stage 2)

| Event | Mode | Parameters |
|---|---|---|
| Friction randomisation | Startup | Static µ ∈ [0.3, 1.6]; dynamic µ ∈ [0.3, 1.2] |
| CoM offset (torso) | Startup | x: ±0.025 m; y: ±0.05 m; z: ±0.05 m |
| Reset base velocity | Reset | x/y: ±0.5 m/s; z: ±0.2 m/s; roll/pitch: ±0.5 rad/s; yaw: ±0.5 rad/s |
| Reset joint state | Reset | Position scale ∈ [0.5, 1.5] × default |
| Push disturbance | Interval 5–15 s | Ramped from 0 → ±0.5 m/s (xy), ±0.2 m/s (z), ±0.52 rad/s (roll/pitch), ±0.78 rad/s (yaw) |

Push ramp schedule: starts at curriculum step 500, fully ramped by step 2,000 (`ramp_steps = 1,500`).

### Curriculum Schedule

| Term | Parameters | Effect |
|---|---|---|
| `widen_velocity_commands` | 3,000 steps, linear | Widens `vx`, `vy`, `ω_z` from initial narrow ranges to final full ranges |
| `ramp_push_velocity` | start=500, ramp=1,500 steps | Linearly increases push impulse magnitude from 0 to `final_*` values |

---

## TensorBoard Monitoring

Launch TensorBoard after starting training:

```bash
tensorboard --logdir logs/skrl/g1_amp_velocity
```

Key scalars to watch:

| Tag | Healthy range (stage 2 end) | Notes |
|---|---|---|
| `Episode / Total timesteps (mean)` | > 930 | Fraction of max 1000-step episode survived |
| `Episode / Total timesteps (min)` | Stable plateau > 300 | Declining minimum = push forces causing falls |
| `Info / vel_err_x` | < 0.18 m/s | Mean absolute forward velocity error |
| `Info / vel_err_y` | < 0.10 m/s | Mean absolute lateral velocity error |
| `Info / vel_err_yaw` | < 0.25 rad/s | Mean absolute yaw-rate error |
| `Info / hl_action_norm` | < 10 (64-dim) | High-level actor output magnitude |
| `Info / hl_jpos_residual_norm` | < 6.5 (29-dim) | Joint position residual (× 0.2 = physical rad) |
| `Info / tracker_action_norm` | 6–8 (29-dim) | Frozen tracker output magnitude |
| `Reward / task_reward (mean)` | > 0.05 | Raw task reward before weighting |
| `Reward / style_reward (mean)` | > 0.25 | Discriminator-scaled style reward |
| `Reward / combined_reward (mean)` | > 0.12 | Weighted combination |
