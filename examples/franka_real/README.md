# Franka real-robot workflow (pi0 / pi0.5)

This directory contains a Franky-based hardware adapter, RealSense capture, task environments, LeRobot data
conversion utilities, replay/visualization helpers, and the websocket policy client for the current OpenPI runtime.

The training registry contains standard pi0 and pi0.5 Franka configs only; it does not require a custom model stack.

## Environment

Install the repository dependencies as described in the top-level README. The helper scripts use `python` from the
active environment by default. To select another interpreter explicitly, set:

```bash
export OPENPI_PYTHON=/path/to/venv/bin/python
```

Hardware-side imports additionally require `franky`, `pyrealsense2`, OpenCV, SciPy, `dm_env`, and, for the table/ROS
tools, `pyserial` or ROS 2. These hardware-specific packages are not installed automatically.

## Data and normalization

The converters under `convert_data/` use the following dataset field contract:

- `image`, `wrist_image`, optional `second_image`
- `state`: seven Franka joints plus gripper state
- `actions`: seven joint targets plus gripper command (or six EE values plus gripper)
- task text is exposed as `prompt`

Set `HF_LEROBOT_HOME` to the existing local LeRobot cache if it is not already configured. Then compute stats, for
example:

```bash
scripts/franka/compute_norm_stats.sh pi0_franka_short
```

For existing normalization assets outside `assets/<config-name>/`, pass the portable config override supported by
the OpenPI CLI, for example `--data.assets.assets-dir /path/to/assets`.

For multitask training, set `repo_id` to a list and give the shared normalization assets an explicit name. The
loader opens every LeRobot repository with its own metadata and sampling rate, then concatenates the datasets before
shuffling:

```python
pi05_train_config(
    "pi05_franka_multitask",
    ["franka_task_a", "franka_task_b"],
    asset_id="franka_multitask",
    num_train_steps=30_000,
    keep_period=5_000,
)
```

The fast normalization script accepts either a common dataset root containing those repositories or a comma-separated
list in the same order:

```bash
scripts/franka/compute_norm_stats.sh YOUR_MULTITASK_CONFIG \
  --dataset-root /path/to/lerobot
```

## Training

Representative migrated configs are:

- `pi0_franka_short`, `pi05_franka_short`
- `pi0_franka_long`, `pi05_franka_long`
- `pi0_franka_short_wo_pull_drawer`, `pi05_franka_short_wo_pull_drawer`
- `pi0_franka_4short_add_pull_drawer`, `pi0_franka_4short_add_pull_drawer_new`
- `pi05_franka_4short_add_pull_drawer`
- `pi05_franka_pick_pepper_corn`, `pi05_franka_pick_potato_eggplant`
- `pi05_franka_pick_carrot_cucumber`, `pi05_franka_pick_vegetables_twice`
- `franka_pickblock`, `pi05_franka_pickblock`
- `pi0_franka_push_pick_stack`
- `franka_pai`, `franka_pai_lora`, `franka_pai2`, `franka_pai2_lora`

Example:

```bash
CUDA_VISIBLE_DEVICES=0 scripts/franka/train.sh pi05_franka_short pi05_franka_short_exp1
```

Usual OpenPI overrides can follow the experiment name, including `--resume`, `--batch-size`, dataset repo IDs, and
asset/checkpoint base directories.

## Serve and run the robot client

On the policy server:

```bash
CUDA_VISIBLE_DEVICES=0 scripts/franka/serve.sh \
  pi05_franka_short \
  /path/to/checkpoints/pi05_franka_short/experiment/19999 \
  8000
```

On the Franka control host, using the same existing environment:

```bash
scripts/franka/run_client.sh \
  --args.host 127.0.0.1 \
  --args.port 8000 \
  --args.robot-ip 192.168.3.120 \
  --args.use-policy-metadata
```

The default client mode is the task-specific `ExpEnv`. Use Tyro flags such as `--args.no-exp-mode`,
`--args.interactive-mode`, or `--args.pure-exp-mode` to select another migrated environment. The first hardware run
must be supervised and should use a small episode/action horizon appropriate for the robot setup.

## Open-loop plots from LeRobot data

With the policy server running, replay one recorded episode without commanding the robot and compare each predicted
action chunk against the dataset actions:

```bash
PYTHONPATH="$PWD/src:$PWD/packages/openpi-client/src" \
  "${OPENPI_PYTHON:-python}" scripts/openloop_lerobot_plot.py \
  --dataset /path/to/lerobot/franka_task_a \
  --episode 0 \
  --host 127.0.0.1 \
  --port 8000 \
  --state-key observation/state \
  --image observation/image=image \
  --image observation/wrist_image=wrist_image \
  --stride 10 \
  --out-dir openloop_lerobot_plots
```

The script is robot-independent: state/action dimensions are inferred, camera mappings are repeatable, and dotted
observation paths build nested dictionaries. For example, a bimanual policy can use mappings such as
`images.cam_high=cam_high`, `images.cam_left_wrist=cam_left_wrist`, and
`images.cam_right_wrist=cam_right_wrist` together with `--state-key state`.
