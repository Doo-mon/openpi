# Franka real-robot workflow (pi0 / pi0.5)

This directory is migrated from `/workspace/zzh/E0dev/examples/franka_real` and adapted to the current upstream
OpenPI runtime. It contains the Franky-based hardware adapter, RealSense capture, task environments, LeRobot data
conversion utilities, replay/visualization helpers, and the websocket policy client.

The migration intentionally does not include E0 models/configs, pi0-FAST, or the custom CFG model stack. The training
registry contains standard pi0 and pi0.5 Franka configs only.

## Existing environment

No environment is created or modified. The helper scripts default to the existing interpreter:

```bash
/workspace/zzh/E0dev/.venv-roboreward/bin/python
```

Override it only when the real-robot host uses another already-configured OpenPI environment:

```bash
export OPENPI_PYTHON=/path/to/existing/venv/bin/python
```

Hardware-side imports additionally require the existing environment to provide the packages used by the E0dev
setup, notably `franky`, `pyrealsense2`, OpenCV, SciPy, `dm_env`, and (for the table/ROS tools) `pyserial` or ROS 2.
The repository lockfile is deliberately unchanged.

## Data and normalization

The converters under `convert_data/` retain the E0dev dataset field contract:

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
