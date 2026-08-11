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
- `pi0_franka_short_rtc`, `pi05_franka_short_rtc`
- `pi0_franka_long_rtc`, `pi05_franka_long_rtc`
- `bench_pi0_pick_once_new`, `bench_pi05_pick_once_new`
- `bench_pi0_pick_once_caption`, `bench_pi05_pick_once_caption`
- `bench_pi0_pick_twice_caption`, `bench_pi05_pick_twice_caption`
- `bench_pi0_pick_spatial`, `bench_pi05_pick_spatial`
- `bench_pi0_all_wo_spatial_caption`, `bench_pi05_all_wo_spatial_caption`

Every bench config also has an RTC counterpart with the `_rtc` suffix, for example
`bench_pi0_pick_spatial_rtc` and `bench_pi05_pick_spatial_rtc`.

Standard configs are defined in `src/openpi/training/misc/franka_config.py`. RTC configs are kept separately in
`src/openpi/training/misc/rtc_franka_config.py` so an RTC training run is explicit from both its module and `_rtc`
config suffix. The migrated bench configs live in `src/openpi/training/misc/bench_config.py`, and their RTC variants
live in `src/openpi/training/misc/rtc_bench_config.py`.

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

## Real-time chunking (RTC)

The RTC path combines the asynchronous execution schedule from
[Real-Time Execution of Action Chunking Flow Policies](https://arxiv.org/abs/2506.07339) with the hard-prefix model
conditioning from
[Training-Time Action Conditioning for Efficient Real-Time Chunking](https://arxiv.org/abs/2512.05964). During training,
the RTC configs uniformly sample a simulated inference delay from 0 through 8 control steps. Prefix actions remain
clean conditioning tokens and the flow loss is computed only on the generated postfix. During deployment, the client
starts the next request while the current chunk is executing, sends the still-available raw robot actions as the
prefix, and swaps to the returned chunk at the number of control steps that actually elapsed.

Train and serve an RTC checkpoint with the same portable helpers:

```bash
CUDA_VISIBLE_DEVICES=0 scripts/franka/train.sh pi05_franka_short_rtc rtc_exp

CUDA_VISIBLE_DEVICES=0 scripts/franka/serve.sh \
  pi05_franka_short_rtc \
  /path/to/checkpoints/pi05_franka_short_rtc/rtc_exp/19999 \
  8000
```

Run the asynchronous real-robot client:

```bash
scripts/franka/run_rtc_client.sh \
  --args.host 127.0.0.1 \
  --args.port 8000 \
  --args.robot-ip ROBOT_IP \
  --args.use-policy-metadata \
  --args.rtc-min-execution-horizon 2 \
  --args.rtc-initial-delay-steps 4
```

The client checks the server's RTC protocol metadata and refuses a standard, non-RTC checkpoint by default. The raw
prefix passes through the same Franka delta-action and normalization transforms as training actions; it is not copied
back into the output transform pipeline. `rtc_initial_delay_steps` should conservatively cover the first request, and
the client then forecasts delay from a rolling maximum of observed inference durations. If inference exceeds the
conditioned prefix, the client reports `deadline_missed` in `rtc_timing` and updates its estimate for later requests.

RTC action-prefix conditioning is currently implemented for JAX pi0 and pi0.5 checkpoints. The initial chunk still
requires one synchronous request; subsequent requests overlap model inference with robot execution.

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
