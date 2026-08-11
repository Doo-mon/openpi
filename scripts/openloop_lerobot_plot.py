#!/usr/bin/env python3
"""Run open-loop inference on a LeRobot episode and plot predictions against ground truth.

The observation schema is supplied on the command line instead of being tied to
one robot. Camera mappings support arbitrary single-arm or bimanual layouts,
and vector dimensions are inferred from the LeRobot episode unless overridden.

For example, a policy expecting flat Franka-style keys can use::

    --state-key observation/state \
    --image observation/image=image \
    --image observation/wrist_image=wrist_image

A bimanual policy expecting a nested camera dictionary can instead use::

    --state-key state \
    --image images.cam_high=cam_high \
    --image images.cam_left_wrist=cam_left_wrist \
    --image images.cam_right_wrist=cam_right_wrist
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
from pathlib import Path

import imageio
import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from openpi_client import websocket_client_policy
import pandas as pd
from PIL import Image


def find_episode_parquet(dataset_root: Path, episode: int) -> Path:
    name = f"episode_{episode:06d}.parquet"
    candidates = [
        dataset_root / "data" / "chunk-000" / name,
        dataset_root / "data" / name,
        dataset_root / "chunk-000" / name,
        dataset_root / name,
    ]

    for p in candidates:
        if p.exists():
            return p

    hits = sorted(dataset_root.rglob(name))
    if hits:
        return hits[0]

    raise FileNotFoundError(f"Cannot find {name} under {dataset_root}")


def show_columns(df: pd.DataFrame):
    print("[INFO] parquet columns:")
    for c in df.columns:
        print("  ", c)


def pick_col(df: pd.DataFrame, candidates: list[str], *, required: bool = True) -> str | None:
    cols = list(df.columns)

    for c in candidates:
        if c in cols:
            return c

    norm_map = {c.replace("/", "."): c for c in cols}
    for c in candidates:
        key = c.replace("/", ".")
        if key in norm_map:
            return norm_map[key]

    if required:
        show_columns(df)
        raise KeyError(f"Cannot find any column from candidates: {candidates}")

    return None


def parse_mapping(value: str) -> tuple[str, str]:
    """Parse an ``OBSERVATION_PATH=LEROBOT_FEATURE`` mapping."""
    observation_path, separator, feature = value.partition("=")
    if not separator or not observation_path.strip() or not feature.strip():
        raise argparse.ArgumentTypeError(f"Invalid mapping {value!r}; expected OBSERVATION_PATH=LEROBOT_FEATURE.")
    return observation_path.strip(), feature.strip()


def set_observation_value(observation: dict, path: str, value) -> None:
    """Set a value, treating dots as nesting while preserving slash-delimited literal keys."""
    parts = path.split(".")
    destination = observation
    for part in parts[:-1]:
        existing = destination.setdefault(part, {})
        if not isinstance(existing, dict):
            raise ValueError(f"Observation mapping conflict at {part!r} in {path!r}.")
        destination = existing
    destination[parts[-1]] = value


def get_mapping_value(mapping: dict, path: str):
    """Read a dot-delimited path from a policy response."""
    value = mapping
    for part in path.split("."):
        if not isinstance(value, dict) or part not in value:
            raise KeyError(f"Policy response does not contain {path!r}.")
        value = value[part]
    return value


def image_feature_candidates(feature: str) -> list[str]:
    """Return common parquet spellings for a LeRobot image feature."""
    candidates = [feature, feature.replace("/", "."), feature.replace(".", "/")]
    leaf = feature.replace("/", ".").split(".")[-1]
    candidates.extend(
        [
            leaf,
            f"observation.images.{leaf}",
            f"observation/images/{leaf}",
            f"observation.{leaf}",
            f"observation/{leaf}",
        ]
    )
    return list(dict.fromkeys(candidates))


def image_video_candidates(feature: str) -> list[str]:
    """Return common video-directory spellings for a LeRobot image feature."""
    normalized = feature.replace("/", ".")
    leaf = normalized.split(".")[-1]
    return list(dict.fromkeys([feature, normalized, leaf, f"observation.images.{leaf}"]))


def to_np(v):
    if isinstance(v, np.ndarray):
        return v
    if isinstance(v, (list, tuple)):
        return np.asarray(v)
    return np.asarray(v)


def load_vec(v, dim: int | None = None, dtype=np.float32) -> np.ndarray:
    arr = to_np(v).astype(dtype)
    arr = np.asarray(arr)

    if arr.ndim == 0:
        arr = arr.reshape(1)

    if arr.ndim > 1:
        arr = arr.reshape(-1)

    if dim is not None:
        if arr.shape[0] < dim:
            raise ValueError(f"vector dim too small: got {arr.shape}, need {dim}")
        arr = arr[:dim]

    return np.ascontiguousarray(arr)


def load_action(v, action_dim: int) -> np.ndarray:
    arr = to_np(v).astype(np.float32)
    arr = np.asarray(arr)

    if arr.ndim == 1:
        if arr.shape[0] == action_dim:
            return arr
        if arr.shape[0] % action_dim == 0:
            return arr.reshape(-1, action_dim)

    if arr.ndim == 2 and arr.shape[-1] == action_dim:
        return arr

    raise ValueError(f"Unexpected action shape: {arr.shape}")


def infer_action_dim(v) -> int:
    arr = np.asarray(to_np(v))
    if arr.ndim == 0:
        return 1
    if arr.ndim == 1:
        return int(arr.shape[0])
    return int(arr.shape[-1])


def get_gt_action_timeline(df: pd.DataFrame, action_col: str, action_dim: int) -> np.ndarray:
    out = []
    for i in range(len(df)):
        a = load_action(df.iloc[i][action_col], action_dim)
        if a.ndim == 1:
            out.append(a)
        else:
            out.append(a[0])
    return np.asarray(out, dtype=np.float32)


def get_gt_chunk(df: pd.DataFrame, action_col: str, start: int, horizon: int, action_dim: int) -> np.ndarray:
    a0 = load_action(df.iloc[start][action_col], action_dim)

    if a0.ndim == 2:
        return a0[:horizon].astype(np.float32)

    end = min(start + horizon, len(df))
    out = [load_action(df.iloc[i][action_col], action_dim).reshape(action_dim) for i in range(start, end)]
    return np.asarray(out, dtype=np.float32)


def load_task_prompts(dataset_root: Path) -> dict[int, str]:
    """Load the task-index mapping used by standard LeRobot datasets."""
    tasks_path = dataset_root / "meta" / "tasks.jsonl"
    if not tasks_path.exists():
        return {}

    prompts = {}
    with tasks_path.open() as file:
        for line in file:
            record = json.loads(line)
            if "task_index" in record and "task" in record:
                prompts[int(record["task_index"])] = str(record["task"])
    return prompts


def get_prompt(
    df: pd.DataFrame,
    idx: int,
    prompt_col: str | None,
    prompt_arg: str,
    task_prompts: dict[int, str],
) -> str:
    if prompt_arg:
        return prompt_arg

    if prompt_col is not None:
        v = df.iloc[idx][prompt_col]
        if prompt_col == "task_index":
            task_index = int(v)
            if task_index not in task_prompts:
                raise KeyError(f"No prompt found for task_index={task_index} in meta/tasks.jsonl")
            return task_prompts[task_index]
        if isinstance(v, bytes):
            return v.decode("utf-8")
        return str(v)

    return ""


def normalize_image(arr: np.ndarray, layout: str) -> np.ndarray:
    """Convert an image to uint8 RGB in the requested HWC or CHW layout."""
    arr = np.asarray(arr)

    if arr.ndim != 3:
        raise ValueError(f"image ndim should be 3, got {arr.shape}")

    if np.issubdtype(arr.dtype, np.floating):
        finite = arr[np.isfinite(arr)]
        if finite.size and finite.min() >= 0.0 and finite.max() <= 1.0:
            arr = arr * 255.0
        arr = np.clip(arr, 0, 255)
    arr = arr.astype(np.uint8)

    if arr.shape[-1] in (1, 3, 4):
        hwc = arr
    elif arr.shape[0] in (1, 3, 4):
        hwc = arr.transpose(1, 2, 0)
    else:
        raise ValueError(f"unsupported image shape: {arr.shape}")

    if hwc.shape[-1] == 1:
        hwc = np.repeat(hwc, 3, axis=-1)
    elif hwc.shape[-1] == 4:
        hwc = hwc[..., :3]

    if layout == "hwc":
        return np.ascontiguousarray(hwc)
    if layout == "chw":
        return np.ascontiguousarray(hwc.transpose(2, 0, 1))

    raise ValueError(f"Unsupported image layout: {layout}")


def load_image_from_value(v, dataset_root: Path, layout: str) -> np.ndarray:
    if isinstance(v, Image.Image):
        return normalize_image(np.asarray(v.convert("RGB"), dtype=np.uint8), layout)

    if isinstance(v, dict):
        for k in ("bytes", "data", "image"):
            if k in v and isinstance(v[k], (bytes, bytearray)):
                return load_image_from_value(v[k], dataset_root, layout)
        for k in ("path", "filename"):
            if k in v:
                return load_image_from_value(v[k], dataset_root, layout)

    if isinstance(v, (bytes, bytearray)):
        img = Image.open(io.BytesIO(v)).convert("RGB")
        return normalize_image(np.asarray(img, dtype=np.uint8), layout)

    if isinstance(v, str):
        p = Path(v)
        if not p.is_absolute():
            p = dataset_root / p
        img = Image.open(p).convert("RGB")
        return normalize_image(np.asarray(img, dtype=np.uint8), layout)

    return normalize_image(np.asarray(v), layout)


def find_video(dataset_root: Path, episode: int, names: list[str]) -> Path:
    ep_name = f"episode_{episode:06d}.mp4"

    candidates = []
    for name in names:
        candidates.extend(
            [
                dataset_root / "videos" / "chunk-000" / name / ep_name,
                dataset_root / "videos" / name / ep_name,
            ]
        )

    for p in candidates:
        if p.exists():
            return p

    video_root = dataset_root / "videos"
    all_mp4 = sorted(video_root.rglob(ep_name)) if video_root.exists() else []

    print("[INFO] available episode videos:")
    for p in all_mp4:
        print("  ", p)

    raise FileNotFoundError(f"Cannot find video for episode {episode}, names={names}")


class VideoReaders:
    def __init__(self, paths: dict[str, Path], image_layout: str):
        self.paths = paths
        self.readers = {}
        self.image_layout = image_layout

        for k, p in paths.items():
            print(f"[INFO] video[{k}] = {p}")
            self.readers[k] = imageio.get_reader(str(p), "ffmpeg")

    def get_image(self, key: str, frame_idx: int) -> np.ndarray:
        frame = self.readers[key].get_data(int(frame_idx))
        return normalize_image(frame, self.image_layout)

    def close(self):
        for r in self.readers.values():
            with contextlib.suppress(Exception):
                r.close()


def save_partial(out_dir: Path, tag: str, gt: np.ndarray, pred: np.ndarray):
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_dir / f"{tag}_partial_arrays.npz",
        gt=gt,
        pred=pred,
    )


def plot_all_dims(gt: np.ndarray, pred: np.ndarray, out_dir: Path, tag: str):
    out_dir.mkdir(parents=True, exist_ok=True)

    valid = np.isfinite(pred).all(axis=1)
    gt_cmp = gt[valid]
    pred_cmp = pred[valid]

    if len(gt_cmp) == 0:
        raise RuntimeError("No valid prediction points to plot.")

    err = pred_cmp - gt_cmp
    mae = np.mean(np.abs(err), axis=0)
    rmse = np.sqrt(np.mean(err * err, axis=0))
    maxe = np.max(np.abs(err), axis=0)

    print("[METRIC]")
    print(f"  compared frames: {len(gt_cmp)} / {len(gt)}")
    print(f"  MAE mean : {mae.mean():.6f}")
    print(f"  RMSE mean: {rmse.mean():.6f}")
    print(f"  MAX mean : {maxe.mean():.6f}")
    print("  MAE per dim :", " ".join(f"{x:.4f}" for x in mae))
    print("  RMSE per dim:", " ".join(f"{x:.4f}" for x in rmse))
    print("  MAX per dim :", " ".join(f"{x:.4f}" for x in maxe))

    np.savez(
        out_dir / f"{tag}_arrays.npz",
        gt=gt,
        pred=pred,
        valid=valid,
        mae=mae,
        rmse=rmse,
        maxe=maxe,
    )

    total_steps = len(gt)
    x = np.arange(total_steps)

    num_cols = 2
    num_rows = math.ceil(gt.shape[1] / num_cols)
    fig, axes = plt.subplots(num_rows, num_cols, figsize=(20, 4 * num_rows), sharex=True, squeeze=False)
    axes = axes.reshape(-1)

    for d in range(gt.shape[1]):
        ax = axes[d]
        ax.plot(x, gt[:, d], label="GT", linewidth=1.0)
        ax.plot(x, pred[:, d], label="Pred", linewidth=1.0, linestyle="--")
        ax.set_title(f"dim {d} | MAE={mae[d]:.4f}, RMSE={rmse[d]:.4f}, MAX={maxe[d]:.4f}")
        ax.grid(visible=True, alpha=0.3)
        if d == 0:
            ax.legend()

    for ax in axes[gt.shape[1] :]:
        ax.set_visible(False)

    fig.suptitle(f"Open-loop action curves: {tag}", fontsize=18)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig_path = out_dir / f"{tag}_all_dims.png"
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)

    dim_dir = out_dir / f"{tag}_dims"
    dim_dir.mkdir(exist_ok=True)

    for d in range(gt.shape[1]):
        plt.figure(figsize=(14, 5))
        plt.plot(x, gt[:, d], label="GT", linewidth=1.2)
        plt.plot(x, pred[:, d], label="Pred", linewidth=1.2, linestyle="--")
        plt.title(f"{tag} dim {d} | MAE={mae[d]:.4f}, RMSE={rmse[d]:.4f}, MAX={maxe[d]:.4f}")
        plt.xlabel("frame")
        plt.ylabel("action value")
        plt.grid(visible=True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(dim_dir / f"dim_{d:02d}.png", dpi=160)
        plt.close()

    metrics = {
        "compared_frames": len(gt_cmp),
        "total_frames": len(gt),
        "mae_mean": float(mae.mean()),
        "rmse_mean": float(rmse.mean()),
        "max_mean": float(maxe.mean()),
        "mae_per_dim": mae.tolist(),
        "rmse_per_dim": rmse.tolist(),
        "max_per_dim": maxe.tolist(),
    }

    metrics_path = out_dir / f"{tag}_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"[OK] saved: {fig_path}")
    print(f"[OK] saved dim plots: {dim_dir}")
    print(f"[OK] saved arrays: {out_dir / f'{tag}_arrays.npz'}")
    print(f"[OK] saved metrics: {metrics_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Replay a LeRobot episode through a policy server and plot open-loop actions."
    )
    parser.add_argument("--dataset", type=Path, required=True, help="Local LeRobot dataset root.")
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8888)
    parser.add_argument("--prompt", type=str, default="", help="Override the dataset task prompt.")
    parser.add_argument("--tag", type=str, default="openloop")
    parser.add_argument("--out-dir", type=Path, default=Path("openloop_lerobot_plots"))
    parser.add_argument("--action-dim", type=int, default=0, help="0 infers the dimension from the dataset.")
    parser.add_argument("--state-dim", type=int, default=0, help="0 keeps the full state vector.")
    parser.add_argument("--state-dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--image-layout", choices=("chw", "hwc"), default="chw")
    parser.add_argument(
        "--action-horizon",
        type=int,
        default=0,
        help="Maximum actions used from each prediction; 0 uses the complete returned chunk.",
    )
    parser.add_argument("--stride", type=int, default=1, help="Number of dataset frames between policy calls.")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--state-col", type=str, default="")
    parser.add_argument("--action-col", type=str, default="")
    parser.add_argument("--prompt-col", type=str, default="")
    parser.add_argument("--frame-index-col", type=str, default="")
    parser.add_argument("--state-key", type=str, default="", help="Policy observation path for the state vector.")
    parser.add_argument("--prompt-key", type=str, default="prompt")
    parser.add_argument("--policy-action-key", type=str, default="actions")
    parser.add_argument(
        "--image",
        dest="image_mappings",
        action="append",
        type=parse_mapping,
        metavar="OBSERVATION_PATH=LEROBOT_FEATURE",
        help="Camera mapping; repeat once per camera. Dots in OBSERVATION_PATH create nested dictionaries.",
    )
    parser.add_argument("--print-columns-only", action="store_true")
    args = parser.parse_args()

    if args.action_dim < 0 or args.state_dim < 0 or args.action_horizon < 0 or args.stride <= 0:
        raise ValueError("Dimensions and horizon cannot be negative, and stride must be positive.")

    dataset = args.dataset.resolve()
    out_dir = args.out_dir.resolve()
    episode_path = find_episode_parquet(dataset, args.episode)
    print(f"[INFO] dataset: {dataset}")
    print(f"[INFO] episode parquet: {episode_path}")

    df = pd.read_parquet(episode_path)
    if args.max_frames > 0:
        df = df.iloc[: args.max_frames].reset_index(drop=True)
    if len(df) == 0:
        raise ValueError("The selected episode contains no frames.")

    show_columns(df)
    if args.print_columns_only:
        return
    if not args.state_key or not args.image_mappings:
        parser.error("--state-key and at least one --image mapping are required for inference.")

    state_col = args.state_col or pick_col(df, ["observation.state", "observation/state", "state"])
    action_col = args.action_col or pick_col(df, ["action", "actions", "action_chunk"])
    prompt_col = args.prompt_col or pick_col(
        df,
        ["prompt", "task", "instruction", "language_instruction", "subtask", "task_index"],
        required=False,
    )
    frame_index_col = args.frame_index_col or pick_col(
        df,
        ["frame_index", "frame_idx", "index"],
        required=False,
    )
    action_dim = args.action_dim or infer_action_dim(df.iloc[0][action_col])
    state_dim = args.state_dim or None

    image_sources = {}
    video_paths = {}
    for observation_path, feature in args.image_mappings:
        if observation_path in image_sources:
            raise ValueError(f"Duplicate image observation path: {observation_path}")
        image_column = pick_col(df, image_feature_candidates(feature), required=False)
        if image_column is not None:
            image_sources[observation_path] = ("column", image_column)
        else:
            video_paths[observation_path] = find_video(
                dataset,
                args.episode,
                image_video_candidates(feature),
            )
            image_sources[observation_path] = ("video", observation_path)

    print("[INFO] resolved schema:")
    print(f"  state: {state_col} -> {args.state_key} (dim={state_dim or 'all'})")
    print(f"  action: {action_col} (dim={action_dim})")
    print(f"  prompt: {prompt_col or '<command line/default empty>'} -> {args.prompt_key}")
    for observation_path, (source_type, source) in image_sources.items():
        print(f"  image: {source_type}:{source} -> {observation_path}")

    video_readers = VideoReaders(video_paths, args.image_layout) if video_paths else None
    client = websocket_client_policy.WebsocketClientPolicy(host=args.host, port=args.port)
    print(f"[INFO] connected to policy server: {args.host}:{args.port}")

    gt = get_gt_action_timeline(df, action_col, action_dim)
    pred = np.full_like(gt, np.nan, dtype=np.float32)
    task_prompts = load_task_prompts(dataset)
    tag = f"{args.tag}_ep{args.episode:06d}"
    total_frames = len(df)
    starts = list(range(0, total_frames, args.stride))
    horizon_label = args.action_horizon or "server chunk"
    print(f"[INFO] frames={total_frames}, calls={len(starts)}, stride={args.stride}, horizon={horizon_label}")

    try:
        for call_index, start in enumerate(starts):
            row = df.iloc[start]
            frame_index = int(row[frame_index_col]) if frame_index_col is not None else start
            observation = {}
            for observation_path, (source_type, source) in image_sources.items():
                if source_type == "column":
                    image = load_image_from_value(row[source], dataset, args.image_layout)
                else:
                    if video_readers is None:
                        raise RuntimeError("Video reader was not initialized.")
                    image = video_readers.get_image(source, frame_index)
                set_observation_value(observation, observation_path, image)

            set_observation_value(
                observation,
                args.state_key,
                load_vec(row[state_col], dim=state_dim, dtype=np.dtype(args.state_dtype)),
            )
            set_observation_value(
                observation,
                args.prompt_key,
                get_prompt(df, start, prompt_col, args.prompt, task_prompts),
            )

            response = client.infer(observation)
            chunk = np.asarray(get_mapping_value(response, args.policy_action_key), dtype=np.float32)
            if chunk.ndim == 1:
                chunk = chunk[None, :]
            if chunk.ndim != 2 or chunk.shape[1] != action_dim:
                raise RuntimeError(
                    f"Policy returned actions with shape {chunk.shape}; expected [horizon, {action_dim}]."
                )

            horizon = min(len(chunk), total_frames - start)
            if args.action_horizon > 0:
                horizon = min(horizon, args.action_horizon)
            pred[start : start + horizon] = chunk[:horizon]
            save_partial(out_dir, tag, gt, pred)

            gt_chunk = get_gt_chunk(df, action_col, start, horizon, action_dim)
            difference = chunk[:horizon] - gt_chunk
            print(
                f"[{call_index + 1:04d}/{len(starts):04d}] "
                f"frame={start:06d} video_frame={frame_index:06d} H={horizon} "
                f"MAE={np.mean(np.abs(difference)):.5f} "
                f"RMSE={np.sqrt(np.mean(difference * difference)):.5f} "
                f"MAX={np.max(np.abs(difference)):.5f}"
            )
    finally:
        if video_readers is not None:
            video_readers.close()

    plot_all_dims(gt, pred, out_dir, tag)


if __name__ == "__main__":
    main()
