"""Fast exact normalization statistics from LeRobot parquet files.

This version does NOT use OpenPI DataLoader.
It directly reads parquet files and only loads state/actions columns.

It computes exact:
    mean / std / q01 / q99

Output format is compatible with openpi.shared.normalize.save.
"""

from __future__ import annotations

import gc
import os
from pathlib import Path

import numpy as np
import pandas as pd
import tqdm
import tyro

import openpi.shared.normalize as normalize
import openpi.training.config as _config

# Common LeRobot spellings for the two fields used by OpenPI normalization.
COLUMN_CANDIDATES = {
    "state": [
        "state",
        "observation.state",
    ],
    "actions": [
        "actions",
        "action",
    ],
}


def _as_repo_id_list(repo_id) -> list[str]:
    """Normalize repo_id to a list[str]."""
    if isinstance(repo_id, (list, tuple)):
        if len(repo_id) == 0:
            raise ValueError("repo_id is an empty list.")

        repo_ids = []
        for r in repo_id:
            if not isinstance(r, str):
                raise TypeError(f"Each repo_id must be str, got {type(r)}: {r}")
            repo_ids.append(r)

        return repo_ids

    if not isinstance(repo_id, str):
        raise TypeError(f"repo_id must be str or list[str], got {type(repo_id)}: {repo_id}")

    return [repo_id]


def _find_dataset_roots(repo_id, dataset_root: str | None = None) -> list[Path]:
    """Find one or multiple local LeRobot dataset roots."""

    repo_ids = _as_repo_id_list(repo_id)

    # Accept a comma-separated path list or one common parent directory.
    if dataset_root is not None and len(repo_ids) > 1:
        root_text = str(dataset_root)

        if "," in root_text:
            root_paths = [Path(p.strip()).expanduser() for p in root_text.split(",") if p.strip()]
            if len(root_paths) != len(repo_ids):
                raise ValueError(
                    f"Got {len(root_paths)} dataset_root paths but {len(repo_ids)} repo_ids. "
                    "For multi repo_id, pass --dataset_root='path1,path2,path3' or leave it None."
                )

            for p in root_paths:
                if not p.exists():
                    raise FileNotFoundError(f"dataset_root does not exist: {p}")

            return root_paths

        # Resolve every repository below the common root.
        base = Path(root_text).expanduser()
        if not base.exists():
            raise FileNotFoundError(f"dataset_root does not exist: {base}")

        roots = []
        for rid in repo_ids:
            candidates = [
                base / rid,
                base / rid.rsplit("/", maxsplit=1)[-1],
            ]
            for c in candidates:
                if c.exists():
                    roots.append(c)
                    break
            else:
                msg = f"[ERROR] Cannot find dataset under dataset_root={base} for repo_id={rid}\n"
                msg += "Tried:\n"
                for c in candidates:
                    msg += f"  - {c}\n"
                raise FileNotFoundError(msg)

        return roots

    return [_find_dataset_root(rid, dataset_root) for rid in repo_ids]


def _find_dataset_root(repo_id: str, dataset_root: str | None = None) -> Path:
    """Find local LeRobot dataset root."""

    if dataset_root is not None:
        root = Path(dataset_root).expanduser()
        if not root.exists():
            raise FileNotFoundError(f"dataset_root does not exist: {root}")
        return root

    candidates = []

    # Standard LeRobot cache path.
    candidates.append(Path.home() / ".cache" / "huggingface" / "lerobot" / repo_id)

    # Local links sometimes keep only the final component of a namespaced repo ID.
    candidates.append(Path.home() / ".cache" / "huggingface" / "lerobot" / repo_id.rsplit("/", maxsplit=1)[-1])

    # Environment-specific cache roots.
    for env_name in ["LEROBOT_HOME", "HF_LEROBOT_HOME", "HF_HOME"]:
        env_value = os.environ.get(env_name)
        if env_value:
            env_path = Path(env_value).expanduser()
            candidates.append(env_path / "lerobot" / repo_id)
            candidates.append(env_path / "lerobot" / repo_id.rsplit("/", maxsplit=1)[-1])
            candidates.append(env_path / repo_id)
            candidates.append(env_path / repo_id.rsplit("/", maxsplit=1)[-1])

    for c in candidates:
        if c.exists():
            return c

    msg = "[ERROR] Cannot find dataset root automatically.\n"
    msg += f"repo_id = {repo_id}\n"
    msg += "Tried:\n"
    for c in candidates:
        msg += f"  - {c}\n"
    msg += "\nPlease pass --dataset_root=/path/to/your/lerobot_dataset"
    raise FileNotFoundError(msg)


def _find_parquet_paths(dataset_root: Path) -> list[Path]:
    """Find all episode parquet files."""

    # Standard LeRobot layout.
    paths = sorted((dataset_root / "data").glob("**/*.parquet"))

    # Fall back to a recursive scan for older layouts.
    if not paths:
        paths = sorted(dataset_root.glob("**/*.parquet"))

    if not paths:
        raise FileNotFoundError(f"No parquet files found under: {dataset_root}")

    return paths


def _resolve_column_names(parquet_paths: list[Path]) -> dict[str, str]:
    """Resolve actual parquet column names for state/actions."""

    # Inspect the first readable parquet file.
    all_columns = None
    for pp in parquet_paths[:20]:
        try:
            df_head = pd.read_parquet(pp)
            all_columns = set(df_head.columns)
            del df_head
            break
        except Exception:
            continue

    if all_columns is None:
        raise RuntimeError("Failed to read parquet columns from first 20 parquet files.")

    resolved = {}

    for out_key, candidates in COLUMN_CANDIDATES.items():
        for c in candidates:
            if c in all_columns:
                resolved[out_key] = c
                break

    missing = set(COLUMN_CANDIDATES) - set(resolved)
    if missing:
        raise ValueError(
            f"Cannot find required stats columns {sorted(missing)}. "
            f"Available columns example: {sorted(all_columns)}"
        )

    print("[INFO] Resolved parquet columns:")
    for k, v in resolved.items():
        print(f"  {k} <- {v}")

    return resolved


def _read_vector_column(df: pd.DataFrame, col: str, key: str) -> np.ndarray:
    """Read vector column and flatten to [N, D]."""

    values = df[col].to_numpy()

    # Vector cells are commonly lists or NumPy arrays.
    try:
        arr = np.stack(values)
    except Exception:
        arr = np.asarray(values.tolist())

    if arr.size == 0:
        raise ValueError(f"Empty array for key={key}, col={col}")

    if arr.ndim == 0:
        arr = arr.reshape(1, 1)
    elif arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    else:
        # [T, D] or [B, H, D] -> [-1, D]
        arr = arr.reshape(-1, arr.shape[-1])

    if not np.issubdtype(arr.dtype, np.number):
        raise TypeError(f"Column {col} for key={key} must be numeric, got dtype={arr.dtype}")

    return arr.astype(np.float32, copy=False)


def _compute_exact_stats(
    parquet_paths: list[Path],
    resolved_columns: dict[str, str],
    max_frames: int | None = None,
) -> dict:
    """Collect all state/actions and compute exact stats."""

    all_data: dict[str, list[np.ndarray]] = {k: [] for k in resolved_columns}
    counts: dict[str, int] = dict.fromkeys(resolved_columns, 0)

    for pp in tqdm.tqdm(parquet_paths, desc="Reading parquet state/actions"):
        # Do not load image, video, or text columns.
        read_cols = list(resolved_columns.values())

        try:
            df = pd.read_parquet(pp, columns=read_cols)
        except Exception as e:
            print(f"[WARN] Failed to read {pp}: {e!r}")
            continue

        for key, col in resolved_columns.items():
            if col not in df.columns:
                continue

            arr = _read_vector_column(df, col, key)

            if max_frames is not None:
                remain = max_frames - counts[key]
                if remain <= 0:
                    continue
                arr = arr[:remain]

            all_data[key].append(arr)
            counts[key] += arr.shape[0]

        del df

        if max_frames is not None and all(counts[k] >= max_frames for k in resolved_columns):
            print(f"[INFO] Reached max_frames={max_frames}, stop reading.")
            break

    norm_stats = {}
    for key, chunks in all_data.items():
        if not chunks:
            raise ValueError(f"No readable data found for required key={key}.")

        dimensions = {chunk.shape[-1] for chunk in chunks}
        if len(dimensions) != 1:
            raise ValueError(
                f"Cannot combine {key} arrays with dimensions {sorted(dimensions)}. "
                "All datasets in one multitask config must share the same state/action schema."
            )

        print(f"[INFO] Concatenating {key}: chunks={len(chunks)}, frames={counts[key]}")
        data = np.concatenate(chunks, axis=0).astype(np.float32, copy=False)

        print(f"[INFO] {key}: shape={data.shape}, dtype={data.dtype}, memory={data.nbytes / 1024 / 1024 / 1024:.3f} GB")

        mean = np.mean(data, axis=0)
        std = np.std(data, axis=0)

        print(f"[INFO] Computing exact q01/q99 for {key}")
        q01 = np.quantile(data, 0.01, axis=0)
        q99 = np.quantile(data, 0.99, axis=0)

        norm_stats[key] = normalize.NormStats(
            mean=mean,
            std=std,
            q01=q01,
            q99=q99,
        )

        del data
        gc.collect()

    return norm_stats


def main(
    config_name: str,
    max_frames: int | None = None,
    dataset_root: str | None = None,
    overwrite: bool = False,  # noqa: FBT001, FBT002
):
    config = _config.get_config(config_name)
    data_config = config.data.create(config.assets_dirs, config.model)

    if data_config.repo_id is None:
        raise ValueError("data_config.repo_id is None")
    if max_frames is not None and max_frames <= 0:
        raise ValueError("max_frames must be positive when provided.")

    assets_config = config.data.assets

    # Respect an assets directory override from the selected data config.
    if assets_config.assets_dir is not None:
        base_assets_dir = Path(assets_config.assets_dir)
    else:
        base_assets_dir = Path(config.assets_dirs)

    asset_id = data_config.asset_id
    if asset_id is None or not str(asset_id).strip():
        raise ValueError("The data config must resolve an asset_id for normalization statistics.")
    output_path = base_assets_dir / str(asset_id)
    stats_file = output_path / "norm_stats.json"

    if stats_file.exists() and not overwrite:
        print(f"norm_stats.json already exists at {stats_file}")
        print("[HINT] Use --overwrite=True if you want to recompute.")
        return

    repo_ids = _as_repo_id_list(data_config.repo_id)
    dataset_root_paths = _find_dataset_roots(data_config.repo_id, dataset_root)

    all_parquet_paths = []
    for single_repo_id, dataset_root_path in zip(repo_ids, dataset_root_paths, strict=True):
        parquet_paths_i = _find_parquet_paths(dataset_root_path)
        all_parquet_paths.extend(parquet_paths_i)

        print(
            f"[INFO] Found repo_id={single_repo_id}, "
            f"dataset_root={dataset_root_path}, "
            f"num_parquet={len(parquet_paths_i)}"
        )

    parquet_paths = all_parquet_paths
    resolved_columns = _resolve_column_names(parquet_paths)

    print("============================================================")
    print("[INFO] Fast exact norm stats from parquet")
    print(f"[INFO] config_name   = {config_name}")
    print(f"[INFO] repo_id       = {data_config.repo_id}")
    print("[INFO] dataset_roots =")
    for single_repo_id, dataset_root_path in zip(repo_ids, dataset_root_paths, strict=True):
        print(f"  - {single_repo_id}: {dataset_root_path}")
    print(f"[INFO] num parquet   = {len(parquet_paths)}")
    print(f"[INFO] output_path   = {output_path}")
    print(f"[INFO] max_frames    = {max_frames}")
    print("============================================================")

    norm_stats = _compute_exact_stats(
        parquet_paths=parquet_paths,
        resolved_columns=resolved_columns,
        max_frames=max_frames,
    )

    print(f"[INFO] Writing stats to: {output_path}")
    normalize.save(output_path, norm_stats)
    print("[INFO] Done.")


if __name__ == "__main__":
    tyro.cli(main)
