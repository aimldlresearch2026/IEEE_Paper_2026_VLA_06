#!/usr/bin/env python3
"""Executable offline baselines for recurring VLA future-work themes.

This suite deliberately avoids claiming that a foundation VLA was trained. It
implements dataset-grounded components and evaluates them on locally available
records: quality/integrity auditing, robust action safety scores, adaptive
chunking, temporal semantic memory, phase rewards, cross-embodiment splits,
and simple future-action prediction baselines.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
import statistics
import struct
import sys
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import google_crc32c
import h5py
import numpy as np
import pyarrow.parquet as pq


DEFAULT_VLA_ROOT = Path(r"C:\Users\Dr S Alex David\Documents\Codex\VLA")
TOKEN_GROUPS = {
    "approach": ("approach", "reach", "move toward", "position"),
    "grasp": ("grasp", "pick", "grab", "hold"),
    "transport": ("lift", "move", "carry", "transfer", "raise"),
    "release": ("place", "release", "drop", "lower", "put"),
    "manipulate": ("push", "pull", "rotate", "open", "close", "arrange"),
    "recover": ("retry", "recover", "correct", "reposition"),
}
RISK_WORDS = ("collision", "drop", "slip", "fail", "unsafe", "force", "jerk", "blocked")


def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(json_ready(payload), indent=2, ensure_ascii=False), encoding="utf-8")


def percentile(values: Iterable[float], q: float) -> float | None:
    data = np.asarray(list(values), dtype=np.float64)
    if not data.size:
        return None
    return float(np.percentile(data, q))


def semantic_tokens(text: str) -> list[str]:
    lower = text.lower()
    return [name for name, phrases in TOKEN_GROUPS.items() if any(p in lower for p in phrases)] or ["other"]


def parse_seconds(value: str) -> tuple[float | None, float | None]:
    nums = re.findall(r"(?:(\d+):)?(\d+(?:\.\d+)?)", value or "")
    seconds = [int(m or 0) * 60 + float(s) for m, s in nums]
    if len(seconds) >= 2:
        return seconds[0], seconds[1]
    return (seconds[0], seconds[0]) if seconds else (None, None)


def robust_action_metrics(actions: np.ndarray) -> dict[str, Any]:
    actions = np.asarray(actions, dtype=np.float64)
    if actions.ndim == 1:
        actions = actions[:, None]
    if actions.ndim != 2 or len(actions) == 0:
        return {"steps": 0, "dimensions": 0}
    delta = np.diff(actions, axis=0)
    jerk = np.diff(delta, axis=0)
    velocity = np.linalg.norm(delta, axis=1) if len(delta) else np.array([])
    jerk_norm = np.linalg.norm(jerk, axis=1) if len(jerk) else np.array([])
    med = np.median(actions, axis=0)
    mad = np.median(np.abs(actions - med), axis=0)
    robust_z = np.abs(actions - med) / (1.4826 * mad + 1e-6)
    anomaly = np.max(robust_z, axis=1)
    p95_velocity = percentile(velocity, 95) or 0.0
    high_change = float(np.mean(velocity > p95_velocity)) if velocity.size else 0.0
    adaptive_chunks = np.where(
        np.pad(velocity, (1, 0), constant_values=0) > p95_velocity,
        2,
        np.where(np.pad(velocity, (1, 0), constant_values=0) > (percentile(velocity, 50) or 0), 4, 8),
    )
    return {
        "steps": int(actions.shape[0]),
        "dimensions": int(actions.shape[1]),
        "action_abs_mean": float(np.mean(np.abs(actions))),
        "velocity_mean": float(np.mean(velocity)) if velocity.size else 0.0,
        "velocity_p95": p95_velocity,
        "jerk_mean": float(np.mean(jerk_norm)) if jerk_norm.size else 0.0,
        "robust_anomaly_rate_z_gt_6": float(np.mean(anomaly > 6.0)),
        "high_change_rate": high_change,
        "adaptive_chunk_mean": float(np.mean(adaptive_chunks)),
        "fixed8_decisions": int(math.ceil(len(actions) / 8)),
        "adaptive_estimated_decisions": int(math.ceil(float(np.sum(1.0 / adaptive_chunks)))),
        "persistence_next_action_mse": float(np.mean(delta**2)) if delta.size else 0.0,
    }


def merge_metric_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"evaluated_trajectories": 0}
    numeric = defaultdict(list)
    for row in rows:
        for key, value in row.items():
            if isinstance(value, (int, float)):
                numeric[key].append(float(value))
    result = {"evaluated_trajectories": len(rows)}
    for key, values in numeric.items():
        result[f"mean_{key}"] = statistics.fmean(values)
    result["total_steps"] = int(sum(r.get("steps", 0) for r in rows))
    result["total_fixed8_decisions"] = int(sum(r.get("fixed8_decisions", 0) for r in rows))
    result["total_adaptive_estimated_decisions"] = int(sum(r.get("adaptive_estimated_decisions", 0) for r in rows))
    return result


def audit_bridge(folder: Path, results: Path, max_records: int) -> dict[str, Any]:
    files = sorted(folder.rglob("caption.json"))[:max_records]
    memories, chunk_rows = [], []
    invalid = 0
    durations, action_counts, missing = [], [], Counter()
    phase_counts, risk_count = Counter(), 0
    caption_hashes = Counter()
    for path in files:
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            invalid += 1
            continue
        for field in ("temporal_caption", "actions", "segments", "duration", "fps"):
            if not obj.get(field):
                missing[field] += 1
        text = str(obj.get("temporal_caption", ""))
        caption_hashes[hashlib.sha256(text.encode()).hexdigest()] += 1
        duration_nums = re.findall(r"\d+(?:\.\d+)?", str(obj.get("duration", "")))
        duration = float(duration_nums[0]) if duration_nums else None
        if duration is not None:
            durations.append(duration)
        actions = obj.get("actions") or []
        action_counts.append(len(actions))
        for idx, action in enumerate(actions):
            desc = str(action.get("description", ""))
            tokens = semantic_tokens(desc)
            phase_counts.update(tokens)
            start, end = parse_seconds(str(action.get("time", "")))
            risk = any(word in desc.lower() for word in RISK_WORDS)
            risk_count += int(risk)
            chunk = 2 if risk or "recover" in tokens else (4 if len(tokens) > 1 else 8)
            reward = (idx + 1) / max(1, len(actions))
            item = {
                "episode": path.parent.name,
                "action_index": idx,
                "start_s": start,
                "end_s": end,
                "description": desc,
                "semantic_action_tokens": tokens,
                "risk_flag": risk,
                "adaptive_chunk": chunk,
                "dense_phase_progress_reward": reward,
            }
            memories.append(item)
            chunk_rows.append({k: item[k] for k in ("episode", "action_index", "adaptive_chunk", "risk_flag", "dense_phase_progress_reward")})
    with (results / "bridge_temporal_memory.jsonl").open("w", encoding="utf-8") as out:
        for item in memories:
            out.write(json.dumps(item, ensure_ascii=False) + "\n")
    with (results / "bridge_adaptive_chunks_and_rewards.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(chunk_rows[0]) if chunk_rows else ["episode"])
        writer.writeheader()
        writer.writerows(chunk_rows)
    unique = len(caption_hashes)
    return {
        "records_discovered": len(list(folder.rglob("caption.json"))),
        "records_evaluated": len(files),
        "invalid_json": invalid,
        "memory_items": len(memories),
        "mean_episode_duration_s": statistics.fmean(durations) if durations else None,
        "mean_actions_per_caption": statistics.fmean(action_counts) if action_counts else None,
        "semantic_phase_counts": dict(phase_counts),
        "risk_phrase_count": risk_count,
        "duplicate_caption_rate": 1 - unique / max(1, sum(caption_hashes.values())),
        "missing_field_counts": dict(missing),
        "implemented": ["temporal semantic memory", "semantic action tokens", "adaptive chunking", "phase-progress rewards", "text risk flags"],
    }


def audit_calvin(folder: Path, max_records: int) -> dict[str, Any]:
    archives = list(folder.glob("*.zip"))
    if not archives:
        return {"status": "not_available"}
    archive = archives[0]
    action_frames, failures, key_counts = [], 0, Counter()
    with zipfile.ZipFile(archive) as zf:
        npz_names = sorted(x.filename for x in zf.infolist() if x.filename.endswith(".npz"))
        selected = npz_names[:max_records]
        for name in selected:
            try:
                with np.load(io.BytesIO(zf.read(name)), allow_pickle=False) as data:
                    key_counts.update(data.files)
                    key = "rel_actions" if "rel_actions" in data else "actions" if "actions" in data else None
                    if key:
                        action_frames.append(np.asarray(data[key]).reshape(-1))
            except Exception:
                failures += 1
    compatible = [x for x in action_frames if x.shape == action_frames[0].shape] if action_frames else []
    stream_metrics = robust_action_metrics(np.vstack(compatible)) if compatible else {"steps": 0, "dimensions": 0}
    result = {"contiguous_action_stream_metrics": stream_metrics}
    result.update({
        "status": "complete_zip" if archive.stat().st_size == 1_299_150_917 else "unexpected_zip_size",
        "archive_bytes": archive.stat().st_size,
        "npz_records_in_archive": len(npz_names),
        "sampled_action_frames": len(selected),
        "usable_action_frames": len(compatible),
        "read_failures": failures,
        "common_npz_keys": dict(key_counts.most_common(20)),
        "implemented": ["robust action safety shield", "adaptive action chunking", "action smoothness", "future-action persistence baseline"],
    })
    return result


def iter_h5_episodes(group: h5py.Group):
    for name, node in group.items():
        if isinstance(node, h5py.Group):
            if "actions" in node and isinstance(node["actions"], h5py.Dataset):
                yield name, node
            else:
                yield from iter_h5_episodes(node)


def audit_robomimic(folder: Path, max_records: int) -> dict[str, Any]:
    rows, files_report, failures = [], [], 0
    action_sum = action_sq_sum = None
    action_n = 0
    for path in sorted(folder.rglob("*.hdf5")):
        file_count = 0
        try:
            with h5py.File(path, "r") as h5:
                for episode, group in iter_h5_episodes(h5):
                    if len(rows) >= max_records:
                        break
                    actions = np.asarray(group["actions"])
                    metrics = robust_action_metrics(actions)
                    metrics.update({"file": path.name, "episode": episode})
                    rows.append(metrics)
                    file_count += 1
                    flat = actions.reshape(-1, actions.shape[-1]).astype(np.float64)
                    current_sum, current_sq = flat.sum(0), np.square(flat).sum(0)
                    action_sum = current_sum if action_sum is None else action_sum + current_sum
                    action_sq_sum = current_sq if action_sq_sum is None else action_sq_sum + current_sq
                    action_n += len(flat)
            files_report.append({"file": path.name, "bytes": path.stat().st_size, "episodes_sampled": file_count, "readable": True})
        except Exception as exc:
            failures += 1
            files_report.append({"file": path.name, "bytes": path.stat().st_size, "readable": False, "error": str(exc)})
    normalization = None
    if action_n and action_sum is not None:
        mean = action_sum / action_n
        variance = np.maximum(action_sq_sum / action_n - mean**2, 0)
        normalization = {"count": action_n, "mean": mean, "std": np.sqrt(variance), "method": "per-action-dimension z-score"}
    result = merge_metric_rows(rows)
    result.update({
        "hdf5_files": files_report,
        "read_failures": failures,
        "cross_file_action_normalization": normalization,
        "implemented": ["trajectory safety/anomaly shield", "adaptive chunking", "cross-dataset action normalization", "future-action persistence baseline"],
    })
    return result


def audit_navitrace(folder: Path, results: Path) -> dict[str, Any]:
    rows = []
    failures = []
    columns = ["sample_id", "task", "embodiments", "category", "context", "metadata"]
    for path in sorted(folder.rglob("*.parquet")):
        try:
            rows.extend(pq.read_table(path, columns=columns).to_pylist())
        except Exception as exc:
            failures.append({"file": path.name, "error": str(exc)})
    embodiments, tasks, categories, conditions, splits = Counter(), Counter(), Counter(), Counter(), Counter()
    missing_context = 0
    split_rows = []
    for row in rows:
        embs = row.get("embodiments") or []
        embodiments.update(embs)
        tasks.update([str(row.get("task") or "missing")])
        categories.update(row.get("category") or [])
        meta = row.get("metadata") or {}
        for field in ("weather_conditions", "lighting_conditions", "urban_rural", "country"):
            conditions[f"{field}:{meta.get(field) or 'missing'}"] += 1
        missing_context += int(not row.get("context"))
        sid = str(row.get("sample_id") or "")
        split = "test" if int(hashlib.sha256(sid.encode()).hexdigest()[:8], 16) % 5 == 0 else "train"
        splits[split] += 1
        split_rows.append({"sample_id": sid, "split": split, "embodiments": "|".join(embs), "task": row.get("task")})
    split_path = results / "navitrace_generalization_split.csv"
    with split_path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=["sample_id", "split", "embodiments", "task"])
        writer.writeheader()
        writer.writerows(split_rows)
    return {
        "records": len(rows),
        "parquet_files_read": len(list(folder.rglob("*.parquet"))) - len(failures),
        "read_failures": failures,
        "embodiment_distribution": dict(embodiments),
        "task_distribution": dict(tasks),
        "category_distribution": dict(categories),
        "condition_distribution": dict(conditions),
        "missing_context_rate": missing_context / max(1, len(rows)),
        "deterministic_split": dict(splits),
        "implemented": ["cross-embodiment audit", "environment-condition audit", "deterministic generalization split", "missing-context check"],
    }


def masked_crc32c(data: bytes) -> int:
    crc = int(google_crc32c.value(data))
    return (((crc >> 15) | (crc << 17)) + 0xA282EAD8) & 0xFFFFFFFF


def audit_tfrecord(path: Path, verify_limit: int = 10) -> dict[str, Any]:
    records = verified = 0
    structural_error = None
    with path.open("rb") as stream:
        while True:
            header = stream.read(12)
            if not header:
                break
            if len(header) != 12:
                structural_error = "truncated_header"
                break
            length = struct.unpack("<Q", header[:8])[0]
            length_crc = struct.unpack("<I", header[8:])[0]
            if records < verify_limit and masked_crc32c(header[:8]) != length_crc:
                structural_error = "length_crc_mismatch"
                break
            payload = stream.read(length)
            footer = stream.read(4)
            if len(payload) != length or len(footer) != 4:
                structural_error = "truncated_record"
                break
            if records < verify_limit:
                data_crc = struct.unpack("<I", footer)[0]
                if masked_crc32c(payload) != data_crc:
                    structural_error = "data_crc_mismatch"
                    break
                verified += 1
            records += 1
    return {"file": path.name, "bytes": path.stat().st_size, "records": records, "crc_verified_records": verified, "structural_error": structural_error}


def audit_droid(folder: Path, manifest_path: Path) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else []
    expected = {Path(x["name"]).name: int(x["size"]) for x in manifest if "tfrecord" in x["name"]}
    local = sorted(p for p in folder.rglob("*.tfrecord-*") if not p.name.endswith(".part"))
    reports = [audit_tfrecord(path) for path in local]
    complete = sum(1 for p in local if expected.get(p.name) == p.stat().st_size)
    return {
        "expected_tfrecord_shards": len(expected),
        "complete_local_shards": complete,
        "audited_shards": len(reports),
        "records_observed": sum(x["records"] for x in reports),
        "crc_verified_records": sum(x["crc_verified_records"] for x in reports),
        "structural_errors": [x for x in reports if x["structural_error"]],
        "shards": reports,
        "implemented": ["stream integrity audit", "CRC verification", "download completeness tracking"],
    }


def inventory(downloads: Path) -> list[dict[str, Any]]:
    rows = []
    for folder in sorted(p for p in downloads.iterdir() if p.is_dir()):
        files = [p for p in folder.rglob("*") if p.is_file()]
        stable = [p for p in files if not p.name.endswith(".part") and ".cache" not in p.parts]
        rows.append({
            "dataset": folder.name,
            "all_files": len(files),
            "stable_data_files": len(stable),
            "bytes_on_disk": sum(p.stat().st_size for p in files),
            "stable_data_bytes": sum(p.stat().st_size for p in stable),
            "partial_files": sum(p.name.endswith(".part") for p in files),
        })
    return rows


def write_summary(results: Path, outputs: dict[str, Any], elapsed: float) -> None:
    inv = outputs["inventory"]
    total_bytes = sum(x["bytes_on_disk"] for x in inv)
    lines = [
        "# VLA Future-Enhancement Prototype Results",
        "",
        "This is an offline, dataset-grounded prototype. It does not claim foundation-model training or physical-robot validation.",
        "",
        f"- Execution time: {elapsed:.1f} seconds",
        f"- Datasets inspected: {len(inv)}",
        f"- Bytes visible during run: {total_bytes:,}",
        f"- Bridge temporal-memory items: {outputs['bridge'].get('memory_items', 0):,}",
        f"- CALVIN contiguous action frames evaluated: {outputs['calvin'].get('usable_action_frames', 0):,}",
        f"- robomimic trajectories evaluated: {outputs['robomimic'].get('evaluated_trajectories', 0):,}",
        f"- NaviTrace records evaluated: {outputs['navitrace'].get('records', 0):,}",
        f"- DROID complete shards audited: {outputs['droid'].get('complete_local_shards', 0)}/{outputs['droid'].get('expected_tfrecord_shards', 0)}",
        "",
        "## Implemented enhancement components",
        "",
        "1. Robust action anomaly scoring as a safety-shield signal.",
        "2. Change-aware adaptive action chunks (2/4/8 steps) with an inference-decision estimate.",
        "3. Temporal semantic memory generated from action descriptions.",
        "4. Semantic action tokens and dense phase-progress rewards.",
        "5. Cross-file action normalization for embodiment/dataset adaptation.",
        "6. One-step persistence prediction error as a transparent world-model baseline.",
        "7. Cross-embodiment and environmental-condition auditing with deterministic splits.",
        "8. Native-format integrity and completeness checks for ZIP, HDF5, Parquet, JSON, and TFRecord.",
        "",
        "## Not implemented by this offline suite",
        "",
        "Physical safety validation, adversarial robot experiments, large-model training, closed-loop control, tactile/force hardware, clinical validation, multi-agent vehicle communication, and accelerator co-design require additional checkpoints, simulators, or hardware.",
    ]
    (results / "EXECUTIVE_SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vla-root", type=Path, default=DEFAULT_VLA_ROOT)
    parser.add_argument("--max-bridge", type=int, default=10_000)
    parser.add_argument("--max-calvin", type=int, default=300)
    parser.add_argument("--max-robomimic", type=int, default=300)
    parser.add_argument("--results-dir", type=Path, default=None, help="Optional isolated output directory")
    args = parser.parse_args()
    started = time.time()
    root = args.vla_root.resolve()
    downloads = root / "Datasets" / "04_downloads"
    results = (args.results_dir or (root / "Future_Enhancement_Implementation" / "results")).resolve()
    results.mkdir(parents=True, exist_ok=True)
    outputs = {
        "run_metadata": {"schema_version": 2, "started_unix": started, "python": sys.version, "vla_root": str(root)},
        "inventory": inventory(downloads),
        "bridge": audit_bridge(downloads / "BridgeData2_Subset", results, args.max_bridge),
        "calvin": audit_calvin(downloads / "CALVIN_debug", args.max_calvin),
        "robomimic": audit_robomimic(downloads / "robomimic", args.max_robomimic),
        "navitrace": audit_navitrace(downloads / "NaviTrace", results),
        "droid": audit_droid(downloads / "DROID_100", root / "Datasets" / "01_manifests" / "droid_100_gcs_manifest.json"),
    }
    outputs["run_metadata"]["elapsed_seconds"] = time.time() - started
    write_json(results / "enhancement_metrics.json", outputs)
    with (results / "dataset_inventory.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(outputs["inventory"][0]) if outputs["inventory"] else ["dataset"])
        writer.writeheader()
        writer.writerows(outputs["inventory"])
    write_summary(results, outputs, outputs["run_metadata"]["elapsed_seconds"])
    print(json.dumps({
        "status": "completed",
        "elapsed_seconds": round(outputs["run_metadata"]["elapsed_seconds"], 2),
        "results": str(results),
        "bridge_memory_items": outputs["bridge"].get("memory_items"),
        "calvin_action_frames": outputs["calvin"].get("usable_action_frames"),
        "robomimic_trajectories": outputs["robomimic"].get("evaluated_trajectories"),
        "navitrace_records": outputs["navitrace"].get("records"),
        "droid_complete_shards": outputs["droid"].get("complete_local_shards"),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
