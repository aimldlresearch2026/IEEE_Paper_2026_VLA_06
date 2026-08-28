import ast
import csv
import json
import struct
import tempfile
import unittest
import zipfile
from pathlib import Path

import h5py
import numpy as np
import pyarrow.parquet as pq

from run_enhancement_suite import (
    audit_tfrecord,
    masked_crc32c,
    merge_metric_rows,
    parse_seconds,
    robust_action_metrics,
    semantic_tokens,
)


VLA_ROOT = Path(r"C:\Users\Dr S Alex David\Documents\Codex\VLA")
PROJECT = VLA_ROOT / "Future_Enhancement_Implementation"
RESULTS = PROJECT / "results"
DOWNLOADS = VLA_ROOT / "Datasets" / "04_downloads"


def make_tfrecord(path: Path, payloads: list[bytes]) -> None:
    with path.open("wb") as out:
        for payload in payloads:
            length = struct.pack("<Q", len(payload))
            out.write(length)
            out.write(struct.pack("<I", masked_crc32c(length)))
            out.write(payload)
            out.write(struct.pack("<I", masked_crc32c(payload)))


class UnitTests(unittest.TestCase):
    def test_semantic_action_tokens_multiple_phases(self):
        self.assertEqual(semantic_tokens("Approach, grasp, then lift the cup"), ["approach", "grasp", "transport"])

    def test_semantic_action_tokens_other(self):
        self.assertEqual(semantic_tokens("Observe the scene"), ["other"])

    def test_time_range_parser(self):
        self.assertEqual(parse_seconds("0:02-0:06"), (2.0, 6.0))

    def test_stationary_action_metrics(self):
        result = robust_action_metrics(np.zeros((16, 7)))
        self.assertEqual(result["steps"], 16)
        self.assertEqual(result["velocity_mean"], 0.0)
        self.assertEqual(result["robust_anomaly_rate_z_gt_6"], 0.0)

    def test_action_metrics_dimensions_and_decisions(self):
        result = robust_action_metrics(np.arange(70, dtype=float).reshape(10, 7))
        self.assertEqual(result["dimensions"], 7)
        self.assertGreaterEqual(result["adaptive_estimated_decisions"], 1)
        self.assertTrue(np.isfinite(result["persistence_next_action_mse"]))

    def test_empty_action_metrics(self):
        self.assertEqual(robust_action_metrics(np.empty((0, 7))), {"steps": 0, "dimensions": 0})

    def test_metric_merge(self):
        result = merge_metric_rows([{"steps": 2, "velocity": 1.0}, {"steps": 4, "velocity": 3.0}])
        self.assertEqual(result["evaluated_trajectories"], 2)
        self.assertEqual(result["mean_velocity"], 2.0)
        self.assertEqual(result["total_steps"], 6)

    def test_crc32c_is_stable_and_input_sensitive(self):
        self.assertEqual(masked_crc32c(b"123456789"), masked_crc32c(b"123456789"))
        self.assertNotEqual(masked_crc32c(b"123456789"), masked_crc32c(b"123456788"))

    def test_valid_tfrecord_fixture(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.tfrecord"
            make_tfrecord(path, [b"one", b"two", b"three"])
            report = audit_tfrecord(path)
            self.assertEqual(report["records"], 3)
            self.assertIsNone(report["structural_error"])

    def test_corrupt_tfrecord_fixture_is_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.tfrecord"
            make_tfrecord(path, [b"one"])
            raw = bytearray(path.read_bytes())
            raw[-1] ^= 0xFF
            path.write_bytes(raw)
            self.assertEqual(audit_tfrecord(path)["structural_error"], "data_crc_mismatch")


class RealDatasetAndArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.metrics = json.loads((RESULTS / "enhancement_metrics.json").read_text(encoding="utf-8"))

    def test_required_result_artifacts_exist_and_nonempty(self):
        names = [
            "enhancement_metrics.json", "dataset_inventory.csv", "bridge_temporal_memory.jsonl",
            "bridge_adaptive_chunks_and_rewards.csv", "navitrace_generalization_split.csv", "EXECUTIVE_SUMMARY.md",
        ]
        for name in names:
            path = RESULTS / name
            self.assertTrue(path.is_file(), name)
            self.assertGreater(path.stat().st_size, 0, name)

    def test_bridge_metrics_match_real_json_files(self):
        files = sorted((DOWNLOADS / "BridgeData2_Subset").rglob("caption.json"))
        actions = sum(len(json.loads(path.read_text(encoding="utf-8")).get("actions") or []) for path in files)
        self.assertEqual(self.metrics["bridge"]["records_discovered"], len(files))
        self.assertEqual(self.metrics["bridge"]["memory_items"], actions)

    def test_bridge_memory_has_no_untraceable_episode(self):
        source_episodes = {p.parent.name for p in (DOWNLOADS / "BridgeData2_Subset").rglob("caption.json")}
        entries = [json.loads(x) for x in (RESULTS / "bridge_temporal_memory.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertTrue(entries)
        self.assertTrue({x["episode"] for x in entries}.issubset(source_episodes))

    def test_bridge_chunks_and_rewards_are_in_contract(self):
        with (RESULTS / "bridge_adaptive_chunks_and_rewards.csv").open(newline="", encoding="utf-8") as src:
            rows = list(csv.DictReader(src))
        self.assertEqual(len(rows), self.metrics["bridge"]["memory_items"])
        self.assertTrue(all(int(x["adaptive_chunk"]) in {2, 4, 8} for x in rows))
        self.assertTrue(all(0 < float(x["dense_phase_progress_reward"]) <= 1 for x in rows))

    def test_calvin_archive_identity_and_all_members(self):
        archive = next((DOWNLOADS / "CALVIN_debug").glob("*.zip"))
        self.assertEqual(archive.stat().st_size, 1_299_150_917)
        with zipfile.ZipFile(archive) as zf:
            npz_count = sum(x.filename.endswith(".npz") for x in zf.infolist())
            self.assertEqual(npz_count, self.metrics["calvin"]["npz_records_in_archive"])
            self.assertIsNone(zf.testzip())

    def test_robomimic_hdf5_sources_are_readable(self):
        reports = self.metrics["robomimic"]["hdf5_files"]
        self.assertTrue(reports)
        self.assertTrue(all(x["readable"] for x in reports))
        for path in (DOWNLOADS / "robomimic").rglob("*.hdf5"):
            with h5py.File(path, "r") as h5:
                self.assertIn("data", h5)

    def test_robomimic_reported_trajectory_totals(self):
        self.assertEqual(self.metrics["robomimic"]["total_steps"], 42093)
        self.assertEqual(self.metrics["robomimic"]["evaluated_trajectories"], 300)

    def test_navitrace_rows_reconcile_with_parquet(self):
        total = sum(pq.ParquetFile(p).metadata.num_rows for p in (DOWNLOADS / "NaviTrace").rglob("*.parquet"))
        self.assertEqual(self.metrics["navitrace"]["records"], total)
        with (RESULTS / "navitrace_generalization_split.csv").open(newline="", encoding="utf-8") as src:
            self.assertEqual(sum(1 for _ in csv.DictReader(src)), total)

    def test_droid_complete_shards_match_manifest_sizes(self):
        manifest = json.loads((VLA_ROOT / "Datasets" / "01_manifests" / "droid_100_gcs_manifest.json").read_text())
        expected = {Path(x["name"]).name: int(x["size"]) for x in manifest if "tfrecord" in x["name"]}
        complete = sum(1 for p in (DOWNLOADS / "DROID_100").rglob("*.tfrecord-*") if expected.get(p.name) == p.stat().st_size)
        self.assertEqual(self.metrics["droid"]["complete_local_shards"], complete)
        self.assertFalse(self.metrics["droid"]["structural_errors"])

    def test_no_fake_data_generator_in_production_code(self):
        source = (PROJECT / "run_enhancement_suite.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        imported = {n.names[0].name for n in ast.walk(tree) if isinstance(n, ast.Import)}
        self.assertFalse(imported.intersection({"faker", "mimesis", "random"}))
        for forbidden in ("np.random", "numpy.random", "Faker(", "fake_dataset", "dummy_result"):
            self.assertNotIn(forbidden, source)

    def test_test_fixtures_do_not_enter_research_results(self):
        result_text = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in RESULTS.iterdir() if p.suffix in {".json", ".jsonl", ".csv", ".md"})
        self.assertNotIn("fixture.tfrecord", result_text)
        self.assertNotIn("synthetic unit-test fixture", result_text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
