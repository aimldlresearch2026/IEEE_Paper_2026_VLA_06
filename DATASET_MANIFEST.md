# Datasets used — 06_RL_Post_Training_Rewards_and_Credit_Assignment

Full raw dataset files live once, shared across all 10 papers, at:
`VLA/Datasets/04_downloads/<name>` — not duplicated per paper (CALVIN/robomimic/NaviTrace/DROID
are hundreds of MB to multiple GB each). This manifest states exactly what this paper used and
where to find it.

| Dataset | Role in this paper | Format | Sampled units | On-disk size | Location |
|---|---|---|---|---|---|
| BridgeData2_Subset | Primary reward-export evidence | JSON captions | 194 caption records | ~3.1 MB | `VLA/Datasets/04_downloads/BridgeData2_Subset/` |
| CALVIN_debug | Integrity coverage only | ZIP / NPZ | 300 contiguous frames sampled (4,446 records in archive) | ~1.3 GB | `VLA/Datasets/04_downloads/CALVIN_debug/` |
| robomimic | Integrity coverage only | HDF5 | 300 trajectories / 42,093 steps sampled (5 files) | ~1.1 GB | `VLA/Datasets/04_downloads/robomimic/` |
| NaviTrace | Integrity coverage only | Parquet | 695 rows / 18 shards sampled (50 files present) | ~330 MB | `VLA/Datasets/04_downloads/NaviTrace/` |
| DROID_100 | Integrity coverage only | TFRecord | 30 of 31 shards read (CRC-checked) | ~2.1 GB | `VLA/Datasets/04_downloads/DROID_100/` |

SHA-256 prefixes for the derived artifacts each dataset feeds into are in
`../results/artifact_hashes.csv` and Table V of the paper.

## Real data samples included in this folder

These are the EXACT records this paper's audit sampled (same sort order, same
selection logic as `Future_Enhancement_Implementation/run_enhancement_suite.py`),
extracted into small standalone files so you can inspect or recompute from them
without touching the multi-GB raw datasets:

- **bridge_194_captions.json** (BridgeData2_Subset): 194 caption records (temporal_caption, actions, segments, duration)

Note: Bridge/NaviTrace samples are pulled from the datasets' current on-disk state, which has a handful more records now than the frozen audit snapshot the paper's numbers come from (197 vs 194 Bridge captions; NaviTrace trimmed to the first 695 of ~1,002 currently present, matching the frozen count). This has no effect on the paper's reported numbers, which come from the frozen `enhancement_metrics.json`, not from these convenience samples.
