# SM120 board profiles

`andante.sm120.profile.v3` and `andante.sm120.profile.v4` define the board facts, allocation rules, compute service parameters and global/L1D/L2/DRAM memory parameters consumed by plan validation, lowering and the SM120 timing engine. See the authoritative schema tables and entry constraints in [engine.md](../engine.md#board-profile) and [memory.md](../memory.md#profile-additions).

## Versions

- **`andante.sm120.profile.v3`**: base core, SM admission, compute units and global memory / L2 / DRAM parameters.
- **`andante.sm120.profile.v4`**: adds the per-SM unified L1D/shared-memory SRAM parameters (`l1_smem_total_bytes`, `l1_sets`, `l1_ways`, `l1_hit_cycles`) and optional `"resource"` sharing on entries in `units` (units sharing an effective resource name must declare identical `scope` and `count`).

## Provenance and storage rules

- Every entry in `andante.sm120.profile.v3` and `andante.sm120.profile.v4` is `{"value": v, "unit": u, "source": s, "evidence": e}` alongside the top-level `"schema"` field (`"andante.sm120.profile.v3"` or `"andante.sm120.profile.v4"`).
- Valid `source` values are `device_attribute`, `probe`, `fit` and `assumption`.
- Entries with source `device_attribute`, `probe` or `fit` require non-empty `evidence` (for example, a CUDA device attribute name or a probe ID and run ID). Entries with source `assumption` may use an empty string.
- Measured RTX 5090 profiles live in local run directories under `experiments/`, never in version control. Only the schema specification and synthetic test profiles whose entries all carry `source` `assumption` belong in the repository.
