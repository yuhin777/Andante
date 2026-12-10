# SM120 board profiles

`andante.sm120.profile.v1` defines the board facts, allocation rules and service parameters consumed by plan validation, lowering and the SM120 timing engine. See the authoritative schema table and entry constraints in [engine.md](../engine.md#board-profile).

## Provenance and storage rules

- Every entry in `andante.sm120.profile.v1` is `{"value": v, "unit": u, "source": s, "evidence": e}` alongside the top-level `"schema": "andante.sm120.profile.v1"` field.
- Valid `source` values are `device_attribute`, `probe`, `fit` and `assumption`.
- Entries with source `device_attribute`, `probe` or `fit` require non-empty `evidence` (for example, a CUDA device attribute name or a probe ID and run ID). Entries with source `assumption` may use an empty string.
- Measured RTX 5090 profiles live in local run directories under `experiments/`, never in version control. Only the schema specification and synthetic test profiles whose entries all carry `source` `assumption` belong in the repository.
