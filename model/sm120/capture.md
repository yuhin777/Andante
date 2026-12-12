# Untimed capture contract

A capture bundle records the exact selections, page tables and stage boundaries of one native execution without any timing. The native exporters in [`experiments/level2-sm120/e04-validation/native/`](../../experiments/level2-sm120/e04-validation/native/) write bundles. The independent reader in this package checks them and reconstructs the selected logical rows and physical KV addresses. The reader never imports driver, backend or reference code. The exporter never computes addresses.

This is trace-conditioned input as described in the [package scope](README.md#scope). IDs, page tables and valid counts come from the execution being predicted. Timestamps, SM placement, cache outcomes and profiler counters never enter a bundle.

## Bundle layout

```text
<bundle>/manifest.json
<bundle>/arrays/<name>.bin      raw little-endian, C order, no header
```

`manifest.json` is a single JSON object with exactly these keys.

| Key | Type | Meaning |
|---|---|---|
| `schema` | string | `andante.sm120.capture.v1` |
| `workload` | string | `csa` |
| `endpoint` | string | `consumer_only`, `index_to_output` or `complete`, as defined in [`endpoints.json`](endpoints.json) |
| `mode` | string | `trace_conditioned` |
| `backend` | object | `name`, `revision` and optional `kernels` (stage name to list of kernel names) and notes. Descriptive only. |
| `source` | object | `revision`, `driver` and `command`. Descriptive only. |
| `device` | object | Free-form device facts (name, UUID, SM count, driver). Descriptive only. |
| `case` | object | Workload case integers. See [CSA](#csa). |
| `layout` | object | Workload layout constants. See [CSA](#csa). |
| `stages` | list | Executed stages in order: `{"name": str, "outputs": [array names]}` |
| `arrays` | object | Array name to array record |

Each array record has exactly these keys.

| Key | Meaning |
|---|---|
| `file` | `arrays/<name>.bin` |
| `dtype` | One of `int8`, `uint8`, `int16`, `uint16`, `int32`, `int64`, `float32`, `bfloat16`. `bfloat16` is stored as raw 2-byte words and is not decoded by the reader. |
| `shape` | List of non-negative integers |
| `sha256` | Hex SHA-256 of the file bytes |
| `unit` | Semantic unit of each element. See the workload tables. |
| `producer` | Stage name that wrote the array, or `input` if it exists before the endpoint begins |

The reader rejects unknown or missing keys, unknown dtypes, a file size different from `prod(shape) * itemsize`, a digest mismatch, files not named in the manifest and array names that are not Python identifiers. Descriptive fields never affect checks or reports.

## Producers and endpoints

[`endpoints.json`](endpoints.json) lists each workload's stages in execution order with the arrays they read and write, and names the first stage of each endpoint. An endpoint runs from its first stage through the last stage. The reader enforces the following.

1. The endpoint exists for the workload and its status is `available`.
2. The names in `stages` equal the endpoint's stage sequence, in order.
3. An array that a recorded stage writes under the contract has that stage as its `producer`. Any other array has producer `input`. Each recorded stage's `outputs` lists exactly the captured arrays it produced.
4. Every array that the reader requires is present. Optional arrays may be absent.

A bundle that declares `extra` produced by `map` without recording `map`, or labels `extra` as `input` on the `index_to_output` path, fails with the array and stage names.

## CSA

Driver: [`shared-baseline/batch.py`](../../experiments/level1-rtx5090/shared-baseline/batch.py). One row is one query token. Row `r` belongs to request `req = r // rows`, has local index `i = r % rows` and sees raw tokens `[0, end)` with `end = first + i + 1`.

| `case` key | Meaning |
|---|---|
| `batch`, `rows` | Requests and new query tokens per request |
| `first` | Cached raw tokens before the new rows. `length = first + rows`. |

| `layout` key | Production value | Meaning |
|---|---|---|
| `page_tokens` | 64 | Slots per page in both pools |
| `window` | 128 | Local raw-token window |
| `top_k` | 512 | Compressed selection capacity |
| `ratio` | 4 | Raw tokens per compressed entry. `nkeys = length // ratio`. |
| `slot_bytes` | 576 | Payload bytes per slot: 448 FP8 NoPE bytes then 128 BF16 RoPE bytes |
| `scale_bytes` | 8 | Footer bytes per slot: seven E8M0 scales and one zero byte |

A page holds `page_tokens * slot_bytes` payload bytes followed by `page_tokens * scale_bytes` footer bytes. Small fixtures may use other positive geometry. The reader requires `rows % ratio == 0` and `first % ratio == 0`.

| Array | dtype, shape | `unit` | Required |
|---|---|---|---|
| `table_main` | int32 `[batch, ceil(length / page_tokens)]` | `physical_page` | yes |
| `table_extra` | int32 `[batch, ceil(nkeys / page_tokens)]` | `physical_page` | yes |
| `ids` | int32 `[batch * rows, top_k]` | `compressed_entry` | yes |
| `counts` | int32 `[batch * rows]` | `count` | yes |
| `local` | int32 `[batch * rows, window]` | `physical_slot` | yes |
| `extra` | int32 `[batch * rows, top_k]` | `physical_slot` | yes |
| `lens` | int32 `[batch * rows]` | `count` | yes |
| `scores` | float32 `[batch * rows, top_k]` | `score` | no |
| `out` | bfloat16 `[batch * rows, 1, heads, 512]` | `value` | no |

Table entries are pool-wide page numbers, or `-1` for a page that is not resident. Each resident physical page appears once across all requests. For each row the reader checks:

- `counts[r] = min(top_k, visible)` with `visible = min(nkeys, end // ratio)`. `ids[r, :counts[r]]` is strictly ascending within `[0, visible)` and the remainder is `-1`.
- `extra[r, k] = table_extra[req, id // page_tokens] * page_tokens + id % page_tokens` for each valid ID, on a resident page, and `-1` otherwise.
- `lens[r] = min(end, window)`. `local[r, w]` maps raw token `end - lens[r] + w` through `table_main` the same way, and the remainder is `-1`.

The attention reads `local[r, :lens[r]]` from the main pool and `extra[r, :counts[r]]` from the compressed pool, without deduplication. For slot `s` on page `p = s // page_tokens`, offset `o = s % page_tokens`, the payload occupies `slot_bytes` bytes at `p * page_bytes + o * slot_bytes` and the footer occupies `scale_bytes` bytes at `p * page_bytes + page_tokens * slot_bytes + o * scale_bytes`, with `page_bytes = page_tokens * (slot_bytes + scale_bytes)`.

## Reconstruction report

`python3 -B -m model.sm120 check <bundle> [<report.json>]` writes a JSON report to a new file, or to stdout when the report is omitted or `-`. The report has the schema `andante.sm120.capture-report.v1`. It contains the manifest SHA-256, per-array digests, the endpoint and its stages, and per-workload totals. CSA totals: rows, valid compressed IDs, local tokens, distinct pages per pool and payload and footer bytes. Distinct aligned 32-byte sectors are reported for each address stream. The report contains no timing.
