# CSA stream inputs

Use the [E12 stream protocol](../README.md) for simulation. For U250, build
both arms from the repository root into a fresh directory per case with
the C++17 and RV64 toolchains described there.

```sh
st=experiments/level3-rtl/e12-kernel-performance/stream
out=$(mktemp -d)
for length in 90112 131072 262144 524288; do
    requests=6
    if [ "$length" = 90112 ]; then requests=2; fi
    OB4_BOARD=1 bash "$st/csa/build.sh" "$out/$length" csa "$length" "$requests" 64
    python3 -B "$st/audit.py" "$out/$length" "$requests" full
done
```

Length counts original tokens visible to the last of four causal suffix
rows. Row `r` ranks the first `floor((length-3+r)/4)` compressed keys.
At 512 Ki the last row reaches the hardware Top-512 limit of 131,072
keys. Each row gathers 128 local tokens followed by 512 selected global
entries. All requests use separate DDR arenas and share one linked Main
section across both arms for a given shape.

The 88 Ki case retains the production offsets. For 128–512 Ki, `long.py`
synthesizes a request layout with disjoint payloads, score rows, ID lists,
page tables and outputs. The C++ oracle checks these bounds at compile
time. The global page pool has power-of-two size for the per-request XOR
permutation. The two SMEM score schedules for short contexts do not apply.

`OB4_BOARD=1` omits simulator-only Main and mass traces and duplicate
per-request input images. The board host should start each arm from the
same `input.bin` and check the full DDR arena against that initial image
with these replacements at `j * REQUEST_BYTES` for each request `j`.

| Arm | File | Destination |
| --- | --- | --- |
| Both | `expected_output{j}.bin` | `OUTPUT`, all four BF16 rows |
| Both | `expected_lse{j}.bin` | `LSE`, all four FP32 rows |
| Native | `scores{j}.bin` | Four packed FP32 rows of `INDEX_KEYS(HISTORY)` scores, scattered at `SCORES + (r << SCORE_LOG2)` |
| Andante | `expected_ids{j}.bin` | `INDEX_IDS`, four ascending Top-512 ID lists |

Native writes the complete score rows including the causal padding slot.
Its selected IDs stay in SMEM and are consumed directly by Main. DDR
readback checks their effect on Main but cannot directly observe those
lists. Andante publishes ID lists and leaves DDR scores untouched.
