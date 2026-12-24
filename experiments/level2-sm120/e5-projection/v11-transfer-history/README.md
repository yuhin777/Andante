# Historical transfer adapter

This CPU-only adapter replays the archived `20261222-cache/op/5090-test-d` scanner and Mapping plus Attention graph on the registered V11 memory model. The data are previously examined diagnostic evidence. They cannot become a new held-out sample. New measurements, remote access and counter extraction are unnecessary.

## Boundary

- Use the old time and shuffled repeat phases independently. Each forecast uses medians of 21 I and A solos from the same key, phase and setup. The five pilot samples set the original +30% of I or −70% of A release lag. Simultaneous release uses zero. The engine never reads experimental concurrent intervals or assigned SM IDs.
- Validate the mapping digest and candidate identity against the original V11 map manifest. Use the recorded per-tile byte counts and timing specification. Reproduce the eight blocks of sixteen warps, independent Q reads, tile-pair or common K base, ID output stores, and separate scanner and consumer address spaces.
- The scanner is a pressure proxy. Its checksum IDs never feed Main. Its vector walker enforces absolute pacing after groups of 512 vectors (8 KiB) per warp. Model each gate as a batch and preserve line order within the batch. The first access follows the archived 43 ns guard. The final phase uses the archived per-warp retire delay, 1 KiB groups of ID stores and a 312 ns drain. Scale the resulting schedule to the supplied solo interval. The actual per-instruction acceptance times remain unknown.
- Replay the frozen Main template and calibrated auxiliary bytes. Charge a one-touch Q read and one ID store on both links. In warm setups, preheat with a complete Main replay. Start other states from an empty cache after the experiment's sweep. Use V11 sector tags, MSHR merging, 96 MiB, 16 ways, seed 13, 312 ns fill and an explicit set sampling stride. The nominal calibration contains no per-key fitted correction for these requests.
- For M5 use source fairness with eight scanner CTAs and 170 available consumer SMs. For dual, also test the registered half-service pressure at the more exposed link. Re-evaluate the cache after clock changes up to four times. One-client floors use the same service convention as the V11 native proxy. No reduced-SM A solo or independent historical admission prior exists in this panel. Both variants omit these scheduling effects. Elapsed time spans the first programmed release through the later completion.
- `audit.py` joins measured concurrent events only after checking the forecast digest. It also imports the three older forecasts under `archive_*` for comparison, checking the independent-clock reconstruction against the older M0. The time and repeat samples share requests. Keep their metrics separate.

## Offline reproduction

Run from this directory using Python 3.12 and a C++17 compiler. Set `DATA` to the absolute main archive path ending in `Andante/experiments/level2-sm120` and `DEST` to a fresh local output directory. On macOS, if the compiler needs the SDK include path, set `CPLUS_INCLUDE_PATH="$(xcrun --show-sdk-path)/usr/include/c++/v1"` before compiling.

```sh
mkdir "$DEST"
OP="$DATA/e05-operator/results/20261222-cache/op"
ORIGINAL="$DATA/e07-design-space/results/20261224-v11"
c++ -std=c++17 -O3 -Wall -Wextra history.cpp -o "$DEST/engine"
python3.12 -B forecast.py "$OP" "$ORIGINAL" "$DEST/engine" "$DEST/main"
python3.12 -B audit.py "$OP" "$DEST/main" "$DEST/scores"
python3.12 -B forecast.py "$OP" "$ORIGINAL" "$DEST/engine" "$DEST/fine" --stride 64
python3.12 -B audit.py "$OP" "$DEST/fine" "$DEST/fine-scores"
```

Use `--workers 1` for sequential execution. The input JSON retains exactly the per-key text given to the executable, excluding the physical template file, whose checksum is available in the solo table.
