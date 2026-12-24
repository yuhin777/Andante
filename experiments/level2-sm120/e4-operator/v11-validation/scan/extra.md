# Additional scanner holdout

This second registration follows the first panel. It targets finer
capacity steps around the 64 MiB board limit and intermediate speed
ratios for the 84-reader stress test. It is a prospective check on
a new design chosen after inspecting the first panel. Report it
separately from that panel.

[extra.py](extra.py) checks the first design's digest and generates
a standalone experiment directory, replacing only the panel definition.
It rejects any geometry in the first 132 conditions or the development
trials. The executable, profiling process and [measurement rules](protocol.md)
stay fixed.

* For 61, 62, 63, 65, 66, 67, 69, 70, 71, 73, 76 and 84 MiB target
  histories, use two cohorts of 16 CTAs, 512 cycles per half and
  offsets of 3/4 and 5/4 scan lengths. Test actual separation in
  the latter case.
* For 80, 104, 144, 176, 224 and 256 MiB, release 42 plus 42 CTAs
  together on one prefix. Keep 512 cycles per half on the first
  cohort and use 640 or 768 on the second. The fast cohort then
  runs at 1.25 or 1.50 times the commanded rate of the other.

Preserve the source recipe and hashed generated inputs. The generated
acquisition script still takes `test` as its only nondevelopment panel
name. The X-prefixed case identifiers, distinct run ID and archive
directories distinguish the second registration.

```bash
python3 -B extra.py "$dest/extra-source"
python3 -B "$dest/extra-source/design.py" test "$dest/extra-design"
cp scan.cu design.py reduce.py run.sh submit.sh extra.py submit_extra.sh "$acquire/"
(cd "$acquire" && bash submit_extra.sh)
python3 -B "$dest/extra-source/reduce.py" "$acquire/output" "$dest/extra-summary"
```
