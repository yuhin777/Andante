# Complete row selection and local control

Use [decode.py](decode.py) with the [pinned device environment](../spice/README.md). A 2+2+3 address predecoder drives all 128 row decisions, sixteen local inhibit branches and one or two segmented wordline drivers per row. The common qualification signal is active low. Precharge release, sense enable and both polarities of the hold gate have separate distributed trees. Each branch serves sixteen columns. Unselected rows retain the full nominal lumped wordline capacitance. Split and monolithic options keep the same aggregate storage.

The mono case has one decoder driving 128 columns. Twin has one shared decoder with two final branches across 64 columns each. Mirror has two independent local decoders, each driving 64 columns. Simulate one and charge it twice. Do not charge the column control source proxy on top of driver supply current. The loaded decoder owns access-gate, precharge, sensing and hold inputs. The write data branches and upstream pulse synthesis have separate costs in the [ledger](../physical/ledger.py).

## Run

Prepare a flat managed 5080 CPU input directory with decode.py, cards.py from spice, the locked device cards and environment archive. Add cases.json as a list of keyword arguments for design. Keep the complete input manifest. Use a fresh empty output space. The archived run directories pin solver versions, watchdog duration and vectors.

~~~sh
tar xzf env.tgz
sha256sum -c binary.sha256
export LD_LIBRARY_PATH="$PWD" OMP_NUM_THREADS=1
mkdir raw reports
sha256sum *.py *.pm cases.json > raw/input.sha256
python3 -Bu decode.py "$N"
tar czf reports/decode.tgz -C raw .
~~~

Cases specify arch, old and new row, plus optional op (read by default), plateau span and alternating pin skew in ps, corner and temperature in Celsius. seed_dc provides logic-consistent operating point hints. warm discards that many ps of transient initialization instead of solving the DC operating point. Neither option changes steady-state rail or pulse amplitudes. Check convergence on an overlapping TT case. Never infer a valid pulse from a job exit code.

For the local audit, extract jobs b and c into final and extra in DEC. Supply the optional seeded and warm cases from d and e. Preserve original job inputs next to each return.

~~~sh
python3.11 -B check_decode.py "$DEC" > "$DEC/decoder.json"
~~~

The script checks the unselected maximum, width, order of the far selected word, far control windows, and the count of changed predecode fields in the cyclic H64 address sequence. Use one common transition for each field count. Additional transitions and corner cases are checks, outside the TT average. Only the first three passing indices per job have compact waveform files. Use the corresponding full read waveforms in [the two-access column experiment](../column/README.md).

The pin loads, device sizes, delay generation at ideal upstream sources and distributed wires are explicit hypotheses. This is a schematic test with representative addresses, without extracted cell geometry, array-wide statistical yield or evidence of a ready-to-fabricate clock generator.
