# Read-port and partial-product experiments

Run in an isolated experiment directory with the Python files here, stock [ASAP7](https://github.com/The-OpenROAD-Project/asap7_pdk_r1p7/tree/main/models/hspice) TT, SS and FF 160803 cards renamed TT.pm, SS.pm and FF.pm, ngspice with OSDI support at ./ngspice and a BSIM-CMG **107** module at ./bsimcmg.osdi. Use local copies of the third-party materials under their original licenses. Build [CMG 107](https://github.com/CedarEDA/CMC.jl/tree/main/cmc_models/bsimcmg107) with [OpenVAF Reloaded](https://github.com/OpenVAF/OpenVAF-Reloaded) after [OSDI parameter adaptation](https://github.com/iic-jku/IIC-OSIC-TOOLS/blob/main/_build/images/open_pdks/scripts/fix_bsimcmg107_va.py). Preserve the source, patch, simulator build, library versions, hashes and run image with the local evidence. Do not commit the binaries or device cards.

The card translator preserves every parameter except the HSPICE model selector and version, and explicitly sets device polarity. The nominal circuit uses a drawn 20 nm instance length and the unmodified model offsets. The sanity experiment varies drawn length separately. Simulate in the designated ASIC environment. Schedule one experiment per new directory. Avoid overwriting generated data.

~~~sh
mkdir reports
python3 -B check.py >reports/devices.json
python3 -B cards.py >reports/device.log
~~~

Run the sweep groups separately in fresh directories, each with its own reports directory. GROUP can be matrix, six, direct, stress, repeat or sanity. N is the number of reserved CPUs. Use Python 3.10 or later with assertions enabled.

~~~sh
python3 -B sweep.py "$GROUP" "$N"
~~~

The matrix covers the full Q code and the four possible K significands. Apply K sign and exponent in digital logic. Both signs of zero K disable enhanced reads. The 6T comparison uses both lines and a single-ended full-swing receiver. It includes no small-signal latch sense amplifier. For an 8T column each isolated read stack has a separate read-select and stored-bit transistor. Split adds a parallel two-stack implicit-bit line. Footer also gates the four products with separate conditional virtual sources. Clamp holds each disabled product line high. Direct tests a static compound gate fed by conventional bitlines and an identical-data second-read sensitivity for Clamp. Classify any static CMOS solution available at the same ordinary read boundary as a digital control.

Run the two latch experiments from separate directories. Prepare each manifest offline, send only the selected codes with the scripts and inputs, and retain the corresponding local evidence. For a second run, the optional reuse file must come from the same simulator, technology, source definitions, absolute module path and solver. Deck identity is mandatory. Omit the option to run every case from scratch.

~~~sh
python3 -B held.py draws.json --prepare "$WORKLOAD"
python3 -B held.py draws.json --cpus "$N"

python3 -B held.py firstkey.json --first-key --prepare "$WORKLOAD"
python3 -B held.py firstkey.json --first-key --cpus "$N" --reuse "$EARLIER/data.jsonl"
~~~

The first manifest samples the existing same-key transition histogram. The second builds the same first-key streams as [the gate experiment](../digital/power/README.md). Use the **charged gate** field. Receiver pin energy is already in the loaded transistor circuit. Reconcile the local results offline after every transfer. Supply the paths to the individual result directories.

~~~sh
python3 -B compare.py "$WORKLOAD" "$MATRIX" "$SIX" --held "$EARLIER"
python3 -B paired.py "$WORKLOAD" "$MATRIX" "$DIRECT" "$FIRSTKEY" "$GATE_AUDIT"
~~~

## Reading results

- Check all records for simulator errors, then check logic levels, data retention, recovery and initial conditions. Sweep scripts retain failing rows for diagnosis. A successful process exit alone is insufficient. An incomplete mode cannot enter a matched average.
- A nibble generates LL, LH, HL, HH, E0, E1 and sign. Raw returns F, E0, E1 and sign. The bit ordering and masked behavior match [the RTL controls](../digital/README.md). Late precharge must leave captured outputs intact.
- Integrate the signed currents of all modeled supplies using the actual transient time steps. The idle sample is a tail diagnostic. Repeat cycles are separate windows, each shorter than the full initiation interval. Never use their sum as a cycle energy.
- Report first-key values before and after the sampling adjustment. The adjustment adds the population mean of the ideal load charging term and subtracts its sample mean. It cancels identically between the seven-output topologies. It cannot remove error in compact models, wire assumptions, logic glitches or the stimulus.
- Keep costs of sector selection, unselected sectors, writes, omitted wiring, macro controls, clock distribution, K changes and boundary traffic explicit. The scripts do not produce a complete SRAM view, layout area or signoff energy.
