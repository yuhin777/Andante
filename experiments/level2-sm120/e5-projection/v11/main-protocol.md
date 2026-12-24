# V11 Main traffic registration

Freeze the C++ replay, scoring scripts and per-profile calibration CSV before
collecting the new panel. Store the hashes and UTC cut in the experiment
directory. No time or performance ratio enters this fit.

* Train on historical requests with offsets 200000 and lengths 131072 or
  262144. Use all seven profiles, two requests per profile. The remaining
  70 historical requests are diagnostics. The acquisition team and model
  developer already have access to the entire historical panel.
* For each training request compute the exact sum of touched 32 B sectors per
  mapped KV visit and head pass. The per-profile mean L2 read residual after
  KV and one ID sweep estimates other reads. The mean L2 write count estimates
  writes. Estimate external writes from average writebacks, bounded by L2
  writes. After address replay with this scratch footprint, the mean residual
  of DRAM reads after KV fills and cold IDs estimates other external reads.
  Clip to the corresponding L2 range. Retain the signed unclipped estimate.
  Reuse these four coefficients for every new length and offset.
* Hold out one new 5080 request per profile at length 524288, offset 500000.
  This tests new seeds in known kernel families at an uncalibrated length.
  Use the supplied candidate IDs and map. Do not use new times or counters
  for prediction. Use 64 MiB, 16-way, LRU, 1/64 whole sets, seed 13, 84 CTA
  slots, 16384 sector entries, 32 consumers, fill latency 852 model cycles,
  and the deterministic arrival prior in traffic.py. Use a cold cache per
  range. Profile warmup and repeat effects are possible sources of error.
* Write predictions before joining counters. Use both profiler processes'
  mean bytes, verify map identity, and keep every result. Report per-point
  signed errors, MAPE and worst absolute percentage errors separately for
  L2 reads, L2 writes, DRAM reads, DRAM writes and both totals. Report the
  absolute error of 100 × (1 − DRAM reads / L2 reads) in percentage points.
  This last quantity includes range effects and other read streams. It is
  not a direct observation of a KV-specific hit counter.
* For the 170-client-pair projection use 96 MiB, 170 CTA slots, 1/256 sets,
  three coupled passes and the same per-profile fit. Reuse the V10 solo
  service and control costs. Compare the predicted time with the archived
  serial Native baseline. No Andante hardware observation exists here.
