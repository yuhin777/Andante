# Geometry replication

Change only the scanner geometry for the second native panel. Redistribute
the 128 prefix warps over 64 two-warp CTAs. Cold deep shapes and all three
fan settings, all releases and matched controls, pair to the same primary
rows. Keep resident SM demand for A at 84. The source term is the
**requested CTA count**, including when hardware places two on the same
SM. Recompile with the sole guard substitution `ni==8` to `ni==64`.
No observed residency or joint counters enter this replication. Test
the same alternatives, including 128 active warp sources, equal weight,
dominant resource and priority. This intervention also changes issue rate,
latency hiding and launch skew. Matched controls are diagnostics.

Separate sensitivity test for both panels. During overlap, compare the
frozen grants with a hypothetical uniform warp capacity penalty on A of
128/(84*48), and an extreme exclusive-SM bound of requested CTAs/84.
Recompute the completion boundary ignoring bandwidth for these two
resource scenarios. No effects are added to the original V11 estimates.
Do not interpret either extreme as the hardware scheduler. Use the same
design lags and independent single-client event times.
