# SM120 DSA operands and consumers

[DSA](dsa.py) generates and decodes packed index operands, maps IDs and runs the Triton sparse MLA path. [FlashInfer](dsa_native.py) handles native FP8 KV and [SGLang](dsa_sglang.py) handles BF16. Stage the files together with the [pinned SGLang source](../../../experiments/level2-sm120/e05-operator/prefill/native/README.md). The adapter checks the upstream SHA-256 before execution. The measurement harness and model-specific choices belong to E5.

The retained classes and functions come from the Andante E01 driver, run `20261210-rtx5090-prefill-index-sweep`. The source hashes below identify the original files before removing the old benchmark CLI and unrelated model presets. A fresh run records hashes of the current staged sources.

- `dsa.py` — `951a6d83b3cab16c23446a295da82c758f05417dc2606b1b72847265e1b66dbf`
- `dsa_sglang.py` — `6a60b402ed89d1379e125207cc47accc25706a9c798ec40c0559614118f49467`
- `dsa_native.py` — `fe2e6d6e380693935723b1546e87e0e2d47f617074726a9e3c9a1c7821359d9a`
