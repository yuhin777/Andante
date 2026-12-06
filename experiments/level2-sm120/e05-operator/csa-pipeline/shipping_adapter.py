"""Generate private host-launch fragments from the pinned FlashInfer checkout."""
import hashlib
from pathlib import Path
import sys

DIGESTS = {
    "binding.cu": "9e1cb04e0892bc1d0e67cf2d941ae4de0f364926708739437527ca76b0e80204",
    "sm120_dsa_indexer.cuh": "94d4f8eaffed51dd165b0c9dcc1f62c5e565691d673974ac982408deca752361",
}


def generate(root, output):
    src = root / "flashinfer/experimental/sm120_dsa_indexer/csrc"
    for name, expected in DIGESTS.items():
        if hashlib.sha256((src / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected FlashInfer source revision for {name}")
    binding = (src / "binding.cu").read_text()

    def part(start, stop):
        first = binding.index(start)
        return binding[first:binding.index(stop, first)]

    notice = part("/*", "// TVM-FFI")
    helpers = (part("template <typename T>\nT* ptr", "// The SMs this launch")
               + part("int choose_kv_splits", "// The outputs:")
               + part("template <int kNumHeads, Mode kMode", "template <Mode kMode"))
    # The simulator has no cooperative occupancy API. Only a non-fused scan
    # with a provably empty exact list can run. The adapter checks both.
    helpers = helpers.replace("if (coop) {", "if (coop && !simulating()) {")
    body = part("  // rows_kernel's per-CTA", "\n}\n\nnamespace {")
    # Check *every* chunk before launching the cooperative exact kernel in
    # the simulator. No added synchronization in the physical launch path.
    exact = "    dispatch_score<Mode::kExact>"
    assert body.count(exact) == 1
    body = body.replace(exact, "    if (simulating()) require_empty_list(fb_count);\n" + exact)
    output.mkdir(exist_ok=True, parents=True)
    (output / "helpers.inc").write_text(notice + helpers)
    (output / "ragged.inc").write_text(notice + body + "\n")


if __name__ == "__main__":
    generate(Path(sys.argv[1]), Path(sys.argv[2]))
