"""CPU regression tests for profiler multiplicity and workload-specific dispatch."""

from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock

import benchmark
import dispatch


def case(model, short):
    # The two compressed profiles use a resident-only launch at 128 Ki.
    ns = "flashinfer::sm120_dsa_indexer::"
    heads = 64 if model in ("csa", "ernie", "ax", "dots_bf") else 32

    def score(mode, slots):
        return f"void {ns}score_kernel<{heads}, ({ns}Mode){mode}, true, {slots}>(params)"

    names = [ns + "rows_kernel(params)", score(3, 4), score(3, 2)]
    if not (short and model in ("csa", "glm")):
        names += [score(3, 2), score(0, 4), ns + "tau_kernel(params)", score(1, 4),
                  ns + "finalize_kernel(params)", score(2, 4)]
    names += ["pointwise_conversion"]
    names += [dispatch.ATTENTION[model]] * {"kimi": 3, "dots_bf": 4}.get(model, 1)
    return dict(workload=model, context=131072 if short else 524288,
                requests=[dict(validation=dict(backend=dispatch.BACKENDS[model]))],
                dispatch=dict(status="recorded", kernels=names))


class DispatchTests(unittest.TestCase):
    def test_profiler_preserves_three_kimi_launches(self):
        torch, request = MagicMock(), MagicMock()
        trace = torch.profiler.profile.return_value.__enter__.return_value
        event = SimpleNamespace(name="_sparse_mla_prefill_kernel", device_type="DeviceType.CUDA")
        trace.events.return_value = [event, event, event, SimpleNamespace(name="cpu", device_type="CPU")]
        self.assertEqual(benchmark.dispatch(torch, request)["kernels"], [event.name] * 3)
        request.serial.replay.assert_called_once()
        request.verify.assert_called_once()

    def test_attention_count_and_backend(self):
        for model in ("csa", "glm", "ernie", "kimi", "mistral", "ax", "dots_bf"):
            for short in (True, False):
                with self.subTest(model=model, short=short):
                    record = case(model, short)
                    signature = dispatch.dispatch(record)
                    names = record["dispatch"]["kernels"]
                    names.append("copy")
                    self.assertEqual(dispatch.dispatch(record), signature)
                    names.pop()
                    attention = names[-1]
                    for calls in (names[:-1], names + [attention], names[:-1] + ["fallback_mla"]):
                        record["dispatch"]["kernels"] = calls
                        with self.assertRaisesRegex(ValueError, "attention kernel"):
                            dispatch.dispatch(record)
                    record["dispatch"]["kernels"] = names
                    record["requests"][0]["validation"]["backend"] = "different backend"
                    with self.assertRaisesRegex(ValueError, "attention backend"):
                        dispatch.dispatch(record)

    def test_new_profiles_require_64_index_heads_and_distinct_consumers(self):
        for model in ("ax", "dots_bf"):
            with self.assertRaisesRegex(ValueError, "index kernels"):
                dispatch.index(model, benchmark.EXTRA[model], case("kimi", False)["dispatch"]["kernels"])
        dots = case("dots_bf", False)
        dots["requests"][0]["validation"]["backend"] = dispatch.BACKENDS["ax"]
        with self.assertRaisesRegex(ValueError, "attention backend"):
            dispatch.dispatch(dots)

    def test_reject_deduplicated_index_and_attention(self):
        record = case("kimi", True)
        names = record["dispatch"]["kernels"]
        # A single invocation and three identical calls used to match in a pressure audit.
        with self.assertRaisesRegex(ValueError, "attention kernel"):
            dispatch.attention("kimi", dispatch.BACKENDS["kimi"], names[:-2])
        record["dispatch"]["kernels"] = names[:-2]
        with self.assertRaisesRegex(ValueError, "attention kernel"):
            dispatch.dispatch(record)
        # The two-slot resident class has identical names on two distinct launches.
        self.assertEqual(names[2], names[3])
        for bad in (names[:2] + names[3:], names + [names[2]], names[:2] + [names[1]] + names[3:]):
            record["dispatch"]["kernels"] = bad
            with self.assertRaisesRegex(ValueError, "index kernels"):
                dispatch.dispatch(record)

    def test_extra_development_offsets_are_check_only(self):
        args = SimpleNamespace(counts=[1, 2], uuid="test")
        for args.offset in (110000, 120000):
            args.tier = "check"
            benchmark.check_args(args)
            for args.tier in ("pilot", "confirm"):
                with self.assertRaises(ValueError):
                    benchmark.check_args(args)
        args.tier = "check"
        for args.offset in benchmark.HOLDOUT:
            with self.assertRaises(ValueError):
                benchmark.check_args(args)


if __name__ == "__main__":
    unittest.main()
