"""Unit, C++ parity, fuzz, invariance, error and scaling tests for SM120 engine."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest

from .engine_fixtures import (
    all_valid_fixtures,
    deadlock_fixtures,
    fixture_cross_stream_and_same_stream,
    fixture_grid_skip_backfill,
    fixture_mixed_template_partition_placement,
    fixture_occupancy_tie_break,
    lower_fixture,
    make_grid,
    make_plan,
    make_profile,
    make_role,
    make_template,
    op_barrier,
    op_issue,
    op_loop,
    op_wait,
)
from .reference_engine import (
    EngineError,
    occupancy as ref_occupancy,
    run as ref_run,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
RUNTIME_DIR = REPO_ROOT / "model" / "sm120" / "runtime"
BUILD_SCRIPT = RUNTIME_DIR / "build.sh"
ENGINE_BIN = RUNTIME_DIR / "build" / "sm120-engine"

_CPP_BUILT = False
_CPP_SKIP_REASON: str | None = None


def _has_cpp_compiler() -> bool:
    for compiler in ("c++", "g++", "clang++"):
        if shutil.which(compiler) is not None:
            return True
    return False


def setUpModule() -> None:
    global _CPP_BUILT, _CPP_SKIP_REASON
    if not BUILD_SCRIPT.is_file():
        _CPP_SKIP_REASON = f"Missing C++ build script at {BUILD_SCRIPT}"
        return
    if not _has_cpp_compiler():
        _CPP_SKIP_REASON = "No C++ compiler available to build sm120-engine"
        return
    proc = subprocess.run(
        ["bash", str(BUILD_SCRIPT)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not ENGINE_BIN.is_file():
        raise RuntimeError(
            f"Failed to build sm120-engine (exit {proc.returncode}):\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    _CPP_BUILT = True


def _require_cpp(test: unittest.TestCase) -> None:
    if not _CPP_BUILT:
        test.skipTest(_CPP_SKIP_REASON or "sm120-engine binary not built")


def _compact_json(obj: object) -> str:
    return json.dumps(obj, separators=(",", ":"))


def _run_cpp_cli(cmd: str, lowered_text: str, tmp_dir: Path, name: str = "input.lowered") -> subprocess.CompletedProcess[str]:
    path = tmp_dir / name
    path.write_text(lowered_text, encoding="utf-8")
    return subprocess.run(
        [str(ENGINE_BIN), cmd, str(path)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def _rename_plan_labels_and_ids(plan: dict) -> dict:
    """Return a copy of plan with permuted labels, renamed IDs (order preserved) and renamed tokens."""
    out = copy.deepcopy(plan)
    out["labels"] = {
        "renamed": True,
        "notes": ["permuted", "metadata", "does", "not", "matter"],
        "original_keys_reversed": list(reversed(list(out["labels"].keys()))),
    }

    tmpl_map = {tid: f"renamed_tmpl_{i:03d}" for i, tid in enumerate(out["templates"])}
    new_templates = {}
    for tid, tmpl in out["templates"].items():
        new_tmpl = copy.deepcopy(tmpl)
        for r_idx, role in enumerate(new_tmpl["roles"]):
            tok_counter = [0]

            def rewrite_ops(ops: list[dict], scope_map: dict[str, str]) -> list[dict]:
                rewritten: list[dict] = []
                for op in ops:
                    kind = op["op"]
                    if kind == "issue":
                        new_after = [scope_map[t] for t in op["after"]]
                        if op["token"] is None:
                            new_tok = None
                        else:
                            new_tok = f"r{r_idx}_tk_{tok_counter[0]}"
                            tok_counter[0] += 1
                            scope_map[op["token"]] = new_tok
                        rewritten.append(
                            op_issue(unit=op["unit"], n=op["n"], after=new_after, token=new_tok)
                        )
                    elif kind == "wait":
                        rewritten.append(op_wait([scope_map[t] for t in op["tokens"]]))
                    elif kind == "barrier":
                        rewritten.append(op_barrier(op["id"], op["warps"]))
                    elif kind == "loop":
                        inner_map = dict(scope_map)
                        rewritten.append(op_loop(op["count"], rewrite_ops(op["body"], inner_map)))
                return rewritten

            role["program"] = rewrite_ops(role["program"], {})
        new_templates[tmpl_map[tid]] = new_tmpl
    out["templates"] = new_templates

    grid_map = {g["id"]: f"renamed_grid_{i:03d}" for i, g in enumerate(out["grids"])}
    new_grids = []
    for g in out["grids"]:
        new_grids.append(
            make_grid(
                grid_map[g["id"]],
                tmpl_map[g["template"]],
                stream=g["stream"],
                after=[grid_map[a] for a in g["after"]],
                ctas=g["ctas"],
            )
        )
    out["grids"] = new_grids
    return out


def _generate_random_program(
    rng: random.Random,
    *,
    unit_names: list[str],
    checkpoints: list[tuple],
    outer_tokens: list[str],
    tok_counter: list[int],
    depth: int,
    max_ops: int,
) -> list[dict]:
    """Generate a legal, deadlock-free random op list for one role.

    Each checkpoint tuple is one of:
    - ("bar", bid, bwarps)
    - ("loop_bar", count, inner_checkpoints)
    """
    ops: list[dict] = []
    local_tokens: list[str] = []
    cp_idx = 0
    num_ops = rng.randint(0, max_ops)

    def emit_checkpoint(cp: tuple) -> None:
        visible = outer_tokens + local_tokens
        if cp[0] == "bar":
            _, bid, bwarps = cp
            ops.append(op_barrier(bid, bwarps))
        elif cp[0] == "loop_bar":
            _, count, inner_cps = cp
            body = _generate_random_program(
                rng,
                unit_names=unit_names,
                checkpoints=inner_cps,
                outer_tokens=visible,
                tok_counter=tok_counter,
                depth=depth + 1,
                max_ops=3,
            )
            ops.append(op_loop(count, body))

    for step in range(num_ops):
        if cp_idx < len(checkpoints) and rng.random() < 0.4:
            emit_checkpoint(checkpoints[cp_idx])
            cp_idx += 1

        visible = outer_tokens + local_tokens
        choices = ["issue"]
        if visible:
            choices.append("wait")
        if depth < 2:
            choices.append("loop")
        kind = rng.choice(choices)

        if kind == "issue":
            unit = rng.choice(unit_names)
            n = rng.randint(1, 3)
            after = (
                rng.sample(visible, k=rng.randint(0, min(2, len(visible))))
                if visible and rng.random() < 0.6
                else []
            )
            if rng.random() < 0.65:
                tok_name = f"t{tok_counter[0]}"
                tok_counter[0] += 1
                local_tokens.append(tok_name)
            else:
                tok_name = None
            ops.append(op_issue(unit=unit, n=n, after=after, token=tok_name))
        elif kind == "wait":
            tokens = rng.sample(visible, k=rng.randint(1, min(3, len(visible))))
            ops.append(op_wait(tokens))
        else:
            count = rng.randint(1, 3)
            body = _generate_random_program(
                rng,
                unit_names=unit_names,
                checkpoints=[],
                outer_tokens=visible,
                tok_counter=tok_counter,
                depth=depth + 1,
                max_ops=3,
            )
            ops.append(op_loop(count, body))

        # Periodically test sibling-loop reuse of the same token name.
        if depth == 0 and kind == "loop" and rng.random() < 0.3:
            sibling_name = f"sib_{step}"
            ops.append(
                op_loop(
                    rng.randint(1, 2),
                    [op_issue(rng.choice(unit_names), n=1, token=sibling_name), op_wait([sibling_name])],
                )
            )
            ops.append(
                op_loop(
                    1,
                    [op_issue(rng.choice(unit_names), n=1, token=sibling_name)],
                )
            )

    while cp_idx < len(checkpoints):
        emit_checkpoint(checkpoints[cp_idx])
        cp_idx += 1

    return ops


def _generate_random_legal_case(
    rng: random.Random,
    case_id: int,
    *,
    allow_deadlock: bool = False,
) -> tuple[dict, dict]:
    """Generate one legal random (plan, profile) pair (deadlock-free unless allow_deadlock)."""
    sms = rng.randint(1, 4)
    partitions = rng.choice([1, 2, 3, 4])
    reg_alloc_unit = rng.choice([128, 256])
    regs_per_part = reg_alloc_unit * rng.randint(4, 12)
    regs_per_sm = regs_per_part * partitions

    smem_alloc_unit = rng.choice([128, 256])
    smem_reserved = rng.choice([0, smem_alloc_unit])
    smem_per_sm = rng.randint(4, 16) * smem_alloc_unit + smem_reserved
    smem_per_block_optin = smem_per_sm

    max_blocks = rng.randint(1, 5)
    max_warps = rng.randint(4, 8)
    barriers_per_cta = rng.randint(1, 4)

    num_units = rng.randint(1, 3)
    units: dict[str, dict] = {}
    for u_i in range(num_units):
        interval = rng.randint(1, 3)
        latency = interval + rng.randint(0, 4)
        units[f"u{u_i}"] = {
            "scope": rng.choice(["partition", "sm"]),
            "count": rng.randint(1, 2),
            "interval": interval,
            "latency": latency,
        }
    unit_names = sorted(units.keys())

    profile = make_profile(
        core_mhz=rng.choice([1000, 2400]),
        sms=sms,
        partitions_per_sm=partitions,
        max_threads_per_block=max_warps * 32,
        max_blocks_per_sm=max_blocks,
        max_warps_per_sm=max_warps,
        regs_per_sm=regs_per_sm,
        max_regs_per_thread=128,
        reg_alloc_unit=reg_alloc_unit,
        smem_per_sm=smem_per_sm,
        smem_per_block_optin=smem_per_block_optin,
        smem_reserved_per_block=smem_reserved,
        smem_alloc_unit=smem_alloc_unit,
        barriers_per_cta=barriers_per_cta,
        grid_launch_cycles=rng.randint(0, 3),
        cta_launch_cycles=rng.randint(0, 3),
        cta_dispatch_per_cycle=rng.randint(1, 4),
        issue_per_partition=rng.randint(1, 3),
        barrier_release_cycles=rng.randint(0, 3),
        arbitration=rng.choice(["oldest", "round_robin"]),
        units=units,
    )

    num_templates = rng.randint(1, 3)
    templates: dict[str, dict] = {}
    for t_i in range(num_templates):
        cta_warps = rng.randint(1, min(4, max_warps))
        if cta_warps > 1 and rng.random() < 0.35:
            threads = (cta_warps - 1) * 32 + rng.randint(1, 31)
        else:
            threads = cta_warps * 32

        # Keep regs_per_thread within launchable per-partition bounds (accounting for rounding).
        warps_needed_per_part = (cta_warps + partitions - 1) // partitions
        max_rpw = (regs_per_part // warps_needed_per_part // reg_alloc_unit) * reg_alloc_unit
        max_rpt = max(1, min(128, max_rpw // 32))
        regs_pt = rng.randint(1, max_rpt)

        max_req_smem = max(0, smem_per_sm - smem_reserved)
        total_req_smem = rng.randint(0, max_req_smem)
        static_smem = rng.randint(0, total_req_smem)
        dynamic_smem = total_req_smem - static_smem

        # Split cta_warps across 1..cta_warps roles.
        role_warps: list[int] = []
        rem = cta_warps
        while rem > 0:
            take = rem if len(role_warps) == 2 else rng.randint(1, rem)
            role_warps.append(take)
            rem -= take

        # Choose 0..2 barrier checkpoints (either top-level or inside matched loops).
        role_checkpoints: list[list[tuple]] = [[] for _ in role_warps]
        min_bars = 1 if (allow_deadlock and len(role_warps) >= 2 and barriers_per_cta >= 1) else 0
        num_bars = rng.randint(min_bars, min(2, barriers_per_cta))
        for bid in rng.sample(range(barriers_per_cta), k=num_bars):
            participants = [
                r_idx for r_idx in range(len(role_warps)) if rng.random() < 0.7
            ]
            if not participants:
                participants = [rng.randrange(len(role_warps))]
            if allow_deadlock and len(role_warps) >= 2 and len(participants) == len(role_warps) and rng.random() < 0.5:
                participants.pop()
            participant_warps = sum(role_warps[r_idx] for r_idx in participants)
            if allow_deadlock and participant_warps < cta_warps and rng.random() < 0.6:
                # Deliberate deadlock: declare more warps than participating roles provide.
                bwarps = rng.randint(participant_warps + 1, cta_warps)
            else:
                bwarps = participant_warps

            if rng.random() < 0.55 or (allow_deadlock and len(participants) >= 2):
                loop_count = rng.randint(1, 3)
                cp: tuple = ("loop_bar", loop_count, [("bar", bid, bwarps)])
            else:
                cp = ("bar", bid, bwarps)
            for r_idx in participants:
                if allow_deadlock and cp[0] == "loop_bar" and rng.random() < 0.35:
                    role_checkpoints[r_idx].append(("loop_bar", rng.randint(1, 3), [("bar", bid, bwarps)]))
                else:
                    role_checkpoints[r_idx].append(cp)

        roles = []
        for r_idx, r_w in enumerate(role_warps):
            prog = _generate_random_program(
                rng,
                unit_names=unit_names,
                checkpoints=role_checkpoints[r_idx],
                outer_tokens=[],
                tok_counter=[0],
                depth=0,
                max_ops=4,
            )
            roles.append(make_role(r_w, prog))

        templates[f"T{t_i}"] = make_template(
            threads=threads,
            regs_per_thread=regs_pt,
            static_smem=static_smem,
            dynamic_smem=dynamic_smem,
            roles=roles,
        )

    tmpl_ids = list(templates.keys())
    num_grids = max(len(tmpl_ids), rng.randint(1, 5))
    chosen_tmpls = list(tmpl_ids)
    while len(chosen_tmpls) < num_grids:
        chosen_tmpls.append(rng.choice(tmpl_ids))
    rng.shuffle(chosen_tmpls)

    grids: list[dict] = []
    for g_i in range(num_grids):
        after_count = rng.randint(0, min(2, g_i)) if g_i > 0 else 0
        after = [f"g{idx}" for idx in sorted(rng.sample(range(g_i), k=after_count))]
        grids.append(
            make_grid(
                f"g{g_i}",
                chosen_tmpls[g_i],
                stream=rng.randint(0, 2),
                after=after,
                ctas=rng.randint(1, 5),
            )
        )

    plan = make_plan(labels={"fuzz_id": case_id}, templates=templates, grids=grids)
    return plan, profile


class TestReferenceFixtures(unittest.TestCase):
    """Verify the pure-Python reference engine against hand-derived fixture outputs."""

    def test_valid_fixtures_match_hand_derivations(self) -> None:
        for case in all_valid_fixtures():
            with self.subTest(case=case.name):
                lowered = lower_fixture(case.plan, case.profile)
                actual = ref_run(lowered)
                self.assertIsNotNone(case.expected)
                self.assertEqual(actual, case.expected)
                self.assertEqual(_compact_json(actual), _compact_json(case.expected))

                occ = ref_occupancy(lowered)
                expected_occ = {
                    "schema": "andante.sm120.occupancy.v1",
                    "templates": [
                        {"occupancy": t["occupancy"], "limit": t["limit"]}
                        for t in case.expected["templates"]  # type: ignore[index]
                    ],
                }
                self.assertEqual(occ, expected_occ)
                self.assertEqual(_compact_json(occ), _compact_json(expected_occ))

    def test_wave_break_170sm_ratio(self) -> None:
        """Confirm 168 vs 172 CTAs on 170 SMs produces a >2x wave break from admission alone."""
        cases = {c.name: c for c in all_valid_fixtures()}
        out_168 = ref_run(lower_fixture(cases["wave_break_170sm_168ctas"].plan, cases["wave_break_170sm_168ctas"].profile))
        out_172 = ref_run(lower_fixture(cases["wave_break_170sm_172ctas"].plan, cases["wave_break_170sm_172ctas"].profile))
        self.assertEqual(out_168["cycles"], 4)
        self.assertEqual(out_172["cycles"], 9)
        self.assertGreater(out_172["cycles"] / out_168["cycles"], 2.0)

    def test_deadlock_fixtures_raise(self) -> None:
        for case in deadlock_fixtures():
            with self.subTest(case=case.name):
                lowered = lower_fixture(case.plan, case.profile)
                with self.assertRaises(EngineError) as ctx:
                    ref_run(lowered)
                self.assertIn(case.expected_error or "deadlock at cycle", str(ctx.exception))


class TestCppParity(unittest.TestCase):
    """Compare C++ sm120-engine stdout byte-for-byte against the Python reference."""

    def test_cpp_matches_reference_on_all_fixtures(self) -> None:
        _require_cpp(self)
        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for case in all_valid_fixtures():
                with self.subTest(case=case.name):
                    lowered = lower_fixture(case.plan, case.profile)
                    expected_run_bytes = _compact_json(ref_run(lowered))
                    expected_occ_bytes = _compact_json(ref_occupancy(lowered))

                    run_proc = _run_cpp_cli("run", lowered, tmp_dir, f"{case.name}.lowered")
                    self.assertEqual(
                        run_proc.returncode,
                        0,
                        f"{case.name} run failed (rc={run_proc.returncode}): {run_proc.stderr}",
                    )
                    self.assertEqual(run_proc.stderr, "")
                    self.assertTrue(run_proc.stdout.endswith("\n"))
                    self.assertEqual(run_proc.stdout[:-1], expected_run_bytes)

                    occ_proc = _run_cpp_cli("occupancy", lowered, tmp_dir, f"{case.name}.lowered")
                    self.assertEqual(
                        occ_proc.returncode,
                        0,
                        f"{case.name} occupancy failed (rc={occ_proc.returncode}): {occ_proc.stderr}",
                    )
                    self.assertEqual(occ_proc.stderr, "")
                    self.assertTrue(occ_proc.stdout.endswith("\n"))
                    self.assertEqual(occ_proc.stdout[:-1], expected_occ_bytes)

    def test_cpp_matches_reference_on_200_fuzz_plans(self) -> None:
        _require_cpp(self)
        rng = random.Random(20261210)
        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            lowered_path = tmp_dir / "fuzz.lowered"
            for i in range(200):
                plan, profile = _generate_random_legal_case(rng, i)
                lowered = lower_fixture(plan, profile)
                ref_bytes = _compact_json(ref_run(lowered))
                occ_bytes = _compact_json(ref_occupancy(lowered))

                lowered_path.write_text(lowered, encoding="utf-8")
                run_proc = subprocess.run(
                    [str(ENGINE_BIN), "run", str(lowered_path)],
                    cwd=REPO_ROOT,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(
                    run_proc.returncode,
                    0,
                    f"Fuzz case {i} C++ failed (rc={run_proc.returncode}): {run_proc.stderr}\n{lowered}",
                )
                self.assertEqual(
                    run_proc.stdout.rstrip("\n"),
                    ref_bytes,
                    f"Fuzz case {i} run mismatch:\nlowered:\n{lowered}",
                )

                occ_proc = subprocess.run(
                    [str(ENGINE_BIN), "occupancy", str(lowered_path)],
                    cwd=REPO_ROOT,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(occ_proc.returncode, 0)
                self.assertEqual(
                    occ_proc.stdout.rstrip("\n"),
                    occ_bytes,
                    f"Fuzz case {i} occupancy mismatch:\nlowered:\n{lowered}",
                )

    def test_cpp_matches_reference_on_mixed_deadlock_fuzz(self) -> None:
        _require_cpp(self)
        rng = random.Random(20261211)
        with TemporaryDirectory() as tmp:
            lowered_path = Path(tmp) / "fuzz_deadlock.lowered"
            for i in range(40):
                plan, profile = _generate_random_legal_case(rng, i, allow_deadlock=True)
                lowered = lower_fixture(plan, profile)
                lowered_path.write_text(lowered, encoding="utf-8")

                ref_err: str | None = None
                ref_bytes: str | None = None
                try:
                    ref_bytes = _compact_json(ref_run(lowered))
                except EngineError as exc:
                    ref_err = str(exc)

                proc = subprocess.run(
                    [str(ENGINE_BIN), "run", str(lowered_path)],
                    cwd=REPO_ROOT,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if ref_err is not None:
                    self.assertEqual(proc.returncode, 2, f"Fuzz deadlock {i} C++ rc={proc.returncode}:\n{lowered}")
                    self.assertEqual(proc.stdout, "")
                    prefix = ref_err.split(":", 1)[0] + ":"
                    self.assertIn(prefix, proc.stderr, f"Fuzz deadlock {i} cycle mismatch: ref={ref_err!r}, cpp={proc.stderr!r}\n{lowered}")
                else:
                    self.assertEqual(proc.returncode, 0, f"Fuzz case {i} C++ error: {proc.stderr}\n{lowered}")
                    self.assertEqual(proc.stdout.rstrip("\n"), ref_bytes)


class TestLabelPermutationInvariance(unittest.TestCase):
    """Renaming labels, template IDs, grid IDs and tokens leaves lowered plan and predictions identical."""

    def _cases(self) -> list:
        return [
            fixture_grid_skip_backfill(),
            fixture_occupancy_tie_break(),
            fixture_cross_stream_and_same_stream(),
            fixture_mixed_template_partition_placement(),
        ]

    def test_label_and_id_renaming_invariance_reference(self) -> None:
        for case in self._cases():
            with self.subTest(case=case.name):
                renamed_plan = _rename_plan_labels_and_ids(case.plan)
                orig_lowered = lower_fixture(case.plan, case.profile)
                renamed_lowered = lower_fixture(renamed_plan, case.profile)
                self.assertEqual(orig_lowered, renamed_lowered)
                self.assertEqual(_compact_json(ref_run(orig_lowered)), _compact_json(ref_run(renamed_lowered)))

    def test_label_and_id_renaming_invariance_cpp(self) -> None:
        _require_cpp(self)
        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for case in self._cases():
                with self.subTest(case=case.name):
                    renamed_plan = _rename_plan_labels_and_ids(case.plan)
                    orig_lowered = lower_fixture(case.plan, case.profile)
                    renamed_lowered = lower_fixture(renamed_plan, case.profile)
                    p1 = _run_cpp_cli("run", orig_lowered, tmp_dir, f"{case.name}_orig.lowered")
                    p2 = _run_cpp_cli("run", renamed_lowered, tmp_dir, f"{case.name}_ren.lowered")
                    self.assertEqual(p1.returncode, 0)
                    self.assertEqual(p2.returncode, 0)
                    self.assertEqual(p1.stdout, p2.stdout)


class TestErrorsAndDeadlock(unittest.TestCase):
    """Verify exit code 2 and error messages on deadlock and corrupted lowered files."""

    def _corruptions(self) -> list[tuple[str, str]]:
        base_case = fixture_cross_stream_and_same_stream()
        valid_lowered = lower_fixture(base_case.plan, base_case.profile)
        valid_lines = valid_lowered.strip().split("\n")

        def lower_simple(ops: list[dict], *, threads: int = 32, roles: list[dict] | None = None, grids: list[dict] | None = None, profile: dict | None = None) -> str:
            if roles is None:
                roles = [make_role(1, ops)]
            if grids is None:
                grids = [make_grid("g", "T")]
            if profile is None:
                profile = make_profile()
            return lower_fixture(
                make_plan(templates={"T": make_template(threads=threads, roles=roles)}, grids=grids),
                profile,
            )

        return [
            ("empty_file", ""),
            ("bad_header", "\n".join(["wrong.header.v1", *valid_lines[1:]]) + "\n"),
            ("missing_end", "\n".join(valid_lines[:-1]) + "\n"),
            ("trailing_garbage", valid_lowered + "extra 1 2 3\n"),
            ("unknown_tag", valid_lowered.replace("units ", "bogus ")),
            ("wrong_profile_fields", "\n".join([valid_lines[0], valid_lines[1] + " 99", *valid_lines[2:]]) + "\n"),
            ("bad_warp_size", valid_lowered.replace(" 32 ", " 64 ", 1)),
            (
                "non_divisible_regs",
                lower_simple([], profile=make_profile(partitions_per_sm=2, regs_per_sm=2048)).replace(" 2048 ", " 2049 ", 1),
            ),
            (
                "out_of_range_unit_idx",
                lower_simple([op_issue("u0")]).replace("op 0 0 1 -1 0 0", "op 0 5 1 -1 0 0"),
            ),
            (
                "out_of_range_grid_after",
                lower_simple([]).replace("grid 0 0 1 0", "grid 0 0 1 1 0"),
            ),
            ("double_space", valid_lowered.replace("units ", "units  ", 1)),
            (
                "negative_token_dep",
                lower_simple([op_issue("u0", token="t"), op_wait(["t"])]).replace("op 1 0 0 -1 0 1 0", "op 1 0 0 -1 0 1 -1"),
            ),
            (
                "barrier_warps_gt_cta_warps",
                lower_simple([op_barrier(0, 1)]).replace("op 2 0 1 -1 0 0", "op 2 0 2 -1 0 0"),
            ),
            (
                "duplicate_deps_wait",
                lower_simple([op_issue("u0", token="t"), op_wait(["t"])]).replace("op 1 0 0 -1 0 1 0", "op 1 0 0 -1 0 2 0 0"),
            ),
            (
                "duplicate_deps_issue",
                lower_simple([op_issue("u0", token="t"), op_issue("u0", after=["t"])]).replace("op 0 0 1 -1 0 1 0", "op 0 0 1 -1 0 2 0 0"),
            ),
            (
                "duplicate_grid_after",
                lower_simple([], grids=[make_grid("g0", "T"), make_grid("g1", "T", after=["g0"])]).replace(
                    "grid 0 0 1 1 0", "grid 0 0 1 2 0 0"
                ),
            ),
            (
                "slot_redefined",
                lower_simple([op_issue("u0", token="t0"), op_issue("u0", token="t1")]).replace("op 0 0 1 1 0 0", "op 0 0 1 0 0 0"),
            ),
            (
                "forward_reference",
                lower_simple([op_issue("u0", token="t0"), op_wait(["t0"])])
                .replace("op 0 0 1 0 0 0\nop 1 0 0 -1 0 1 0", "op 1 0 0 -1 0 1 0\nop 0 0 1 0 0 0"),
            ),
            (
                "self_reference",
                lower_simple([op_issue("u0", token="t0")]).replace("op 0 0 1 0 0 0", "op 0 0 1 0 0 1 0"),
            ),
            (
                "slot_used_after_loop",
                lower_simple([op_loop(1, [op_issue("u0", token="t0")]), op_issue("u0")]).replace(
                    "op 0 0 1 -1 0 0", "op 1 0 0 -1 0 1 0"
                ),
            ),
            (
                "non_contiguous_role_ops_gap",
                lower_simple(
                    [],
                    threads=64,
                    roles=[make_role(1, [op_issue("u0")]), make_role(1, [op_issue("u0")])],
                ).replace("role 1 0 1\nrole 1 1 1", "role 1 0 1\nrole 1 0 1"),
            ),
            (
                "non_contiguous_role_ops_order",
                lower_simple(
                    [],
                    threads=64,
                    roles=[make_role(1, [op_issue("u0")]), make_role(1, [op_issue("u0")])],
                ).replace("role 1 0 1\nrole 1 1 1", "role 1 1 1\nrole 1 0 1"),
            ),
            (
                "integer_gt_int32_max",
                lower_simple([]).replace("grid 0 0 1 0", "grid 0 0 2147483648 0"),
            ),
            (
                "barriers_per_cta_gt_1024",
                lower_simple([], profile=make_profile(barriers_per_cta=1024)).replace(" 1024 ", " 1025 ", 1),
            ),
        ]

    def test_cpp_deadlock_exit_2(self) -> None:
        _require_cpp(self)
        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for case in deadlock_fixtures():
                with self.subTest(case=case.name):
                    lowered = lower_fixture(case.plan, case.profile)
                    proc = _run_cpp_cli("run", lowered, tmp_dir, f"{case.name}.lowered")
                    self.assertEqual(proc.returncode, 2)
                    self.assertEqual(proc.stdout, "")
                    self.assertIn(case.expected_error or "deadlock at cycle", proc.stderr)

    def test_corrupted_lowered_files_rejected_reference(self) -> None:
        for label, bad_text in self._corruptions():
            with self.subTest(corruption=label):
                with self.assertRaises(EngineError):
                    ref_run(bad_text)
                with self.assertRaises(EngineError):
                    ref_occupancy(bad_text)

    def test_corrupted_lowered_files_rejected_cpp(self) -> None:
        _require_cpp(self)
        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for label, bad_text in self._corruptions():
                with self.subTest(corruption=label):
                    for cmd in ("run", "occupancy"):
                        proc = _run_cpp_cli(cmd, bad_text, tmp_dir, f"bad_{label}.lowered")
                        self.assertEqual(
                            proc.returncode,
                            2,
                            f"{label} ({cmd}) expected exit 2, got {proc.returncode}; stdout={proc.stdout!r}",
                        )
                        self.assertEqual(proc.stdout, "")
                        self.assertTrue(proc.stderr.strip(), f"{label} ({cmd}) missing stderr message")


class TestScalingBoundedMemory(unittest.TestCase):
    """Verify increasing CTAs at fixed occupancy keeps C++ runtime fast and peak RSS bounded."""

    def test_100k_ctas_bounded_rss_and_runtime(self) -> None:
        _require_cpp(self)
        profile = make_profile(
            sms=170,
            partitions_per_sm=4,
            max_blocks_per_sm=1,
            max_warps_per_sm=8,
            regs_per_sm=16384,
            cta_dispatch_per_cycle=256,
        )

        def measure_child(ctas: int, tmp_dir: Path) -> tuple[dict, int, float]:
            plan = make_plan(
                labels={"scaling_ctas": ctas},
                templates={"T": make_template(threads=32, roles=[make_role(1, [op_issue("u0", n=2)])])},
                grids=[make_grid("g0", "T", ctas=ctas)],
            )
            lowered = lower_fixture(plan, profile)
            lpath = tmp_dir / f"scale_{ctas}.lowered"
            lpath.write_text(lowered, encoding="utf-8")

            # Run in an isolated Python child so resource.getrusage(RUSAGE_CHILDREN)
            # measures strictly this single sm120-engine invocation.
            probe_code = (
                "import resource, subprocess, sys, time\n"
                "t0 = time.monotonic()\n"
                "p = subprocess.run(sys.argv[1:], capture_output=True, text=True)\n"
                "dt = time.monotonic() - t0\n"
                "rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss\n"
                "if p.returncode != 0:\n"
                "    sys.stderr.write(p.stderr)\n"
                "    sys.exit(p.returncode)\n"
                "print(f'{rss}\\t{dt:.6f}\\t{p.stdout.strip()}')\n"
            )
            res = subprocess.run(
                [sys.executable, "-B", "-c", probe_code, str(ENGINE_BIN), "run", str(lpath)],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, f"Scaling {ctas} CTAs failed: {res.stderr}")
            rss_s, dt_s, out_json = res.stdout.strip().split("\t", 2)
            return json.loads(out_json), int(rss_s), float(dt_s)

        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            out_1k, rss_1k, dt_1k = measure_child(1_000, tmp_dir)
            out_100k, rss_100k, dt_100k = measure_child(100_000, tmp_dir)

        self.assertEqual(sum(out_1k["ctas_per_sm"]), 1_000)
        self.assertEqual(sum(out_100k["ctas_per_sm"]), 100_000)
        self.assertEqual(out_1k["peak_resident_ctas"], 170)
        self.assertEqual(out_100k["peak_resident_ctas"], 170)
        self.assertEqual(out_100k["templates"][0]["stalls"]["issued"], 200_000)
        # 100k CTAs on 170 SMs = ceil(100000 / 170) = 589 waves * 3 cycles - 1 = 1766 cycles
        # (each 170-CTA wave takes 2 issue cycles + 1 retire cycle, with 1-cycle gap between waves).
        self.assertEqual(out_100k["cycles"], 589 * 3 - 1)
        self.assertLess(dt_100k, 10.0, f"100k CTA simulation took too long: {dt_100k:.2f}s")
        # Peak RSS for 100k CTAs must stay bounded close to 1k CTAs (allow modest noise margin).
        self.assertLessEqual(
            rss_100k,
            max(rss_1k * 2, rss_1k + (16 * 1024 * 1024 if sys.platform == "darwin" else 16 * 1024)),
            f"Peak RSS grew excessively from 1k ({rss_1k}) to 100k ({rss_100k}) CTAs",
        )


if __name__ == "__main__":
    unittest.main()
