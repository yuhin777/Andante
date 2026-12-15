"""Stage continuous ATTENTION_ONLY cluster maps using the sealed T4 bank interfaces."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

from module_screen import SEALS, digest, write


def require(value, reason):
    if not value:
        raise ValueError(reason)


# A reviewed cache uses one row for both directions. Re-create the
# original overlay before accepting the replacement, including masks.
CACHE_ROWS = {
    "openbpu4_l1d_cache.sv": ("64", "63", "set_idx",
        "44c66350c14ebf18c7aa40a002c5500d019a9a2c5fba5a386f765d4ac0e0d33d"),
    "openbpu4_l2_cache.sv": ("Sets", "Sets-1", "index",
        "9aed38cccfa74a58aec4d46217624e2328faf6c6ecde4713fc2b6c988cfdb79b"),
}


def cache_binding(source, words, last, read, write):
    declaration = f'    (* ram_style = "block" *) logic [511:0] data_mem [0:{last}];'
    array = f"""    always_ff @(posedge clk) begin
      if (data_re) data_rdata_q <= data_mem[{read}];
      if (data_we) begin
        for (int b = 0; b < 64; b++) begin
          if (data_wstrb[b]) data_mem[{write}][8*b +: 8] <= data_wdata[8*b +: 8];
        end
      end
    end"""
    instance = f"""    ob4_logical_bank #(.WORDS({words}), .WIDTH(512)) ram (
      .clk, .re(data_re), .ra({read}), .rd(data_rdata_q),
      .we(data_we), .wa({write}), .wd(data_wdata), .mask(data_wstrb)
    );"""
    require(source.count(declaration) == 1 and source.count(array) == 1, "Review cache RAM")
    result = source.replace(declaration, "").replace(array, instance)
    require("data_mem" not in result, "Unbound cache port")
    return result


def rebind_cache(path, data, bound, overlays):
    name = path.name
    require(name in CACHE_ROWS, f"Review new SRAM binding in {name}")
    words, last, read, approved = CACHE_ROWS[name]
    require(hashlib.sha256(data).hexdigest() == approved, f"Review cache RTL in {name}")
    old = cache_binding(path.read_text(), words, last, read, "data_waddr")
    require(old == (bound / name).read_text(), f"Cannot reproduce original binding in {name}")
    bank = cache_binding(data.decode(), words, last, "data_addr", "data_addr")
    (bound / name).write_text(bank)
    overlays["sources"][name] = dict(original=approved, bound=digest(bound / name))


def stage(archive, dest, revision):
    src = archive / "inputs-t4"
    manifest = src / "SHA256SUMS"
    require(digest(manifest) == SEALS["inputs-t4"], "Review changed T4 inputs")
    dest.mkdir(parents=True)
    # Start from sealed sources and check any new cache overlay below.
    for row in manifest.read_text().splitlines():
        expected, name = row.split(maxsplit=1)
        old, new = src / name, dest / name
        require(digest(old) == expected, name)
        new.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(old, new)
    release = dest / "design/release.json"
    d = json.loads(release.read_text())
    repo = Path(__file__).resolve().parents[4]

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=repo)

    sha = git("rev-parse", "--verify", "--end-of-options", revision + "^{commit}").decode().strip()
    parent = d["git_sha"]
    git("merge-base", "--is-ancestor", parent, sha)
    require(sha != parent, "T4 has no attention profile")
    require(set(d["sha256"]) == set(d["sources"] + d["support"]), "Review source closure")
    bound = dest / "bound"
    overlays = json.loads((bound / "overlays.json").read_text())
    changed = {}
    for name, old in d["sha256"].items():
        data = git("cat-file", "blob", f"{sha}:{name}")
        new = hashlib.sha256(data).hexdigest()
        if new == old:
            continue
        require(name not in d["support"], f"Review FPU recipe or source order change in {name}")
        if Path(name).name in overlays["sources"]:
            rebind_cache(dest / "design" / name, data, bound, overlays)
        (dest / "design" / name).write_bytes(data)
        changed[name] = {"before": old, "after": new}
        d["sha256"][name] = new
    require(any(n.endswith("openbpu4_cluster_top.sv") for n in changed), "Missing candidate top")
    require(len(overlays["sources"]) == 7, "Unexpected overlay count")
    for name, hashes in overlays["sources"].items():
        names = [n for n in d["sources"] if Path(n).name == name]
        require(len(names) == 1 and d["sha256"][names[0]] == hashes["original"] and
                digest(bound / name) == hashes["bound"], name)
    for key in ("changed", "functional_base", "baseline_manifest_sha256"):
        d.pop(key, None)
    d.update(git_sha=sha, parent_git_sha=parent, parent_manifest_sha256=digest(release),
             changed_vs_parent=changed, role="Continuous attention cluster screen",
             service="Both arms share 5000 ps external service slots. See v2/absolute-service.md in E12.",
             contents="Two cores, four warp contexts, X64 and F32 register storage. T4 payload macros.",
             exclusions=["Pre-layout timing screen only. No activity, clock tree or route."],
             verification="Check candidate replay evidence separately.", results="Local E13 results",
             test=d["test"].replace("--top-module openbpu4_xrt",
                                    "--top-module openbpu4_xrt \"-GATTENTION_ONLY=1'b1\""))
    d["parameters"]["ATTENTION_ONLY"] = 1
    write(release, d)
    overlays["git_sha"] = sha
    write(bound / "overlays.json", overlays)
    scripts = []
    for arm, bit in (("native", 0), ("andante", 1)):
        build = dict(d, parameters=dict(d["parameters"], ENABLE_FOLD=bit))
        write(bound / f"{arm}.json", build)
        script = bound / f"{arm}.ys"
        old = script.read_text()
        option = f"-G ENABLE_FOLD={bit}"
        require(old.count(option) == 1 and "ATTENTION_ONLY" not in old, "Review mapping parameters")
        new = old.replace(option, option + " -G ATTENTION_ONLY=1")
        script.write_text(new)
        scripts.append(new.replace(option, "-G ENABLE_FOLD=ARM"))
    require(scripts[0] == scripts[1], "Different arm scripts")
    write(bound / "hashes.json", {f.name: digest(f) for f in sorted(bound.iterdir())
                                  if f.name != "hashes.json"})
    subprocess.run([sys.executable, "-B", "-c", "from partition import verify_arm\n"
                    "for arm in ('native', 'andante'):\n"
                    "    print(arm, verify_arm(arm)['parameters'])"], cwd=dest, check=True)
    shutil.copyfile(Path(__file__).with_name("cluster_screen.py"), dest / "cluster_screen.py")
    (dest / "SHA256SUMS").write_text("".join(
        f"{digest(p)}  {p.relative_to(dest)}\n" for p in sorted(dest.rglob("*")) if p.is_file()))
    print(sha, len(changed), "RTL replacements", digest(dest / "SHA256SUMS"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("revision")
    args = parser.parse_args()
    stage(args.archive.resolve(), args.dest.resolve(), args.revision)
