#!/usr/bin/env python3
"""Compare a candidate benchmark JSON (e.g., prick) against bench/rivals/results.json.

Accepts candidate JSON in any of these shapes:
  1. {"libraries": {"dunder": {"workloads": {"<name>": {"median_ns_per_op": ..., "checksum": ..., "abs_sum": ...}}}}}
  2. {"workloads": {"<name>": {"median_ns_per_op": ..., ...}}}   (uses --name, default "prick")
  3. {"<name>": {"median_ns_per_op": ..., ...}}                  (flat map, uses --name)

Speedup ratio = rival_median_ns / candidate_median_ns (>1.00x means candidate is FASTER).
"""
import argparse
import json
import math
import sys
from pathlib import Path

DEFAULT_RIVALS = Path(__file__).resolve().parent / "results.json"


def load_candidate(path: Path, default_name: str):
    data = json.loads(path.read_text())
    if "libraries" in data and isinstance(data["libraries"], dict):
        name = next(iter(data["libraries"].keys()))
        return name, data["libraries"][name]["workloads"]
    if "workloads" in data and isinstance(data["workloads"], dict):
        return data.get("name", default_name), data["workloads"]
    return default_name, data


def geomean(vals):
    pos = [v for v in vals if v > 0 and math.isfinite(v)]
    if not pos:
        return float("nan")
    return math.exp(sum(math.log(v) for v in pos) / len(pos))


def main():
    ap = argparse.ArgumentParser(description="Compare candidate math bench JSON vs rivals.")
    ap.add_argument("candidate", help="Path to candidate JSON (e.g. prick results.json)")
    ap.add_argument("--rivals", default=str(DEFAULT_RIVALS), help="Path to rivals results.json")
    ap.add_argument("--name", default="prick", help="Display name if not embedded in JSON")
    ap.add_argument("--compare", nargs="*", default=None, help="Subset of rival library names")
    ap.add_argument("--tol", type=float, default=1e-4, help="Relative checksum tolerance (default 1e-4)")
    ap.add_argument("--json-out", default=None, help="Optional JSON summary output path")
    args = ap.parse_args()

    rivals_doc = json.loads(Path(args.rivals).read_text())
    rivals_libs = rivals_doc["libraries"]
    workloads = rivals_doc["workloads"]
    rival_names = args.compare if args.compare else [
        n for n in ["glam", "glam_vec3a", "nalgebra", "glm_default", "glm_neon", "cglm", "eigen", "hmm", "swift_simd", "swift_simd_unchecked"]
        if n in rivals_libs
    ]
    for n in rival_names:
        if n not in rivals_libs:
            sys.exit(f"Unknown rival '{n}'. Available: {', '.join(rivals_libs.keys())}")

    cand_name, cand_w = load_candidate(Path(args.candidate), args.name)
    ref_w = rivals_libs["glam"]["workloads"] if "glam" in rivals_libs else rivals_libs[rival_names[0]]["workloads"]

    # Header
    cols = [f"{'workload':<30}", f"{cand_name:>10}"] + [f"{'vs ' + r:>12}" for r in rival_names] + [f"{'chk':>5}"]
    header = "  ".join(cols)
    print(header)
    print("-" * len(header))

    ratios_by_rival = {r: [] for r in rival_names}
    wins_by_rival = {r: 0 for r in rival_names}
    summary_rows = []
    chk_fails = 0

    for w in workloads:
        if w not in cand_w:
            continue
        entry = cand_w[w]
        c_ns = entry["median_ns_per_op"] if isinstance(entry, dict) else float(entry)
        row = [f"{w:<30}", f"{c_ns:>8.2f}ns"]
        row_ratios = {}
        for r in rival_names:
            r_ns = rivals_libs[r]["workloads"][w]["median_ns_per_op"]
            ratio = r_ns / c_ns if c_ns > 0 else float("nan")
            ratios_by_rival[r].append(ratio)
            if ratio >= 1.0:
                wins_by_rival[r] += 1
            row_ratios[r] = ratio
            row.append(f"{ratio:>11.2f}x")

        chk_str = "n/a"
        if isinstance(entry, dict) and "checksum" in entry:
            cs = entry["checksum"]
            rcs = ref_w[w]["checksum"]
            rab = ref_w[w].get("abs_sum", abs(rcs))
            if not math.isfinite(cs):
                chk_str = "NAN"
                chk_fails += 1
            elif w == "frustum_cull_spheres":
                ok = int(round(cs)) == int(round(rcs))
                chk_str = "OK" if ok else "FAIL"
                if not ok:
                    chk_fails += 1
            else:
                tol = 5e-3 if w in ("mat4_mul_chain", "quat_mul_chain") else args.tol
                rel = abs(cs - rcs) / max(1.0, rab)
                ok = rel <= tol
                chk_str = "OK" if ok else "FAIL"
                if not ok:
                    chk_fails += 1
        row.append(f"{chk_str:>5}")
        print("  ".join(row))
        summary_rows.append({"workload": w, "candidate_ns": c_ns, "ratios": row_ratios, "checksum_status": chk_str})

    print("-" * len(header))
    gm_row = [f"{'GEOMEAN speedup':<30}", f"{'':>10}"]
    win_row = [f"{'Wins (>=1.00x)':<30}", f"{'':>10}"]
    geomeans = {}
    for r in rival_names:
        gm = geomean(ratios_by_rival[r])
        geomeans[r] = gm
        gm_row.append(f"{gm:>11.2f}x")
        n_w = len(ratios_by_rival[r])
        win_row.append(f"{wins_by_rival[r]:>8}/{n_w:<3}")
    gm_row.append(f"{'':>5}")
    win_row.append(f"{'':>5}")
    print("  ".join(gm_row))
    print("  ".join(win_row))
    if chk_fails:
        print(f"\n[WARNING] {chk_fails} workload checksum check(s) failed!", file=sys.stderr)

    if args.json_out:
        Path(args.json_out).write_text(json.dumps({
            "candidate": cand_name,
            "rivals": rival_names,
            "geomean_speedup": geomeans,
            "wins": {r: [wins_by_rival[r], len(ratios_by_rival[r])] for r in rival_names},
            "checksum_failures": chk_fails,
            "rows": summary_rows,
        }, indent=2) + "\n")

    if chk_fails:
        sys.exit(2)


if __name__ == "__main__":
    main()
