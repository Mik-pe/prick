#!/usr/bin/env python3
"""Build & run bench/dunder (AoS + SoA4 separately), save JSON, and compare vs rivals."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RIVALS_DIR = HERE.parent / "rivals"
COMPARE_PY = RIVALS_DIR / "compare.py"
RIVALS_JSON = RIVALS_DIR / "results.json"
DUNDER = "/Users/mikpe/.local/bin/dunder"


def build():
    cmd = [DUNDER, "build", "--symbols"]
    print(f"[cmd] {' '.join(cmd)}", file=sys.stderr)
    subprocess.run(cmd, cwd=HERE, check=True)


def run_mode(mode: str, out_path: Path):
    exe = HERE / "build" / "arm64-macos" / "prick-bench"
    if not exe.exists():
        # Check fallback output name
        candidates = sorted((HERE / "build").glob("*")) if (HERE / "build").exists() else []
        sys.exit(f"Built binary not found at {exe}; build/ contains: {candidates}")
    print(f"[cmd] {exe} {mode}", file=sys.stderr)
    proc = subprocess.run([str(exe), mode], check=True, text=True, capture_output=True)
    # Validate JSON cleanly before writing
    data = json.loads(proc.stdout)
    out_path.write_text(json.dumps(data, indent=2) + "\n")
    print(f"[ok] Wrote {out_path}", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-build", action="store_true")
    ap.add_argument("--mode", choices=["aos", "soa", "both"], default="both")
    ap.add_argument("--compare", action="store_true", default=True)
    args = ap.parse_args()

    if not args.no_build:
        build()

    aos_json = HERE / "results_dunder.json"
    soa_json = HERE / "results_dunder_soa.json"

    if args.mode in ("aos", "both"):
        run_mode("aos", aos_json)
        if args.compare:
            print("\n=== DUNDER AoS vs RIVALS ===", flush=True)
            subprocess.run([
                sys.executable, str(COMPARE_PY), str(aos_json),
                "--rivals", str(RIVALS_JSON),
                "--compare", "glam", "glam_vec3a", "nalgebra", "glm_neon", "cglm", "eigen", "hmm", "swift_simd", "swift_simd_unchecked",
            ], check=False)

    if args.mode in ("soa", "both"):
        run_mode("soa", soa_json)
        if args.compare:
            print("\n=== DUNDER SoA4/AoSoA4 (separate!) vs RIVALS ===", flush=True)
            subprocess.run([
                sys.executable, str(COMPARE_PY), str(soa_json),
                "--rivals", str(RIVALS_JSON),
                "--compare", "glam", "glam_vec3a", "nalgebra", "glm_neon", "cglm", "eigen", "hmm", "swift_simd", "swift_simd_unchecked",
            ], check=False)


if __name__ == "__main__":
    main()
