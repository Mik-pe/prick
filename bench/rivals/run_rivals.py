#!/usr/bin/env python3
"""Build (optionally), run, verify checksums, and save results.json for all rival benchmarks."""
import argparse
import datetime
import json
import math
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUST_DIR = ROOT / "rust"
CPP_DIR = ROOT / "cpp"
VENDOR_DIR = ROOT / "vendor"
OUT_JSON = ROOT / "results.json"

WORKLOADS = [
    "vec3_dot_batch",
    "vec3_cross_batch",
    "vec3_normalize_batch",
    "vec4_dot_batch",
    "vec4_fma_batch",
    "mat4_mul_chain",
    "mat4_mul_batch",
    "mat4_mul_vec4_batch",
    "mat4_transform_point3_batch",
    "mat4_inverse_general_batch",
    "mat4_inverse_affine_batch",
    "mat4_transpose_batch",
    "mat4_perspective_look_at_batch",
    "quat_mul_chain",
    "quat_mul_batch",
    "quat_normalize_batch",
    "quat_rotate_vec3_batch",
    "quat_slerp_batch",
    "quat_to_mat4_batch",
    "mat4_from_trs_batch",
    "skinning_pipeline",
    "frustum_cull_spheres",
    "aabb_transform_batch",
]

CHAIN_WORKLOADS = {"mat4_mul_chain", "quat_mul_chain"}


def run_cmd(cmd, cwd=None, env=None, capture=False):
    print(f"[cmd] {' '.join(cmd)}", file=sys.stderr)
    return subprocess.run(cmd, cwd=cwd, env=env, check=True, text=True, capture_output=capture)


def build_all():
    env = os.environ.copy()
    env["RUSTFLAGS"] = "-C target-cpu=native"
    run_cmd(["cargo", "build", "--release"], cwd=RUST_DIR, env=env)

    bin_dir = CPP_DIR / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    glm_inc = str(VENDOR_DIR / "glm")
    cglm_inc = str(VENDOR_DIR / "cglm" / "include")
    eigen_inc = str(VENDOR_DIR / "eigen")
    hmm_inc = str(VENDOR_DIR / "HandmadeMath")

    run_cmd([
        "clang++", "-std=c++17", "-O3", "-mcpu=native", "-DNDEBUG",
        f"-I{glm_inc}", '-DBENCH_LIB_NAME="glm_default"',
        "bench_glm.cpp", "-o", "bin/bench_glm_default",
    ], cwd=CPP_DIR)
    run_cmd([
        "clang++", "-std=c++17", "-O3", "-mcpu=native", "-DNDEBUG",
        "-DGLM_FORCE_NEON", "-DGLM_FORCE_DEFAULT_ALIGNED_GENTYPES",
        f"-I{glm_inc}", '-DBENCH_LIB_NAME="glm_neon"',
        "bench_glm.cpp", "-o", "bin/bench_glm_neon",
    ], cwd=CPP_DIR)
    run_cmd([
        "clang", "-std=c11", "-O3", "-mcpu=native", "-DNDEBUG",
        f"-I{cglm_inc}", "bench_cglm.c", "-lm", "-o", "bin/bench_cglm",
    ], cwd=CPP_DIR)
    run_cmd([
        "clang++", "-std=c++17", "-O3", "-mcpu=native", "-DNDEBUG",
        f"-I{eigen_inc}", "bench_eigen.cpp", "-o", "bin/bench_eigen",
    ], cwd=CPP_DIR)
    run_cmd([
        "clang", "-std=c11", "-O3", "-mcpu=native", "-DNDEBUG",
        f"-I{hmm_inc}", "bench_hmm.c", "-lm", "-o", "bin/bench_hmm",
    ], cwd=CPP_DIR)


    swift_inc = str(ROOT / "swift" / "bridge.h")
    swift_src = str(ROOT / "swift" / "bench_swift_simd.swift")
    swift_bin_dir = ROOT / "swift" / "bin"
    swift_bin_dir.mkdir(parents=True, exist_ok=True)
    run_cmd([
        "swiftc", "-O", "-whole-module-optimization",
        "-import-objc-header", swift_inc,
        swift_src, "-o", str(swift_bin_dir / "bench_swift_simd"),
    ])
    run_cmd([
        "swiftc", "-Ounchecked", "-whole-module-optimization",
        "-import-objc-header", swift_inc,
        swift_src, "-o", str(swift_bin_dir / "bench_swift_simd_unchecked"),
    ])


def get_sys_meta():
    def sysctl(key):
        try:
            return subprocess.check_output(["sysctl", "-n", key], text=True).strip()
        except Exception:
            return "unknown"

    rustc_v = subprocess.check_output(["rustc", "--version"], text=True).strip()
    clang_v = subprocess.check_output(["clang++", "--version"], text=True).splitlines()[0].strip()
    swift_v = subprocess.check_output(["swiftc", "--version"], text=True).splitlines()[0].strip()
    return {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "os": platform.platform(),
        "arch": platform.machine(),
        "cpu_brand": sysctl("machdep.cpu.brand_string"),
        "perf_l1d_bytes": int(sysctl("hw.perflevel0.l1dcachesize")) if sysctl("hw.perflevel0.l1dcachesize").isdigit() else None,
        "perf_l2_bytes": int(sysctl("hw.perflevel0.l2cachesize")) if sysctl("hw.perflevel0.l2cachesize").isdigit() else None,
        "eff_l1d_bytes": int(sysctl("hw.perflevel1.l1dcachesize")) if sysctl("hw.perflevel1.l1dcachesize").isdigit() else None,
        "eff_l2_bytes": int(sysctl("hw.perflevel1.l2cachesize")) if sysctl("hw.perflevel1.l2cachesize").isdigit() else None,
        "mem_bytes": int(sysctl("hw.memsize")) if sysctl("hw.memsize").isdigit() else None,
        "rustc_version": rustc_v,
        "rust_flags": "-C opt-level=3 -C target-cpu=native -C lto=fat -C codegen-units=1",
        "clang_version": clang_v,
        "c_cpp_flags": "-O3 -mcpu=native -DNDEBUG",
        "swift_version": swift_v,
        "swift_flags": "-O -whole-module-optimization (plus separate -Ounchecked -whole-module-optimization)",
        "clock_c_cpp": "clock_gettime(CLOCK_MONOTONIC_RAW)",
        "clock_rust": "std::time::Instant",
        "warmup_samples": 5,
        "timed_samples": 15,
        "target_sample_ns": 2_500_000,
        "p95_method": "sorted[int(0.95 * (n - 1))]",
        "skipped": {
            "DirectXMath": "Windows SDK / sal.h target; skipped cleanly on macOS arm64-apple-darwin"
        },
    }


def verify_checksums(libraries):
    ref = libraries["glam"]["workloads"]
    errors = []
    warnings = []
    for lib_name, lib_data in libraries.items():
        wmap = lib_data["workloads"]
        for w in WORKLOADS:
            if w not in wmap:
                errors.append(f"{lib_name}/{w}: MISSING workload")
                continue
            cs = wmap[w]["checksum"]
            ab = wmap[w]["abs_sum"]
            if not math.isfinite(cs) or not math.isfinite(ab):
                errors.append(f"{lib_name}/{w}: NaN/Inf checksum ({cs}, {ab})")
                continue
            if lib_name == "glam":
                continue
            rcs = ref[w]["checksum"]
            rab = ref[w]["abs_sum"]
            denom = max(1.0, rab)
            rel_cs = abs(cs - rcs) / denom
            rel_ab = abs(ab - rab) / denom
            if w == "frustum_cull_spheres":
                if int(round(cs)) != int(round(rcs)):
                    errors.append(f"{lib_name}/{w}: count {cs} != glam {rcs}")
            else:
                tol = 5e-3 if w in CHAIN_WORKLOADS else 1e-4
                if rel_cs > tol or rel_ab > tol:
                    msg = f"{lib_name}/{w}: rel_cs={rel_cs:.3e} rel_ab={rel_ab:.3e} (val={cs:.6e} ref={rcs:.6e}, abs={ab:.6e} ref_abs={rab:.6e})"
                    errors.append(msg)
                elif rel_cs > 1e-5 or rel_ab > 1e-5:
                    warnings.append(f"{lib_name}/{w}: rel_cs={rel_cs:.3e} rel_ab={rel_ab:.3e}")
    return errors, warnings


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true", help="Compile all rival binaries before running")
    ap.add_argument("--out", default=str(OUT_JSON), help="Output JSON path")
    args = ap.parse_args()

    if args.build:
        build_all()

    target_dir = Path(os.environ.get("CARGO_TARGET_DIR", str(RUST_DIR / "target")))
    rust_bin = target_dir / "release" / "rivals-rust"
    cpp_bins = [
        CPP_DIR / "bin" / "bench_glm_default",
        CPP_DIR / "bin" / "bench_glm_neon",
        CPP_DIR / "bin" / "bench_cglm",
        CPP_DIR / "bin" / "bench_eigen",
        CPP_DIR / "bin" / "bench_hmm",
    ]

    all_libs = {}
    swift_bin_dir = ROOT / "swift" / "bin"
    cmds = (
        [[str(rust_bin), "all"]]
        + [[str(b)] for b in cpp_bins]
        + [
            [str(swift_bin_dir / "bench_swift_simd"), "swift_simd", "swiftc -O -whole-module-optimization"],
            [str(swift_bin_dir / "bench_swift_simd_unchecked"), "swift_simd_unchecked", "swiftc -Ounchecked -whole-module-optimization"],
        ]
    )
    for cmd in cmds:
        proc = run_cmd(cmd, capture=True)
        parsed = json.loads(proc.stdout)
        all_libs.update(parsed["libraries"])

    errors, warnings = verify_checksums(all_libs)
    for w in warnings:
        print(f"[warn] {w}", file=sys.stderr)
    if errors:
        print("[ERROR] Checksum verification failures:", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)

    doc = {
        "spec_version": 1,
        "meta": get_sys_meta(),
        "workloads": WORKLOADS,
        "libraries": all_libs,
        "verification": {
            "passed": len(errors) == 0,
            "errors": errors,
            "warnings": warnings,
        },
    }
    out_path = Path(args.out)
    out_path.write_text(json.dumps(doc, indent=2) + "\n")
    print(f"[ok] Wrote {out_path} ({len(all_libs)} libraries, {len(WORKLOADS)} workloads, errors={len(errors)}, warnings={len(warnings)})", file=sys.stderr)
    if errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
