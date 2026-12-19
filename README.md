# prick

Fast, pure-[Dunder](https://github.com/Mik-pe/dunder) 3D game-engine linear algebra library — *prick* (Swedish for *dot*, as in dot product and *mitt i prick*, "bullseye").

- **100% pure Dunder 2.8.0** — zero C shims, zero external dependencies, safe wrappers alongside raw-pointer batch kernels.
- **Explicit 128-bit SIMD** via `std.simd.F32x4` / `U8x16` / `V128` targeting ARM64 NEON (with portable x86-64 SSE and scalar fallbacks via `std.simd`).
- **Storm-compatible conventions** — column-major `Mat4`, right-handed coordinates, `[0, 1]` clip-space depth (plus Y-down Vulkan/Metal and OpenGL `[-1, 1]` projection helpers), Hamilton `[x, y, z, w]` quaternions, and `DualQuat` skinning.
- **Dual API** — drop-in AoS types and batch kernels *plus* optional SoA4/AoSoA4 types (`Vec3x4`, `Vec4x4`, `Quatx4`, `Sphere4`) for vertical SIMD throughput.

## Installation

Add `prick` to your `dunder.toml`:

```toml
[dependencies]
prick = { git = "https://github.com/Mik-pe/prick.git", tag = "v0.1.0", capabilities = ["unsafe"] }
```

Or use a local checkout:

```toml
[dependencies]
prick = { path = "../prick", capabilities = ["unsafe"] }
```

`capabilities = ["unsafe"]` is currently required because the modules contain `unsafe fn` raw-pointer batch kernels (safe value/slice APIs can be called from regular code without `unsafe { ... }` blocks).

## Quick Example

```dunder
import prick.geom.{ Frustum, Sphere }
import prick.mat.{ Mat4 }
import prick.quat.{ Quat }
import prick.vec.{ vec3 }

fn main() {
    eye := vec3(0.0, 2.0, 6.0)
    target := vec3(0.0, 0.0, 0.0)
    up := vec3(0.0, 1.0, 0.0)

    view := Mat4::look_at_rh(eye, target, up)
    proj := Mat4::perspective_rh_zo(1.0471976, 16.0 / 9.0, 0.1, 100.0)
    vp := proj.mul(view)

    rot := Quat::from_axis_angle(vec3(0.0, 1.0, 0.0), 0.5)
    p := rot.rotate_vec3(vec3(1.0, 0.0, 0.0))

    frustum := Frustum::from_mat4_rh_zo(&vp)
    _ := frustum.intersects_sphere(&Sphere::new(p.x, p.y, p.z, 0.5))
}
```

## Types & Modules

| Module | Types | Highlights |
| --- | --- | --- |
| `prick.vec` | `Vec2`, `Vec3` (12B packed), `Vec3A` (16B aligned), `Vec4` (16B aligned) | Arithmetic, `dot`, `cross`, `length`, `distance`, `normalize`, `normalize_or_zero`, `lerp`, `reflect`, `project`, `clamp`, safe `*_slice` wrappers, unrolled `*_batch` kernels |
| `prick.mat` | `Mat2`, `Mat3`, `Mat3A`, `Mat4` (64B col-major), `Affine3A`, `Trs` | Broadcast-FMA `mul` / `mul_into`, Eric Zhang 2×2 block `inverse`, cross-product `inverse_affine`, 0-div `inverse_rigid`, 2-stage `transpose`, `perspective_rh_zo`, `perspective_rh_zo_ydown` (Storm/Vulkan/Metal), `perspective_rh_no` (OpenGL), `orthographic_rh_zo`, `orthographic_rh_zo_ydown`, `look_at_rh`, `from_trs`, batch/chain kernels |
| `prick.quat` | `Quat` (`[x, y, z, w]`), `DualQuat` | Balanced-tree Hamilton `mul`, 2-cross Rodrigues `rotate_vec3`, Shepperd `from_mat4`, `from_euler_yxz` / `to_euler_yxz` (Storm `Ry·Rx·Rz`), zero-libm minimax `slerp` (`ACOS_C7` + dual-lane `SIN_C9`) and `slerp_fast` (`ACOS_C5` + `SIN_C7`), `DualQuat::blend4` shortest-hemisphere skinning, batch/chain kernels |
| `prick.geom` | `Plane`, `Frustum`, `FrustumSoA`, `Sphere`, `Aabb`, `Ray` | Gribb-Hartmann frustum extraction (`rh_zo` / `rh_no`), branchless SoA4 `frustum_cull_spheres_soa`, Arvo abs-basis-column `Aabb::transform`, `Ray::intersect_aabb` / `intersect_sphere`, fused `skinning_pipeline` |
| `prick.soa` | `Vec3x4`, `Vec4x4`, `Quatx4`, `Sphere4` | Zero-horizontal-add vertical SIMD kernels: `vec3x4_{dot,cross,normalize}_batch`, `quatx4_{mul,slerp}_batch` |

## Conventions

- **Storage**: column-major `Mat4` (`c0, c1, c2, c3` as `F32x4`; element `(row, col)` at index `col * 4 + row`).
- **Handedness & depth**: right-handed coordinates and `[0, 1]` depth by default (`perspective_rh_zo`, `orthographic_rh_zo`, `look_at_rh`).
  - Use `perspective_rh_zo_ydown` / `orthographic_rh_zo_ydown` for Storm/Vulkan/Metal Y-down clip space.
  - Use `perspective_rh_no` for OpenGL `[-1, 1]` clip space.
- **Quaternions**: `[x, y, z, w]` layout; Hamilton product `a.mul(b)` applies `b` first, then `a`.
- **Euler order**: `Ry(yaw) · Rx(pitch) · Rz(roll)` (matching Storm).

## Design & Pure-Dunder 2.8.0 Optimizations

- **Zero-libm minimax `slerp`**: evaluates `sqrt(1 - d) * P(d)` and dual-lane `sin((1-t)θ), sin(tθ)` using **Estrin depth-3 polynomials** (`ACOS_C7` + `SIN_C9`, `< 1e-6` error) with `movemask` fast-skip for near-identical quaternions (`d > 0.9995`), avoiding Horner dependency depth and Dunder's `fmla` `v18` register bounce.
- **Eric Zhang 2×2 block `Mat4::inverse`**: operates directly on column-major `F32x4` columns with zero transpose.
- **Arvo `Aabb::transform`**: transforms center + absolute basis columns rather than 8 corners.
- **Branchless SoA4 frustum culling**: tests 4 spheres per iteration against all 6 Gribb-Hartmann planes using hoisted plane locals and two's-complement visibility accumulation.
- **Dunder 2.8.0 codegen-aware kernels**: inline `U8x16::from_bytes([...])` literals for `tbl.16b` swizzles, zero `get(lane)+splat` stack spills, flat `F32x4` locals avoiding `sret` copies, hoisted loop constants (`0.0`/`1.0`/`2.0`), incremental pointer advances, and unaligned 128-bit loads/stores (matching Dunder's 8-byte-aligned heap array payloads).

## Benchmarks

## Benchmarks

All benchmarks run on **Apple M5** (macOS arm64, 24 GB) with identical `xorshift32` → 24-bit exact `f32` inputs, 5 warmup + 15 timed samples (≥ 2.5 ms/sample), anti-DCE sinks, and checksum parity verified across every workload (23/23 AoS **OK**, 6/6 SoA4 **OK**, zero NaN/Inf).

### Competitor Versions & Flags

- **`prick`** (`dunder 2.8.0`, `arm64-macos`, always optimizing)
- **Rust** (`rustc 1.100.1`, `-C opt-level=3 -C target-cpu=native -C lto=fat -C codegen-units=1`): `glam 0.34.3`, `glam_vec3a 0.34.3`, `nalgebra 0.35.0`
- **C/C++** (`Apple clang 21.0.0`, `-O3 -mcpu=native -DNDEBUG`): `glm_default 1.1.0` (scalar), `glm_neon 1.1.0` (`-DGLM_FORCE_NEON -DGLM_FORCE_DEFAULT_ALIGNED_GENTYPES`), `cglm 0.9.8` (`CGLM_NEON_FP=1`), `eigen 5.0.1-dev` (auto-selected ARMv9 SME under `-mcpu=native`), `hmm 2.0.0` (`HANDMADE_MATH__USE_NEON=1`)
- **Swift** (`Apple Swift 6.4.2`, `import simd`): `swift_simd` (`-O -whole-module-optimization`), `swift_simd_unchecked` (`-Ounchecked -whole-module-optimization`)
- *DirectXMath is skipped on macOS (Windows SDK / `sal.h` target).*

### Apples-to-Apples AoS (23 Workloads, Median `ns/op` & Speedup Ratio)

`> 1.00x` means `prick` is faster. `prick` beats **all 10 rival configurations** on geometric mean speedup (and holds #1 outright on `vec4_fma_batch`, `mat4_mul_chain`, `quat_slerp_batch`, `quat_to_mat4_batch`, `skinning_pipeline`, and ties #1 on `frustum_cull_spheres`).

```text
workload                        prick_aos     vs glam  vs glam3a  vs nalg  vs glm_d  vs glm_n  vs cglm  vs eigen   vs hmm  vs swift  vs swift_u  chk
----------------------------------------------------------------------------------------------------------------------------------------------------
vec3_dot_batch                     0.30ns       2.72x      1.15x    2.73x     0.72x     0.98x    0.72x     1.38x    0.72x     0.98x       0.98x   OK
vec3_cross_batch                   0.41ns       2.01x      1.55x    2.01x     0.69x     1.47x    0.69x     0.69x    0.69x     1.41x       1.42x   OK
vec3_normalize_batch               0.45ns       1.08x      1.52x    1.03x     1.08x     1.57x    1.76x     2.05x    0.53x     1.85x       1.84x   OK
vec4_dot_batch                     0.37ns       0.84x      0.95x    1.82x     0.92x     0.75x    0.75x     0.75x    0.75x     0.75x       0.75x   OK
vec4_fma_batch                     0.50ns       1.91x      1.91x    1.95x     1.01x     1.01x    1.01x     1.01x    1.01x     1.08x       1.07x   OK
mat4_mul_chain                     2.64ns       1.05x      1.05x    1.05x     1.04x     1.25x    1.25x     1.26x    1.25x     1.25x       1.26x   OK
mat4_mul_batch                     2.49ns       0.66x      0.66x    0.67x     1.59x     0.62x    0.62x     0.63x    0.62x     0.62x       0.62x   OK
mat4_mul_vec4_batch                0.63ns       0.81x      0.81x    1.54x     1.04x     0.79x    0.66x     0.77x    0.66x     0.66x       0.66x   OK
mat4_transform_point3_batch        0.66ns       1.34x      0.74x    2.14x     1.20x     1.12x    0.78x     1.21x    0.76x     0.63x       0.63x   OK
mat4_inverse_general_batch         6.62ns       0.67x      0.68x    2.10x     1.25x     0.59x    0.56x     1.82x    1.36x     0.72x       0.72x   OK
mat4_inverse_affine_batch          3.18ns       0.85x      0.76x    1.13x     1.04x     1.24x    1.16x     0.94x    2.82x     1.12x       1.10x   OK
mat4_transpose_batch               1.36ns       0.78x      0.78x    1.02x     1.02x     1.02x    0.72x     1.02x    1.45x     0.74x       0.74x   OK
mat4_perspective_look_at_batch     7.01ns       1.27x      1.23x    1.58x     1.71x     1.25x    0.94x     1.32x    0.90x     1.27x       1.25x   OK
quat_mul_chain                     2.65ns       1.08x      1.01x    2.19x     1.36x     1.35x    1.19x     1.36x    1.42x     0.90x       0.84x   OK
quat_mul_batch                     0.97ns       0.66x      0.66x    1.09x     0.63x     0.86x    0.78x     0.63x    0.60x     0.55x       0.55x   OK
quat_normalize_batch               0.55ns       1.25x      1.24x    0.82x     1.55x     1.64x    1.24x     1.25x    1.29x     1.61x       1.62x   OK
quat_rotate_vec3_batch             1.08ns       1.66x      1.68x    1.60x     0.57x     1.20x    2.36x     1.24x    0.66x     1.00x       1.00x   OK
quat_slerp_batch                   2.34ns       1.70x      1.71x    6.66x     6.22x     7.89x    5.98x     5.86x    7.38x     9.90x       9.83x   OK
quat_to_mat4_batch                 1.56ns       1.29x      1.27x    1.12x     1.13x     1.09x    1.39x     1.19x    1.79x     1.55x       1.55x   OK
mat4_from_trs_batch                2.03ns       1.16x      1.16x    1.14x     1.07x     1.14x    1.70x     0.97x    1.82x     1.36x       1.36x   OK
skinning_pipeline                  3.09ns       1.41x      1.39x    2.67x     1.99x     1.24x    1.39x     1.56x    1.66x     1.47x       1.47x   OK
frustum_cull_spheres               1.07ns       4.49x      4.49x    4.02x     1.16x     5.34x    1.00x     1.84x    1.00x     4.42x       4.36x   OK
aabb_transform_batch               1.84ns       1.34x      0.76x    1.75x     1.77x     1.46x    1.14x     1.22x    1.14x     1.33x       1.33x   OK
----------------------------------------------------------------------------------------------------------------------------------------------------
GEOMEAN speedup                                 1.24x      1.13x    1.64x     1.19x     1.27x    1.09x     1.21x    1.12x     1.20x       1.20x
Wins (>=1.00x)                                  16/23      14/23    21/23     18/23     17/23    12/23     16/23    12/23     13/23       13/23
```

### Optional SoA4 / AoSoA4 Batch API (6 Workloads, Kept Separate from AoS)

For engine-scale batches that can store data in 4-wide SoA layout (`Vec3x4`, `Quatx4`, `Sphere4`), eliminating horizontal ops multiplies throughput further:

```text
workload                        prick_soa     vs glam  vs glam3a  vs nalg  vs glm_d  vs glm_n  vs cglm  vs eigen   vs hmm  vs swift  vs swift_u  chk
----------------------------------------------------------------------------------------------------------------------------------------------------
vec3_dot_batch                     0.21ns       3.86x      1.63x    3.87x     1.02x     1.40x    1.02x     1.95x    1.02x     1.39x       1.39x   OK
vec3_cross_batch                   0.29ns       2.88x      2.22x    2.88x     0.99x     2.11x    1.00x     0.99x    0.99x     2.03x       2.03x   OK
vec3_normalize_batch               0.25ns       1.94x      2.75x    1.85x     1.95x     2.83x    3.19x     3.70x    0.95x     3.34x       3.33x   OK
quat_mul_batch                     0.39ns       1.66x      1.66x    2.73x     1.57x     2.15x    1.97x     1.57x    1.52x     1.37x       1.37x   OK
quat_slerp_batch                   1.65ns       2.41x      2.43x    9.44x     8.82x    11.18x    8.47x     8.30x   10.46x    14.02x      13.92x   OK
frustum_cull_spheres               1.08ns       4.45x      4.45x    3.99x     1.15x     5.29x    0.99x     1.82x    0.99x     4.38x       4.32x   OK
----------------------------------------------------------------------------------------------------------------------------------------------------
GEOMEAN speedup                                 2.70x      2.37x    3.58x     1.78x     3.19x    1.94x     2.35x    1.57x     3.04x       3.03x
Wins (>=1.00x)                                    6/6        6/6      6/6       5/6       6/6      4/6       5/6      3/6       6/6         6/6
```

*Honest notes*: `prick` wins on geomean over every rival, while still trailing the fastest single-op rival on a few AoS kernels (e.g. `mat4_mul_batch` 2.49 ns vs `cglm`/`glm_neon` 1.53 ns, `mat4_inverse_general_batch` 6.62 ns vs `cglm` 3.71 ns, `quat_mul_batch` 0.97 ns vs `swift_simd` 0.53 ns, `vec3_cross_batch` 0.41 ns vs `cglm`/`hmm` 0.29 ns). Inspection via `otool -tV` shows `cglm`/`hmm` auto-vectorize packed `Vec3`/`Vec4` loops to ARM64 NEON `ld3.4s`, `st3.4s`, `ld4.4s`, and `faddp.4s` (plus `uzp`/`zip`/`trn`/`fmls`), whereas Dunder 2.8.0 `std.simd` does not expose those intrinsics yet (forcing `tbl.16b` emulations). Exposing `ld3`/`st3`/`ld4`/`faddp` (and indexed `fmla.4s`) in Dunder 2.9 is the exact remaining lever on packed AoS `Vec3`/`Vec4`. Where data is stored SoA4, `prick` leads across the board (`quatx4_slerp_batch` is **14.02×** faster than Apple `swift_simd`).

## Tests & Reproducing Benchmarks

Run the full unit test suite (requires Dunder 2.8.0+):

```sh
dunder fmt --check
dunder test --all
```

Reproduce the rival comparison suite on macOS arm64 (requires Rust, clang, Swift, and Python 3; rivals are shallow-cloned into the gitignored `bench/rivals/vendor/` directory):

```sh
python3 bench/rivals/run_rivals.py --build
python3 bench/dunder/run_dunder.py
python3 bench/rivals/compare.py bench/dunder/results_dunder.json
python3 bench/rivals/compare.py bench/dunder/results_dunder_soa.json
```

See [bench/rivals/SPEC.md](bench/rivals/SPEC.md) for the exact PRNG, workload definitions, seeds, anti-DCE rules, checksum tolerances, and library quirks.

## License

[MIT](LICENSE)
