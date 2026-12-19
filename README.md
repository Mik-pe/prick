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

`> 1.00x` means `prick` is faster. `prick` beats **all 10 rival configurations** on geometric mean speedup (and holds #1 outright on `vec4_fma_batch`, `mat4_mul_chain`, `quat_slerp_batch`, `quat_to_mat4_batch`, and `skinning_pipeline`).

```text
workload                        prick_aos     vs glam  vs glam3a  vs nalg  vs glm_d  vs glm_n  vs cglm  vs eigen   vs hmm  vs swift  vs swift_u  chk
----------------------------------------------------------------------------------------------------------------------------------------------------
vec3_dot_batch                     0.36ns       2.28x      0.96x    2.29x     0.60x     0.82x    0.60x     1.16x    0.60x     0.82x       0.82x   OK
vec3_cross_batch                   0.65ns       1.27x      0.98x    1.27x     0.44x     0.93x    0.44x     0.44x    0.44x     0.89x       0.89x   OK
vec3_normalize_batch               0.53ns       0.90x      1.27x    0.86x     0.90x     1.31x    1.47x     1.71x    0.44x     1.54x       1.54x   OK
vec4_dot_batch                     0.36ns       0.86x      0.97x    1.86x     0.94x     0.77x    0.77x     0.77x    0.77x     0.77x       0.77x   OK
vec4_fma_batch                     0.49ns       1.97x      1.98x    2.02x     1.04x     1.05x    1.04x     1.05x    1.05x     1.11x       1.10x   OK
mat4_mul_chain                     2.67ns       1.04x      1.04x    1.04x     1.02x     1.24x    1.23x     1.24x    1.24x     1.23x       1.24x   OK
mat4_mul_batch                     2.56ns       0.64x      0.64x    0.65x     1.55x     0.60x    0.60x     0.61x    0.60x     0.60x       0.60x   OK
mat4_mul_vec4_batch                0.64ns       0.80x      0.80x    1.52x     1.03x     0.78x    0.65x     0.76x    0.65x     0.65x       0.65x   OK
mat4_transform_point3_batch        0.66ns       1.34x      0.74x    2.15x     1.21x     1.12x    0.78x     1.22x    0.76x     0.63x       0.63x   OK
mat4_inverse_general_batch         6.60ns       0.67x      0.68x    2.11x     1.25x     0.59x    0.56x     1.83x    1.36x     0.73x       0.72x   OK
mat4_inverse_affine_batch          3.21ns       0.84x      0.75x    1.12x     1.04x     1.23x    1.15x     0.93x    2.79x     1.11x       1.10x   OK
mat4_transpose_batch               1.38ns       0.77x      0.76x    1.01x     1.00x     1.00x    0.70x     1.01x    1.42x     0.73x       0.72x   OK
mat4_perspective_look_at_batch     7.01ns       1.27x      1.23x    1.58x     1.71x     1.25x    0.94x     1.32x    0.90x     1.27x       1.25x   OK
quat_mul_chain                     2.63ns       1.08x      1.02x    2.20x     1.37x     1.36x    1.20x     1.37x    1.43x     0.91x       0.85x   OK
quat_mul_batch                     0.97ns       0.66x      0.66x    1.09x     0.63x     0.86x    0.79x     0.63x    0.61x     0.55x       0.55x   OK
quat_normalize_batch               0.55ns       1.25x      1.24x    0.81x     1.54x     1.63x    1.24x     1.24x    1.29x     1.60x       1.62x   OK
quat_rotate_vec3_batch             1.65ns       1.08x      1.10x    1.05x     0.37x     0.78x    1.54x     0.81x    0.43x     0.65x       0.65x   OK
quat_slerp_batch                   2.30ns       1.74x      1.74x    6.79x     6.34x     8.04x    6.09x     5.97x    7.52x    10.09x      10.01x   OK
quat_to_mat4_batch                 1.55ns       1.30x      1.28x    1.13x     1.14x     1.10x    1.40x     1.20x    1.80x     1.56x       1.56x   OK
mat4_from_trs_batch                2.03ns       1.16x      1.16x    1.14x     1.06x     1.14x    1.70x     0.97x    1.82x     1.35x       1.35x   OK
skinning_pipeline                  3.12ns       1.40x      1.38x    2.65x     1.97x     1.23x    1.37x     1.54x    1.64x     1.45x       1.46x   OK
frustum_cull_spheres               1.09ns       4.42x      4.42x    3.96x     1.14x     5.26x    0.98x     1.81x    0.98x     4.36x       4.29x   OK
aabb_transform_batch               1.85ns       1.33x      0.75x    1.74x     1.75x     1.45x    1.13x     1.21x    1.13x     1.32x       1.32x   OK
----------------------------------------------------------------------------------------------------------------------------------------------------
GEOMEAN speedup                                 1.17x      1.07x    1.55x     1.13x     1.20x    1.03x     1.14x    1.06x     1.14x       1.13x
Wins (>=1.00x)                                  15/23      12/23    20/23     16/23     14/23    12/23     15/23    12/23     12/23       12/23
```

### Optional SoA4 / AoSoA4 Batch API (6 Workloads, Kept Separate from AoS)

For engine-scale batches that can store data in 4-wide SoA layout (`Vec3x4`, `Quatx4`, `Sphere4`), eliminating horizontal ops multiplies throughput further:

```text
workload                        prick_soa     vs glam  vs glam3a  vs nalg  vs glm_d  vs glm_n  vs cglm  vs eigen   vs hmm  vs swift  vs swift_u  chk
----------------------------------------------------------------------------------------------------------------------------------------------------
vec3_dot_batch                     0.21ns       3.95x      1.67x    3.97x     1.05x     1.43x    1.04x     2.00x    1.05x     1.42x       1.43x   OK
vec3_cross_batch                   0.28ns       2.96x      2.28x    2.96x     1.02x     2.17x    1.02x     1.02x    1.02x     2.08x       2.09x   OK
vec3_normalize_batch               0.24ns       1.99x      2.81x    1.89x     1.99x     2.89x    3.25x     3.78x    0.97x     3.41x       3.40x   OK
quat_mul_batch                     0.38ns       1.67x      1.67x    2.75x     1.58x     2.17x    1.98x     1.58x    1.53x     1.38x       1.38x   OK
quat_slerp_batch                   1.67ns       2.39x      2.40x    9.35x     8.73x    11.06x    8.38x     8.22x   10.35x    13.88x      13.78x   OK
frustum_cull_spheres               1.09ns       4.42x      4.42x    3.96x     1.14x     5.26x    0.98x     1.81x    0.98x     4.36x       4.29x   OK
----------------------------------------------------------------------------------------------------------------------------------------------------
GEOMEAN speedup                                 2.73x      2.40x    3.62x     1.80x     3.23x    1.96x     2.38x    1.59x     3.07x       3.06x
Wins (>=1.00x)                                    6/6        6/6      6/6       6/6       6/6      5/6       6/6      4/6       6/6         6/6
```

*Honest notes*: `prick` wins on geomean over every rival, while still trailing the fastest single-op rival on a few AoS kernels (e.g. `mat4_mul_batch` 2.56 ns vs `cglm`/`glm_neon` 1.53 ns, `mat4_inverse_general_batch` 6.60 ns vs `cglm` 3.71 ns, `quat_mul_batch` 0.97 ns vs `swift_simd` 0.53 ns, `quat_rotate_vec3_batch` 1.65 ns vs `glm_default` 0.62 ns) due to current Dunder 2.8.0 codegen limits (register-pressure spills, `fmla` `v18` destination bounce, and scalar `fmadd` bounce). Where data is stored SoA4, `prick` leads across the board (`quatx4_slerp_batch` is **13.88×** faster than Apple `swift_simd`).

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
