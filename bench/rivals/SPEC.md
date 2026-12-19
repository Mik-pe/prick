# prick Rivals Benchmark Specification (v1)

Apples-to-apples 3D game-engine linear-algebra benchmark specification for Apple M5 (`arm64-macos`).
Every competitor implementation (`glam`, `glam_vec3a`, `nalgebra`, `glm_default`, `glm_neon`, `cglm`, `eigen`, `hmm`, `swift_simd`, `swift_simd_unchecked`) and the future `prick` harness MUST follow this exact spec so inputs, math conventions, and checksums match across languages.

## 1. Conventions

- **Scalar type**: IEEE-754 `f32` for all benchmark math operations.
- **Matrix layout**: Column-major `mat4` (`m[col][row]`, 64 bytes, 16-byte aligned where supported).
- **Handedness & clip space**: Right-handed, depth `[0, 1]` (`RH_ZO`, matching Vulkan / Metal / WGPU / Storm).
- **Quaternion storage**: `[x, y, z, w]` (vector part `xyz`, scalar part `w`), Hamilton product `q1 * q2`.
- **Vectors**:
  - `vec3`: packed `[f32; 3]` (12 bytes) for apples-to-apples memory layout.
  - `glam_vec3a`, `glm_neon` (`GLM_FORCE_DEFAULT_ALIGNED_GENTYPES`), and Swift `SIMD3<Float>` (`stride = 16B`) additionally benchmark padded 16-byte 3D vectors as their native/peak SIMD mode (working-set size difference documented explicitly per entry in `results.json`).
  - `vec4`: `[f32; 4]` (16 bytes).

## 2. Deterministic PRNG

All inputs are generated deterministically with `xorshift32` using wrapping 32-bit unsigned arithmetic:

```text
state: u32   (non-zero)

next_u32() -> u32:
    x = state
    x ^= (x << 13)   // wrapping u32
    x ^= (x >> 17)   // logical shift right
    x ^= (x << 5)    // wrapping u32
    state = x
    return x

next_f32_01() -> f32:
    u = next_u32() >> 8                     // exact 24-bit int in [0, 2^24 - 1]
    return f32(u) * (1.0f32 / 16777216.0f32) // exact multiply by 2^-24 -> [0, 1)

next_f32_range(lo: f32, hi: f32) -> f32:
    return lo + (hi - lo) * next_f32_01()
```

### Shared Generators (exact draw order)

- `gen_vec3(lo, hi)`: draws `x`, `y`, `z` via `next_f32_range(lo, hi)`.
- `gen_vec3_nonzero(lo, hi)`: `v = gen_vec3(lo, hi)`; if `v.x*v.x + v.y*v.y + v.z*v.z < 0.01f32`, set `v.x += 1.0f32`.
- `gen_vec4(lo, hi)`: draws `x`, `y`, `z`, `w` via `next_f32_range(lo, hi)`.
- `gen_unit_quat()` (Shoemake uniform SO(3)):
  - `u1 = next_f32_01()`
  - `u2 = next_f32_range(0.0, 2*PI)` (`PI = 3.14159265358979323846f32`)
  - `u3 = next_f32_range(0.0, 2*PI)`
  - `r1 = sqrt(1.0 - u1)`, `r2 = sqrt(u1)`
  - `(x, y, z, w) = (r1 * sin(u2), r1 * cos(u2), r2 * sin(u3), r2 * cos(u3))`
- `gen_quat_nonzero()`: draws `x, y, z, w` via `next_f32_range(-10.0, 10.0)`; if `dot(q,q) < 0.01f32`, set `q.w += 1.0f32`.
- `gen_mat4_non_affine_inv()` (strictly diagonally dominant, invertible, genuinely non-affine):
  - For `col in 0..4`, for `row in 0..4`:
    - if `col == row`: `m[col][row] = next_f32_range(2.0, 3.5)`
    - else: `m[col][row] = next_f32_range(-0.4, 0.4)`
  - Note: off-diagonal sum per col/row ≤ `1.2 < 2.0`, so strictly invertible and well-conditioned; bottom row has non-zero `m[0..3][3]`.
- `gen_mat4_affine()` (`T * R * S`, positive non-uniform scale):
  - `t = gen_vec3(-50.0, 50.0)`
  - `q = gen_unit_quat()`
  - `s = gen_vec3(0.5, 2.5)`
  - `M = from_trs(t, q, s)`
- `gen_mat4_rot()`: `q = gen_unit_quat()`, `M = quat_to_mat4(q)` (orthogonal, `det = +1`, prevents chain overflow/NaN).
- `gen_frustum_planes()` (fixed camera, Gribb-Hartmann inward-pointing RH_ZO planes):
  - `eye = (0, 5, 20)`, `center = (0, 0, 0)`, `up = (0, 1, 0)`
  - `fov_y = 1.04719755f32` (60°), `aspect = 16.0 / 9.0`, `z_near = 0.1f32`, `z_far = 500.0f32`
  - `vp = perspective_rh_zo(fov_y, aspect, z_near, z_far) * look_at_rh(eye, center, up)`
  - Rows `r_k = (vp[0][k], vp[1][k], vp[2][k], vp[3][k])`:
    - `planes[0]` (left)   = `normalize_plane(r3 + r0)`
    - `planes[1]` (right)  = `normalize_plane(r3 - r0)`
    - `planes[2]` (bottom) = `normalize_plane(r3 + r1)`
    - `planes[3]` (top)    = `normalize_plane(r3 - r1)`
    - `planes[4]` (near)   = `normalize_plane(r2)`
    - `planes[5]` (far)    = `normalize_plane(r3 - r2)`
  - `normalize_plane(p) = p / sqrt(p.x*p.x + p.y*p.y + p.z*p.z)`

## 3. Workloads (23 total)

Each workload initializes its own PRNG seed `0x13579B00 + id` (1-indexed `id = 1..23`).
All arrays are generated in index order `i = 0..N-1` (all fields of input A first, then input B, then input C — exact order specified per row).

| # | Workload | Seed | N | Working Set (packed f32) | Inputs (generation order) | Operation & Output |
|---|---|---|---:|---:|---|---|
| 1 | `vec3_dot_batch` | `0x13579B01` | 65,536 | 1.75 MB (a:768K, b:768K, out:256K) | `a[i]=vec3(-10,10)`, `b[i]=vec3(-10,10)` | `out[i] = dot(a[i], b[i])` |
| 2 | `vec3_cross_batch` | `0x13579B02` | 65,536 | 2.25 MB (a,b,out:768K) | `a[i]=vec3(-10,10)`, `b[i]=vec3(-10,10)` | `out[i] = cross(a[i], b[i])` |
| 3 | `vec3_normalize_batch` | `0x13579B03` | 65,536 | 1.50 MB (a,out:768K) | `a[i]=vec3_nonzero(-10,10)` | `out[i] = normalize(a[i])` |
| 4 | `vec4_dot_batch` | `0x13579B04` | 65,536 | 2.25 MB (a,b:1M, out:256K) | `a[i]=vec4(-10,10)`, `b[i]=vec4(-10,10)` | `out[i] = dot(a[i], b[i])` |
| 5 | `vec4_fma_batch` | `0x13579B05` | 65,536 | 4.00 MB (a,b,c,out:1M) | `a,b,c[i]=vec4(-10,10)` | `out[i] = a[i] * b[i] + c[i]` |
| 6 | `mat4_mul_chain` | `0x13579B06` | 1,048,576 | 4 KB (64 mats, L1D) | `t[0..64]=mat4_rot()` | `acc = I; for i: acc = acc * t[i & 63]` |
| 7 | `mat4_mul_batch` | `0x13579B07` | 16,384 | 3.00 MB (a,b,out:1M) | `a[i]=mat4_affine()`, `b[i]=mat4_affine()` | `out[i] = a[i] * b[i]` |
| 8 | `mat4_mul_vec4_batch` | `0x13579B08` | 100,000 | 3.05 MB (v,out:1.53M, m:64B) | `mats[0..64]=mat4_affine()`, `v[i]=vec4(-100,100)` | `out[i] = mats[i & 63] * v[i]` |
| 9 | `mat4_transform_point3_batch` | `0x13579B09` | 100,000 | 2.29 MB (p,out:1.14M, m:4K) | `mats[0..64]=mat4_affine()`, `p[i]=vec3(-100,100)` | `out[i] = transform_point3(mats[i & 63], p[i])` |
| 10 | `mat4_inverse_general_batch` | `0x13579B0A` | 16,384 | 2.00 MB (a,out:1M) | `a[i]=mat4_non_affine_inv()` | `out[i] = inverse(a[i])` |
| 11 | `mat4_inverse_affine_batch` | `0x13579B0B` | 16,384 | 2.00 MB (a,out:1M) | `a[i]=mat4_affine()` | `out[i] = inverse_affine(a[i])` (notes below) |
| 12 | `mat4_transpose_batch` | `0x13579B0C` | 16,384 | 2.00 MB (a,out:1M) | `a[i]=mat4_non_affine_inv()` | `out[i] = transpose(a[i])` |
| 13 | `mat4_perspective_look_at_batch` | `0x13579B0D` | 16,384 | 1.69 MB (in:0.69M, out:1M) | per `i`: `eye=vec3(-50,50)`, `yaw=range(0,2π)`, `pitch=range(-0.8,0.8)`, `dist=range(5,30)`, `fov=range(0.5,1.8)`, `aspect=range(1.0,2.5)`, `zn=range(0.05,1.0)`, `zf=range(50,1000)`; `center = eye + dist*(cos(p)*cos(y), sin(p), cos(p)*sin(y))`, `up=(0,1,0)` | `out[i] = perspective_rh_zo(fov, aspect, zn, zf) * look_at_rh(eye, center, up)` |
| 14 | `quat_mul_chain` | `0x13579B0E` | 1,048,576 | 1 KB (64 quats, L1D) | `t[0..64]=unit_quat()` | `acc = (0,0,0,1); for i: acc = acc * t[i & 63]` |
| 15 | `quat_mul_batch` | `0x13579B0F` | 65,536 | 3.00 MB (a,b,out:1M) | `a[i]=unit_quat()`, `b[i]=unit_quat()` | `out[i] = a[i] * b[i]` |
| 16 | `quat_normalize_batch` | `0x13579B10` | 65,536 | 2.00 MB (a,out:1M) | `a[i]=quat_nonzero()` | `out[i] = normalize(a[i])` |
| 17 | `quat_rotate_vec3_batch` | `0x13579B11` | 65,536 | 2.50 MB (q:1M, v,out:768K) | `q[i]=unit_quat()`, `v[i]=vec3(-10,10)` | `out[i] = rotate(q[i], v[i])` |
| 18 | `quat_slerp_batch` | `0x13579B12` | 65,536 | 3.25 MB (a,b:1M, t:256K, out:1M) | `a[i]=unit_quat()`, `b[i]=unit_quat()`, `t[i]=range(0,1)` | `out[i] = slerp_shortest(a[i], b[i], t[i])` |
| 19 | `quat_to_mat4_batch` | `0x13579B13` | 16,384 | 1.25 MB (q:256K, out:1M) | `q[i]=unit_quat()` | `out[i] = quat_to_mat4(q[i])` |
| 20 | `mat4_from_trs_batch` | `0x13579B14` | 16,384 | 1.63 MB (t,s:192K, q:256K, out:1M) | `t[i]=vec3(-50,50)`, `q[i]=unit_quat()`, `s[i]=vec3(0.5,2.5)` | `out[i] = from_trs(t[i], q[i], s[i])` |
| 21 | `skinning_pipeline` | `0x13579B15` | 16,384 | 2.00 MB (p:1M, t,s,v,out:192K, q:256K) | `parent[i]=mat4_affine()`, `t[i]=vec3(-50,50)`, `q[i]=unit_quat()`, `s[i]=vec3(0.5,2.5)`, `v[i]=vec3(-10,10)` | `local = from_trs(t,q,s); world = parent * local; out[i] = transform_point3(world, v)` |
| 22 | `frustum_cull_spheres` | `0x13579B16` | 65,536 | 1.00 MB (spheres:1M, planes:96B) | `spheres[i] = (cx:[-120,120], cy:[-80,80], cz:[-250,50], r:[0.5,8.0])` | count `i` where `for p in 0..6: dot(planes[p].xyz, c) + planes[p].w >= -r` |
| 23 | `aabb_transform_batch` | `0x13579B17` | 16,384 | 1.75 MB (m:1M, in:384K, out:384K) | `m[i]=mat4_affine()`, `min[i]=vec3(-20,0)`, `max[i]=min[i]+vec3(0.5,10)` | Arvo center+extents: `c=(min+max)*0.5`, `e=(max-min)*0.5`, `c'=transform_point3(m,c)`, `e'=abs(m.c0)*e.x+abs(m.c1)*e.y+abs(m.c2)*e.z`, `out=(c'-e', c'+e')` |

### Library-Specific Implementation Notes

- **`mat4_inverse_affine_batch`**:
  - `glam`: `Affine3A::from_mat4(m).inverse()` → `Mat4::from(...)`.
  - `glam_vec3a`: stores pre-converted `Affine3A` inputs and outputs directly (`Affine3A::inverse()`), showing glam's peak affine inverse path.
  - `nalgebra`: `Matrix4` 3×3 submatrix `try_inverse()` + `-inv * t` (nalgebra's `Affine3` uses the same 3×3 inverse on homogeneous matrix).
  - `glm_default` / `glm_neon`: `glm::affineInverse(m)` from `<glm/gtc/matrix_inverse.hpp>`.
  - `cglm`: `glm_mat4_inv` (because `cglm`'s `glm_inv_tr` only handles rigid unscaled transforms and produces incorrect results on scaled affine matrices!).
  - `eigen`: `Eigen::Affine3f` `.inverse(Eigen::Affine)`.
  - `hmm`: `HMM_InvGeneralM4` (HandmadeMath has no scaled affine inverse helper).
- **`mat4_perspective_look_at_batch`**:
  - Every library uses its own RH_ZO (Y-up, depth `[0, 1]`) perspective and RH look-at helpers (`glam::camera::rh::proj::directx::perspective` + `glam::camera::rh::view::look_at_mat4`, `glm::perspectiveRH_ZO` + `lookAtRH`, `cglm` `glm_perspective_rh_zo` + `glm_lookat_rh`, `HMM_Perspective_RH_ZO` + `HMM_LookAt_RH`). Note: in `glam 0.34.3`, `vulkan::perspective` flips Y, while `directx::perspective` is Y-up RH `[0, 1]`.
  - `nalgebra` and `eigen` construct the exact RH_ZO perspective matrix directly (their default helpers emit `[-1, 1]` GL clip depth) + `look_at_rh`.
- **`mat4_mul_vec4_batch` & `mat4_transform_point3_batch`**:
  - Arrays of 64 matrices (4 KB, hot in L1D) indexed by `i & 63` avoid saturating DRAM/L2 with 6.4 MB of unique matrices while preventing constant-folding a single matrix.
- **`mat4_from_trs_batch`**:
  - `glam` / `glam_vec3a`: `Mat4::from_scale_rotation_translation(s, q, t)`.
  - `cglm` / `glm` / `nalgebra` / `eigen` / `hmm`: idiomatic fast path — convert `q` to `mat4`, scale columns `0..2` by `s.x, s.y, s.z`, set column `3` to `(t, 1)`.
- **`glm_default` vs `glm_neon` quaternion constructor quirk**: With `GLM_FORCE_QUAT_DATA_XYZW` set in GLM 1.1.0, `glm::quat(a, b, c, d)` changes argument order from `(w, x, y, z)` to `(x, y, z, w)`. Both harnesses use `glm::quat::wxyz(w, x, y, z)` so inputs match identically.
- **`cglm` `glm_quat_slerp` antipodal sign quirk**: In cglm 0.9.8 (`include/cglm/quat.h`), when `dot(from, to) < 0`, `glm_quat_slerp` negates `from` instead of `to`, yielding the antipodal `-q` (identical SO(3) rotation). The timed loop runs unmodified `glm_quat_slerp`; only the post-timing checksum canonicalizes sign for parity against `glam`.
- **`swift_simd` / `swift_simd_unchecked` (Apple Swift 6.4.2, `import simd`)**: Uses `SIMD3<Float>` (`stride = 16B`), `SIMD4<Float>`, `simd_float4x4`, `simd_quatf`, `simd_dot`, `simd_cross`, `simd_normalize`, `simd_mul`, `simd_inverse`, `simd_transpose`, `simd_slerp`, `simd_act`, `simd_matrix4x4`, `simd_abs`, `addingProduct`. `inverse_affine` uses `simd_inverse(simd_float3x3)` + `-inv * t`. `swift_simd` is compiled with `-O -whole-module-optimization` (fair release build with safety checks); `swift_simd_unchecked` is compiled with `-Ounchecked -whole-module-optimization` and reported separately.
- **`DirectXMath`**: Skipped on macOS `arm64-apple-darwin` because it targets the Windows SDK (`sal.h` / MSVC intrinsics / DirectX calling conventions) without a clean macOS package; all other 10 configs compile natively on M5.

## 4. Apple M5 Cache Context

Measured via `sysctl` on this machine:
- Performance core L1D: `128 KB`, L1I: `192 KB`, L2: `16 MB`.
- Efficiency core L1D: `64 KB`, L2: `6 MB`.
- Chain benchmarks (`mat4_mul_chain`, `quat_mul_chain`) are 4 KB / 1 KB (**L1D resident**, pure dependent latency).
- All batch benchmarks have working sets between 1.0 MB and 4.0 MB (**L2 resident**, realistic game-engine frame slice throughput).

## 5. Timing & Anti-DCE Rules

- Clock: `clock_gettime(CLOCK_MONOTONIC_RAW)` (C/C++, ~42 ns / 24 MHz resolution on M5) and `std::time::Instant` (Rust, monotonic `mach_absolute_time` / `CLOCK_UPTIME_RAW`).
- Warmup: 5 full untimed sample runs before timing.
- Timed samples: 15 samples per workload; each sample runs `inner_reps` back-to-back passes chosen so each sample runs ≥ ~2 ms (≥ 50,000 clock ticks, < 0.01% quantization).
- Anti-DCE:
  - Batch loops write every result to a pre-allocated output array `out[i]`.
  - After each inner rep, invoke an opaque memory clobber barrier on `out` (and mutate nothing):
    - C/C++: `asm volatile("" : : "r"(ptr) : "memory");`
    - Rust: `std::hint::black_box(out.as_ptr());`
  - Latency chains (`mat4_mul_chain`, `quat_mul_chain`) sink the final `acc` after each inner rep via opaque barrier (and feed `acc` back or start fresh with opaque barrier on `table` pointer so the compiler cannot reuse across reps).
  - For `frustum_cull_spheres`, accumulate `count` and sink via opaque barrier after each inner rep.
- Reporting: `median_ns_per_op`, `min_ns_per_op`, `p95_ns_per_op` (linear/nearest-rank p95 over 15 sorted samples — index `14` or `ceil(0.95*15)-1 = 14`, i.e., `samples[13]` or `samples[14]`; we use standard `sorted[int(0.95 * (len(s) - 1))]` = index `13` and document it in `results.json`).

## 6. Checksum Definition & Accuracy Gates

Computed **outside** the timed loop over the final `out` buffer:
- `checksum`: `f64` sum of every output scalar element (`out[k] as f64`).
- `abs_sum`: `f64` sum of `|out[k] as f64|`.
- For `frustum_cull_spheres`: `checksum = visible_count as f64`, `abs_sum = visible_count as f64`.
- Verification gate (vs `glam` reference):
  - No `NaN` or `Inf` allowed in any workload.
  - Relative error `|c - ref| / max(1.0, ref_abs_sum)` < `1e-4` (with `mat4_mul_chain` and `quat_mul_chain` checked up to `5e-3` because 1,048,576 chained `f32` multiplications amplify 0.5-ULP rounding / FMA contraction differences!).
  - Exact integer match for `frustum_cull_spheres` (verified no sphere is ambiguous across libs).
