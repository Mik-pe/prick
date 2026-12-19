use std::hint::black_box;
use glam::{Affine3A, Mat4, Quat, Vec3, Vec3A, Vec4};
use crate::common::{gen_frustum_planes_ref, finalize, run_bench, BenchResult, Rng};

pub fn run_all(use_vec3a: bool) -> Vec<BenchResult> {
    let mut res = Vec::with_capacity(23);

    // 1. vec3_dot_batch
    {
        const N: usize = 65_536;
        let mut rng = Rng::new(1);
        let a: Vec<[f32; 3]> = (0..N).map(|_| rng.vec3(-10.0, 10.0)).collect();
        let b: Vec<[f32; 3]> = (0..N).map(|_| rng.vec3(-10.0, 10.0)).collect();
        if !use_vec3a {
            let a: Vec<Vec3> = a.into_iter().map(Vec3::from_array).collect();
            let b: Vec<Vec3> = b.into_iter().map(Vec3::from_array).collect();
            let mut out = vec![0.0f32; N];
            let _r = run_bench("vec3_dot_batch", N, N * (12 + 12 + 4), || {
                let a = black_box(a.as_slice());
                let b = black_box(b.as_slice());
                for i in 0..N {
                    out[i] = a[i].dot(b[i]);
                }
                black_box(out.as_ptr());
            }); res.push(finalize(_r, {
                let mut s = 0.0f64; let mut ab = 0.0f64;
                for &v in &out { s += v as f64; ab += (v as f64).abs(); }
                (s, ab)
            }));
        } else {
            let a: Vec<Vec3A> = a.into_iter().map(Vec3A::from_array).collect();
            let b: Vec<Vec3A> = b.into_iter().map(Vec3A::from_array).collect();
            let mut out = vec![0.0f32; N];
            let _r = run_bench("vec3_dot_batch", N, N * (16 + 16 + 4), || {
                let a = black_box(a.as_slice());
                let b = black_box(b.as_slice());
                for i in 0..N {
                    out[i] = a[i].dot(b[i]);
                }
                black_box(out.as_ptr());
            }); res.push(finalize(_r, {
                let mut s = 0.0f64; let mut ab = 0.0f64;
                for &v in &out { s += v as f64; ab += (v as f64).abs(); }
                (s, ab)
            }));
        }
    }

    // 2. vec3_cross_batch
    {
        const N: usize = 65_536;
        let mut rng = Rng::new(2);
        let a: Vec<[f32; 3]> = (0..N).map(|_| rng.vec3(-10.0, 10.0)).collect();
        let b: Vec<[f32; 3]> = (0..N).map(|_| rng.vec3(-10.0, 10.0)).collect();
        if !use_vec3a {
            let a: Vec<Vec3> = a.into_iter().map(Vec3::from_array).collect();
            let b: Vec<Vec3> = b.into_iter().map(Vec3::from_array).collect();
            let mut out = vec![Vec3::ZERO; N];
            let _r = run_bench("vec3_cross_batch", N, N * 36, || {
                let a = black_box(a.as_slice());
                let b = black_box(b.as_slice());
                for i in 0..N {
                    out[i] = a[i].cross(b[i]);
                }
                black_box(out.as_ptr());
            }); res.push(finalize(_r, {
                let mut s = 0.0f64; let mut ab = 0.0f64;
                for v in &out { for c in v.to_array() { s += c as f64; ab += (c as f64).abs(); } }
                (s, ab)
            }));
        } else {
            let a: Vec<Vec3A> = a.into_iter().map(Vec3A::from_array).collect();
            let b: Vec<Vec3A> = b.into_iter().map(Vec3A::from_array).collect();
            let mut out = vec![Vec3A::ZERO; N];
            let _r = run_bench("vec3_cross_batch", N, N * 48, || {
                let a = black_box(a.as_slice());
                let b = black_box(b.as_slice());
                for i in 0..N {
                    out[i] = a[i].cross(b[i]);
                }
                black_box(out.as_ptr());
            }); res.push(finalize(_r, {
                let mut s = 0.0f64; let mut ab = 0.0f64;
                for v in &out { for c in v.to_array() { s += c as f64; ab += (c as f64).abs(); } }
                (s, ab)
            }));
        }
    }

    // 3. vec3_normalize_batch
    {
        const N: usize = 65_536;
        let mut rng = Rng::new(3);
        let a: Vec<[f32; 3]> = (0..N).map(|_| rng.vec3_nonzero(-10.0, 10.0)).collect();
        if !use_vec3a {
            let a: Vec<Vec3> = a.into_iter().map(Vec3::from_array).collect();
            let mut out = vec![Vec3::ZERO; N];
            let _r = run_bench("vec3_normalize_batch", N, N * 24, || {
                let a = black_box(a.as_slice());
                for i in 0..N {
                    out[i] = a[i].normalize();
                }
                black_box(out.as_ptr());
            }); res.push(finalize(_r, {
                let mut s = 0.0f64; let mut ab = 0.0f64;
                for v in &out { for c in v.to_array() { s += c as f64; ab += (c as f64).abs(); } }
                (s, ab)
            }));
        } else {
            let a: Vec<Vec3A> = a.into_iter().map(Vec3A::from_array).collect();
            let mut out = vec![Vec3A::ZERO; N];
            let _r = run_bench("vec3_normalize_batch", N, N * 32, || {
                let a = black_box(a.as_slice());
                for i in 0..N {
                    out[i] = a[i].normalize();
                }
                black_box(out.as_ptr());
            }); res.push(finalize(_r, {
                let mut s = 0.0f64; let mut ab = 0.0f64;
                for v in &out { for c in v.to_array() { s += c as f64; ab += (c as f64).abs(); } }
                (s, ab)
            }));
        }
    }

    // 4. vec4_dot_batch
    {
        const N: usize = 65_536;
        let mut rng = Rng::new(4);
        let a: Vec<Vec4> = (0..N).map(|_| Vec4::from_array(rng.vec4(-10.0, 10.0))).collect();
        let b: Vec<Vec4> = (0..N).map(|_| Vec4::from_array(rng.vec4(-10.0, 10.0))).collect();
        let mut out = vec![0.0f32; N];
        let _r = run_bench("vec4_dot_batch", N, N * (16 + 16 + 4), || {
            let a = black_box(a.as_slice());
            let b = black_box(b.as_slice());
            for i in 0..N {
                out[i] = a[i].dot(b[i]);
            }
            black_box(out.as_ptr());
        }); res.push(finalize(_r, {
            let mut s = 0.0f64; let mut ab = 0.0f64;
            for &v in &out { s += v as f64; ab += (v as f64).abs(); }
            (s, ab)
        }));
    }

    // 5. vec4_fma_batch
    {
        const N: usize = 65_536;
        let mut rng = Rng::new(5);
        let a: Vec<Vec4> = (0..N).map(|_| Vec4::from_array(rng.vec4(-10.0, 10.0))).collect();
        let b: Vec<Vec4> = (0..N).map(|_| Vec4::from_array(rng.vec4(-10.0, 10.0))).collect();
        let c: Vec<Vec4> = (0..N).map(|_| Vec4::from_array(rng.vec4(-10.0, 10.0))).collect();
        let mut out = vec![Vec4::ZERO; N];
        let _r = run_bench("vec4_fma_batch", N, N * 64, || {
            let a = black_box(a.as_slice());
            let b = black_box(b.as_slice());
            let c = black_box(c.as_slice());
            for i in 0..N {
                out[i] = a[i] * b[i] + c[i];
            }
            black_box(out.as_ptr());
        }); res.push(finalize(_r, {
            let mut s = 0.0f64; let mut ab = 0.0f64;
            for v in &out { for x in v.to_array() { s += x as f64; ab += (x as f64).abs(); } }
            (s, ab)
        }));
    }

    // 6. mat4_mul_chain
    {
        const N: usize = 1_048_576;
        let mut rng = Rng::new(6);
        let table: Vec<Mat4> = (0..64).map(|_| Mat4::from_cols_array(&rng.mat4_rot())).collect();
        let mut last = Mat4::IDENTITY;
        let _r = run_bench("mat4_mul_chain", N, 64 * 64, || {
            let table = black_box(table.as_slice());
            let mut acc = black_box(Mat4::IDENTITY);
            for i in 0..N {
                acc = acc * table[i & 63];
            }
            last = black_box(acc);
        }); res.push(finalize(_r, {
            let mut s = 0.0f64; let mut ab = 0.0f64;
            for x in last.to_cols_array() { s += x as f64; ab += (x as f64).abs(); }
            (s, ab)
        }));
    }

    // 7. mat4_mul_batch
    {
        const N: usize = 16_384;
        let mut rng = Rng::new(7);
        let a: Vec<Mat4> = (0..N).map(|_| Mat4::from_cols_array(&rng.mat4_affine())).collect();
        let b: Vec<Mat4> = (0..N).map(|_| Mat4::from_cols_array(&rng.mat4_affine())).collect();
        let mut out = vec![Mat4::IDENTITY; N];
        let _r = run_bench("mat4_mul_batch", N, N * 192, || {
            let a = black_box(a.as_slice());
            let b = black_box(b.as_slice());
            for i in 0..N {
                out[i] = a[i] * b[i];
            }
            black_box(out.as_ptr());
        }); res.push(finalize(_r, {
            let mut s = 0.0f64; let mut ab = 0.0f64;
            for m in &out { for x in m.to_cols_array() { s += x as f64; ab += (x as f64).abs(); } }
            (s, ab)
        }));
    }

    // 8. mat4_mul_vec4_batch
    {
        const N: usize = 100_000;
        let mut rng = Rng::new(8);
        let mats: Vec<Mat4> = (0..64).map(|_| Mat4::from_cols_array(&rng.mat4_affine())).collect();
        let v: Vec<Vec4> = (0..N).map(|_| Vec4::from_array(rng.vec4(-100.0, 100.0))).collect();
        let mut out = vec![Vec4::ZERO; N];
        let _r = run_bench("mat4_mul_vec4_batch", N, 64 * 64 + N * 32, || {
            let mats = black_box(mats.as_slice());
            let v = black_box(v.as_slice());
            for i in 0..N {
                out[i] = mats[i & 63] * v[i];
            }
            black_box(out.as_ptr());
        }); res.push(finalize(_r, {
            let mut s = 0.0f64; let mut ab = 0.0f64;
            for x in &out { for c in x.to_array() { s += c as f64; ab += (c as f64).abs(); } }
            (s, ab)
        }));
    }

    // 9. mat4_transform_point3_batch
    {
        const N: usize = 100_000;
        let mut rng = Rng::new(9);
        let mats: Vec<Mat4> = (0..64).map(|_| Mat4::from_cols_array(&rng.mat4_affine())).collect();
        let p_raw: Vec<[f32; 3]> = (0..N).map(|_| rng.vec3(-100.0, 100.0)).collect();
        if !use_vec3a {
            let p: Vec<Vec3> = p_raw.into_iter().map(Vec3::from_array).collect();
            let mut out = vec![Vec3::ZERO; N];
            let _r = run_bench("mat4_transform_point3_batch", N, 64 * 64 + N * 24, || {
                let mats = black_box(mats.as_slice());
                let p = black_box(p.as_slice());
                for i in 0..N {
                    out[i] = mats[i & 63].transform_point3(p[i]);
                }
                black_box(out.as_ptr());
            }); res.push(finalize(_r, {
                let mut s = 0.0f64; let mut ab = 0.0f64;
                for v in &out { for c in v.to_array() { s += c as f64; ab += (c as f64).abs(); } }
                (s, ab)
            }));
        } else {
            let p: Vec<Vec3A> = p_raw.into_iter().map(Vec3A::from_array).collect();
            let mut out = vec![Vec3A::ZERO; N];
            let _r = run_bench("mat4_transform_point3_batch", N, 64 * 64 + N * 32, || {
                let mats = black_box(mats.as_slice());
                let p = black_box(p.as_slice());
                for i in 0..N {
                    out[i] = mats[i & 63].transform_point3a(p[i]);
                }
                black_box(out.as_ptr());
            }); res.push(finalize(_r, {
                let mut s = 0.0f64; let mut ab = 0.0f64;
                for v in &out { for c in v.to_array() { s += c as f64; ab += (c as f64).abs(); } }
                (s, ab)
            }));
        }
    }

    // 10. mat4_inverse_general_batch
    {
        const N: usize = 16_384;
        let mut rng = Rng::new(10);
        let a: Vec<Mat4> = (0..N).map(|_| Mat4::from_cols_array(&rng.mat4_non_affine_inv())).collect();
        let mut out = vec![Mat4::IDENTITY; N];
        let _r = run_bench("mat4_inverse_general_batch", N, N * 128, || {
            let a = black_box(a.as_slice());
            for i in 0..N {
                out[i] = a[i].inverse();
            }
            black_box(out.as_ptr());
        }); res.push(finalize(_r, {
            let mut s = 0.0f64; let mut ab = 0.0f64;
            for m in &out { for x in m.to_cols_array() { s += x as f64; ab += (x as f64).abs(); } }
            (s, ab)
        }));
    }

    // 11. mat4_inverse_affine_batch
    {
        const N: usize = 16_384;
        let mut rng = Rng::new(11);
        let a_raw: Vec<Mat4> = (0..N).map(|_| Mat4::from_cols_array(&rng.mat4_affine())).collect();
        if !use_vec3a {
            let mut out = vec![Mat4::IDENTITY; N];
            let _r = run_bench("mat4_inverse_affine_batch", N, N * 128, || {
                let a = black_box(a_raw.as_slice());
                for i in 0..N {
                    out[i] = Mat4::from(Affine3A::from_mat4(a[i]).inverse());
                }
                black_box(out.as_ptr());
            }); res.push(finalize(_r, {
                let mut s = 0.0f64; let mut ab = 0.0f64;
                for m in &out { for x in m.to_cols_array() { s += x as f64; ab += (x as f64).abs(); } }
                (s, ab)
            }));
        } else {
            let a: Vec<Affine3A> = a_raw.into_iter().map(Affine3A::from_mat4).collect();
            let mut out = vec![Affine3A::IDENTITY; N];
            let _r = run_bench("mat4_inverse_affine_batch", N, N * 128, || {
                let a = black_box(a.as_slice());
                for i in 0..N {
                    out[i] = a[i].inverse();
                }
                black_box(out.as_ptr());
            }); res.push(finalize(_r, {
                let mut s = 0.0f64; let mut ab = 0.0f64;
                for af in &out { for x in Mat4::from(*af).to_cols_array() { s += x as f64; ab += (x as f64).abs(); } }
                (s, ab)
            }));
        }
    }

    // 12. mat4_transpose_batch
    {
        const N: usize = 16_384;
        let mut rng = Rng::new(12);
        let a: Vec<Mat4> = (0..N).map(|_| Mat4::from_cols_array(&rng.mat4_non_affine_inv())).collect();
        let mut out = vec![Mat4::IDENTITY; N];
        let _r = run_bench("mat4_transpose_batch", N, N * 128, || {
            let a = black_box(a.as_slice());
            for i in 0..N {
                out[i] = a[i].transpose();
            }
            black_box(out.as_ptr());
        }); res.push(finalize(_r, {
            let mut s = 0.0f64; let mut ab = 0.0f64;
            for m in &out { for x in m.to_cols_array() { s += x as f64; ab += (x as f64).abs(); } }
            (s, ab)
        }));
    }

    // 13. mat4_perspective_look_at_batch
    {
        const N: usize = 16_384;
        #[derive(Clone, Copy)]
        struct Cam { eye: Vec3, center: Vec3, fov: f32, aspect: f32, zn: f32, zf: f32 }
        let mut rng = Rng::new(13);
        let cams: Vec<Cam> = (0..N).map(|_| {
            let eye = Vec3::from_array(rng.vec3(-50.0, 50.0));
            let yaw = rng.range(0.0, crate::common::TWO_PI);
            let pitch = rng.range(-0.8, 0.8);
            let dist = rng.range(5.0, 30.0);
            let fov = rng.range(0.5, 1.8);
            let aspect = rng.range(1.0, 2.5);
            let zn = rng.range(0.05, 1.0);
            let zf = rng.range(50.0, 1000.0);
            let center = eye + Vec3::new(pitch.cos() * yaw.cos(), pitch.sin(), pitch.cos() * yaw.sin()) * dist;
            Cam { eye, center, fov, aspect, zn, zf }
        }).collect();
        let mut out = vec![Mat4::IDENTITY; N];
        let _r = run_bench("mat4_perspective_look_at_batch", N, N * (40 + 64), || {
            let cams = black_box(cams.as_slice());
            for i in 0..N {
                let c = cams[i];
                let proj = glam::camera::rh::proj::directx::perspective(c.fov, c.aspect, c.zn, c.zf);
                let view = glam::camera::rh::view::look_at_mat4(c.eye, c.center, Vec3::Y);
                out[i] = proj * view;
            }
            black_box(out.as_ptr());
        }); res.push(finalize(_r, {
            let mut s = 0.0f64; let mut ab = 0.0f64;
            for m in &out { for x in m.to_cols_array() { s += x as f64; ab += (x as f64).abs(); } }
            (s, ab)
        }));
    }

    // 14. quat_mul_chain
    {
        const N: usize = 1_048_576;
        let mut rng = Rng::new(14);
        let table: Vec<Quat> = (0..64).map(|_| Quat::from_array(rng.unit_quat())).collect();
        let mut last = Quat::IDENTITY;
        let _r = run_bench("quat_mul_chain", N, 64 * 16, || {
            let table = black_box(table.as_slice());
            let mut acc = black_box(Quat::IDENTITY);
            for i in 0..N {
                acc = acc * table[i & 63];
            }
            last = black_box(acc);
        }); res.push(finalize(_r, {
            let mut s = 0.0f64; let mut ab = 0.0f64;
            for x in last.to_array() { s += x as f64; ab += (x as f64).abs(); }
            (s, ab)
        }));
    }

    // 15. quat_mul_batch
    {
        const N: usize = 65_536;
        let mut rng = Rng::new(15);
        let a: Vec<Quat> = (0..N).map(|_| Quat::from_array(rng.unit_quat())).collect();
        let b: Vec<Quat> = (0..N).map(|_| Quat::from_array(rng.unit_quat())).collect();
        let mut out = vec![Quat::IDENTITY; N];
        let _r = run_bench("quat_mul_batch", N, N * 48, || {
            let a = black_box(a.as_slice());
            let b = black_box(b.as_slice());
            for i in 0..N {
                out[i] = a[i] * b[i];
            }
            black_box(out.as_ptr());
        }); res.push(finalize(_r, {
            let mut s = 0.0f64; let mut ab = 0.0f64;
            for q in &out { for x in q.to_array() { s += x as f64; ab += (x as f64).abs(); } }
            (s, ab)
        }));
    }

    // 16. quat_normalize_batch
    {
        const N: usize = 65_536;
        let mut rng = Rng::new(16);
        let a: Vec<Quat> = (0..N).map(|_| Quat::from_array(rng.quat_nonzero())).collect();
        let mut out = vec![Quat::IDENTITY; N];
        let _r = run_bench("quat_normalize_batch", N, N * 32, || {
            let a = black_box(a.as_slice());
            for i in 0..N {
                out[i] = a[i].normalize();
            }
            black_box(out.as_ptr());
        }); res.push(finalize(_r, {
            let mut s = 0.0f64; let mut ab = 0.0f64;
            for q in &out { for x in q.to_array() { s += x as f64; ab += (x as f64).abs(); } }
            (s, ab)
        }));
    }

    // 17. quat_rotate_vec3_batch
    {
        const N: usize = 65_536;
        let mut rng = Rng::new(17);
        let q: Vec<Quat> = (0..N).map(|_| Quat::from_array(rng.unit_quat())).collect();
        let v_raw: Vec<[f32; 3]> = (0..N).map(|_| rng.vec3(-10.0, 10.0)).collect();
        if !use_vec3a {
            let v: Vec<Vec3> = v_raw.into_iter().map(Vec3::from_array).collect();
            let mut out = vec![Vec3::ZERO; N];
            let _r = run_bench("quat_rotate_vec3_batch", N, N * (16 + 12 + 12), || {
                let q = black_box(q.as_slice());
                let v = black_box(v.as_slice());
                for i in 0..N {
                    out[i] = q[i] * v[i];
                }
                black_box(out.as_ptr());
            }); res.push(finalize(_r, {
                let mut s = 0.0f64; let mut ab = 0.0f64;
                for x in &out { for c in x.to_array() { s += c as f64; ab += (c as f64).abs(); } }
                (s, ab)
            }));
        } else {
            let v: Vec<Vec3A> = v_raw.into_iter().map(Vec3A::from_array).collect();
            let mut out = vec![Vec3A::ZERO; N];
            let _r = run_bench("quat_rotate_vec3_batch", N, N * 48, || {
                let q = black_box(q.as_slice());
                let v = black_box(v.as_slice());
                for i in 0..N {
                    out[i] = q[i] * v[i];
                }
                black_box(out.as_ptr());
            }); res.push(finalize(_r, {
                let mut s = 0.0f64; let mut ab = 0.0f64;
                for x in &out { for c in x.to_array() { s += c as f64; ab += (c as f64).abs(); } }
                (s, ab)
            }));
        }
    }

    // 18. quat_slerp_batch
    {
        const N: usize = 65_536;
        let mut rng = Rng::new(18);
        let a: Vec<Quat> = (0..N).map(|_| Quat::from_array(rng.unit_quat())).collect();
        let b: Vec<Quat> = (0..N).map(|_| Quat::from_array(rng.unit_quat())).collect();
        let t: Vec<f32> = (0..N).map(|_| rng.range(0.0, 1.0)).collect();
        let mut out = vec![Quat::IDENTITY; N];
        let _r = run_bench("quat_slerp_batch", N, N * (16 + 16 + 4 + 16), || {
            let a = black_box(a.as_slice());
            let b = black_box(b.as_slice());
            let t = black_box(t.as_slice());
            for i in 0..N {
                out[i] = a[i].slerp(b[i], t[i]);
            }
            black_box(out.as_ptr());
        }); res.push(finalize(_r, {
            let mut s = 0.0f64; let mut ab = 0.0f64;
            for q in &out { for x in q.to_array() { s += x as f64; ab += (x as f64).abs(); } }
            (s, ab)
        }));
    }

    // 19. quat_to_mat4_batch
    {
        const N: usize = 16_384;
        let mut rng = Rng::new(19);
        let q: Vec<Quat> = (0..N).map(|_| Quat::from_array(rng.unit_quat())).collect();
        let mut out = vec![Mat4::IDENTITY; N];
        let _r = run_bench("quat_to_mat4_batch", N, N * (16 + 64), || {
            let q = black_box(q.as_slice());
            for i in 0..N {
                out[i] = Mat4::from_quat(q[i]);
            }
            black_box(out.as_ptr());
        }); res.push(finalize(_r, {
            let mut s = 0.0f64; let mut ab = 0.0f64;
            for m in &out { for x in m.to_cols_array() { s += x as f64; ab += (x as f64).abs(); } }
            (s, ab)
        }));
    }

    // 20. mat4_from_trs_batch
    {
        const N: usize = 16_384;
        let mut rng = Rng::new(20);
        let t: Vec<Vec3> = (0..N).map(|_| Vec3::from_array(rng.vec3(-50.0, 50.0))).collect();
        let q: Vec<Quat> = (0..N).map(|_| Quat::from_array(rng.unit_quat())).collect();
        let s: Vec<Vec3> = (0..N).map(|_| Vec3::from_array(rng.vec3(0.5, 2.5))).collect();
        let mut out = vec![Mat4::IDENTITY; N];
        let _r = run_bench("mat4_from_trs_batch", N, N * (12 + 16 + 12 + 64), || {
            let t = black_box(t.as_slice());
            let q = black_box(q.as_slice());
            let s = black_box(s.as_slice());
            for i in 0..N {
                out[i] = Mat4::from_scale_rotation_translation(s[i], q[i], t[i]);
            }
            black_box(out.as_ptr());
        }); res.push(finalize(_r, {
            let mut s = 0.0f64; let mut ab = 0.0f64;
            for m in &out { for x in m.to_cols_array() { s += x as f64; ab += (x as f64).abs(); } }
            (s, ab)
        }));
    }

    // 21. skinning_pipeline
    {
        const N: usize = 16_384;
        let mut rng = Rng::new(21);
        let parent: Vec<Mat4> = (0..N).map(|_| Mat4::from_cols_array(&rng.mat4_affine())).collect();
        let t: Vec<Vec3> = (0..N).map(|_| Vec3::from_array(rng.vec3(-50.0, 50.0))).collect();
        let q: Vec<Quat> = (0..N).map(|_| Quat::from_array(rng.unit_quat())).collect();
        let s: Vec<Vec3> = (0..N).map(|_| Vec3::from_array(rng.vec3(0.5, 2.5))).collect();
        let v_raw: Vec<[f32; 3]> = (0..N).map(|_| rng.vec3(-10.0, 10.0)).collect();
        if !use_vec3a {
            let v: Vec<Vec3> = v_raw.into_iter().map(Vec3::from_array).collect();
            let mut out = vec![Vec3::ZERO; N];
            let _r = run_bench("skinning_pipeline", N, N * (64 + 12 + 16 + 12 + 12 + 12), || {
                let parent = black_box(parent.as_slice());
                let t = black_box(t.as_slice());
                let q = black_box(q.as_slice());
                let s = black_box(s.as_slice());
                let v = black_box(v.as_slice());
                for i in 0..N {
                    let local = Mat4::from_scale_rotation_translation(s[i], q[i], t[i]);
                    let world = parent[i] * local;
                    out[i] = world.transform_point3(v[i]);
                }
                black_box(out.as_ptr());
            }); res.push(finalize(_r, {
                let mut sum = 0.0f64; let mut ab = 0.0f64;
                for p in &out { for c in p.to_array() { sum += c as f64; ab += (c as f64).abs(); } }
                (sum, ab)
            }));
        } else {
            let v: Vec<Vec3A> = v_raw.into_iter().map(Vec3A::from_array).collect();
            let mut out = vec![Vec3A::ZERO; N];
            let _r = run_bench("skinning_pipeline", N, N * (64 + 12 + 16 + 12 + 16 + 16), || {
                let parent = black_box(parent.as_slice());
                let t = black_box(t.as_slice());
                let q = black_box(q.as_slice());
                let s = black_box(s.as_slice());
                let v = black_box(v.as_slice());
                for i in 0..N {
                    let local = Mat4::from_scale_rotation_translation(s[i], q[i], t[i]);
                    let world = parent[i] * local;
                    out[i] = world.transform_point3a(v[i]);
                }
                black_box(out.as_ptr());
            }); res.push(finalize(_r, {
                let mut sum = 0.0f64; let mut ab = 0.0f64;
                for p in &out { for c in p.to_array() { sum += c as f64; ab += (c as f64).abs(); } }
                (sum, ab)
            }));
        }
    }

    // 22. frustum_cull_spheres
    {
        const N: usize = 65_536;
        let planes_raw = gen_frustum_planes_ref();
        let planes: [Vec4; 6] = [
            Vec4::from_array(planes_raw[0]),
            Vec4::from_array(planes_raw[1]),
            Vec4::from_array(planes_raw[2]),
            Vec4::from_array(planes_raw[3]),
            Vec4::from_array(planes_raw[4]),
            Vec4::from_array(planes_raw[5]),
        ];
        let mut rng = Rng::new(22);
        let spheres: Vec<Vec4> = (0..N).map(|_| {
            let cx = rng.range(-120.0, 120.0);
            let cy = rng.range(-80.0, 80.0);
            let cz = rng.range(-250.0, 50.0);
            let r = rng.range(0.5, 8.0);
            Vec4::new(cx, cy, cz, r)
        }).collect();
        let mut last_count = 0u32;
        let _r = run_bench("frustum_cull_spheres", N, N * 16 + 96, || {
            let spheres = black_box(spheres.as_slice());
            let planes = black_box(&planes);
            let mut count = 0u32;
            for i in 0..N {
                let s = spheres[i];
                let c = s.truncate();
                let r = s.w;
                let mut vis = true;
                for p in planes {
                    if p.truncate().dot(c) + p.w < -r {
                        vis = false;
                        break;
                    }
                }
                if vis { count += 1; }
            }
            last_count = black_box(count);
        }); res.push(finalize(_r, (last_count as f64, last_count as f64)));
    }

    // 23. aabb_transform_batch
    {
        const N: usize = 16_384;
        let mut rng = Rng::new(23);
        let m: Vec<Mat4> = (0..N).map(|_| Mat4::from_cols_array(&rng.mat4_affine())).collect();
        let bmin_raw: Vec<[f32; 3]> = (0..N).map(|_| rng.vec3(-20.0, 0.0)).collect();
        let bmax_raw: Vec<[f32; 3]> = (0..N).enumerate().map(|(i, _)| {
            let d = rng.vec3(0.5, 10.0);
            [bmin_raw[i][0] + d[0], bmin_raw[i][1] + d[1], bmin_raw[i][2] + d[2]]
        }).collect();
        if !use_vec3a {
            let bmin: Vec<Vec3> = bmin_raw.into_iter().map(Vec3::from_array).collect();
            let bmax: Vec<Vec3> = bmax_raw.into_iter().map(Vec3::from_array).collect();
            let mut omin = vec![Vec3::ZERO; N];
            let mut omax = vec![Vec3::ZERO; N];
            let _r = run_bench("aabb_transform_batch", N, N * (64 + 48), || {
                let m = black_box(m.as_slice());
                let bmin = black_box(bmin.as_slice());
                let bmax = black_box(bmax.as_slice());
                for i in 0..N {
                    let c = (bmin[i] + bmax[i]) * 0.5;
                    let e = (bmax[i] - bmin[i]) * 0.5;
                    let mat = m[i];
                    let nc = mat.transform_point3(c);
                    let ne = mat.x_axis.truncate().abs() * e.x
                        + mat.y_axis.truncate().abs() * e.y
                        + mat.z_axis.truncate().abs() * e.z;
                    omin[i] = nc - ne;
                    omax[i] = nc + ne;
                }
                black_box(omin.as_ptr());
                black_box(omax.as_ptr());
            }); res.push(finalize(_r, {
                let mut s = 0.0f64; let mut ab = 0.0f64;
                for i in 0..N {
                    for x in omin[i].to_array() { s += x as f64; ab += (x as f64).abs(); }
                    for x in omax[i].to_array() { s += x as f64; ab += (x as f64).abs(); }
                }
                (s, ab)
            }));
        } else {
            let bmin: Vec<Vec3A> = bmin_raw.into_iter().map(Vec3A::from_array).collect();
            let bmax: Vec<Vec3A> = bmax_raw.into_iter().map(Vec3A::from_array).collect();
            let mut omin = vec![Vec3A::ZERO; N];
            let mut omax = vec![Vec3A::ZERO; N];
            let _r = run_bench("aabb_transform_batch", N, N * (64 + 64), || {
                let m = black_box(m.as_slice());
                let bmin = black_box(bmin.as_slice());
                let bmax = black_box(bmax.as_slice());
                for i in 0..N {
                    let c = (bmin[i] + bmax[i]) * 0.5;
                    let e = (bmax[i] - bmin[i]) * 0.5;
                    let mat = m[i];
                    let nc = mat.transform_point3a(c);
                    let ne = Vec3A::from_vec4(mat.x_axis).abs() * e.x
                        + Vec3A::from_vec4(mat.y_axis).abs() * e.y
                        + Vec3A::from_vec4(mat.z_axis).abs() * e.z;
                    omin[i] = nc - ne;
                    omax[i] = nc + ne;
                }
                black_box(omin.as_ptr());
                black_box(omax.as_ptr());
            }); res.push(finalize(_r, {
                let mut s = 0.0f64; let mut ab = 0.0f64;
                for i in 0..N {
                    for x in omin[i].to_array() { s += x as f64; ab += (x as f64).abs(); }
                    for x in omax[i].to_array() { s += x as f64; ab += (x as f64).abs(); }
                }
                (s, ab)
            }));
        }
    }

    res
}
