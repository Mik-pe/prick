use std::hint::black_box;
use nalgebra::{Matrix3, Matrix4, Point3, Quaternion, UnitQuaternion, Vector3, Vector4};
use crate::common::{gen_frustum_planes_ref, finalize, run_bench, BenchResult, Rng};

#[inline]
fn perspective_rh_zo(fov_y: f32, aspect: f32, z_near: f32, z_far: f32) -> Matrix4<f32> {
    let f = 1.0f32 / (fov_y * 0.5f32).tan();
    Matrix4::new(
        f / aspect, 0.0, 0.0, 0.0,
        0.0, f, 0.0, 0.0,
        0.0, 0.0, z_far / (z_near - z_far), (z_near * z_far) / (z_near - z_far),
        0.0, 0.0, -1.0, 0.0,
    )
}

#[inline]
fn from_trs(t: Vector3<f32>, q: UnitQuaternion<f32>, s: Vector3<f32>) -> Matrix4<f32> {
    let mut m = q.to_homogeneous();
    m.fixed_view_mut::<3, 1>(0, 0).scale_mut(s.x);
    m.fixed_view_mut::<3, 1>(0, 1).scale_mut(s.y);
    m.fixed_view_mut::<3, 1>(0, 2).scale_mut(s.z);
    m[(0, 3)] = t.x;
    m[(1, 3)] = t.y;
    m[(2, 3)] = t.z;
    m
}

#[inline]
fn inverse_affine(m: &Matrix4<f32>) -> Matrix4<f32> {
    let r: Matrix3<f32> = m.fixed_view::<3, 3>(0, 0).into_owned();
    let inv_r = r.try_inverse().unwrap();
    let t = Vector3::new(m[(0, 3)], m[(1, 3)], m[(2, 3)]);
    let inv_t = -(inv_r * t);
    let mut out = Matrix4::identity();
    out.fixed_view_mut::<3, 3>(0, 0).copy_from(&inv_r);
    out[(0, 3)] = inv_t.x;
    out[(1, 3)] = inv_t.y;
    out[(2, 3)] = inv_t.z;
    out
}

pub fn run_all() -> Vec<BenchResult> {
    let mut res = Vec::with_capacity(23);

    // 1. vec3_dot_batch
    {
        const N: usize = 65_536;
        let mut rng = Rng::new(1);
        let a: Vec<Vector3<f32>> = (0..N).map(|_| Vector3::from(rng.vec3(-10.0, 10.0))).collect();
        let b: Vec<Vector3<f32>> = (0..N).map(|_| Vector3::from(rng.vec3(-10.0, 10.0))).collect();
        let mut out = vec![0.0f32; N];
        let _r = run_bench("vec3_dot_batch", N, N * 28, || {
            let a = black_box(a.as_slice());
            let b = black_box(b.as_slice());
            for i in 0..N { out[i] = a[i].dot(&b[i]); }
            black_box(out.as_ptr());
        }); res.push(finalize(_r, {
            let mut s = 0.0f64; let mut ab = 0.0f64;
            for &v in &out { s += v as f64; ab += (v as f64).abs(); }
            (s, ab)
        }));
    }

    // 2. vec3_cross_batch
    {
        const N: usize = 65_536;
        let mut rng = Rng::new(2);
        let a: Vec<Vector3<f32>> = (0..N).map(|_| Vector3::from(rng.vec3(-10.0, 10.0))).collect();
        let b: Vec<Vector3<f32>> = (0..N).map(|_| Vector3::from(rng.vec3(-10.0, 10.0))).collect();
        let mut out = vec![Vector3::zeros(); N];
        let _r = run_bench("vec3_cross_batch", N, N * 36, || {
            let a = black_box(a.as_slice());
            let b = black_box(b.as_slice());
            for i in 0..N { out[i] = a[i].cross(&b[i]); }
            black_box(out.as_ptr());
        }); res.push(finalize(_r, {
            let mut s = 0.0f64; let mut ab = 0.0f64;
            for v in &out { for &c in v.as_slice() { s += c as f64; ab += (c as f64).abs(); } }
            (s, ab)
        }));
    }

    // 3. vec3_normalize_batch
    {
        const N: usize = 65_536;
        let mut rng = Rng::new(3);
        let a: Vec<Vector3<f32>> = (0..N).map(|_| Vector3::from(rng.vec3_nonzero(-10.0, 10.0))).collect();
        let mut out = vec![Vector3::zeros(); N];
        let _r = run_bench("vec3_normalize_batch", N, N * 24, || {
            let a = black_box(a.as_slice());
            for i in 0..N { out[i] = a[i].normalize(); }
            black_box(out.as_ptr());
        }); res.push(finalize(_r, {
            let mut s = 0.0f64; let mut ab = 0.0f64;
            for v in &out { for &c in v.as_slice() { s += c as f64; ab += (c as f64).abs(); } }
            (s, ab)
        }));
    }

    // 4. vec4_dot_batch
    {
        const N: usize = 65_536;
        let mut rng = Rng::new(4);
        let a: Vec<Vector4<f32>> = (0..N).map(|_| Vector4::from(rng.vec4(-10.0, 10.0))).collect();
        let b: Vec<Vector4<f32>> = (0..N).map(|_| Vector4::from(rng.vec4(-10.0, 10.0))).collect();
        let mut out = vec![0.0f32; N];
        let _r = run_bench("vec4_dot_batch", N, N * 36, || {
            let a = black_box(a.as_slice());
            let b = black_box(b.as_slice());
            for i in 0..N { out[i] = a[i].dot(&b[i]); }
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
        let a: Vec<Vector4<f32>> = (0..N).map(|_| Vector4::from(rng.vec4(-10.0, 10.0))).collect();
        let b: Vec<Vector4<f32>> = (0..N).map(|_| Vector4::from(rng.vec4(-10.0, 10.0))).collect();
        let c: Vec<Vector4<f32>> = (0..N).map(|_| Vector4::from(rng.vec4(-10.0, 10.0))).collect();
        let mut out = vec![Vector4::zeros(); N];
        let _r = run_bench("vec4_fma_batch", N, N * 64, || {
            let a = black_box(a.as_slice());
            let b = black_box(b.as_slice());
            let c = black_box(c.as_slice());
            for i in 0..N { out[i] = a[i].component_mul(&b[i]) + c[i]; }
            black_box(out.as_ptr());
        }); res.push(finalize(_r, {
            let mut s = 0.0f64; let mut ab = 0.0f64;
            for v in &out { for &x in v.as_slice() { s += x as f64; ab += (x as f64).abs(); } }
            (s, ab)
        }));
    }

    // 6. mat4_mul_chain
    {
        const N: usize = 1_048_576;
        let mut rng = Rng::new(6);
        let table: Vec<Matrix4<f32>> = (0..64).map(|_| Matrix4::from_column_slice(&rng.mat4_rot())).collect();
        let mut last: Matrix4<f32> = Matrix4::identity();
        let _r = run_bench("mat4_mul_chain", N, 64 * 64, || {
            let table = black_box(table.as_slice());
            let mut acc = black_box(Matrix4::identity());
            for i in 0..N {
                acc = acc * table[i & 63];
            }
            last = black_box(acc);
        }); res.push(finalize(_r, {
            let mut s = 0.0f64; let mut ab = 0.0f64;
            for &x in last.as_slice() { s += x as f64; ab += (x as f64).abs(); }
            (s, ab)
        }));
    }

    // 7. mat4_mul_batch
    {
        const N: usize = 16_384;
        let mut rng = Rng::new(7);
        let a: Vec<Matrix4<f32>> = (0..N).map(|_| Matrix4::from_column_slice(&rng.mat4_affine())).collect();
        let b: Vec<Matrix4<f32>> = (0..N).map(|_| Matrix4::from_column_slice(&rng.mat4_affine())).collect();
        let mut out = vec![Matrix4::identity(); N];
        let _r = run_bench("mat4_mul_batch", N, N * 192, || {
            let a = black_box(a.as_slice());
            let b = black_box(b.as_slice());
            for i in 0..N { out[i] = a[i] * b[i]; }
            black_box(out.as_ptr());
        }); res.push(finalize(_r, {
            let mut s = 0.0f64; let mut ab = 0.0f64;
            for m in &out { for &x in m.as_slice() { s += x as f64; ab += (x as f64).abs(); } }
            (s, ab)
        }));
    }

    // 8. mat4_mul_vec4_batch
    {
        const N: usize = 100_000;
        let mut rng = Rng::new(8);
        let mats: Vec<Matrix4<f32>> = (0..64).map(|_| Matrix4::from_column_slice(&rng.mat4_affine())).collect();
        let v: Vec<Vector4<f32>> = (0..N).map(|_| Vector4::from(rng.vec4(-100.0, 100.0))).collect();
        let mut out = vec![Vector4::zeros(); N];
        let _r = run_bench("mat4_mul_vec4_batch", N, 64 * 64 + N * 32, || {
            let mats = black_box(mats.as_slice());
            let v = black_box(v.as_slice());
            for i in 0..N { out[i] = mats[i & 63] * v[i]; }
            black_box(out.as_ptr());
        }); res.push(finalize(_r, {
            let mut s = 0.0f64; let mut ab = 0.0f64;
            for x in &out { for &c in x.as_slice() { s += c as f64; ab += (c as f64).abs(); } }
            (s, ab)
        }));
    }

    // 9. mat4_transform_point3_batch
    {
        const N: usize = 100_000;
        let mut rng = Rng::new(9);
        let mats: Vec<Matrix4<f32>> = (0..64).map(|_| Matrix4::from_column_slice(&rng.mat4_affine())).collect();
        let p: Vec<Point3<f32>> = (0..N).map(|_| Point3::from(rng.vec3(-100.0, 100.0))).collect();
        let mut out = vec![Point3::origin(); N];
        let _r = run_bench("mat4_transform_point3_batch", N, 64 * 64 + N * 24, || {
            let mats = black_box(mats.as_slice());
            let p = black_box(p.as_slice());
            for i in 0..N { out[i] = mats[i & 63].transform_point(&p[i]); }
            black_box(out.as_ptr());
        }); res.push(finalize(_r, {
            let mut s = 0.0f64; let mut ab = 0.0f64;
            for v in &out { for &c in v.coords.as_slice() { s += c as f64; ab += (c as f64).abs(); } }
            (s, ab)
        }));
    }

    // 10. mat4_inverse_general_batch
    {
        const N: usize = 16_384;
        let mut rng = Rng::new(10);
        let a: Vec<Matrix4<f32>> = (0..N).map(|_| Matrix4::from_column_slice(&rng.mat4_non_affine_inv())).collect();
        let mut out = vec![Matrix4::identity(); N];
        let _r = run_bench("mat4_inverse_general_batch", N, N * 128, || {
            let a = black_box(a.as_slice());
            for i in 0..N { out[i] = a[i].try_inverse().unwrap(); }
            black_box(out.as_ptr());
        }); res.push(finalize(_r, {
            let mut s = 0.0f64; let mut ab = 0.0f64;
            for m in &out { for &x in m.as_slice() { s += x as f64; ab += (x as f64).abs(); } }
            (s, ab)
        }));
    }

    // 11. mat4_inverse_affine_batch
    {
        const N: usize = 16_384;
        let mut rng = Rng::new(11);
        let a: Vec<Matrix4<f32>> = (0..N).map(|_| Matrix4::from_column_slice(&rng.mat4_affine())).collect();
        let mut out = vec![Matrix4::identity(); N];
        let _r = run_bench("mat4_inverse_affine_batch", N, N * 128, || {
            let a = black_box(a.as_slice());
            for i in 0..N { out[i] = inverse_affine(&a[i]); }
            black_box(out.as_ptr());
        }); res.push(finalize(_r, {
            let mut s = 0.0f64; let mut ab = 0.0f64;
            for m in &out { for &x in m.as_slice() { s += x as f64; ab += (x as f64).abs(); } }
            (s, ab)
        }));
    }

    // 12. mat4_transpose_batch
    {
        const N: usize = 16_384;
        let mut rng = Rng::new(12);
        let a: Vec<Matrix4<f32>> = (0..N).map(|_| Matrix4::from_column_slice(&rng.mat4_non_affine_inv())).collect();
        let mut out = vec![Matrix4::identity(); N];
        let _r = run_bench("mat4_transpose_batch", N, N * 128, || {
            let a = black_box(a.as_slice());
            for i in 0..N { out[i] = a[i].transpose(); }
            black_box(out.as_ptr());
        }); res.push(finalize(_r, {
            let mut s = 0.0f64; let mut ab = 0.0f64;
            for m in &out { for &x in m.as_slice() { s += x as f64; ab += (x as f64).abs(); } }
            (s, ab)
        }));
    }

    // 13. mat4_perspective_look_at_batch
    {
        const N: usize = 16_384;
        #[derive(Clone, Copy)]
        struct Cam { eye: Point3<f32>, center: Point3<f32>, fov: f32, aspect: f32, zn: f32, zf: f32 }
        let mut rng = Rng::new(13);
        let cams: Vec<Cam> = (0..N).map(|_| {
            let eye_a = rng.vec3(-50.0, 50.0);
            let eye = Point3::new(eye_a[0], eye_a[1], eye_a[2]);
            let yaw = rng.range(0.0, crate::common::TWO_PI);
            let pitch = rng.range(-0.8, 0.8);
            let dist = rng.range(5.0, 30.0);
            let fov = rng.range(0.5, 1.8);
            let aspect = rng.range(1.0, 2.5);
            let zn = rng.range(0.05, 1.0);
            let zf = rng.range(50.0, 1000.0);
            let center = eye + Vector3::new(pitch.cos() * yaw.cos(), pitch.sin(), pitch.cos() * yaw.sin()) * dist;
            Cam { eye, center, fov, aspect, zn, zf }
        }).collect();
        let up = Vector3::y();
        let mut out = vec![Matrix4::identity(); N];
        let _r = run_bench("mat4_perspective_look_at_batch", N, N * 104, || {
            let cams = black_box(cams.as_slice());
            for i in 0..N {
                let c = cams[i];
                let proj = perspective_rh_zo(c.fov, c.aspect, c.zn, c.zf);
                let view = Matrix4::look_at_rh(&c.eye, &c.center, &up);
                out[i] = proj * view;
            }
            black_box(out.as_ptr());
        }); res.push(finalize(_r, {
            let mut s = 0.0f64; let mut ab = 0.0f64;
            for m in &out { for &x in m.as_slice() { s += x as f64; ab += (x as f64).abs(); } }
            (s, ab)
        }));
    }

    // 14. quat_mul_chain
    {
        const N: usize = 1_048_576;
        let mut rng = Rng::new(14);
        let table: Vec<UnitQuaternion<f32>> = (0..64).map(|_| {
            let q = rng.unit_quat();
            UnitQuaternion::new_unchecked(Quaternion::new(q[3], q[0], q[1], q[2]))
        }).collect();
        let mut last = UnitQuaternion::identity();
        let _r = run_bench("quat_mul_chain", N, 64 * 16, || {
            let table = black_box(table.as_slice());
            let mut acc = black_box(UnitQuaternion::identity());
            for i in 0..N { acc = acc * table[i & 63]; }
            last = black_box(acc);
        }); res.push(finalize(_r, {
            let v = last.quaternion().coords;
            let mut s = 0.0f64; let mut ab = 0.0f64;
            for &x in v.as_slice() { s += x as f64; ab += (x as f64).abs(); }
            (s, ab)
        }));
    }

    // 15. quat_mul_batch
    {
        const N: usize = 65_536;
        let mut rng = Rng::new(15);
        let a: Vec<UnitQuaternion<f32>> = (0..N).map(|_| {
            let q = rng.unit_quat();
            UnitQuaternion::new_unchecked(Quaternion::new(q[3], q[0], q[1], q[2]))
        }).collect();
        let b: Vec<UnitQuaternion<f32>> = (0..N).map(|_| {
            let q = rng.unit_quat();
            UnitQuaternion::new_unchecked(Quaternion::new(q[3], q[0], q[1], q[2]))
        }).collect();
        let mut out = vec![UnitQuaternion::identity(); N];
        let _r = run_bench("quat_mul_batch", N, N * 48, || {
            let a = black_box(a.as_slice());
            let b = black_box(b.as_slice());
            for i in 0..N { out[i] = a[i] * b[i]; }
            black_box(out.as_ptr());
        }); res.push(finalize(_r, {
            let mut s = 0.0f64; let mut ab = 0.0f64;
            for q in &out { for &x in q.quaternion().coords.as_slice() { s += x as f64; ab += (x as f64).abs(); } }
            (s, ab)
        }));
    }

    // 16. quat_normalize_batch
    {
        const N: usize = 65_536;
        let mut rng = Rng::new(16);
        let a: Vec<Quaternion<f32>> = (0..N).map(|_| {
            let q = rng.quat_nonzero();
            Quaternion::new(q[3], q[0], q[1], q[2])
        }).collect();
        let mut out = vec![Quaternion::identity(); N];
        let _r = run_bench("quat_normalize_batch", N, N * 32, || {
            let a = black_box(a.as_slice());
            for i in 0..N { out[i] = a[i].normalize(); }
            black_box(out.as_ptr());
        }); res.push(finalize(_r, {
            let mut s = 0.0f64; let mut ab = 0.0f64;
            for q in &out { for &x in q.coords.as_slice() { s += x as f64; ab += (x as f64).abs(); } }
            (s, ab)
        }));
    }

    // 17. quat_rotate_vec3_batch
    {
        const N: usize = 65_536;
        let mut rng = Rng::new(17);
        let q: Vec<UnitQuaternion<f32>> = (0..N).map(|_| {
            let q = rng.unit_quat();
            UnitQuaternion::new_unchecked(Quaternion::new(q[3], q[0], q[1], q[2]))
        }).collect();
        let v: Vec<Vector3<f32>> = (0..N).map(|_| Vector3::from(rng.vec3(-10.0, 10.0))).collect();
        let mut out = vec![Vector3::zeros(); N];
        let _r = run_bench("quat_rotate_vec3_batch", N, N * 40, || {
            let q = black_box(q.as_slice());
            let v = black_box(v.as_slice());
            for i in 0..N { out[i] = q[i] * v[i]; }
            black_box(out.as_ptr());
        }); res.push(finalize(_r, {
            let mut s = 0.0f64; let mut ab = 0.0f64;
            for x in &out { for &c in x.as_slice() { s += c as f64; ab += (c as f64).abs(); } }
            (s, ab)
        }));
    }

    // 18. quat_slerp_batch
    {
        const N: usize = 65_536;
        let mut rng = Rng::new(18);
        let a: Vec<UnitQuaternion<f32>> = (0..N).map(|_| {
            let q = rng.unit_quat();
            UnitQuaternion::new_unchecked(Quaternion::new(q[3], q[0], q[1], q[2]))
        }).collect();
        let b: Vec<UnitQuaternion<f32>> = (0..N).map(|_| {
            let q = rng.unit_quat();
            UnitQuaternion::new_unchecked(Quaternion::new(q[3], q[0], q[1], q[2]))
        }).collect();
        let t: Vec<f32> = (0..N).map(|_| rng.range(0.0, 1.0)).collect();
        let mut out = vec![UnitQuaternion::identity(); N];
        let _r = run_bench("quat_slerp_batch", N, N * 52, || {
            let a = black_box(a.as_slice());
            let b = black_box(b.as_slice());
            let t = black_box(t.as_slice());
            for i in 0..N { out[i] = a[i].slerp(&b[i], t[i]); }
            black_box(out.as_ptr());
        }); res.push(finalize(_r, {
            let mut s = 0.0f64; let mut ab = 0.0f64;
            for q in &out { for &x in q.quaternion().coords.as_slice() { s += x as f64; ab += (x as f64).abs(); } }
            (s, ab)
        }));
    }

    // 19. quat_to_mat4_batch
    {
        const N: usize = 16_384;
        let mut rng = Rng::new(19);
        let q: Vec<UnitQuaternion<f32>> = (0..N).map(|_| {
            let q = rng.unit_quat();
            UnitQuaternion::new_unchecked(Quaternion::new(q[3], q[0], q[1], q[2]))
        }).collect();
        let mut out = vec![Matrix4::identity(); N];
        let _r = run_bench("quat_to_mat4_batch", N, N * 80, || {
            let q = black_box(q.as_slice());
            for i in 0..N { out[i] = q[i].to_homogeneous(); }
            black_box(out.as_ptr());
        }); res.push(finalize(_r, {
            let mut s = 0.0f64; let mut ab = 0.0f64;
            for m in &out { for &x in m.as_slice() { s += x as f64; ab += (x as f64).abs(); } }
            (s, ab)
        }));
    }

    // 20. mat4_from_trs_batch
    {
        const N: usize = 16_384;
        let mut rng = Rng::new(20);
        let t: Vec<Vector3<f32>> = (0..N).map(|_| Vector3::from(rng.vec3(-50.0, 50.0))).collect();
        let q: Vec<UnitQuaternion<f32>> = (0..N).map(|_| {
            let q = rng.unit_quat();
            UnitQuaternion::new_unchecked(Quaternion::new(q[3], q[0], q[1], q[2]))
        }).collect();
        let s: Vec<Vector3<f32>> = (0..N).map(|_| Vector3::from(rng.vec3(0.5, 2.5))).collect();
        let mut out = vec![Matrix4::identity(); N];
        let _r = run_bench("mat4_from_trs_batch", N, N * 104, || {
            let t = black_box(t.as_slice());
            let q = black_box(q.as_slice());
            let s = black_box(s.as_slice());
            for i in 0..N { out[i] = from_trs(t[i], q[i], s[i]); }
            black_box(out.as_ptr());
        }); res.push(finalize(_r, {
            let mut s = 0.0f64; let mut ab = 0.0f64;
            for m in &out { for &x in m.as_slice() { s += x as f64; ab += (x as f64).abs(); } }
            (s, ab)
        }));
    }

    // 21. skinning_pipeline
    {
        const N: usize = 16_384;
        let mut rng = Rng::new(21);
        let parent: Vec<Matrix4<f32>> = (0..N).map(|_| Matrix4::from_column_slice(&rng.mat4_affine())).collect();
        let t: Vec<Vector3<f32>> = (0..N).map(|_| Vector3::from(rng.vec3(-50.0, 50.0))).collect();
        let q: Vec<UnitQuaternion<f32>> = (0..N).map(|_| {
            let q = rng.unit_quat();
            UnitQuaternion::new_unchecked(Quaternion::new(q[3], q[0], q[1], q[2]))
        }).collect();
        let s: Vec<Vector3<f32>> = (0..N).map(|_| Vector3::from(rng.vec3(0.5, 2.5))).collect();
        let v: Vec<Point3<f32>> = (0..N).map(|_| Point3::from(rng.vec3(-10.0, 10.0))).collect();
        let mut out = vec![Point3::origin(); N];
        let _r = run_bench("skinning_pipeline", N, N * 128, || {
            let parent = black_box(parent.as_slice());
            let t = black_box(t.as_slice());
            let q = black_box(q.as_slice());
            let s = black_box(s.as_slice());
            let v = black_box(v.as_slice());
            for i in 0..N {
                let local = from_trs(t[i], q[i], s[i]);
                let world = parent[i] * local;
                out[i] = world.transform_point(&v[i]);
            }
            black_box(out.as_ptr());
        }); res.push(finalize(_r, {
            let mut sum = 0.0f64; let mut ab = 0.0f64;
            for p in &out { for &c in p.coords.as_slice() { sum += c as f64; ab += (c as f64).abs(); } }
            (sum, ab)
        }));
    }

    // 22. frustum_cull_spheres
    {
        const N: usize = 65_536;
        let planes_raw = gen_frustum_planes_ref();
        let planes: [Vector4<f32>; 6] = [
            Vector4::from(planes_raw[0]),
            Vector4::from(planes_raw[1]),
            Vector4::from(planes_raw[2]),
            Vector4::from(planes_raw[3]),
            Vector4::from(planes_raw[4]),
            Vector4::from(planes_raw[5]),
        ];
        let mut rng = Rng::new(22);
        let spheres: Vec<Vector4<f32>> = (0..N).map(|_| {
            let cx = rng.range(-120.0, 120.0);
            let cy = rng.range(-80.0, 80.0);
            let cz = rng.range(-250.0, 50.0);
            let r = rng.range(0.5, 8.0);
            Vector4::new(cx, cy, cz, r)
        }).collect();
        let mut last_count = 0u32;
        let _r = run_bench("frustum_cull_spheres", N, N * 16 + 96, || {
            let spheres = black_box(spheres.as_slice());
            let planes = black_box(&planes);
            let mut count = 0u32;
            for i in 0..N {
                let s = spheres[i];
                let c = Vector3::new(s.x, s.y, s.z);
                let r = s.w;
                let mut vis = true;
                for p in planes {
                    if Vector3::new(p.x, p.y, p.z).dot(&c) + p.w < -r {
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
        let m: Vec<Matrix4<f32>> = (0..N).map(|_| Matrix4::from_column_slice(&rng.mat4_affine())).collect();
        let bmin: Vec<Vector3<f32>> = (0..N).map(|_| Vector3::from(rng.vec3(-20.0, 0.0))).collect();
        let bmax: Vec<Vector3<f32>> = (0..N).map(|i| bmin[i] + Vector3::from(rng.vec3(0.5, 10.0))).collect();
        let mut omin = vec![Vector3::zeros(); N];
        let mut omax = vec![Vector3::zeros(); N];
        let _r = run_bench("aabb_transform_batch", N, N * 112, || {
            let m = black_box(m.as_slice());
            let bmin = black_box(bmin.as_slice());
            let bmax = black_box(bmax.as_slice());
            for i in 0..N {
                let c = (bmin[i] + bmax[i]) * 0.5;
                let e = (bmax[i] - bmin[i]) * 0.5;
                let mat = &m[i];
                let nc = mat.transform_point(&Point3::from(c)).coords;
                let c0 = mat.column(0).xyz().abs();
                let c1 = mat.column(1).xyz().abs();
                let c2 = mat.column(2).xyz().abs();
                let ne = c0 * e.x + c1 * e.y + c2 * e.z;
                omin[i] = nc - ne;
                omax[i] = nc + ne;
            }
            black_box(omin.as_ptr());
            black_box(omax.as_ptr());
        }); res.push(finalize(_r, {
            let mut s = 0.0f64; let mut ab = 0.0f64;
            for i in 0..N {
                for &x in omin[i].as_slice() { s += x as f64; ab += (x as f64).abs(); }
                for &x in omax[i].as_slice() { s += x as f64; ab += (x as f64).abs(); }
            }
            (s, ab)
        }));
    }

    res
}
