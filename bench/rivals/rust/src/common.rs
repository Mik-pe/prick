use std::hint::black_box;
use std::time::Instant;

pub const SEED_BASE: u32 = 0x1357_9B00;
pub const PI: f32 = 3.14159265358979323846;
pub const TWO_PI: f32 = 2.0 * PI;
pub const WARMUP_SAMPLES: usize = 5;
pub const TIMED_SAMPLES: usize = 15;
pub const TARGET_SAMPLE_NS: f64 = 2_500_000.0; // 2.5 ms (>= ~60,000 ticks at 24 MHz)

#[derive(Clone, Copy)]
pub struct Rng {
    state: u32,
}

impl Rng {
    #[inline]
    pub fn new(id: u32) -> Self {
        Self { state: SEED_BASE + id }
    }

    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.state = x;
        x
    }

    #[inline]
    pub fn next_f32_01(&mut self) -> f32 {
        let u = self.next_u32() >> 8;
        (u as f32) * (1.0f32 / 16777216.0f32)
    }

    #[inline]
    pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next_f32_01()
    }

    #[inline]
    pub fn vec3(&mut self, lo: f32, hi: f32) -> [f32; 3] {
        [self.range(lo, hi), self.range(lo, hi), self.range(lo, hi)]
    }

    #[inline]
    pub fn vec3_nonzero(&mut self, lo: f32, hi: f32) -> [f32; 3] {
        let mut v = self.vec3(lo, hi);
        if v[0] * v[0] + v[1] * v[1] + v[2] * v[2] < 0.01f32 {
            v[0] += 1.0f32;
        }
        v
    }

    #[inline]
    pub fn vec4(&mut self, lo: f32, hi: f32) -> [f32; 4] {
        [
            self.range(lo, hi),
            self.range(lo, hi),
            self.range(lo, hi),
            self.range(lo, hi),
        ]
    }

    #[inline]
    pub fn unit_quat(&mut self) -> [f32; 4] {
        let u1 = self.next_f32_01();
        let u2 = self.range(0.0, TWO_PI);
        let u3 = self.range(0.0, TWO_PI);
        let r1 = (1.0f32 - u1).sqrt();
        let r2 = u1.sqrt();
        [r1 * u2.sin(), r1 * u2.cos(), r2 * u3.sin(), r2 * u3.cos()]
    }

    #[inline]
    pub fn quat_nonzero(&mut self) -> [f32; 4] {
        let mut q = self.vec4(-10.0, 10.0);
        if q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3] < 0.01f32 {
            q[3] += 1.0f32;
        }
        q
    }

    #[inline]
    pub fn mat4_non_affine_inv(&mut self) -> [f32; 16] {
        let mut m = [0.0f32; 16];
        for col in 0..4 {
            for row in 0..4 {
                m[col * 4 + row] = if col == row {
                    self.range(2.0, 3.5)
                } else {
                    self.range(-0.4, 0.4)
                };
            }
        }
        m
    }

    #[inline]
    pub fn mat4_affine(&mut self) -> [f32; 16] {
        let t = self.vec3(-50.0, 50.0);
        let q = self.unit_quat();
        let s = self.vec3(0.5, 2.5);
        from_trs_ref(t, q, s)
    }

    #[inline]
    pub fn mat4_rot(&mut self) -> [f32; 16] {
        let q = self.unit_quat();
        quat_to_mat4_ref(q)
    }
}

#[inline]
pub fn quat_to_mat4_ref(q: [f32; 4]) -> [f32; 16] {
    let [x, y, z, w] = q;
    let x2 = x + x;
    let y2 = y + y;
    let z2 = z + z;
    let xx = x * x2;
    let xy = x * y2;
    let xz = x * z2;
    let yy = y * y2;
    let yz = y * z2;
    let zz = z * z2;
    let wx = w * x2;
    let wy = w * y2;
    let wz = w * z2;
    [
        1.0 - (yy + zz), xy + wz, xz - wy, 0.0,
        xy - wz, 1.0 - (xx + zz), yz + wx, 0.0,
        xz + wy, yz - wx, 1.0 - (xx + yy), 0.0,
        0.0, 0.0, 0.0, 1.0,
    ]
}

#[inline]
pub fn from_trs_ref(t: [f32; 3], q: [f32; 4], s: [f32; 3]) -> [f32; 16] {
    let mut m = quat_to_mat4_ref(q);
    m[0] *= s[0]; m[1] *= s[0]; m[2] *= s[0];
    m[4] *= s[1]; m[5] *= s[1]; m[6] *= s[1];
    m[8] *= s[2]; m[9] *= s[2]; m[10] *= s[2];
    m[12] = t[0]; m[13] = t[1]; m[14] = t[2]; m[15] = 1.0;
    m
}

pub fn mul_mat4_ref(a: [f32; 16], b: [f32; 16]) -> [f32; 16] {
    let mut out = [0.0f32; 16];
    for c in 0..4 {
        for r in 0..4 {
            out[c * 4 + r] = a[r] * b[c * 4]
                + a[4 + r] * b[c * 4 + 1]
                + a[8 + r] * b[c * 4 + 2]
                + a[12 + r] * b[c * 4 + 3];
        }
    }
    out
}

pub fn gen_frustum_planes_ref() -> [[f32; 4]; 6] {
    let eye = [0.0f32, 5.0, 20.0];
    let center = [0.0f32, 0.0, 0.0];
    let up = [0.0f32, 1.0, 0.0];
    let fov_y = 1.04719755f32;
    let aspect = 16.0f32 / 9.0f32;
    let z_near = 0.1f32;
    let z_far = 500.0f32;

    let f_val = 1.0f32 / (fov_y * 0.5f32).tan();
    let proj = [
        f_val / aspect, 0.0, 0.0, 0.0,
        0.0, f_val, 0.0, 0.0,
        0.0, 0.0, z_far / (z_near - z_far), -1.0,
        0.0, 0.0, (z_near * z_far) / (z_near - z_far), 0.0,
    ];

    let norm3 = |v: [f32; 3]| -> [f32; 3] {
        let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        [v[0] / l, v[1] / l, v[2] / l]
    };
    let cross3 = |a: [f32; 3], b: [f32; 3]| -> [f32; 3] {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let dot3 = |a: [f32; 3], b: [f32; 3]| -> f32 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] };

    let f = norm3([center[0] - eye[0], center[1] - eye[1], center[2] - eye[2]]);
    let s = norm3(cross3(f, up));
    let u = cross3(s, f);
    let view = [
        s[0], u[0], -f[0], 0.0,
        s[1], u[1], -f[1], 0.0,
        s[2], u[2], -f[2], 0.0,
        -dot3(s, eye), -dot3(u, eye), dot3(f, eye), 1.0,
    ];

    let vp = mul_mat4_ref(proj, view);
    let row = |k: usize| -> [f32; 4] { [vp[k], vp[4 + k], vp[8 + k], vp[12 + k]] };
    let r0 = row(0);
    let r1 = row(1);
    let r2 = row(2);
    let r3 = row(3);
    let norm_p = |p: [f32; 4]| -> [f32; 4] {
        let l = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        [p[0] / l, p[1] / l, p[2] / l, p[3] / l]
    };
    let add4 = |a: [f32; 4], b: [f32; 4]| -> [f32; 4] {
        [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]]
    };
    let sub4 = |a: [f32; 4], b: [f32; 4]| -> [f32; 4] {
        [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]]
    };
    [
        norm_p(add4(r3, r0)),
        norm_p(sub4(r3, r0)),
        norm_p(add4(r3, r1)),
        norm_p(sub4(r3, r1)),
        norm_p(r2),
        norm_p(sub4(r3, r2)),
    ]
}

pub struct BenchResult {
    pub name: &'static str,
    pub n: usize,
    pub inner_reps: usize,
    pub median_ns: f64,
    pub min_ns: f64,
    pub p95_ns: f64,
    pub checksum: f64,
    pub abs_sum: f64,
    pub working_set_bytes: usize,
    pub samples_ns_per_op: Vec<f64>,
}

pub fn run_bench<F>(
    name: &'static str,
    n: usize,
    working_set_bytes: usize,
    mut run_once: F,
) -> BenchResult
where
    F: FnMut(),
{
    // Calibrate inner_reps using one untimed probe.
    run_once();
    let t0 = Instant::now();
    run_once();
    let single_ns = t0.elapsed().as_nanos().max(1) as f64;
    let inner_reps = ((TARGET_SAMPLE_NS / single_ns).ceil() as usize).clamp(1, 100_000);

    // Warmup
    for _ in 0..WARMUP_SAMPLES {
        for _ in 0..inner_reps {
            run_once();
        }
    }

    let mut samples = Vec::with_capacity(TIMED_SAMPLES);
    for _ in 0..TIMED_SAMPLES {
        let start = Instant::now();
        for _ in 0..inner_reps {
            run_once();
        }
        let elapsed_ns = start.elapsed().as_nanos() as f64;
        samples.push(elapsed_ns / ((inner_reps as f64) * (n as f64)));
    }

    let mut sorted = samples.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median_ns = sorted[sorted.len() / 2];
    let min_ns = sorted[0];
    let p95_idx = (0.95 * ((sorted.len() - 1) as f64)) as usize;
    let p95_ns = sorted[p95_idx];

    BenchResult {
        name,
        n,
        inner_reps,
        median_ns,
        min_ns,
        p95_ns,
        checksum: 0.0,
        abs_sum: 0.0,
        working_set_bytes,
        samples_ns_per_op: samples,
    }
}

#[inline]
pub fn finalize(mut r: BenchResult, sum: (f64, f64)) -> BenchResult {
    let (c, a) = black_box(sum);
    r.checksum = c;
    r.abs_sum = a;
    r
}

#[allow(dead_code)]
#[inline]
pub fn sum_f32_slice(xs: &[f32]) -> (f64, f64) {
    let mut s = 0.0f64;
    let mut a = 0.0f64;
    for &v in xs {
        let d = v as f64;
        s += d;
        a += d.abs();
    }
    (s, a)
}

pub fn emit_json(lib_name: &str, version: &str, notes: &str, results: &[BenchResult]) {
    print!("    \"{}\": {{\n", lib_name);
    print!("      \"version\": \"{}\",\n", version);
    print!("      \"notes\": \"{}\",\n", notes);
    print!("      \"workloads\": {{\n");
    for (idx, r) in results.iter().enumerate() {
        let comma = if idx + 1 < results.len() { "," } else { "" };
        print!("        \"{}\": {{\n", r.name);
        print!("          \"n\": {},\n", r.n);
        print!("          \"inner_reps\": {},\n", r.inner_reps);
        print!("          \"working_set_bytes\": {},\n", r.working_set_bytes);
        print!("          \"median_ns_per_op\": {:.6},\n", r.median_ns);
        print!("          \"min_ns_per_op\": {:.6},\n", r.min_ns);
        print!("          \"p95_ns_per_op\": {:.6},\n", r.p95_ns);
        print!("          \"checksum\": {:.9e},\n", r.checksum);
        print!("          \"abs_sum\": {:.9e},\n", r.abs_sum);
        print!("          \"samples_ns_per_op\": [");
        for (si, sv) in r.samples_ns_per_op.iter().enumerate() {
            if si > 0 { print!(", "); }
            print!("{:.6}", sv);
        }
        print!("]\n        }}{}\n", comma);
    }
    print!("      }}\n    }}");
}
