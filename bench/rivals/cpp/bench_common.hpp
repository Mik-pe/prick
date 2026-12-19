#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <vector>

static constexpr uint32_t RIVAL_SEED_BASE = 0x13579B00u;
static constexpr float RIVAL_PI = 3.14159265358979323846f;
static constexpr float RIVAL_TWO_PI = 2.0f * RIVAL_PI;
static constexpr int RIVAL_WARMUP_SAMPLES = 5;
static constexpr int RIVAL_TIMED_SAMPLES = 15;
static constexpr double RIVAL_TARGET_SAMPLE_NS = 2500000.0;

static inline uint64_t now_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ull + static_cast<uint64_t>(ts.tv_nsec);
}

static inline void escape_ptr(const void* p) {
    asm volatile("" : : "r"(p) : "memory");
}

static inline void escape_u32(uint32_t v) {
    asm volatile("" : : "r"(v) : "memory");
}

struct Rng {
    uint32_t state;
    explicit Rng(uint32_t id) : state(RIVAL_SEED_BASE + id) {}

    inline uint32_t next_u32() {
        uint32_t x = state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        state = x;
        return x;
    }

    inline float next_f32_01() {
        uint32_t u = next_u32() >> 8;
        return static_cast<float>(u) * (1.0f / 16777216.0f);
    }

    inline float range(float lo, float hi) {
        return lo + (hi - lo) * next_f32_01();
    }

    inline void vec3(float lo, float hi, float out[3]) {
        out[0] = range(lo, hi);
        out[1] = range(lo, hi);
        out[2] = range(lo, hi);
    }

    inline void vec3_nonzero(float lo, float hi, float out[3]) {
        vec3(lo, hi, out);
        if (out[0]*out[0] + out[1]*out[1] + out[2]*out[2] < 0.01f) {
            out[0] += 1.0f;
        }
    }

    inline void vec4(float lo, float hi, float out[4]) {
        out[0] = range(lo, hi);
        out[1] = range(lo, hi);
        out[2] = range(lo, hi);
        out[3] = range(lo, hi);
    }

    inline void unit_quat(float out[4]) {
        float u1 = next_f32_01();
        float u2 = range(0.0f, RIVAL_TWO_PI);
        float u3 = range(0.0f, RIVAL_TWO_PI);
        float r1 = std::sqrt(1.0f - u1);
        float r2 = std::sqrt(u1);
        out[0] = r1 * std::sin(u2);
        out[1] = r1 * std::cos(u2);
        out[2] = r2 * std::sin(u3);
        out[3] = r2 * std::cos(u3);
    }

    inline void quat_nonzero(float out[4]) {
        vec4(-10.0f, 10.0f, out);
        if (out[0]*out[0] + out[1]*out[1] + out[2]*out[2] + out[3]*out[3] < 0.01f) {
            out[3] += 1.0f;
        }
    }

    inline void mat4_non_affine_inv(float out[16]) {
        for (int col = 0; col < 4; ++col) {
            for (int row = 0; row < 4; ++row) {
                out[col * 4 + row] = (col == row) ? range(2.0f, 3.5f) : range(-0.4f, 0.4f);
            }
        }
    }

    inline void quat_to_mat4_ref(const float q[4], float m[16]) {
        float x = q[0], y = q[1], z = q[2], w = q[3];
        float x2 = x + x, y2 = y + y, z2 = z + z;
        float xx = x * x2, xy = x * y2, xz = x * z2;
        float yy = y * y2, yz = y * z2, zz = z * z2;
        float wx = w * x2, wy = w * y2, wz = w * z2;
        m[0]  = 1.0f - (yy + zz); m[1]  = xy + wz;          m[2]  = xz - wy;          m[3]  = 0.0f;
        m[4]  = xy - wz;          m[5]  = 1.0f - (xx + zz); m[6]  = yz + wx;          m[7]  = 0.0f;
        m[8]  = xz + wy;          m[9]  = yz - wx;          m[10] = 1.0f - (xx + yy); m[11] = 0.0f;
        m[12] = 0.0f;             m[13] = 0.0f;             m[14] = 0.0f;             m[15] = 1.0f;
    }

    inline void mat4_affine(float out[16]) {
        float t[3], q[4], s[3];
        vec3(-50.0f, 50.0f, t);
        unit_quat(q);
        vec3(0.5f, 2.5f, s);
        quat_to_mat4_ref(q, out);
        out[0] *= s[0]; out[1] *= s[0]; out[2] *= s[0];
        out[4] *= s[1]; out[5] *= s[1]; out[6] *= s[1];
        out[8] *= s[2]; out[9] *= s[2]; out[10] *= s[2];
        out[12] = t[0]; out[13] = t[1]; out[14] = t[2]; out[15] = 1.0f;
    }

    inline void mat4_rot(float out[16]) {
        float q[4];
        unit_quat(q);
        quat_to_mat4_ref(q, out);
    }
};

static inline void mul_mat4_ref(const float a[16], const float b[16], float out[16]) {
    for (int c = 0; c < 4; ++c) {
        for (int r = 0; r < 4; ++r) {
            out[c*4 + r] = a[r]*b[c*4] + a[4+r]*b[c*4+1] + a[8+r]*b[c*4+2] + a[12+r]*b[c*4+3];
        }
    }
}

static inline void gen_frustum_planes_ref(float planes[6][4]) {
    const float eye[3] = {0.0f, 5.0f, 20.0f};
    const float center[3] = {0.0f, 0.0f, 0.0f};
    const float up[3] = {0.0f, 1.0f, 0.0f};
    const float fov_y = 1.04719755f;
    const float aspect = 16.0f / 9.0f;
    const float zn = 0.1f, zf = 500.0f;
    const float fv = 1.0f / std::tan(fov_y * 0.5f);
    const float proj[16] = {
        fv/aspect, 0, 0, 0,
        0, fv, 0, 0,
        0, 0, zf/(zn-zf), -1,
        0, 0, (zn*zf)/(zn-zf), 0
    };
    auto norm3 = [](float v[3]) {
        float l = std::sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
        v[0] /= l; v[1] /= l; v[2] /= l;
    };
    auto cross3 = [](const float a[3], const float b[3], float o[3]) {
        o[0] = a[1]*b[2] - a[2]*b[1];
        o[1] = a[2]*b[0] - a[0]*b[2];
        o[2] = a[0]*b[1] - a[1]*b[0];
    };
    auto dot3 = [](const float a[3], const float b[3]) {
        return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
    };
    float f[3] = {center[0]-eye[0], center[1]-eye[1], center[2]-eye[2]};
    norm3(f);
    float s[3]; cross3(f, up, s); norm3(s);
    float u[3]; cross3(s, f, u);
    const float view[16] = {
        s[0], u[0], -f[0], 0,
        s[1], u[1], -f[1], 0,
        s[2], u[2], -f[2], 0,
        -dot3(s, eye), -dot3(u, eye), dot3(f, eye), 1
    };
    float vp[16];
    mul_mat4_ref(proj, view, vp);
    auto row = [&](int k, float r[4]) { r[0]=vp[k]; r[1]=vp[4+k]; r[2]=vp[8+k]; r[3]=vp[12+k]; };
    float r0[4], r1[4], r2[4], r3[4];
    row(0, r0); row(1, r1); row(2, r2); row(3, r3);
    auto norm_p = [](const float p[4], float o[4]) {
        float l = std::sqrt(p[0]*p[0] + p[1]*p[1] + p[2]*p[2]);
        o[0]=p[0]/l; o[1]=p[1]/l; o[2]=p[2]/l; o[3]=p[3]/l;
    };
    float tmp[4];
    for (int i = 0; i < 4; ++i) tmp[i] = r3[i] + r0[i]; norm_p(tmp, planes[0]);
    for (int i = 0; i < 4; ++i) tmp[i] = r3[i] - r0[i]; norm_p(tmp, planes[1]);
    for (int i = 0; i < 4; ++i) tmp[i] = r3[i] + r1[i]; norm_p(tmp, planes[2]);
    for (int i = 0; i < 4; ++i) tmp[i] = r3[i] - r1[i]; norm_p(tmp, planes[3]);
    norm_p(r2, planes[4]);
    for (int i = 0; i < 4; ++i) tmp[i] = r3[i] - r2[i]; norm_p(tmp, planes[5]);
}

struct BenchResult {
    const char* name;
    size_t n;
    size_t inner_reps;
    size_t working_set_bytes;
    double median_ns;
    double min_ns;
    double p95_ns;
    double checksum;
    double abs_sum;
    std::vector<double> samples;
};

template <typename RunFn, typename SumFn>
static BenchResult run_bench(
    const char* name,
    size_t n,
    size_t working_set_bytes,
    RunFn&& run_once,
    SumFn&& sum_fn
) {
    run_once();
    uint64_t t0 = now_ns();
    run_once();
    uint64_t dt = now_ns() - t0;
    double single_ns = static_cast<double>(dt > 0 ? dt : 1);
    size_t inner_reps = static_cast<size_t>(std::ceil(RIVAL_TARGET_SAMPLE_NS / single_ns));
    if (inner_reps < 1) inner_reps = 1;
    if (inner_reps > 100000) inner_reps = 100000;

    for (int w = 0; w < RIVAL_WARMUP_SAMPLES; ++w) {
        for (size_t r = 0; r < inner_reps; ++r) run_once();
    }

    std::vector<double> samples;
    samples.reserve(RIVAL_TIMED_SAMPLES);
    for (int s = 0; s < RIVAL_TIMED_SAMPLES; ++s) {
        uint64_t start = now_ns();
        for (size_t r = 0; r < inner_reps; ++r) run_once();
        uint64_t elapsed = now_ns() - start;
        samples.push_back(static_cast<double>(elapsed) / (static_cast<double>(inner_reps) * static_cast<double>(n)));
    }

    auto [checksum, abs_sum] = sum_fn();
    std::vector<double> sorted = samples;
    std::sort(sorted.begin(), sorted.end());
    double median_ns = sorted[sorted.size() / 2];
    double min_ns = sorted[0];
    size_t p95_idx = static_cast<size_t>(0.95 * static_cast<double>(sorted.size() - 1));
    double p95_ns = sorted[p95_idx];

    return BenchResult{name, n, inner_reps, working_set_bytes, median_ns, min_ns, p95_ns, checksum, abs_sum, std::move(samples)};
}

static inline void emit_json(const char* lib_name, const char* version, const char* notes, const std::vector<BenchResult>& results) {
    std::printf("{\n  \"libraries\": {\n    \"%s\": {\n", lib_name);
    std::printf("      \"version\": \"%s\",\n", version);
    std::printf("      \"notes\": \"%s\",\n", notes);
    std::printf("      \"workloads\": {\n");
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        std::printf("        \"%s\": {\n", r.name);
        std::printf("          \"n\": %zu,\n", r.n);
        std::printf("          \"inner_reps\": %zu,\n", r.inner_reps);
        std::printf("          \"working_set_bytes\": %zu,\n", r.working_set_bytes);
        std::printf("          \"median_ns_per_op\": %.6f,\n", r.median_ns);
        std::printf("          \"min_ns_per_op\": %.6f,\n", r.min_ns);
        std::printf("          \"p95_ns_per_op\": %.6f,\n", r.p95_ns);
        std::printf("          \"checksum\": %.9e,\n", r.checksum);
        std::printf("          \"abs_sum\": %.9e,\n", r.abs_sum);
        std::printf("          \"samples_ns_per_op\": [");
        for (size_t si = 0; si < r.samples.size(); ++si) {
            if (si) std::printf(", ");
            std::printf("%.6f", r.samples[si]);
        }
        std::printf("]\n        }%s\n", (i + 1 < results.size()) ? "," : "");
    }
    std::printf("      }\n    }\n  }\n}\n");
}
