#define CGLM_FORCE_DEPTH_ZERO_TO_ONE
#include <cglm/cglm.h>
#include <cglm/clipspace/persp_rh_zo.h>
#include <cglm/clipspace/view_rh_zo.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define SEED_BASE 0x13579B00u
#define RIVAL_PI 3.14159265358979323846f
#define RIVAL_TWO_PI (2.0f * RIVAL_PI)
#define WARMUP_SAMPLES 5
#define TIMED_SAMPLES 15
#define TARGET_SAMPLE_NS 2500000.0

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}
static inline void escape_ptr(const void* p) { __asm__ volatile("" : : "r"(p) : "memory"); }
static inline void escape_u32(uint32_t v) { __asm__ volatile("" : : "r"(v) : "memory"); }

static inline uint32_t rng_next(uint32_t* st) {
    uint32_t x = *st;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *st = x; return x;
}
static inline float rng_01(uint32_t* st) {
    return (float)(rng_next(st) >> 8) * (1.0f / 16777216.0f);
}
static inline float rng_range(uint32_t* st, float lo, float hi) {
    return lo + (hi - lo) * rng_01(st);
}
static inline void rng_vec3(uint32_t* st, float lo, float hi, vec3 o) {
    o[0] = rng_range(st, lo, hi); o[1] = rng_range(st, lo, hi); o[2] = rng_range(st, lo, hi);
}
static inline void rng_vec3_nz(uint32_t* st, float lo, float hi, vec3 o) {
    rng_vec3(st, lo, hi, o);
    if (o[0]*o[0] + o[1]*o[1] + o[2]*o[2] < 0.01f) o[0] += 1.0f;
}
static inline void rng_vec4(uint32_t* st, float lo, float hi, vec4 o) {
    o[0] = rng_range(st, lo, hi); o[1] = rng_range(st, lo, hi);
    o[2] = rng_range(st, lo, hi); o[3] = rng_range(st, lo, hi);
}
static inline void rng_uquat(uint32_t* st, versor o) {
    float u1 = rng_01(st);
    float u2 = rng_range(st, 0.0f, RIVAL_TWO_PI);
    float u3 = rng_range(st, 0.0f, RIVAL_TWO_PI);
    float r1 = sqrtf(1.0f - u1), r2 = sqrtf(u1);
    o[0] = r1 * sinf(u2); o[1] = r1 * cosf(u2); o[2] = r2 * sinf(u3); o[3] = r2 * cosf(u3);
}
static inline void rng_quat_nz(uint32_t* st, versor o) {
    rng_vec4(st, -10.0f, 10.0f, o);
    if (o[0]*o[0] + o[1]*o[1] + o[2]*o[2] + o[3]*o[3] < 0.01f) o[3] += 1.0f;
}
static inline void rng_mat4_na(uint32_t* st, mat4 m) {
    for (int c = 0; c < 4; ++c)
        for (int r = 0; r < 4; ++r)
            m[c][r] = (c == r) ? rng_range(st, 2.0f, 3.5f) : rng_range(st, -0.4f, 0.4f);
}
static inline void q_to_m4_ref(const versor q, mat4 m) {
    float x=q[0], y=q[1], z=q[2], w=q[3];
    float x2=x+x, y2=y+y, z2=z+z;
    float xx=x*x2, xy=x*y2, xz=x*z2, yy=y*y2, yz=y*z2, zz=z*z2, wx=w*x2, wy=w*y2, wz=w*z2;
    m[0][0]=1-(yy+zz); m[0][1]=xy+wz;     m[0][2]=xz-wy;     m[0][3]=0;
    m[1][0]=xy-wz;     m[1][1]=1-(xx+zz); m[1][2]=yz+wx;     m[1][3]=0;
    m[2][0]=xz+wy;     m[2][1]=yz-wx;     m[2][2]=1-(xx+yy); m[2][3]=0;
    m[3][0]=0;         m[3][1]=0;         m[3][2]=0;         m[3][3]=1;
}
static inline void rng_mat4_aff(uint32_t* st, mat4 m) {
    vec3 t, s; versor q;
    rng_vec3(st, -50.0f, 50.0f, t);
    rng_uquat(st, q);
    rng_vec3(st, 0.5f, 2.5f, s);
    q_to_m4_ref(q, m);
    m[0][0]*=s[0]; m[0][1]*=s[0]; m[0][2]*=s[0];
    m[1][0]*=s[1]; m[1][1]*=s[1]; m[1][2]*=s[1];
    m[2][0]*=s[2]; m[2][1]*=s[2]; m[2][2]*=s[2];
    m[3][0]=t[0]; m[3][1]=t[1]; m[3][2]=t[2]; m[3][3]=1.0f;
}
static inline void rng_mat4_rot(uint32_t* st, mat4 m) {
    versor q; rng_uquat(st, q); q_to_m4_ref(q, m);
}
static inline void from_trs(const vec3 t, const versor q, const vec3 s, mat4 out) {
    glm_quat_mat4((float*)q, out);
    glm_vec4_scale(out[0], s[0], out[0]);
    glm_vec4_scale(out[1], s[1], out[1]);
    glm_vec4_scale(out[2], s[2], out[2]);
    out[3][0] = t[0]; out[3][1] = t[1]; out[3][2] = t[2]; out[3][3] = 1.0f;
}

static void* aligned_alloc16(size_t bytes) {
    size_t sz = (bytes + 15u) & ~15u;
    void* p = NULL;
    if (posix_memalign(&p, 16, sz) != 0) abort();
    return p;
}

static int cmp_double(const void* a, const void* b) {
    double x = *(const double*)a, y = *(const double*)b;
    return (x > y) - (x < y);
}

static void print_entry(const char* name, size_t n, size_t inner_reps, size_t ws,
                        double samples[TIMED_SAMPLES], double checksum, double abs_sum, int last) {
    double sorted[TIMED_SAMPLES];
    memcpy(sorted, samples, sizeof(sorted));
    qsort(sorted, TIMED_SAMPLES, sizeof(double), cmp_double);
    double med = sorted[TIMED_SAMPLES / 2];
    double mn = sorted[0];
    int p95i = (int)(0.95 * (double)(TIMED_SAMPLES - 1));
    double p95 = sorted[p95i];
    printf("        \"%s\": {\n", name);
    printf("          \"n\": %zu,\n", n);
    printf("          \"inner_reps\": %zu,\n", inner_reps);
    printf("          \"working_set_bytes\": %zu,\n", ws);
    printf("          \"median_ns_per_op\": %.6f,\n", med);
    printf("          \"min_ns_per_op\": %.6f,\n", mn);
    printf("          \"p95_ns_per_op\": %.6f,\n", p95);
    printf("          \"checksum\": %.9e,\n", checksum);
    printf("          \"abs_sum\": %.9e,\n", abs_sum);
    printf("          \"samples_ns_per_op\": [");
    for (int i = 0; i < TIMED_SAMPLES; ++i) {
        if (i) printf(", ");
        printf("%.6f", samples[i]);
    }
    printf("]\n        }%s\n", last ? "" : ",");
}

#define BENCH_LOOP(NAME, N, WS, BODY, SUM_BODY, LAST) do { \
    { BODY } \
    uint64_t _t0 = now_ns(); \
    { BODY } \
    uint64_t _dt = now_ns() - _t0; \
    double _s = (double)(_dt ? _dt : 1); \
    size_t _reps = (size_t)ceil(TARGET_SAMPLE_NS / _s); \
    if (_reps < 1) _reps = 1; \
    if (_reps > 100000) _reps = 100000; \
    for (int _w = 0; _w < WARMUP_SAMPLES; ++_w) for (size_t _r = 0; _r < _reps; ++_r) { BODY } \
    double _samples[TIMED_SAMPLES]; \
    for (int _k = 0; _k < TIMED_SAMPLES; ++_k) { \
        uint64_t _st = now_ns(); \
        for (size_t _r = 0; _r < _reps; ++_r) { BODY } \
        uint64_t _el = now_ns() - _st; \
        _samples[_k] = (double)_el / ((double)_reps * (double)(N)); \
    } \
    double _cs = 0.0, _ab = 0.0; \
    { SUM_BODY } \
    print_entry(NAME, N, _reps, WS, _samples, _cs, _ab, LAST); \
} while (0)

static void sum_floats_arr(const float* p, size_t cnt, double* cs, double* ab) {
    double s = 0, a = 0;
    for (size_t i = 0; i < cnt; ++i) { double d = p[i]; s += d; a += fabs(d); }
    *cs = s; *ab = a;
}

static void gen_frustum(vec4 planes[6]) {
    vec3 eye = {0.0f, 5.0f, 20.0f}, center = {0.0f, 0.0f, 0.0f}, up = {0.0f, 1.0f, 0.0f};
    mat4 proj, view, vp;
    glm_perspective_rh_zo(1.04719755f, 16.0f/9.0f, 0.1f, 500.0f, proj);
    glm_lookat_rh(eye, center, up, view);
    glm_mat4_mul(proj, view, vp);
    float r0[4] = {vp[0][0], vp[1][0], vp[2][0], vp[3][0]};
    float r1[4] = {vp[0][1], vp[1][1], vp[2][1], vp[3][1]};
    float r2[4] = {vp[0][2], vp[1][2], vp[2][2], vp[3][2]};
    float r3[4] = {vp[0][3], vp[1][3], vp[2][3], vp[3][3]};
    float tmp[4];
    for (int i = 0; i < 4; ++i) tmp[i] = r3[i] + r0[i]; glm_vec4_copy(tmp, planes[0]);
    for (int i = 0; i < 4; ++i) tmp[i] = r3[i] - r0[i]; glm_vec4_copy(tmp, planes[1]);
    for (int i = 0; i < 4; ++i) tmp[i] = r3[i] + r1[i]; glm_vec4_copy(tmp, planes[2]);
    for (int i = 0; i < 4; ++i) tmp[i] = r3[i] - r1[i]; glm_vec4_copy(tmp, planes[3]);
    glm_vec4_copy(r2, planes[4]);
    for (int i = 0; i < 4; ++i) tmp[i] = r3[i] - r2[i]; glm_vec4_copy(tmp, planes[5]);
    for (int p = 0; p < 6; ++p) {
        float l = sqrtf(planes[p][0]*planes[p][0] + planes[p][1]*planes[p][1] + planes[p][2]*planes[p][2]);
        glm_vec4_scale(planes[p], 1.0f / l, planes[p]);
    }
}

typedef struct { vec3 eye, center; float fov, aspect, zn, zf; } Cam;

int main(void) {
    printf("{\n  \"libraries\": {\n    \"cglm\": {\n");
    printf("      \"version\": \"0.9.8-git-b9b570b\",\n");
#ifdef CGLM_NEON_FP
    printf("      \"notes\": \"CGLM_NEON_FP=1 (ARM64 NEON active), affine_inv uses glm_mat4_inv (glm_inv_tr is rigid-only)\",\n");
#else
    printf("      \"notes\": \"CGLM_NEON_FP=0 (scalar)\",\n");
#endif
    printf("      \"workloads\": {\n");

    // 1. vec3_dot_batch
    {
        const size_t N = 65536; uint32_t st = SEED_BASE + 1;
        vec3* a = aligned_alloc16(N * sizeof(vec3));
        vec3* b = aligned_alloc16(N * sizeof(vec3));
        float* out = aligned_alloc16(N * sizeof(float));
        for (size_t i = 0; i < N; ++i) rng_vec3(&st, -10, 10, a[i]);
        for (size_t i = 0; i < N; ++i) rng_vec3(&st, -10, 10, b[i]);
        BENCH_LOOP("vec3_dot_batch", N, N * 28,
            escape_ptr(a); escape_ptr(b);
            for (size_t i = 0; i < N; ++i) out[i] = glm_vec3_dot(a[i], b[i]);
            escape_ptr(out);,
            sum_floats_arr(out, N, &_cs, &_ab);, 0);
        free(a); free(b); free(out);
    }

    // 2. vec3_cross_batch
    {
        const size_t N = 65536; uint32_t st = SEED_BASE + 2;
        vec3* a = aligned_alloc16(N * sizeof(vec3));
        vec3* b = aligned_alloc16(N * sizeof(vec3));
        vec3* out = aligned_alloc16(N * sizeof(vec3));
        for (size_t i = 0; i < N; ++i) rng_vec3(&st, -10, 10, a[i]);
        for (size_t i = 0; i < N; ++i) rng_vec3(&st, -10, 10, b[i]);
        BENCH_LOOP("vec3_cross_batch", N, N * 36,
            escape_ptr(a); escape_ptr(b);
            for (size_t i = 0; i < N; ++i) glm_vec3_cross(a[i], b[i], out[i]);
            escape_ptr(out);,
            sum_floats_arr((const float*)out, N * 3, &_cs, &_ab);, 0);
        free(a); free(b); free(out);
    }

    // 3. vec3_normalize_batch
    {
        const size_t N = 65536; uint32_t st = SEED_BASE + 3;
        vec3* a = aligned_alloc16(N * sizeof(vec3));
        vec3* out = aligned_alloc16(N * sizeof(vec3));
        for (size_t i = 0; i < N; ++i) rng_vec3_nz(&st, -10, 10, a[i]);
        BENCH_LOOP("vec3_normalize_batch", N, N * 24,
            escape_ptr(a);
            for (size_t i = 0; i < N; ++i) glm_vec3_normalize_to(a[i], out[i]);
            escape_ptr(out);,
            sum_floats_arr((const float*)out, N * 3, &_cs, &_ab);, 0);
        free(a); free(out);
    }

    // 4. vec4_dot_batch
    {
        const size_t N = 65536; uint32_t st = SEED_BASE + 4;
        vec4* a = aligned_alloc16(N * sizeof(vec4));
        vec4* b = aligned_alloc16(N * sizeof(vec4));
        float* out = aligned_alloc16(N * sizeof(float));
        for (size_t i = 0; i < N; ++i) rng_vec4(&st, -10, 10, a[i]);
        for (size_t i = 0; i < N; ++i) rng_vec4(&st, -10, 10, b[i]);
        BENCH_LOOP("vec4_dot_batch", N, N * 36,
            escape_ptr(a); escape_ptr(b);
            for (size_t i = 0; i < N; ++i) out[i] = glm_vec4_dot(a[i], b[i]);
            escape_ptr(out);,
            sum_floats_arr(out, N, &_cs, &_ab);, 0);
        free(a); free(b); free(out);
    }

    // 5. vec4_fma_batch
    {
        const size_t N = 65536; uint32_t st = SEED_BASE + 5;
        vec4* a = aligned_alloc16(N * sizeof(vec4));
        vec4* b = aligned_alloc16(N * sizeof(vec4));
        vec4* c = aligned_alloc16(N * sizeof(vec4));
        vec4* out = aligned_alloc16(N * sizeof(vec4));
        for (size_t i = 0; i < N; ++i) rng_vec4(&st, -10, 10, a[i]);
        for (size_t i = 0; i < N; ++i) rng_vec4(&st, -10, 10, b[i]);
        for (size_t i = 0; i < N; ++i) rng_vec4(&st, -10, 10, c[i]);
        BENCH_LOOP("vec4_fma_batch", N, N * 64,
            escape_ptr(a); escape_ptr(b); escape_ptr(c);
            for (size_t i = 0; i < N; ++i) {
                vec4 tmp;
                glm_vec4_mul(a[i], b[i], tmp);
                glm_vec4_add(tmp, c[i], out[i]);
            }
            escape_ptr(out);,
sum_floats_arr((const float*)out, N * 4, &_cs, &_ab);, 0);
        free(a); free(b); free(c); free(out);
    }

    // 6. mat4_mul_chain
    {
        const size_t N = 1048576; uint32_t st = SEED_BASE + 6;
        CGLM_ALIGN_MAT mat4 table[64];
        for (int i = 0; i < 64; ++i) rng_mat4_rot(&st, table[i]);
        CGLM_ALIGN_MAT mat4 last;
        BENCH_LOOP("mat4_mul_chain", N, 64 * 64,
            escape_ptr(table);
            CGLM_ALIGN_MAT mat4 acc; glm_mat4_identity(acc);
            escape_ptr(acc);
            for (size_t i = 0; i < N; ++i) {
                CGLM_ALIGN_MAT mat4 tmp;
                glm_mat4_mul(acc, table[i & 63], tmp);
                glm_mat4_copy(tmp, acc);
            }
            escape_ptr(acc);
            glm_mat4_copy(acc, last);,
            sum_floats_arr((const float*)last, 16, &_cs, &_ab);, 0);
    }

    // 7. mat4_mul_batch
    {
        const size_t N = 16384; uint32_t st = SEED_BASE + 7;
        mat4* a = aligned_alloc16(N * sizeof(mat4));
        mat4* b = aligned_alloc16(N * sizeof(mat4));
        mat4* out = aligned_alloc16(N * sizeof(mat4));
        for (size_t i = 0; i < N; ++i) rng_mat4_aff(&st, a[i]);
        for (size_t i = 0; i < N; ++i) rng_mat4_aff(&st, b[i]);
        BENCH_LOOP("mat4_mul_batch", N, N * 192,
            escape_ptr(a); escape_ptr(b);
            for (size_t i = 0; i < N; ++i) glm_mat4_mul(a[i], b[i], out[i]);
            escape_ptr(out);,
            sum_floats_arr((const float*)out, N * 16, &_cs, &_ab);, 0);
        free(a); free(b); free(out);
    }

    // 8. mat4_mul_vec4_batch
    {
        const size_t N = 100000; uint32_t st = SEED_BASE + 8;
        CGLM_ALIGN_MAT mat4 mats[64];
        for (int i = 0; i < 64; ++i) rng_mat4_aff(&st, mats[i]);
        vec4* v = aligned_alloc16(N * sizeof(vec4));
        vec4* out = aligned_alloc16(N * sizeof(vec4));
        for (size_t i = 0; i < N; ++i) rng_vec4(&st, -100, 100, v[i]);
        BENCH_LOOP("mat4_mul_vec4_batch", N, 64 * 64 + N * 32,
            escape_ptr(mats); escape_ptr(v);
            for (size_t i = 0; i < N; ++i) glm_mat4_mulv(mats[i & 63], v[i], out[i]);
            escape_ptr(out);,
sum_floats_arr((const float*)out, N * 4, &_cs, &_ab);, 0);
        free(v); free(out);
    }

    // 9. mat4_transform_point3_batch
    {
        const size_t N = 100000; uint32_t st = SEED_BASE + 9;
        CGLM_ALIGN_MAT mat4 mats[64];
        for (int i = 0; i < 64; ++i) rng_mat4_aff(&st, mats[i]);
        vec3* p = aligned_alloc16(N * sizeof(vec3));
        vec3* out = aligned_alloc16(N * sizeof(vec3));
        for (size_t i = 0; i < N; ++i) rng_vec3(&st, -100, 100, p[i]);
        BENCH_LOOP("mat4_transform_point3_batch", N, 64 * 64 + N * 24,
            escape_ptr(mats); escape_ptr(p);
            for (size_t i = 0; i < N; ++i) glm_mat4_mulv3(mats[i & 63], p[i], 1.0f, out[i]);
            escape_ptr(out);,
            sum_floats_arr((const float*)out, N * 3, &_cs, &_ab);, 0);
        free(p); free(out);
    }

    // 10. mat4_inverse_general_batch
    {
        const size_t N = 16384; uint32_t st = SEED_BASE + 10;
        mat4* a = aligned_alloc16(N * sizeof(mat4));
        mat4* out = aligned_alloc16(N * sizeof(mat4));
        for (size_t i = 0; i < N; ++i) rng_mat4_na(&st, a[i]);
        BENCH_LOOP("mat4_inverse_general_batch", N, N * 128,
            escape_ptr(a);
            for (size_t i = 0; i < N; ++i) glm_mat4_inv(a[i], out[i]);
            escape_ptr(out);,
            sum_floats_arr((const float*)out, N * 16, &_cs, &_ab);, 0);
        free(a); free(out);
    }

    // 11. mat4_inverse_affine_batch
    {
        const size_t N = 16384; uint32_t st = SEED_BASE + 11;
        mat4* a = aligned_alloc16(N * sizeof(mat4));
        mat4* out = aligned_alloc16(N * sizeof(mat4));
        for (size_t i = 0; i < N; ++i) rng_mat4_aff(&st, a[i]);
        BENCH_LOOP("mat4_inverse_affine_batch", N, N * 128,
            escape_ptr(a);
            for (size_t i = 0; i < N; ++i) glm_mat4_inv(a[i], out[i]);
            escape_ptr(out);,
            sum_floats_arr((const float*)out, N * 16, &_cs, &_ab);, 0);
        free(a); free(out);
    }

    // 12. mat4_transpose_batch
    {
        const size_t N = 16384; uint32_t st = SEED_BASE + 12;
        mat4* a = aligned_alloc16(N * sizeof(mat4));
        mat4* out = aligned_alloc16(N * sizeof(mat4));
        for (size_t i = 0; i < N; ++i) rng_mat4_na(&st, a[i]);
        BENCH_LOOP("mat4_transpose_batch", N, N * 128,
            escape_ptr(a);
            for (size_t i = 0; i < N; ++i) glm_mat4_transpose_to(a[i], out[i]);
            escape_ptr(out);,
            sum_floats_arr((const float*)out, N * 16, &_cs, &_ab);, 0);
        free(a); free(out);
    }

    // 13. mat4_perspective_look_at_batch
    {
        const size_t N = 16384; uint32_t st = SEED_BASE + 13;
        Cam* cams = aligned_alloc16(N * sizeof(Cam));
        mat4* out = aligned_alloc16(N * sizeof(mat4));
        for (size_t i = 0; i < N; ++i) {
            rng_vec3(&st, -50, 50, cams[i].eye);
            float yaw = rng_range(&st, 0.0f, RIVAL_TWO_PI);
            float pitch = rng_range(&st, -0.8f, 0.8f);
            float dist = rng_range(&st, 5.0f, 30.0f);
            cams[i].fov = rng_range(&st, 0.5f, 1.8f);
            cams[i].aspect = rng_range(&st, 1.0f, 2.5f);
            cams[i].zn = rng_range(&st, 0.05f, 1.0f);
            cams[i].zf = rng_range(&st, 50.0f, 1000.0f);
            cams[i].center[0] = cams[i].eye[0] + dist * cosf(pitch) * cosf(yaw);
            cams[i].center[1] = cams[i].eye[1] + dist * sinf(pitch);
            cams[i].center[2] = cams[i].eye[2] + dist * cosf(pitch) * sinf(yaw);
        }
        vec3 up = {0.0f, 1.0f, 0.0f};
        BENCH_LOOP("mat4_perspective_look_at_batch", N, N * (sizeof(Cam) + 64),
            escape_ptr(cams);
            for (size_t i = 0; i < N; ++i) {
                CGLM_ALIGN_MAT mat4 proj; CGLM_ALIGN_MAT mat4 view;
                glm_perspective_rh_zo(cams[i].fov, cams[i].aspect, cams[i].zn, cams[i].zf, proj);
                glm_lookat_rh(cams[i].eye, cams[i].center, up, view);
                glm_mat4_mul(proj, view, out[i]);
            }
            escape_ptr(out);,
            sum_floats_arr((const float*)out, N * 16, &_cs, &_ab);, 0);
        free(cams); free(out);
    }

    // 14. quat_mul_chain
    {
        const size_t N = 1048576; uint32_t st = SEED_BASE + 14;
        CGLM_ALIGN(16) versor table[64];
        for (int i = 0; i < 64; ++i) rng_uquat(&st, table[i]);
        CGLM_ALIGN(16) versor last;
        BENCH_LOOP("quat_mul_chain", N, 64 * 16,
            escape_ptr(table);
            CGLM_ALIGN(16) versor acc; glm_quat_identity(acc);
            escape_ptr(acc);
            for (size_t i = 0; i < N; ++i) {
                CGLM_ALIGN(16) versor tmp;
                glm_quat_mul(acc, table[i & 63], tmp);
                glm_quat_copy(tmp, acc);
            }
            escape_ptr(acc);
            glm_quat_copy(acc, last);,
            sum_floats_arr((const float*)last, 4, &_cs, &_ab);, 0);
    }

    // 15. quat_mul_batch
    {
        const size_t N = 65536; uint32_t st = SEED_BASE + 15;
        versor* a = aligned_alloc16(N * sizeof(versor));
        versor* b = aligned_alloc16(N * sizeof(versor));
        versor* out = aligned_alloc16(N * sizeof(versor));
        for (size_t i = 0; i < N; ++i) rng_uquat(&st, a[i]);
        for (size_t i = 0; i < N; ++i) rng_uquat(&st, b[i]);
        BENCH_LOOP("quat_mul_batch", N, N * 48,
            escape_ptr(a); escape_ptr(b);
            for (size_t i = 0; i < N; ++i) glm_quat_mul(a[i], b[i], out[i]);
            escape_ptr(out);,
sum_floats_arr((const float*)out, N * 4, &_cs, &_ab);, 0);
        free(a); free(b); free(out);
    }

    // 16. quat_normalize_batch
    {
        const size_t N = 65536; uint32_t st = SEED_BASE + 16;
        versor* a = aligned_alloc16(N * sizeof(versor));
        versor* out = aligned_alloc16(N * sizeof(versor));
        for (size_t i = 0; i < N; ++i) rng_quat_nz(&st, a[i]);
        BENCH_LOOP("quat_normalize_batch", N, N * 32,
            escape_ptr(a);
            for (size_t i = 0; i < N; ++i) glm_quat_normalize_to(a[i], out[i]);
            escape_ptr(out);,
sum_floats_arr((const float*)out, N * 4, &_cs, &_ab);, 0);
        free(a); free(out);
    }

    // 17. quat_rotate_vec3_batch
    {
        const size_t N = 65536; uint32_t st = SEED_BASE + 17;
        versor* q = aligned_alloc16(N * sizeof(versor));
        vec3* v = aligned_alloc16(N * sizeof(vec3));
        vec3* out = aligned_alloc16(N * sizeof(vec3));
        for (size_t i = 0; i < N; ++i) rng_uquat(&st, q[i]);
        for (size_t i = 0; i < N; ++i) rng_vec3(&st, -10, 10, v[i]);
        BENCH_LOOP("quat_rotate_vec3_batch", N, N * 40,
            escape_ptr(q); escape_ptr(v);
            for (size_t i = 0; i < N; ++i) glm_quat_rotatev(q[i], v[i], out[i]);
            escape_ptr(out);,
            sum_floats_arr((const float*)out, N * 3, &_cs, &_ab);, 0);
        free(q); free(v); free(out);
    }

    // 18. quat_slerp_batch
    {
        const size_t N = 65536; uint32_t st = SEED_BASE + 18;
        versor* a = aligned_alloc16(N * sizeof(versor));
        versor* b = aligned_alloc16(N * sizeof(versor));
        float* t = aligned_alloc16(N * sizeof(float));
        versor* out = aligned_alloc16(N * sizeof(versor));
        for (size_t i = 0; i < N; ++i) rng_uquat(&st, a[i]);
        for (size_t i = 0; i < N; ++i) rng_uquat(&st, b[i]);
        for (size_t i = 0; i < N; ++i) t[i] = rng_range(&st, 0.0f, 1.0f);
        BENCH_LOOP("quat_slerp_batch", N, N * 52,
            escape_ptr(a); escape_ptr(b); escape_ptr(t);
            for (size_t i = 0; i < N; ++i) glm_quat_slerp(a[i], b[i], t[i], out[i]);
            escape_ptr(out);,
            /* cglm's glm_quat_slerp negates `from` instead of `to` when dot<0, producing antipodal -q (same SO(3) rotation). Canonicalize outside timing for checksum parity vs glam. */
            for (size_t i = 0; i < N; ++i) {
                if (glm_quat_dot(a[i], b[i]) < 0.0f) {
                    versor tmp; glm_vec4_negate_to(out[i], tmp);
                    double s = tmp[0]+tmp[1]+tmp[2]+tmp[3];
                    double ab = fabs(tmp[0])+fabs(tmp[1])+fabs(tmp[2])+fabs(tmp[3]);
                    _cs += s; _ab += ab;
                } else {
                    double s = out[i][0]+out[i][1]+out[i][2]+out[i][3];
                    double ab = fabs(out[i][0])+fabs(out[i][1])+fabs(out[i][2])+fabs(out[i][3]);
                    _cs += s; _ab += ab;
                }
            }, 0);
        free(a); free(b); free(t); free(out);
    }

    // 19. quat_to_mat4_batch
    {
        const size_t N = 16384; uint32_t st = SEED_BASE + 19;
        versor* q = aligned_alloc16(N * sizeof(versor));
        mat4* out = aligned_alloc16(N * sizeof(mat4));
        for (size_t i = 0; i < N; ++i) rng_uquat(&st, q[i]);
        BENCH_LOOP("quat_to_mat4_batch", N, N * 80,
            escape_ptr(q);
            for (size_t i = 0; i < N; ++i) glm_quat_mat4(q[i], out[i]);
            escape_ptr(out);,
            sum_floats_arr((const float*)out, N * 16, &_cs, &_ab);, 0);
        free(q); free(out);
    }

    // 20. mat4_from_trs_batch
    {
        const size_t N = 16384; uint32_t st = SEED_BASE + 20;
        vec3* t = aligned_alloc16(N * sizeof(vec3));
        versor* q = aligned_alloc16(N * sizeof(versor));
        vec3* s = aligned_alloc16(N * sizeof(vec3));
        mat4* out = aligned_alloc16(N * sizeof(mat4));
        for (size_t i = 0; i < N; ++i) rng_vec3(&st, -50, 50, t[i]);
        for (size_t i = 0; i < N; ++i) rng_uquat(&st, q[i]);
        for (size_t i = 0; i < N; ++i) rng_vec3(&st, 0.5f, 2.5f, s[i]);
        BENCH_LOOP("mat4_from_trs_batch", N, N * 104,
            escape_ptr(t); escape_ptr(q); escape_ptr(s);
            for (size_t i = 0; i < N; ++i) from_trs(t[i], q[i], s[i], out[i]);
            escape_ptr(out);,
            sum_floats_arr((const float*)out, N * 16, &_cs, &_ab);, 0);
        free(t); free(q); free(s); free(out);
    }

    // 21. skinning_pipeline
    {
        const size_t N = 16384; uint32_t st = SEED_BASE + 21;
        mat4* parent = aligned_alloc16(N * sizeof(mat4));
        vec3* t = aligned_alloc16(N * sizeof(vec3));
        versor* q = aligned_alloc16(N * sizeof(versor));
        vec3* s = aligned_alloc16(N * sizeof(vec3));
        vec3* v = aligned_alloc16(N * sizeof(vec3));
        vec3* out = aligned_alloc16(N * sizeof(vec3));
        for (size_t i = 0; i < N; ++i) rng_mat4_aff(&st, parent[i]);
        for (size_t i = 0; i < N; ++i) rng_vec3(&st, -50, 50, t[i]);
        for (size_t i = 0; i < N; ++i) rng_uquat(&st, q[i]);
        for (size_t i = 0; i < N; ++i) rng_vec3(&st, 0.5f, 2.5f, s[i]);
        for (size_t i = 0; i < N; ++i) rng_vec3(&st, -10, 10, v[i]);
        BENCH_LOOP("skinning_pipeline", N, N * 128,
            escape_ptr(parent); escape_ptr(t); escape_ptr(q); escape_ptr(s); escape_ptr(v);
            for (size_t i = 0; i < N; ++i) {
                CGLM_ALIGN_MAT mat4 local; CGLM_ALIGN_MAT mat4 world;
                from_trs(t[i], q[i], s[i], local);
                glm_mat4_mul(parent[i], local, world);
                glm_mat4_mulv3(world, v[i], 1.0f, out[i]);
            }
            escape_ptr(out);,
            sum_floats_arr((const float*)out, N * 3, &_cs, &_ab);, 0);
        free(parent); free(t); free(q); free(s); free(v); free(out);
    }

    // 22. frustum_cull_spheres
    {
        const size_t N = 65536; uint32_t st = SEED_BASE + 22;
        vec4 planes[6];
        gen_frustum(planes);
        vec4* spheres = aligned_alloc16(N * sizeof(vec4));
        for (size_t i = 0; i < N; ++i) {
            spheres[i][0] = rng_range(&st, -120, 120);
            spheres[i][1] = rng_range(&st, -80, 80);
            spheres[i][2] = rng_range(&st, -250, 50);
            spheres[i][3] = rng_range(&st, 0.5f, 8.0f);
        }
        uint32_t last_count = 0;
        BENCH_LOOP("frustum_cull_spheres", N, N * 16 + 96,
            escape_ptr(spheres); escape_ptr(planes);
            uint32_t count = 0;
            for (size_t i = 0; i < N; ++i) {
                float r = spheres[i][3];
                int vis = 1;
                for (int p = 0; p < 6; ++p) {
                    if (glm_vec3_dot(planes[p], spheres[i]) + planes[p][3] < -r) {
                        vis = 0; break;
                    }
                }
                count += (uint32_t)vis;
            }
            escape_u32(count);
            last_count = count;,
            _cs = (double)last_count; _ab = (double)last_count;, 0);
        free(spheres);
    }

    // 23. aabb_transform_batch
    {
        const size_t N = 16384; uint32_t st = SEED_BASE + 23;
        mat4* m = aligned_alloc16(N * sizeof(mat4));
        vec3* bmin = aligned_alloc16(N * sizeof(vec3));
        vec3* bmax = aligned_alloc16(N * sizeof(vec3));
        vec3* omin = aligned_alloc16(N * sizeof(vec3));
        vec3* omax = aligned_alloc16(N * sizeof(vec3));
        for (size_t i = 0; i < N; ++i) rng_mat4_aff(&st, m[i]);
        for (size_t i = 0; i < N; ++i) rng_vec3(&st, -20, 0, bmin[i]);
        for (size_t i = 0; i < N; ++i) {
            vec3 d; rng_vec3(&st, 0.5f, 10.0f, d);
            glm_vec3_add(bmin[i], d, bmax[i]);
        }
        BENCH_LOOP("aabb_transform_batch", N, N * 112,
            escape_ptr(m); escape_ptr(bmin); escape_ptr(bmax);
            for (size_t i = 0; i < N; ++i) {
                vec3 c; vec3 e; vec3 nc; vec3 ne;
                glm_vec3_add(bmin[i], bmax[i], c); glm_vec3_scale(c, 0.5f, c);
                glm_vec3_sub(bmax[i], bmin[i], e); glm_vec3_scale(e, 0.5f, e);
                glm_mat4_mulv3(m[i], c, 1.0f, nc);
                ne[0] = fabsf(m[i][0][0])*e[0] + fabsf(m[i][1][0])*e[1] + fabsf(m[i][2][0])*e[2];
                ne[1] = fabsf(m[i][0][1])*e[0] + fabsf(m[i][1][1])*e[1] + fabsf(m[i][2][1])*e[2];
                ne[2] = fabsf(m[i][0][2])*e[0] + fabsf(m[i][1][2])*e[1] + fabsf(m[i][2][2])*e[2];
                glm_vec3_sub(nc, ne, omin[i]);
                glm_vec3_add(nc, ne, omax[i]);
            }
            escape_ptr(omin); escape_ptr(omax);,
            double s1=0; double a1=0; double s2=0; double a2=0;
            sum_floats_arr((const float*)omin, N * 3, &s1, &a1);
            sum_floats_arr((const float*)omax, N * 3, &s2, &a2);
            _cs = s1 + s2; _ab = a1 + a2;, 1);
        free(m); free(bmin); free(bmax); free(omin); free(omax);
    }

    printf("      }\n    }\n  }\n}\n");
    return 0;
}
