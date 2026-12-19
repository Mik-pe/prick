#define HANDMADE_MATH_USE_RADIANS
#include <HandmadeMath.h>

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
    uint32_t x = *st; x ^= x << 13; x ^= x >> 17; x ^= x << 5; *st = x; return x;
}
static inline float rng_01(uint32_t* st) { return (float)(rng_next(st) >> 8) * (1.0f / 16777216.0f); }
static inline float rng_range(uint32_t* st, float lo, float hi) { return lo + (hi - lo) * rng_01(st); }
static inline HMM_Vec3 rng_v3(uint32_t* st, float lo, float hi) {
    float x = rng_range(st, lo, hi), y = rng_range(st, lo, hi), z = rng_range(st, lo, hi);
    return HMM_V3(x, y, z);
}
static inline HMM_Vec3 rng_v3_nz(uint32_t* st, float lo, float hi) {
    HMM_Vec3 v = rng_v3(st, lo, hi);
    if (v.X*v.X + v.Y*v.Y + v.Z*v.Z < 0.01f) v.X += 1.0f;
    return v;
}
static inline HMM_Vec4 rng_v4(uint32_t* st, float lo, float hi) {
    float x = rng_range(st, lo, hi), y = rng_range(st, lo, hi);
    float z = rng_range(st, lo, hi), w = rng_range(st, lo, hi);
    return HMM_V4(x, y, z, w);
}
static inline HMM_Quat rng_uquat(uint32_t* st) {
    float u1 = rng_01(st), u2 = rng_range(st, 0.0f, RIVAL_TWO_PI), u3 = rng_range(st, 0.0f, RIVAL_TWO_PI);
    float r1 = sqrtf(1.0f - u1), r2 = sqrtf(u1);
    return HMM_Q(r1*sinf(u2), r1*cosf(u2), r2*sinf(u3), r2*cosf(u3));
}
static inline HMM_Quat rng_quat_nz(uint32_t* st) {
    HMM_Vec4 v = rng_v4(st, -10.0f, 10.0f);
    if (v.X*v.X + v.Y*v.Y + v.Z*v.Z + v.W*v.W < 0.01f) v.W += 1.0f;
    return HMM_Q(v.X, v.Y, v.Z, v.W);
}
static inline HMM_Mat4 rng_m4_na(uint32_t* st) {
    HMM_Mat4 m;
    for (int c = 0; c < 4; ++c)
        for (int r = 0; r < 4; ++r)
            m.Elements[c][r] = (c == r) ? rng_range(st, 2.0f, 3.5f) : rng_range(st, -0.4f, 0.4f);
    return m;
}
static inline HMM_Mat4 q_to_m4_ref(HMM_Quat q) {
    float x=q.X, y=q.Y, z=q.Z, w=q.W;
    float x2=x+x, y2=y+y, z2=z+z;
    float xx=x*x2, xy=x*y2, xz=x*z2, yy=y*y2, yz=y*z2, zz=z*z2, wx=w*x2, wy=w*y2, wz=w*z2;
    HMM_Mat4 m;
    m.Elements[0][0]=1-(yy+zz); m.Elements[0][1]=xy+wz;     m.Elements[0][2]=xz-wy;     m.Elements[0][3]=0;
    m.Elements[1][0]=xy-wz;     m.Elements[1][1]=1-(xx+zz); m.Elements[1][2]=yz+wx;     m.Elements[1][3]=0;
    m.Elements[2][0]=xz+wy;     m.Elements[2][1]=yz-wx;     m.Elements[2][2]=1-(xx+yy); m.Elements[2][3]=0;
    m.Elements[3][0]=0;         m.Elements[3][1]=0;         m.Elements[3][2]=0;         m.Elements[3][3]=1;
    return m;
}
static inline HMM_Mat4 rng_m4_aff(uint32_t* st) {
    HMM_Vec3 t = rng_v3(st, -50.0f, 50.0f);
    HMM_Quat q = rng_uquat(st);
    HMM_Vec3 s = rng_v3(st, 0.5f, 2.5f);
    HMM_Mat4 m = q_to_m4_ref(q);
    m.Columns[0] = HMM_MulV4F(m.Columns[0], s.X);
    m.Columns[1] = HMM_MulV4F(m.Columns[1], s.Y);
    m.Columns[2] = HMM_MulV4F(m.Columns[2], s.Z);
    m.Columns[3] = HMM_V4(t.X, t.Y, t.Z, 1.0f);
    return m;
}
static inline HMM_Mat4 rng_m4_rot(uint32_t* st) { return q_to_m4_ref(rng_uquat(st)); }
static inline HMM_Mat4 from_trs(HMM_Vec3 t, HMM_Quat q, HMM_Vec3 s) {
    HMM_Mat4 m = HMM_QToM4(q);
    m.Columns[0] = HMM_MulV4F(m.Columns[0], s.X);
    m.Columns[1] = HMM_MulV4F(m.Columns[1], s.Y);
    m.Columns[2] = HMM_MulV4F(m.Columns[2], s.Z);
    m.Columns[3] = HMM_V4(t.X, t.Y, t.Z, 1.0f);
    return m;
}
static inline HMM_Vec3 rotate_v3_q(HMM_Quat q, HMM_Vec3 v) {
    HMM_Vec3 u = HMM_V3(q.X, q.Y, q.Z);
    HMM_Vec3 t = HMM_MulV3F(HMM_Cross(u, v), 2.0f);
    return HMM_AddV3(HMM_AddV3(v, HMM_MulV3F(t, q.W)), HMM_Cross(u, t));
}

static void* aligned_alloc16(size_t bytes) {
    size_t sz = (bytes + 15u) & ~15u; void* p = NULL;
    if (posix_memalign(&p, 16, sz) != 0) abort(); return p;
}
static int cmp_double(const void* a, const void* b) {
    double x = *(const double*)a, y = *(const double*)b; return (x > y) - (x < y);
}
static void print_entry(const char* name, size_t n, size_t inner_reps, size_t ws,
                        double samples[TIMED_SAMPLES], double checksum, double abs_sum, int last) {
    double sorted[TIMED_SAMPLES]; memcpy(sorted, samples, sizeof(sorted));
    qsort(sorted, TIMED_SAMPLES, sizeof(double), cmp_double);
    double med = sorted[TIMED_SAMPLES / 2], mn = sorted[0];
    double p95 = sorted[(int)(0.95 * (double)(TIMED_SAMPLES - 1))];
    printf("        \"%s\": {\n", name);
    printf("          \"n\": %zu,\n          \"inner_reps\": %zu,\n          \"working_set_bytes\": %zu,\n", n, inner_reps, ws);
    printf("          \"median_ns_per_op\": %.6f,\n          \"min_ns_per_op\": %.6f,\n          \"p95_ns_per_op\": %.6f,\n", med, mn, p95);
    printf("          \"checksum\": %.9e,\n          \"abs_sum\": %.9e,\n          \"samples_ns_per_op\": [", checksum, abs_sum);
    for (int i = 0; i < TIMED_SAMPLES; ++i) { if (i) printf(", "); printf("%.6f", samples[i]); }
    printf("]\n        }%s\n", last ? "" : ",");
}

#define BENCH_LOOP(NAME, N, WS, BODY, SUM_BODY, LAST) do { \
    { BODY } \
    uint64_t _t0 = now_ns(); { BODY } uint64_t _dt = now_ns() - _t0; \
    size_t _reps = (size_t)ceil(TARGET_SAMPLE_NS / (double)(_dt ? _dt : 1)); \
    if (_reps < 1) _reps = 1; if (_reps > 100000) _reps = 100000; \
    for (int _w = 0; _w < WARMUP_SAMPLES; ++_w) for (size_t _r = 0; _r < _reps; ++_r) { BODY } \
    double _samples[TIMED_SAMPLES]; \
    for (int _k = 0; _k < TIMED_SAMPLES; ++_k) { \
        uint64_t _st = now_ns(); \
        for (size_t _r = 0; _r < _reps; ++_r) { BODY } \
        _samples[_k] = (double)(now_ns() - _st) / ((double)_reps * (double)(N)); \
    } \
    double _cs = 0.0, _ab = 0.0; { SUM_BODY } \
    print_entry(NAME, N, _reps, WS, _samples, _cs, _ab, LAST); \
} while (0)

static void sum_floats_arr(const float* p, size_t cnt, double* cs, double* ab) {
    double s = 0, a = 0;
    for (size_t i = 0; i < cnt; ++i) { double d = p[i]; s += d; a += fabs(d); }
    *cs = s; *ab = a;
}
static void gen_frustum(HMM_Vec4 planes[6]) {
    HMM_Mat4 proj = HMM_Perspective_RH_ZO(1.04719755f, 16.0f/9.0f, 0.1f, 500.0f);
    HMM_Mat4 view = HMM_LookAt_RH(HMM_V3(0, 5, 20), HMM_V3(0, 0, 0), HMM_V3(0, 1, 0));
    HMM_Mat4 vp = HMM_MulM4(proj, view);
    HMM_Vec4 r0 = HMM_V4(vp.Elements[0][0], vp.Elements[1][0], vp.Elements[2][0], vp.Elements[3][0]);
    HMM_Vec4 r1 = HMM_V4(vp.Elements[0][1], vp.Elements[1][1], vp.Elements[2][1], vp.Elements[3][1]);
    HMM_Vec4 r2 = HMM_V4(vp.Elements[0][2], vp.Elements[1][2], vp.Elements[2][2], vp.Elements[3][2]);
    HMM_Vec4 r3 = HMM_V4(vp.Elements[0][3], vp.Elements[1][3], vp.Elements[2][3], vp.Elements[3][3]);
    planes[0] = HMM_AddV4(r3, r0); planes[1] = HMM_SubV4(r3, r0);
    planes[2] = HMM_AddV4(r3, r1); planes[3] = HMM_SubV4(r3, r1);
    planes[4] = r2;                planes[5] = HMM_SubV4(r3, r2);
    for (int p = 0; p < 6; ++p) {
        float l = sqrtf(planes[p].X*planes[p].X + planes[p].Y*planes[p].Y + planes[p].Z*planes[p].Z);
        planes[p] = HMM_MulV4F(planes[p], 1.0f / l);
    }
}
typedef struct { HMM_Vec3 eye, center; float fov, aspect, zn, zf; } Cam;

int main(void) {
    printf("{\n  \"libraries\": {\n    \"hmm\": {\n");
    printf("      \"version\": \"2.0.0-git-661fef0\",\n");
#ifdef HANDMADE_MATH__USE_NEON
    printf("      \"notes\": \"HANDMADE_MATH__USE_NEON=1, affine_inv uses HMM_InvGeneralM4, quat_rotate uses canonical cross formula\",\n");
#else
    printf("      \"notes\": \"HANDMADE_MATH__USE_NEON=0 (scalar)\",\n");
#endif
    printf("      \"workloads\": {\n");

    { const size_t N=65536; uint32_t st=SEED_BASE+1;
      HMM_Vec3 *a=aligned_alloc16(N*sizeof(HMM_Vec3)), *b=aligned_alloc16(N*sizeof(HMM_Vec3)); float *out=aligned_alloc16(N*sizeof(float));
      for (size_t i=0;i<N;++i) a[i]=rng_v3(&st,-10,10); for (size_t i=0;i<N;++i) b[i]=rng_v3(&st,-10,10);
      BENCH_LOOP("vec3_dot_batch", N, N*28, escape_ptr(a); escape_ptr(b); for(size_t i=0;i<N;++i) out[i]=HMM_DotV3(a[i],b[i]); escape_ptr(out);, sum_floats_arr(out,N,&_cs,&_ab);, 0);
      free(a); free(b); free(out); }

    { const size_t N=65536; uint32_t st=SEED_BASE+2;
      HMM_Vec3 *a=aligned_alloc16(N*sizeof(HMM_Vec3)), *b=aligned_alloc16(N*sizeof(HMM_Vec3)), *out=aligned_alloc16(N*sizeof(HMM_Vec3));
      for (size_t i=0;i<N;++i) a[i]=rng_v3(&st,-10,10); for (size_t i=0;i<N;++i) b[i]=rng_v3(&st,-10,10);
      BENCH_LOOP("vec3_cross_batch", N, N*36, escape_ptr(a); escape_ptr(b); for(size_t i=0;i<N;++i) out[i]=HMM_Cross(a[i],b[i]); escape_ptr(out);, sum_floats_arr((const float*)out,N*3,&_cs,&_ab);, 0);
      free(a); free(b); free(out); }

    { const size_t N=65536; uint32_t st=SEED_BASE+3;
      HMM_Vec3 *a=aligned_alloc16(N*sizeof(HMM_Vec3)), *out=aligned_alloc16(N*sizeof(HMM_Vec3));
      for (size_t i=0;i<N;++i) a[i]=rng_v3_nz(&st,-10,10);
      BENCH_LOOP("vec3_normalize_batch", N, N*24, escape_ptr(a); for(size_t i=0;i<N;++i) out[i]=HMM_NormV3(a[i]); escape_ptr(out);, sum_floats_arr((const float*)out,N*3,&_cs,&_ab);, 0);
      free(a); free(out); }

    { const size_t N=65536; uint32_t st=SEED_BASE+4;
      HMM_Vec4 *a=aligned_alloc16(N*sizeof(HMM_Vec4)), *b=aligned_alloc16(N*sizeof(HMM_Vec4)); float *out=aligned_alloc16(N*sizeof(float));
      for (size_t i=0;i<N;++i) a[i]=rng_v4(&st,-10,10); for (size_t i=0;i<N;++i) b[i]=rng_v4(&st,-10,10);
      BENCH_LOOP("vec4_dot_batch", N, N*36, escape_ptr(a); escape_ptr(b); for(size_t i=0;i<N;++i) out[i]=HMM_DotV4(a[i],b[i]); escape_ptr(out);, sum_floats_arr(out,N,&_cs,&_ab);, 0);
      free(a); free(b); free(out); }

    { const size_t N=65536; uint32_t st=SEED_BASE+5;
      HMM_Vec4 *a=aligned_alloc16(N*sizeof(HMM_Vec4)), *b=aligned_alloc16(N*sizeof(HMM_Vec4)), *c=aligned_alloc16(N*sizeof(HMM_Vec4)), *out=aligned_alloc16(N*sizeof(HMM_Vec4));
      for (size_t i=0;i<N;++i) a[i]=rng_v4(&st,-10,10); for (size_t i=0;i<N;++i) b[i]=rng_v4(&st,-10,10); for (size_t i=0;i<N;++i) c[i]=rng_v4(&st,-10,10);
      BENCH_LOOP("vec4_fma_batch", N, N*64, escape_ptr(a); escape_ptr(b); escape_ptr(c); for(size_t i=0;i<N;++i) out[i]=HMM_AddV4(HMM_MulV4(a[i],b[i]),c[i]); escape_ptr(out);, sum_floats_arr((const float*)out,N*4,&_cs,&_ab);, 0);
      free(a); free(b); free(c); free(out); }

    { const size_t N=1048576; uint32_t st=SEED_BASE+6;
      HMM_Mat4 table[64]; for (int i=0;i<64;++i) table[i]=rng_m4_rot(&st);
      HMM_Mat4 last = HMM_M4D(1.0f);
      BENCH_LOOP("mat4_mul_chain", N, 64*64, escape_ptr(table); HMM_Mat4 acc=HMM_M4D(1.0f); escape_ptr(&acc); for(size_t i=0;i<N;++i) acc=HMM_MulM4(acc,table[i&63]); escape_ptr(&acc); last=acc;, sum_floats_arr((const float*)&last,16,&_cs,&_ab);, 0); }

    { const size_t N=16384; uint32_t st=SEED_BASE+7;
      HMM_Mat4 *a=aligned_alloc16(N*sizeof(HMM_Mat4)), *b=aligned_alloc16(N*sizeof(HMM_Mat4)), *out=aligned_alloc16(N*sizeof(HMM_Mat4));
      for (size_t i=0;i<N;++i) a[i]=rng_m4_aff(&st); for (size_t i=0;i<N;++i) b[i]=rng_m4_aff(&st);
      BENCH_LOOP("mat4_mul_batch", N, N*192, escape_ptr(a); escape_ptr(b); for(size_t i=0;i<N;++i) out[i]=HMM_MulM4(a[i],b[i]); escape_ptr(out);, sum_floats_arr((const float*)out,N*16,&_cs,&_ab);, 0);
      free(a); free(b); free(out); }

    { const size_t N=100000; uint32_t st=SEED_BASE+8;
      HMM_Mat4 mats[64]; for (int i=0;i<64;++i) mats[i]=rng_m4_aff(&st);
      HMM_Vec4 *v=aligned_alloc16(N*sizeof(HMM_Vec4)), *out=aligned_alloc16(N*sizeof(HMM_Vec4));
      for (size_t i=0;i<N;++i) v[i]=rng_v4(&st,-100,100);
      BENCH_LOOP("mat4_mul_vec4_batch", N, 64*64+N*32, escape_ptr(mats); escape_ptr(v); for(size_t i=0;i<N;++i) out[i]=HMM_MulM4V4(mats[i&63],v[i]); escape_ptr(out);, sum_floats_arr((const float*)out,N*4,&_cs,&_ab);, 0);
      free(v); free(out); }

    { const size_t N=100000; uint32_t st=SEED_BASE+9;
      HMM_Mat4 mats[64]; for (int i=0;i<64;++i) mats[i]=rng_m4_aff(&st);
      HMM_Vec3 *p=aligned_alloc16(N*sizeof(HMM_Vec3)), *out=aligned_alloc16(N*sizeof(HMM_Vec3));
      for (size_t i=0;i<N;++i) p[i]=rng_v3(&st,-100,100);
      BENCH_LOOP("mat4_transform_point3_batch", N, 64*64+N*24, escape_ptr(mats); escape_ptr(p); for(size_t i=0;i<N;++i) { HMM_Vec4 r=HMM_MulM4V4(mats[i&63],HMM_V4(p[i].X,p[i].Y,p[i].Z,1.0f)); out[i]=HMM_V3(r.X,r.Y,r.Z); } escape_ptr(out);, sum_floats_arr((const float*)out,N*3,&_cs,&_ab);, 0);
      free(p); free(out); }

    { const size_t N=16384; uint32_t st=SEED_BASE+10;
      HMM_Mat4 *a=aligned_alloc16(N*sizeof(HMM_Mat4)), *out=aligned_alloc16(N*sizeof(HMM_Mat4));
      for (size_t i=0;i<N;++i) a[i]=rng_m4_na(&st);
      BENCH_LOOP("mat4_inverse_general_batch", N, N*128, escape_ptr(a); for(size_t i=0;i<N;++i) out[i]=HMM_InvGeneralM4(a[i]); escape_ptr(out);, sum_floats_arr((const float*)out,N*16,&_cs,&_ab);, 0);
      free(a); free(out); }

    { const size_t N=16384; uint32_t st=SEED_BASE+11;
      HMM_Mat4 *a=aligned_alloc16(N*sizeof(HMM_Mat4)), *out=aligned_alloc16(N*sizeof(HMM_Mat4));
      for (size_t i=0;i<N;++i) a[i]=rng_m4_aff(&st);
      BENCH_LOOP("mat4_inverse_affine_batch", N, N*128, escape_ptr(a); for(size_t i=0;i<N;++i) out[i]=HMM_InvGeneralM4(a[i]); escape_ptr(out);, sum_floats_arr((const float*)out,N*16,&_cs,&_ab);, 0);
      free(a); free(out); }

    { const size_t N=16384; uint32_t st=SEED_BASE+12;
      HMM_Mat4 *a=aligned_alloc16(N*sizeof(HMM_Mat4)), *out=aligned_alloc16(N*sizeof(HMM_Mat4));
      for (size_t i=0;i<N;++i) a[i]=rng_m4_na(&st);
      BENCH_LOOP("mat4_transpose_batch", N, N*128, escape_ptr(a); for(size_t i=0;i<N;++i) out[i]=HMM_TransposeM4(a[i]); escape_ptr(out);, sum_floats_arr((const float*)out,N*16,&_cs,&_ab);, 0);
      free(a); free(out); }

    { const size_t N=16384; uint32_t st=SEED_BASE+13;
      Cam *cams=aligned_alloc16(N*sizeof(Cam)); HMM_Mat4 *out=aligned_alloc16(N*sizeof(HMM_Mat4));
      for (size_t i=0;i<N;++i) {
          cams[i].eye=rng_v3(&st,-50,50);
          float yaw=rng_range(&st,0,RIVAL_TWO_PI), pitch=rng_range(&st,-0.8f,0.8f), dist=rng_range(&st,5,30);
          cams[i].fov=rng_range(&st,0.5f,1.8f); cams[i].aspect=rng_range(&st,1.0f,2.5f);
          cams[i].zn=rng_range(&st,0.05f,1.0f); cams[i].zf=rng_range(&st,50.0f,1000.0f);
          cams[i].center=HMM_AddV3(cams[i].eye, HMM_V3(dist*cosf(pitch)*cosf(yaw), dist*sinf(pitch), dist*cosf(pitch)*sinf(yaw)));
      }
      HMM_Vec3 up=HMM_V3(0,1,0);
      BENCH_LOOP("mat4_perspective_look_at_batch", N, N*(sizeof(Cam)+64), escape_ptr(cams);
          for(size_t i=0;i<N;++i) out[i]=HMM_MulM4(HMM_Perspective_RH_ZO(cams[i].fov,cams[i].aspect,cams[i].zn,cams[i].zf), HMM_LookAt_RH(cams[i].eye,cams[i].center,up));
          escape_ptr(out);, sum_floats_arr((const float*)out,N*16,&_cs,&_ab);, 0);
      free(cams); free(out); }

    { const size_t N=1048576; uint32_t st=SEED_BASE+14;
      HMM_Quat table[64]; for(int i=0;i<64;++i) table[i]=rng_uquat(&st);
      HMM_Quat last=HMM_Q(0,0,0,1);
      BENCH_LOOP("quat_mul_chain", N, 64*16, escape_ptr(table); HMM_Quat acc=HMM_Q(0,0,0,1); escape_ptr(&acc); for(size_t i=0;i<N;++i) acc=HMM_MulQ(acc,table[i&63]); escape_ptr(&acc); last=acc;, sum_floats_arr((const float*)&last,4,&_cs,&_ab);, 0); }

    { const size_t N=65536; uint32_t st=SEED_BASE+15;
      HMM_Quat *a=aligned_alloc16(N*sizeof(HMM_Quat)), *b=aligned_alloc16(N*sizeof(HMM_Quat)), *out=aligned_alloc16(N*sizeof(HMM_Quat));
      for(size_t i=0;i<N;++i) a[i]=rng_uquat(&st); for(size_t i=0;i<N;++i) b[i]=rng_uquat(&st);
      BENCH_LOOP("quat_mul_batch", N, N*48, escape_ptr(a); escape_ptr(b); for(size_t i=0;i<N;++i) out[i]=HMM_MulQ(a[i],b[i]); escape_ptr(out);, sum_floats_arr((const float*)out,N*4,&_cs,&_ab);, 0);
      free(a); free(b); free(out); }

    { const size_t N=65536; uint32_t st=SEED_BASE+16;
      HMM_Quat *a=aligned_alloc16(N*sizeof(HMM_Quat)), *out=aligned_alloc16(N*sizeof(HMM_Quat));
      for(size_t i=0;i<N;++i) a[i]=rng_quat_nz(&st);
      BENCH_LOOP("quat_normalize_batch", N, N*32, escape_ptr(a); for(size_t i=0;i<N;++i) out[i]=HMM_NormQ(a[i]); escape_ptr(out);, sum_floats_arr((const float*)out,N*4,&_cs,&_ab);, 0);
      free(a); free(out); }

    { const size_t N=65536; uint32_t st=SEED_BASE+17;
      HMM_Quat *q=aligned_alloc16(N*sizeof(HMM_Quat)); HMM_Vec3 *v=aligned_alloc16(N*sizeof(HMM_Vec3)), *out=aligned_alloc16(N*sizeof(HMM_Vec3));
      for(size_t i=0;i<N;++i) q[i]=rng_uquat(&st); for(size_t i=0;i<N;++i) v[i]=rng_v3(&st,-10,10);
      BENCH_LOOP("quat_rotate_vec3_batch", N, N*40, escape_ptr(q); escape_ptr(v); for(size_t i=0;i<N;++i) out[i]=rotate_v3_q(q[i],v[i]); escape_ptr(out);, sum_floats_arr((const float*)out,N*3,&_cs,&_ab);, 0);
      free(q); free(v); free(out); }

    { const size_t N=65536; uint32_t st=SEED_BASE+18;
      HMM_Quat *a=aligned_alloc16(N*sizeof(HMM_Quat)), *b=aligned_alloc16(N*sizeof(HMM_Quat)), *out=aligned_alloc16(N*sizeof(HMM_Quat)); float *t=aligned_alloc16(N*sizeof(float));
      for(size_t i=0;i<N;++i) a[i]=rng_uquat(&st); for(size_t i=0;i<N;++i) b[i]=rng_uquat(&st); for(size_t i=0;i<N;++i) t[i]=rng_range(&st,0,1);
      BENCH_LOOP("quat_slerp_batch", N, N*52, escape_ptr(a); escape_ptr(b); escape_ptr(t); for(size_t i=0;i<N;++i) out[i]=HMM_SLerp(a[i],t[i],b[i]); escape_ptr(out);, sum_floats_arr((const float*)out,N*4,&_cs,&_ab);, 0);
      free(a); free(b); free(t); free(out); }

    { const size_t N=16384; uint32_t st=SEED_BASE+19;
      HMM_Quat *q=aligned_alloc16(N*sizeof(HMM_Quat)); HMM_Mat4 *out=aligned_alloc16(N*sizeof(HMM_Mat4));
      for(size_t i=0;i<N;++i) q[i]=rng_uquat(&st);
      BENCH_LOOP("quat_to_mat4_batch", N, N*80, escape_ptr(q); for(size_t i=0;i<N;++i) out[i]=HMM_QToM4(q[i]); escape_ptr(out);, sum_floats_arr((const float*)out,N*16,&_cs,&_ab);, 0);
      free(q); free(out); }

    { const size_t N=16384; uint32_t st=SEED_BASE+20;
      HMM_Vec3 *t=aligned_alloc16(N*sizeof(HMM_Vec3)), *s=aligned_alloc16(N*sizeof(HMM_Vec3)); HMM_Quat *q=aligned_alloc16(N*sizeof(HMM_Quat)); HMM_Mat4 *out=aligned_alloc16(N*sizeof(HMM_Mat4));
      for(size_t i=0;i<N;++i) t[i]=rng_v3(&st,-50,50); for(size_t i=0;i<N;++i) q[i]=rng_uquat(&st); for(size_t i=0;i<N;++i) s[i]=rng_v3(&st,0.5f,2.5f);
      BENCH_LOOP("mat4_from_trs_batch", N, N*104, escape_ptr(t); escape_ptr(q); escape_ptr(s); for(size_t i=0;i<N;++i) out[i]=from_trs(t[i],q[i],s[i]); escape_ptr(out);, sum_floats_arr((const float*)out,N*16,&_cs,&_ab);, 0);
      free(t); free(q); free(s); free(out); }

    { const size_t N=16384; uint32_t st=SEED_BASE+21;
      HMM_Mat4 *parent=aligned_alloc16(N*sizeof(HMM_Mat4)); HMM_Vec3 *t=aligned_alloc16(N*sizeof(HMM_Vec3)), *s=aligned_alloc16(N*sizeof(HMM_Vec3)), *v=aligned_alloc16(N*sizeof(HMM_Vec3)), *out=aligned_alloc16(N*sizeof(HMM_Vec3)); HMM_Quat *q=aligned_alloc16(N*sizeof(HMM_Quat));
      for(size_t i=0;i<N;++i) parent[i]=rng_m4_aff(&st); for(size_t i=0;i<N;++i) t[i]=rng_v3(&st,-50,50); for(size_t i=0;i<N;++i) q[i]=rng_uquat(&st); for(size_t i=0;i<N;++i) s[i]=rng_v3(&st,0.5f,2.5f); for(size_t i=0;i<N;++i) v[i]=rng_v3(&st,-10,10);
      BENCH_LOOP("skinning_pipeline", N, N*128, escape_ptr(parent); escape_ptr(t); escape_ptr(q); escape_ptr(s); escape_ptr(v);
          for(size_t i=0;i<N;++i) { HMM_Mat4 local=from_trs(t[i],q[i],s[i]); HMM_Mat4 world=HMM_MulM4(parent[i],local); HMM_Vec4 r=HMM_MulM4V4(world,HMM_V4(v[i].X,v[i].Y,v[i].Z,1.0f)); out[i]=HMM_V3(r.X,r.Y,r.Z); }
          escape_ptr(out);, sum_floats_arr((const float*)out,N*3,&_cs,&_ab);, 0);
      free(parent); free(t); free(q); free(s); free(v); free(out); }

    { const size_t N=65536; uint32_t st=SEED_BASE+22;
      HMM_Vec4 planes[6]; gen_frustum(planes);
      HMM_Vec4 *spheres=aligned_alloc16(N*sizeof(HMM_Vec4));
      for(size_t i=0;i<N;++i) spheres[i]=HMM_V4(rng_range(&st,-120,120), rng_range(&st,-80,80), rng_range(&st,-250,50), rng_range(&st,0.5f,8.0f));
      uint32_t last_count=0;
      BENCH_LOOP("frustum_cull_spheres", N, N*16+96, escape_ptr(spheres); escape_ptr(planes);
          uint32_t count=0;
          for(size_t i=0;i<N;++i) { HMM_Vec3 c=HMM_V3(spheres[i].X,spheres[i].Y,spheres[i].Z); float r=spheres[i].W; int vis=1;
              for(int p=0;p<6;++p) { if(HMM_DotV3(HMM_V3(planes[p].X,planes[p].Y,planes[p].Z),c)+planes[p].W < -r) { vis=0; break; } }
              count += (uint32_t)vis; }
          escape_u32(count); last_count=count;, _cs=(double)last_count; _ab=(double)last_count;, 0);
      free(spheres); }

    { const size_t N=16384; uint32_t st=SEED_BASE+23;
      HMM_Mat4 *m=aligned_alloc16(N*sizeof(HMM_Mat4)); HMM_Vec3 *bmin=aligned_alloc16(N*sizeof(HMM_Vec3)), *bmax=aligned_alloc16(N*sizeof(HMM_Vec3)), *omin=aligned_alloc16(N*sizeof(HMM_Vec3)), *omax=aligned_alloc16(N*sizeof(HMM_Vec3));
      for(size_t i=0;i<N;++i) m[i]=rng_m4_aff(&st); for(size_t i=0;i<N;++i) bmin[i]=rng_v3(&st,-20,0); for(size_t i=0;i<N;++i) bmax[i]=HMM_AddV3(bmin[i], rng_v3(&st,0.5f,10.0f));
      BENCH_LOOP("aabb_transform_batch", N, N*112, escape_ptr(m); escape_ptr(bmin); escape_ptr(bmax);
          for(size_t i=0;i<N;++i) {
              HMM_Vec3 c=HMM_MulV3F(HMM_AddV3(bmin[i],bmax[i]),0.5f);
              HMM_Vec3 e=HMM_MulV3F(HMM_SubV3(bmax[i],bmin[i]),0.5f);
              HMM_Vec4 nc4=HMM_MulM4V4(m[i],HMM_V4(c.X,c.Y,c.Z,1.0f)); HMM_Vec3 nc=HMM_V3(nc4.X,nc4.Y,nc4.Z);
              HMM_Vec3 ne=HMM_V3(
                  fabsf(m[i].Elements[0][0])*e.X + fabsf(m[i].Elements[1][0])*e.Y + fabsf(m[i].Elements[2][0])*e.Z,
                  fabsf(m[i].Elements[0][1])*e.X + fabsf(m[i].Elements[1][1])*e.Y + fabsf(m[i].Elements[2][1])*e.Z,
                  fabsf(m[i].Elements[0][2])*e.X + fabsf(m[i].Elements[1][2])*e.Y + fabsf(m[i].Elements[2][2])*e.Z);
              omin[i]=HMM_SubV3(nc,ne); omax[i]=HMM_AddV3(nc,ne);
          }
          escape_ptr(omin); escape_ptr(omax);,
          double s1=0; double a1=0; double s2=0; double a2=0; sum_floats_arr((const float*)omin,N*3,&s1,&a1); sum_floats_arr((const float*)omax,N*3,&s2,&a2); _cs=s1+s2; _ab=a1+a2;, 1);
      free(m); free(bmin); free(bmax); free(omin); free(omax); }

    printf("      }\n    }\n  }\n}\n");
    return 0;
}
