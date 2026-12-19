#ifndef GLM_FORCE_DEPTH_ZERO_TO_ONE
#define GLM_FORCE_DEPTH_ZERO_TO_ONE
#endif
#ifndef GLM_FORCE_QUAT_DATA_XYZW
#define GLM_FORCE_QUAT_DATA_XYZW
#endif
#ifndef GLM_FORCE_RADIANS
#define GLM_FORCE_RADIANS
#endif

#include <glm/glm.hpp>
#include <glm/gtc/matrix_inverse.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/gtc/type_ptr.hpp>

#include "bench_common.hpp"
#include <utility>

static inline glm::mat4 make_mat4(const float raw[16]) {
    return glm::make_mat4(raw);
}

static inline glm::mat4 from_trs(const glm::vec3& t, const glm::quat& q, const glm::vec3& s) {
    glm::mat4 m = glm::mat4_cast(q);
    m[0] *= s.x;
    m[1] *= s.y;
    m[2] *= s.z;
    m[3] = glm::vec4(t, 1.0f);
    return m;
}

static inline std::pair<double, double> sum_mat4s(const std::vector<glm::mat4>& ms) {
    double s = 0.0, ab = 0.0;
    for (const auto& m : ms) {
        const float* p = glm::value_ptr(m);
        for (int k = 0; k < 16; ++k) { double d = p[k]; s += d; ab += std::fabs(d); }
    }
    return {s, ab};
}

static inline std::pair<double, double> sum_vec3s(const std::vector<glm::vec3>& vs) {
    double s = 0.0, ab = 0.0;
    for (const auto& v : vs) {
        double x = v.x, y = v.y, z = v.z;
        s += x + y + z;
        ab += std::fabs(x) + std::fabs(y) + std::fabs(z);
    }
    return {s, ab};
}

static inline std::pair<double, double> sum_vec4s(const std::vector<glm::vec4>& vs) {
    double s = 0.0, ab = 0.0;
    for (const auto& v : vs) {
        double x = v.x, y = v.y, z = v.z, w = v.w;
        s += x + y + z + w;
        ab += std::fabs(x) + std::fabs(y) + std::fabs(z) + std::fabs(w);
    }
    return {s, ab};
}

static inline std::pair<double, double> sum_quats(const std::vector<glm::quat>& qs) {
    double s = 0.0, ab = 0.0;
    for (const auto& q : qs) {
        double x = q.x, y = q.y, z = q.z, w = q.w;
        s += x + y + z + w;
        ab += std::fabs(x) + std::fabs(y) + std::fabs(z) + std::fabs(w);
    }
    return {s, ab};
}

static inline std::pair<double, double> sum_floats(const std::vector<float>& fs) {
    double s = 0.0, ab = 0.0;
    for (float v : fs) { double d = v; s += d; ab += std::fabs(d); }
    return {s, ab};
}

int main() {
    std::vector<BenchResult> res;
    res.reserve(23);
    constexpr size_t V3SZ = sizeof(glm::vec3);
    constexpr size_t V4SZ = sizeof(glm::vec4);
    constexpr size_t M4SZ = sizeof(glm::mat4);
    constexpr size_t QSZ  = sizeof(glm::quat);

    // 1. vec3_dot_batch
    {
        constexpr size_t N = 65536;
        Rng rng(1);
        std::vector<glm::vec3> a(N), b(N);
        std::vector<float> out(N);
        float tmp[3];
        for (size_t i = 0; i < N; ++i) { rng.vec3(-10, 10, tmp); a[i] = glm::vec3(tmp[0], tmp[1], tmp[2]); }
        for (size_t i = 0; i < N; ++i) { rng.vec3(-10, 10, tmp); b[i] = glm::vec3(tmp[0], tmp[1], tmp[2]); }
        res.push_back(run_bench("vec3_dot_batch", N, N * (2 * V3SZ + 4), [&]() {
            escape_ptr(a.data()); escape_ptr(b.data());
            for (size_t i = 0; i < N; ++i) out[i] = glm::dot(a[i], b[i]);
            escape_ptr(out.data());
        }, [&]() { return sum_floats(out); }));
    }

    // 2. vec3_cross_batch
    {
        constexpr size_t N = 65536;
        Rng rng(2);
        std::vector<glm::vec3> a(N), b(N), out(N);
        float tmp[3];
        for (size_t i = 0; i < N; ++i) { rng.vec3(-10, 10, tmp); a[i] = glm::vec3(tmp[0], tmp[1], tmp[2]); }
        for (size_t i = 0; i < N; ++i) { rng.vec3(-10, 10, tmp); b[i] = glm::vec3(tmp[0], tmp[1], tmp[2]); }
        res.push_back(run_bench("vec3_cross_batch", N, N * (3 * V3SZ), [&]() {
            escape_ptr(a.data()); escape_ptr(b.data());
            for (size_t i = 0; i < N; ++i) out[i] = glm::cross(a[i], b[i]);
            escape_ptr(out.data());
        }, [&]() { return sum_vec3s(out); }));
    }

    // 3. vec3_normalize_batch
    {
        constexpr size_t N = 65536;
        Rng rng(3);
        std::vector<glm::vec3> a(N), out(N);
        float tmp[3];
        for (size_t i = 0; i < N; ++i) { rng.vec3_nonzero(-10, 10, tmp); a[i] = glm::vec3(tmp[0], tmp[1], tmp[2]); }
        res.push_back(run_bench("vec3_normalize_batch", N, N * (2 * V3SZ), [&]() {
            escape_ptr(a.data());
            for (size_t i = 0; i < N; ++i) out[i] = glm::normalize(a[i]);
            escape_ptr(out.data());
        }, [&]() { return sum_vec3s(out); }));
    }

    // 4. vec4_dot_batch
    {
        constexpr size_t N = 65536;
        Rng rng(4);
        std::vector<glm::vec4> a(N), b(N);
        std::vector<float> out(N);
        float tmp[4];
        for (size_t i = 0; i < N; ++i) { rng.vec4(-10, 10, tmp); a[i] = glm::vec4(tmp[0], tmp[1], tmp[2], tmp[3]); }
        for (size_t i = 0; i < N; ++i) { rng.vec4(-10, 10, tmp); b[i] = glm::vec4(tmp[0], tmp[1], tmp[2], tmp[3]); }
        res.push_back(run_bench("vec4_dot_batch", N, N * (2 * V4SZ + 4), [&]() {
            escape_ptr(a.data()); escape_ptr(b.data());
            for (size_t i = 0; i < N; ++i) out[i] = glm::dot(a[i], b[i]);
            escape_ptr(out.data());
        }, [&]() { return sum_floats(out); }));
    }

    // 5. vec4_fma_batch
    {
        constexpr size_t N = 65536;
        Rng rng(5);
        std::vector<glm::vec4> a(N), b(N), c(N), out(N);
        float tmp[4];
        for (size_t i = 0; i < N; ++i) { rng.vec4(-10, 10, tmp); a[i] = glm::vec4(tmp[0], tmp[1], tmp[2], tmp[3]); }
        for (size_t i = 0; i < N; ++i) { rng.vec4(-10, 10, tmp); b[i] = glm::vec4(tmp[0], tmp[1], tmp[2], tmp[3]); }
        for (size_t i = 0; i < N; ++i) { rng.vec4(-10, 10, tmp); c[i] = glm::vec4(tmp[0], tmp[1], tmp[2], tmp[3]); }
        res.push_back(run_bench("vec4_fma_batch", N, N * (4 * V4SZ), [&]() {
            escape_ptr(a.data()); escape_ptr(b.data()); escape_ptr(c.data());
            for (size_t i = 0; i < N; ++i) out[i] = a[i] * b[i] + c[i];
            escape_ptr(out.data());
        }, [&]() { return sum_vec4s(out); }));
    }

    // 6. mat4_mul_chain
    {
        constexpr size_t N = 1048576;
        Rng rng(6);
        glm::mat4 table[64];
        float tmp[16];
        for (int i = 0; i < 64; ++i) { rng.mat4_rot(tmp); table[i] = make_mat4(tmp); }
        glm::mat4 last(1.0f);
        res.push_back(run_bench("mat4_mul_chain", N, 64 * M4SZ, [&]() {
            escape_ptr(table);
            glm::mat4 acc(1.0f);
            escape_ptr(&acc);
            for (size_t i = 0; i < N; ++i) acc = acc * table[i & 63];
            escape_ptr(&acc);
            last = acc;
        }, [&]() {
            double s = 0, ab = 0;
            const float* p = glm::value_ptr(last);
            for (int k = 0; k < 16; ++k) { s += p[k]; ab += std::fabs(p[k]); }
            return std::make_pair(s, ab);
        }));
    }

    // 7. mat4_mul_batch
    {
        constexpr size_t N = 16384;
        Rng rng(7);
        std::vector<glm::mat4> a(N), b(N), out(N);
        float tmp[16];
        for (size_t i = 0; i < N; ++i) { rng.mat4_affine(tmp); a[i] = make_mat4(tmp); }
        for (size_t i = 0; i < N; ++i) { rng.mat4_affine(tmp); b[i] = make_mat4(tmp); }
        res.push_back(run_bench("mat4_mul_batch", N, N * (3 * M4SZ), [&]() {
            escape_ptr(a.data()); escape_ptr(b.data());
            for (size_t i = 0; i < N; ++i) out[i] = a[i] * b[i];
            escape_ptr(out.data());
        }, [&]() { return sum_mat4s(out); }));
    }

    // 8. mat4_mul_vec4_batch
    {
        constexpr size_t N = 100000;
        Rng rng(8);
        glm::mat4 mats[64];
        float mtmp[16], vtmp[4];
        for (int i = 0; i < 64; ++i) { rng.mat4_affine(mtmp); mats[i] = make_mat4(mtmp); }
        std::vector<glm::vec4> v(N), out(N);
        for (size_t i = 0; i < N; ++i) { rng.vec4(-100, 100, vtmp); v[i] = glm::vec4(vtmp[0], vtmp[1], vtmp[2], vtmp[3]); }
        res.push_back(run_bench("mat4_mul_vec4_batch", N, 64 * M4SZ + N * (2 * V4SZ), [&]() {
            escape_ptr(mats); escape_ptr(v.data());
            for (size_t i = 0; i < N; ++i) out[i] = mats[i & 63] * v[i];
            escape_ptr(out.data());
        }, [&]() { return sum_vec4s(out); }));
    }

    // 9. mat4_transform_point3_batch
    {
        constexpr size_t N = 100000;
        Rng rng(9);
        glm::mat4 mats[64];
        float mtmp[16], vtmp[3];
        for (int i = 0; i < 64; ++i) { rng.mat4_affine(mtmp); mats[i] = make_mat4(mtmp); }
        std::vector<glm::vec3> p(N), out(N);
        for (size_t i = 0; i < N; ++i) { rng.vec3(-100, 100, vtmp); p[i] = glm::vec3(vtmp[0], vtmp[1], vtmp[2]); }
        res.push_back(run_bench("mat4_transform_point3_batch", N, 64 * M4SZ + N * (2 * V3SZ), [&]() {
            escape_ptr(mats); escape_ptr(p.data());
            for (size_t i = 0; i < N; ++i) out[i] = glm::vec3(mats[i & 63] * glm::vec4(p[i], 1.0f));
            escape_ptr(out.data());
        }, [&]() { return sum_vec3s(out); }));
    }

    // 10. mat4_inverse_general_batch
    {
        constexpr size_t N = 16384;
        Rng rng(10);
        std::vector<glm::mat4> a(N), out(N);
        float tmp[16];
        for (size_t i = 0; i < N; ++i) { rng.mat4_non_affine_inv(tmp); a[i] = make_mat4(tmp); }
        res.push_back(run_bench("mat4_inverse_general_batch", N, N * (2 * M4SZ), [&]() {
            escape_ptr(a.data());
            for (size_t i = 0; i < N; ++i) out[i] = glm::inverse(a[i]);
            escape_ptr(out.data());
        }, [&]() { return sum_mat4s(out); }));
    }

    // 11. mat4_inverse_affine_batch
    {
        constexpr size_t N = 16384;
        Rng rng(11);
        std::vector<glm::mat4> a(N), out(N);
        float tmp[16];
        for (size_t i = 0; i < N; ++i) { rng.mat4_affine(tmp); a[i] = make_mat4(tmp); }
        res.push_back(run_bench("mat4_inverse_affine_batch", N, N * (2 * M4SZ), [&]() {
            escape_ptr(a.data());
            for (size_t i = 0; i < N; ++i) out[i] = glm::affineInverse(a[i]);
            escape_ptr(out.data());
        }, [&]() { return sum_mat4s(out); }));
    }

    // 12. mat4_transpose_batch
    {
        constexpr size_t N = 16384;
        Rng rng(12);
        std::vector<glm::mat4> a(N), out(N);
        float tmp[16];
        for (size_t i = 0; i < N; ++i) { rng.mat4_non_affine_inv(tmp); a[i] = make_mat4(tmp); }
        res.push_back(run_bench("mat4_transpose_batch", N, N * (2 * M4SZ), [&]() {
            escape_ptr(a.data());
            for (size_t i = 0; i < N; ++i) out[i] = glm::transpose(a[i]);
            escape_ptr(out.data());
        }, [&]() { return sum_mat4s(out); }));
    }

    // 13. mat4_perspective_look_at_batch
    {
        constexpr size_t N = 16384;
        struct Cam { glm::vec3 eye, center; float fov, aspect, zn, zf; };
        Rng rng(13);
        std::vector<Cam> cams(N);
        std::vector<glm::mat4> out(N);
        float et[3];
        for (size_t i = 0; i < N; ++i) {
            rng.vec3(-50, 50, et);
            glm::vec3 eye(et[0], et[1], et[2]);
            float yaw = rng.range(0.0f, RIVAL_TWO_PI);
            float pitch = rng.range(-0.8f, 0.8f);
            float dist = rng.range(5.0f, 30.0f);
            float fov = rng.range(0.5f, 1.8f);
            float aspect = rng.range(1.0f, 2.5f);
            float zn = rng.range(0.05f, 1.0f);
            float zf = rng.range(50.0f, 1000.0f);
            glm::vec3 center = eye + glm::vec3(std::cos(pitch)*std::cos(yaw), std::sin(pitch), std::cos(pitch)*std::sin(yaw)) * dist;
            cams[i] = Cam{eye, center, fov, aspect, zn, zf};
        }
        const glm::vec3 up(0.0f, 1.0f, 0.0f);
        res.push_back(run_bench("mat4_perspective_look_at_batch", N, N * (sizeof(Cam) + M4SZ), [&]() {
            escape_ptr(cams.data());
            for (size_t i = 0; i < N; ++i) {
                const auto& c = cams[i];
                out[i] = glm::perspectiveRH_ZO(c.fov, c.aspect, c.zn, c.zf) * glm::lookAtRH(c.eye, c.center, up);
            }
            escape_ptr(out.data());
        }, [&]() { return sum_mat4s(out); }));
    }

    // 14. quat_mul_chain
    {
        constexpr size_t N = 1048576;
        Rng rng(14);
        glm::quat table[64];
        float tmp[4];
        for (int i = 0; i < 64; ++i) { rng.unit_quat(tmp); table[i] = glm::quat::wxyz(tmp[3], tmp[0], tmp[1], tmp[2]); }
        glm::quat last = glm::quat::wxyz(1.0f, 0.0f, 0.0f, 0.0f);
        res.push_back(run_bench("quat_mul_chain", N, 64 * QSZ, [&]() {
            escape_ptr(table);
            glm::quat acc = glm::quat::wxyz(1.0f, 0.0f, 0.0f, 0.0f);
            escape_ptr(&acc);
            for (size_t i = 0; i < N; ++i) acc = acc * table[i & 63];
            escape_ptr(&acc);
            last = acc;
        }, [&]() {
            double x = last.x, y = last.y, z = last.z, w = last.w;
            return std::make_pair(x+y+z+w, std::fabs(x)+std::fabs(y)+std::fabs(z)+std::fabs(w));
        }));
    }

    // 15. quat_mul_batch
    {
        constexpr size_t N = 65536;
        Rng rng(15);
        std::vector<glm::quat> a(N), b(N), out(N);
        float tmp[4];
        for (size_t i = 0; i < N; ++i) { rng.unit_quat(tmp); a[i] = glm::quat::wxyz(tmp[3], tmp[0], tmp[1], tmp[2]); }
        for (size_t i = 0; i < N; ++i) { rng.unit_quat(tmp); b[i] = glm::quat::wxyz(tmp[3], tmp[0], tmp[1], tmp[2]); }
        res.push_back(run_bench("quat_mul_batch", N, N * (3 * QSZ), [&]() {
            escape_ptr(a.data()); escape_ptr(b.data());
            for (size_t i = 0; i < N; ++i) out[i] = a[i] * b[i];
            escape_ptr(out.data());
        }, [&]() { return sum_quats(out); }));
    }

    // 16. quat_normalize_batch
    {
        constexpr size_t N = 65536;
        Rng rng(16);
        std::vector<glm::quat> a(N), out(N);
        float tmp[4];
        for (size_t i = 0; i < N; ++i) { rng.quat_nonzero(tmp); a[i] = glm::quat::wxyz(tmp[3], tmp[0], tmp[1], tmp[2]); }
        res.push_back(run_bench("quat_normalize_batch", N, N * (2 * QSZ), [&]() {
            escape_ptr(a.data());
            for (size_t i = 0; i < N; ++i) out[i] = glm::normalize(a[i]);
            escape_ptr(out.data());
        }, [&]() { return sum_quats(out); }));
    }

    // 17. quat_rotate_vec3_batch
    {
        constexpr size_t N = 65536;
        Rng rng(17);
        std::vector<glm::quat> q(N);
        std::vector<glm::vec3> v(N), out(N);
        float qt[4], vt[3];
        for (size_t i = 0; i < N; ++i) { rng.unit_quat(qt); q[i] = glm::quat::wxyz(qt[3], qt[0], qt[1], qt[2]); }
        for (size_t i = 0; i < N; ++i) { rng.vec3(-10, 10, vt); v[i] = glm::vec3(vt[0], vt[1], vt[2]); }
        res.push_back(run_bench("quat_rotate_vec3_batch", N, N * (QSZ + 2 * V3SZ), [&]() {
            escape_ptr(q.data()); escape_ptr(v.data());
            for (size_t i = 0; i < N; ++i) out[i] = q[i] * v[i];
            escape_ptr(out.data());
        }, [&]() { return sum_vec3s(out); }));
    }

    // 18. quat_slerp_batch
    {
        constexpr size_t N = 65536;
        Rng rng(18);
        std::vector<glm::quat> a(N), b(N), out(N);
        std::vector<float> t(N);
        float tmp[4];
        for (size_t i = 0; i < N; ++i) { rng.unit_quat(tmp); a[i] = glm::quat::wxyz(tmp[3], tmp[0], tmp[1], tmp[2]); }
        for (size_t i = 0; i < N; ++i) { rng.unit_quat(tmp); b[i] = glm::quat::wxyz(tmp[3], tmp[0], tmp[1], tmp[2]); }
        for (size_t i = 0; i < N; ++i) t[i] = rng.range(0.0f, 1.0f);
        res.push_back(run_bench("quat_slerp_batch", N, N * (3 * QSZ + 4), [&]() {
            escape_ptr(a.data()); escape_ptr(b.data()); escape_ptr(t.data());
            for (size_t i = 0; i < N; ++i) out[i] = glm::slerp(a[i], b[i], t[i]);
            escape_ptr(out.data());
        }, [&]() { return sum_quats(out); }));
    }

    // 19. quat_to_mat4_batch
    {
        constexpr size_t N = 16384;
        Rng rng(19);
        std::vector<glm::quat> q(N);
        std::vector<glm::mat4> out(N);
        float tmp[4];
        for (size_t i = 0; i < N; ++i) { rng.unit_quat(tmp); q[i] = glm::quat::wxyz(tmp[3], tmp[0], tmp[1], tmp[2]); }
        res.push_back(run_bench("quat_to_mat4_batch", N, N * (QSZ + M4SZ), [&]() {
            escape_ptr(q.data());
            for (size_t i = 0; i < N; ++i) out[i] = glm::mat4_cast(q[i]);
            escape_ptr(out.data());
        }, [&]() { return sum_mat4s(out); }));
    }

    // 20. mat4_from_trs_batch
    {
        constexpr size_t N = 16384;
        Rng rng(20);
        std::vector<glm::vec3> t(N), s(N);
        std::vector<glm::quat> q(N);
        std::vector<glm::mat4> out(N);
        float vt[3], qt[4];
        for (size_t i = 0; i < N; ++i) { rng.vec3(-50, 50, vt); t[i] = glm::vec3(vt[0], vt[1], vt[2]); }
        for (size_t i = 0; i < N; ++i) { rng.unit_quat(qt); q[i] = glm::quat::wxyz(qt[3], qt[0], qt[1], qt[2]); }
        for (size_t i = 0; i < N; ++i) { rng.vec3(0.5f, 2.5f, vt); s[i] = glm::vec3(vt[0], vt[1], vt[2]); }
        res.push_back(run_bench("mat4_from_trs_batch", N, N * (2 * V3SZ + QSZ + M4SZ), [&]() {
            escape_ptr(t.data()); escape_ptr(q.data()); escape_ptr(s.data());
            for (size_t i = 0; i < N; ++i) out[i] = from_trs(t[i], q[i], s[i]);
            escape_ptr(out.data());
        }, [&]() { return sum_mat4s(out); }));
    }

    // 21. skinning_pipeline
    {
        constexpr size_t N = 16384;
        Rng rng(21);
        std::vector<glm::mat4> parent(N);
        std::vector<glm::vec3> t(N), s(N), v(N), out(N);
        std::vector<glm::quat> q(N);
        float mt[16], vt[3], qt[4];
        for (size_t i = 0; i < N; ++i) { rng.mat4_affine(mt); parent[i] = make_mat4(mt); }
        for (size_t i = 0; i < N; ++i) { rng.vec3(-50, 50, vt); t[i] = glm::vec3(vt[0], vt[1], vt[2]); }
        for (size_t i = 0; i < N; ++i) { rng.unit_quat(qt); q[i] = glm::quat::wxyz(qt[3], qt[0], qt[1], qt[2]); }
        for (size_t i = 0; i < N; ++i) { rng.vec3(0.5f, 2.5f, vt); s[i] = glm::vec3(vt[0], vt[1], vt[2]); }
        for (size_t i = 0; i < N; ++i) { rng.vec3(-10, 10, vt); v[i] = glm::vec3(vt[0], vt[1], vt[2]); }
        res.push_back(run_bench("skinning_pipeline", N, N * (M4SZ + 4 * V3SZ + QSZ), [&]() {
            escape_ptr(parent.data()); escape_ptr(t.data()); escape_ptr(q.data()); escape_ptr(s.data()); escape_ptr(v.data());
            for (size_t i = 0; i < N; ++i) {
                glm::mat4 local = from_trs(t[i], q[i], s[i]);
                glm::mat4 world = parent[i] * local;
                out[i] = glm::vec3(world * glm::vec4(v[i], 1.0f));
            }
            escape_ptr(out.data());
        }, [&]() { return sum_vec3s(out); }));
    }

    // 22. frustum_cull_spheres
    {
        constexpr size_t N = 65536;
        float praw[6][4];
        gen_frustum_planes_ref(praw);
        glm::vec4 planes[6];
        for (int p = 0; p < 6; ++p) planes[p] = glm::vec4(praw[p][0], praw[p][1], praw[p][2], praw[p][3]);
        Rng rng(22);
        std::vector<glm::vec4> spheres(N);
        for (size_t i = 0; i < N; ++i) {
            float cx = rng.range(-120, 120);
            float cy = rng.range(-80, 80);
            float cz = rng.range(-250, 50);
            float r  = rng.range(0.5f, 8.0f);
            spheres[i] = glm::vec4(cx, cy, cz, r);
        }
        uint32_t last_count = 0;
        res.push_back(run_bench("frustum_cull_spheres", N, N * V4SZ + 6 * V4SZ, [&]() {
            escape_ptr(spheres.data()); escape_ptr(planes);
            uint32_t count = 0;
            for (size_t i = 0; i < N; ++i) {
                glm::vec4 s = spheres[i];
                glm::vec3 c(s.x, s.y, s.z);
                float r = s.w;
                bool vis = true;
                for (int p = 0; p < 6; ++p) {
                    if (glm::dot(glm::vec3(planes[p]), c) + planes[p].w < -r) {
                        vis = false;
                        break;
                    }
                }
                if (vis) ++count;
            }
            escape_u32(count);
            last_count = count;
        }, [&]() { return std::make_pair(static_cast<double>(last_count), static_cast<double>(last_count)); }));
    }

    // 23. aabb_transform_batch
    {
        constexpr size_t N = 16384;
        Rng rng(23);
        std::vector<glm::mat4> m(N);
        std::vector<glm::vec3> bmin(N), bmax(N), omin(N), omax(N);
        float mt[16], vt[3];
        for (size_t i = 0; i < N; ++i) { rng.mat4_affine(mt); m[i] = make_mat4(mt); }
        for (size_t i = 0; i < N; ++i) { rng.vec3(-20, 0, vt); bmin[i] = glm::vec3(vt[0], vt[1], vt[2]); }
        for (size_t i = 0; i < N; ++i) { rng.vec3(0.5f, 10.0f, vt); bmax[i] = bmin[i] + glm::vec3(vt[0], vt[1], vt[2]); }
        res.push_back(run_bench("aabb_transform_batch", N, N * (M4SZ + 4 * V3SZ), [&]() {
            escape_ptr(m.data()); escape_ptr(bmin.data()); escape_ptr(bmax.data());
            for (size_t i = 0; i < N; ++i) {
                glm::vec3 c = (bmin[i] + bmax[i]) * 0.5f;
                glm::vec3 e = (bmax[i] - bmin[i]) * 0.5f;
                const glm::mat4& mat = m[i];
                glm::vec3 nc = glm::vec3(mat * glm::vec4(c, 1.0f));
                glm::vec3 ne = glm::abs(glm::vec3(mat[0])) * e.x
                             + glm::abs(glm::vec3(mat[1])) * e.y
                             + glm::abs(glm::vec3(mat[2])) * e.z;
                omin[i] = nc - ne;
                omax[i] = nc + ne;
            }
            escape_ptr(omin.data()); escape_ptr(omax.data());
        }, [&]() {
            auto a1 = sum_vec3s(omin);
            auto a2 = sum_vec3s(omax);
            return std::make_pair(a1.first + a2.first, a1.second + a2.second);
        }));
    }

    char notes[256];
    std::snprintf(notes, sizeof(notes),
        "GLM_ARCH=0x%x NEON=%d ARMV8=%d sizeof(vec3)=%zu sizeof(vec4)=%zu sizeof(mat4)=%zu sizeof(quat)=%zu alignof(mat4)=%zu",
        static_cast<unsigned>(GLM_ARCH),
        (GLM_ARCH & GLM_ARCH_NEON_BIT) ? 1 : 0,
        (GLM_ARCH & GLM_ARCH_ARMV8_BIT) ? 1 : 0,
        V3SZ, V4SZ, M4SZ, QSZ, alignof(glm::mat4));
    emit_json(BENCH_LIB_NAME, "1.1.0-git-6f14f47", notes, res);
    return 0;
}
