#include <Eigen/Core>
#include <Eigen/Geometry>
#include "bench_common.hpp"
#include <utility>

using Eigen::Affine3f;
using Eigen::Matrix4f;
using Eigen::Quaternionf;
using Eigen::Vector3f;
using Eigen::Vector4f;

static inline Matrix4f make_mat4(const float raw[16]) {
    return Eigen::Map<const Matrix4f>(raw);
}

static inline Matrix4f perspective_rh_zo(float fov_y, float aspect, float zn, float zf) {
    float f = 1.0f / std::tan(fov_y * 0.5f);
    Matrix4f m = Matrix4f::Zero();
    m(0, 0) = f / aspect;
    m(1, 1) = f;
    m(2, 2) = zf / (zn - zf);
    m(2, 3) = (zn * zf) / (zn - zf);
    m(3, 2) = -1.0f;
    return m;
}

static inline Matrix4f look_at_rh(const Vector3f& eye, const Vector3f& center, const Vector3f& up) {
    Vector3f f = (center - eye).normalized();
    Vector3f s = f.cross(up).normalized();
    Vector3f u = s.cross(f);
    Matrix4f m = Matrix4f::Identity();
    m(0, 0) = s.x(); m(0, 1) = s.y(); m(0, 2) = s.z(); m(0, 3) = -s.dot(eye);
    m(1, 0) = u.x(); m(1, 1) = u.y(); m(1, 2) = u.z(); m(1, 3) = -u.dot(eye);
    m(2, 0) = -f.x(); m(2, 1) = -f.y(); m(2, 2) = -f.z(); m(2, 3) = f.dot(eye);
    return m;
}

static inline Matrix4f from_trs(const Vector3f& t, const Quaternionf& q, const Vector3f& s) {
    Matrix4f m = Matrix4f::Identity();
    Eigen::Matrix3f r = q.toRotationMatrix();
    m.block<3, 1>(0, 0) = r.col(0) * s.x();
    m.block<3, 1>(0, 1) = r.col(1) * s.y();
    m.block<3, 1>(0, 2) = r.col(2) * s.z();
    m.block<3, 1>(0, 3) = t;
    return m;
}

static inline std::pair<double, double> sum_mat4s(const std::vector<Matrix4f, Eigen::aligned_allocator<Matrix4f>>& ms) {
    double s = 0.0, ab = 0.0;
    for (const auto& m : ms) {
        const float* p = m.data();
        for (int k = 0; k < 16; ++k) { double d = p[k]; s += d; ab += std::fabs(d); }
    }
    return {s, ab};
}

static inline std::pair<double, double> sum_vec3s(const std::vector<Vector3f>& vs) {
    double s = 0.0, ab = 0.0;
    for (const auto& v : vs) {
        s += (double)v.x() + v.y() + v.z();
        ab += std::fabs((double)v.x()) + std::fabs((double)v.y()) + std::fabs((double)v.z());
    }
    return {s, ab};
}

template <typename Vec>
static inline std::pair<double, double> sum_vec4s(const Vec& vs) {
    double s = 0.0, ab = 0.0;
    for (const auto& v : vs) {
        s += (double)v.x() + v.y() + v.z() + v.w();
        ab += std::fabs((double)v.x()) + std::fabs((double)v.y()) + std::fabs((double)v.z()) + std::fabs((double)v.w());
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
    using M4Vec = std::vector<Matrix4f, Eigen::aligned_allocator<Matrix4f>>;
    using V4Vec = std::vector<Vector4f, Eigen::aligned_allocator<Vector4f>>;
    using QVec = std::vector<Quaternionf, Eigen::aligned_allocator<Quaternionf>>;

    // 1. vec3_dot_batch
    {
        constexpr size_t N = 65536; Rng rng(1);
        std::vector<Vector3f> a(N), b(N); std::vector<float> out(N); float t[3];
        for (size_t i = 0; i < N; ++i) { rng.vec3(-10, 10, t); a[i] = Vector3f(t[0], t[1], t[2]); }
        for (size_t i = 0; i < N; ++i) { rng.vec3(-10, 10, t); b[i] = Vector3f(t[0], t[1], t[2]); }
        res.push_back(run_bench("vec3_dot_batch", N, N * 28, [&]() {
            escape_ptr(a.data()); escape_ptr(b.data());
            for (size_t i = 0; i < N; ++i) out[i] = a[i].dot(b[i]);
            escape_ptr(out.data());
        }, [&]() { return sum_floats(out); }));
    }

    // 2. vec3_cross_batch
    {
        constexpr size_t N = 65536; Rng rng(2);
        std::vector<Vector3f> a(N), b(N), out(N); float t[3];
        for (size_t i = 0; i < N; ++i) { rng.vec3(-10, 10, t); a[i] = Vector3f(t[0], t[1], t[2]); }
        for (size_t i = 0; i < N; ++i) { rng.vec3(-10, 10, t); b[i] = Vector3f(t[0], t[1], t[2]); }
        res.push_back(run_bench("vec3_cross_batch", N, N * 36, [&]() {
            escape_ptr(a.data()); escape_ptr(b.data());
            for (size_t i = 0; i < N; ++i) out[i] = a[i].cross(b[i]);
            escape_ptr(out.data());
        }, [&]() { return sum_vec3s(out); }));
    }

    // 3. vec3_normalize_batch
    {
        constexpr size_t N = 65536; Rng rng(3);
        std::vector<Vector3f> a(N), out(N); float t[3];
        for (size_t i = 0; i < N; ++i) { rng.vec3_nonzero(-10, 10, t); a[i] = Vector3f(t[0], t[1], t[2]); }
        res.push_back(run_bench("vec3_normalize_batch", N, N * 24, [&]() {
            escape_ptr(a.data());
            for (size_t i = 0; i < N; ++i) out[i] = a[i].normalized();
            escape_ptr(out.data());
        }, [&]() { return sum_vec3s(out); }));
    }

    // 4. vec4_dot_batch
    {
        constexpr size_t N = 65536; Rng rng(4);
        V4Vec a(N), b(N); std::vector<float> out(N); float t[4];
        for (size_t i = 0; i < N; ++i) { rng.vec4(-10, 10, t); a[i] = Vector4f(t[0], t[1], t[2], t[3]); }
        for (size_t i = 0; i < N; ++i) { rng.vec4(-10, 10, t); b[i] = Vector4f(t[0], t[1], t[2], t[3]); }
        res.push_back(run_bench("vec4_dot_batch", N, N * 36, [&]() {
            escape_ptr(a.data()); escape_ptr(b.data());
            for (size_t i = 0; i < N; ++i) out[i] = a[i].dot(b[i]);
            escape_ptr(out.data());
        }, [&]() { return sum_floats(out); }));
    }

    // 5. vec4_fma_batch
    {
        constexpr size_t N = 65536; Rng rng(5);
        V4Vec a(N), b(N), c(N), out(N); float t[4];
        for (size_t i = 0; i < N; ++i) { rng.vec4(-10, 10, t); a[i] = Vector4f(t[0], t[1], t[2], t[3]); }
        for (size_t i = 0; i < N; ++i) { rng.vec4(-10, 10, t); b[i] = Vector4f(t[0], t[1], t[2], t[3]); }
        for (size_t i = 0; i < N; ++i) { rng.vec4(-10, 10, t); c[i] = Vector4f(t[0], t[1], t[2], t[3]); }
        res.push_back(run_bench("vec4_fma_batch", N, N * 64, [&]() {
            escape_ptr(a.data()); escape_ptr(b.data()); escape_ptr(c.data());
            for (size_t i = 0; i < N; ++i) out[i] = a[i].cwiseProduct(b[i]) + c[i];
            escape_ptr(out.data());
        }, [&]() { return sum_vec4s(out); }));
    }

    // 6. mat4_mul_chain
    {
        constexpr size_t N = 1048576; Rng rng(6);
        M4Vec table(64); float t[16];
        for (int i = 0; i < 64; ++i) { rng.mat4_rot(t); table[i] = make_mat4(t); }
        Matrix4f last = Matrix4f::Identity();
        res.push_back(run_bench("mat4_mul_chain", N, 64 * 64, [&]() {
            escape_ptr(table.data());
            Matrix4f acc = Matrix4f::Identity();
            escape_ptr(acc.data());
            for (size_t i = 0; i < N; ++i) acc = (acc * table[i & 63]).eval();
            escape_ptr(acc.data());
            last = acc;
        }, [&]() {
            double s = 0, ab = 0;
            for (int k = 0; k < 16; ++k) { s += last.data()[k]; ab += std::fabs(last.data()[k]); }
            return std::make_pair(s, ab);
        }));
    }

    // 7. mat4_mul_batch
    {
        constexpr size_t N = 16384; Rng rng(7);
        M4Vec a(N), b(N), out(N); float t[16];
        for (size_t i = 0; i < N; ++i) { rng.mat4_affine(t); a[i] = make_mat4(t); }
        for (size_t i = 0; i < N; ++i) { rng.mat4_affine(t); b[i] = make_mat4(t); }
        res.push_back(run_bench("mat4_mul_batch", N, N * 192, [&]() {
            escape_ptr(a.data()); escape_ptr(b.data());
            for (size_t i = 0; i < N; ++i) out[i].noalias() = a[i] * b[i];
            escape_ptr(out.data());
        }, [&]() { return sum_mat4s(out); }));
    }

    // 8. mat4_mul_vec4_batch
    {
        constexpr size_t N = 100000; Rng rng(8);
        M4Vec mats(64); float mt[16], vt[4];
        for (int i = 0; i < 64; ++i) { rng.mat4_affine(mt); mats[i] = make_mat4(mt); }
        V4Vec v(N), out(N);
        for (size_t i = 0; i < N; ++i) { rng.vec4(-100, 100, vt); v[i] = Vector4f(vt[0], vt[1], vt[2], vt[3]); }
        res.push_back(run_bench("mat4_mul_vec4_batch", N, 64 * 64 + N * 32, [&]() {
            escape_ptr(mats.data()); escape_ptr(v.data());
            for (size_t i = 0; i < N; ++i) out[i].noalias() = mats[i & 63] * v[i];
            escape_ptr(out.data());
        }, [&]() { return sum_vec4s(out); }));
    }

    // 9. mat4_transform_point3_batch
    {
        constexpr size_t N = 100000; Rng rng(9);
        M4Vec mats(64); float mt[16], vt[3];
        for (int i = 0; i < 64; ++i) { rng.mat4_affine(mt); mats[i] = make_mat4(mt); }
        std::vector<Vector3f> p(N), out(N);
        for (size_t i = 0; i < N; ++i) { rng.vec3(-100, 100, vt); p[i] = Vector3f(vt[0], vt[1], vt[2]); }
        res.push_back(run_bench("mat4_transform_point3_batch", N, 64 * 64 + N * 24, [&]() {
            escape_ptr(mats.data()); escape_ptr(p.data());
            for (size_t i = 0; i < N; ++i) {
                const auto& m = mats[i & 63];
                out[i].noalias() = m.block<3, 3>(0, 0) * p[i] + m.block<3, 1>(0, 3);
            }
            escape_ptr(out.data());
        }, [&]() { return sum_vec3s(out); }));
    }

    // 10. mat4_inverse_general_batch
    {
        constexpr size_t N = 16384; Rng rng(10);
        M4Vec a(N), out(N); float t[16];
        for (size_t i = 0; i < N; ++i) { rng.mat4_non_affine_inv(t); a[i] = make_mat4(t); }
        res.push_back(run_bench("mat4_inverse_general_batch", N, N * 128, [&]() {
            escape_ptr(a.data());
            for (size_t i = 0; i < N; ++i) out[i].noalias() = a[i].inverse();
            escape_ptr(out.data());
        }, [&]() { return sum_mat4s(out); }));
    }

    // 11. mat4_inverse_affine_batch
    {
        constexpr size_t N = 16384; Rng rng(11);
        std::vector<Affine3f, Eigen::aligned_allocator<Affine3f>> a(N), out(N);
        float t[16];
        for (size_t i = 0; i < N; ++i) { rng.mat4_affine(t); a[i] = Affine3f(make_mat4(t)); }
        res.push_back(run_bench("mat4_inverse_affine_batch", N, N * 128, [&]() {
            escape_ptr(a.data());
            for (size_t i = 0; i < N; ++i) out[i] = a[i].inverse(Eigen::Affine);
            escape_ptr(out.data());
        }, [&]() {
            double s = 0, ab = 0;
            for (const auto& af : out) {
                const float* p = af.matrix().data();
                for (int k = 0; k < 16; ++k) { s += p[k]; ab += std::fabs(p[k]); }
            }
            return std::make_pair(s, ab);
        }));
    }

    // 12. mat4_transpose_batch
    {
        constexpr size_t N = 16384; Rng rng(12);
        M4Vec a(N), out(N); float t[16];
        for (size_t i = 0; i < N; ++i) { rng.mat4_non_affine_inv(t); a[i] = make_mat4(t); }
        res.push_back(run_bench("mat4_transpose_batch", N, N * 128, [&]() {
            escape_ptr(a.data());
            for (size_t i = 0; i < N; ++i) out[i].noalias() = a[i].transpose();
            escape_ptr(out.data());
        }, [&]() { return sum_mat4s(out); }));
    }

    // 13. mat4_perspective_look_at_batch
    {
        constexpr size_t N = 16384;
        struct Cam { Vector3f eye, center; float fov, aspect, zn, zf; };
        Rng rng(13); std::vector<Cam> cams(N); M4Vec out(N); float et[3];
        for (size_t i = 0; i < N; ++i) {
            rng.vec3(-50, 50, et); Vector3f eye(et[0], et[1], et[2]);
            float yaw = rng.range(0.0f, RIVAL_TWO_PI);
            float pitch = rng.range(-0.8f, 0.8f);
            float dist = rng.range(5.0f, 30.0f);
            float fov = rng.range(0.5f, 1.8f);
            float aspect = rng.range(1.0f, 2.5f);
            float zn = rng.range(0.05f, 1.0f);
            float zf = rng.range(50.0f, 1000.0f);
            Vector3f center = eye + Vector3f(std::cos(pitch)*std::cos(yaw), std::sin(pitch), std::cos(pitch)*std::sin(yaw)) * dist;
            cams[i] = Cam{eye, center, fov, aspect, zn, zf};
        }
        const Vector3f up(0.0f, 1.0f, 0.0f);
        res.push_back(run_bench("mat4_perspective_look_at_batch", N, N * 104, [&]() {
            escape_ptr(cams.data());
            for (size_t i = 0; i < N; ++i) {
                const auto& c = cams[i];
                out[i].noalias() = perspective_rh_zo(c.fov, c.aspect, c.zn, c.zf) * look_at_rh(c.eye, c.center, up);
            }
            escape_ptr(out.data());
        }, [&]() { return sum_mat4s(out); }));
    }

    // 14. quat_mul_chain
    {
        constexpr size_t N = 1048576; Rng rng(14);
        QVec table(64); float t[4];
        for (int i = 0; i < 64; ++i) { rng.unit_quat(t); table[i] = Quaternionf(t[3], t[0], t[1], t[2]); }
        Quaternionf last = Quaternionf::Identity();
        res.push_back(run_bench("quat_mul_chain", N, 64 * 16, [&]() {
            escape_ptr(table.data());
            Quaternionf acc = Quaternionf::Identity();
            escape_ptr(acc.coeffs().data());
            for (size_t i = 0; i < N; ++i) acc = acc * table[i & 63];
            escape_ptr(acc.coeffs().data());
            last = acc;
        }, [&]() {
            double x=last.x(), y=last.y(), z=last.z(), w=last.w();
            return std::make_pair(x+y+z+w, std::fabs(x)+std::fabs(y)+std::fabs(z)+std::fabs(w));
        }));
    }

    // 15. quat_mul_batch
    {
        constexpr size_t N = 65536; Rng rng(15);
        QVec a(N), b(N), out(N); float t[4];
        for (size_t i = 0; i < N; ++i) { rng.unit_quat(t); a[i] = Quaternionf(t[3], t[0], t[1], t[2]); }
        for (size_t i = 0; i < N; ++i) { rng.unit_quat(t); b[i] = Quaternionf(t[3], t[0], t[1], t[2]); }
        res.push_back(run_bench("quat_mul_batch", N, N * 48, [&]() {
            escape_ptr(a.data()); escape_ptr(b.data());
            for (size_t i = 0; i < N; ++i) out[i] = a[i] * b[i];
            escape_ptr(out.data());
        }, [&]() { return sum_vec4s(out); }));
    }

    // 16. quat_normalize_batch
    {
        constexpr size_t N = 65536; Rng rng(16);
        QVec a(N), out(N); float t[4];
        for (size_t i = 0; i < N; ++i) { rng.quat_nonzero(t); a[i] = Quaternionf(t[3], t[0], t[1], t[2]); }
        res.push_back(run_bench("quat_normalize_batch", N, N * 32, [&]() {
            escape_ptr(a.data());
            for (size_t i = 0; i < N; ++i) out[i] = a[i].normalized();
            escape_ptr(out.data());
        }, [&]() { return sum_vec4s(out); }));
    }

    // 17. quat_rotate_vec3_batch
    {
        constexpr size_t N = 65536; Rng rng(17);
        QVec q(N); std::vector<Vector3f> v(N), out(N); float qt[4], vt[3];
        for (size_t i = 0; i < N; ++i) { rng.unit_quat(qt); q[i] = Quaternionf(qt[3], qt[0], qt[1], qt[2]); }
        for (size_t i = 0; i < N; ++i) { rng.vec3(-10, 10, vt); v[i] = Vector3f(vt[0], vt[1], vt[2]); }
        res.push_back(run_bench("quat_rotate_vec3_batch", N, N * 40, [&]() {
            escape_ptr(q.data()); escape_ptr(v.data());
            for (size_t i = 0; i < N; ++i) out[i].noalias() = q[i] * v[i];
            escape_ptr(out.data());
        }, [&]() { return sum_vec3s(out); }));
    }

    // 18. quat_slerp_batch
    {
        constexpr size_t N = 65536; Rng rng(18);
        QVec a(N), b(N), out(N); std::vector<float> t(N); float qt[4];
        for (size_t i = 0; i < N; ++i) { rng.unit_quat(qt); a[i] = Quaternionf(qt[3], qt[0], qt[1], qt[2]); }
        for (size_t i = 0; i < N; ++i) { rng.unit_quat(qt); b[i] = Quaternionf(qt[3], qt[0], qt[1], qt[2]); }
        for (size_t i = 0; i < N; ++i) t[i] = rng.range(0.0f, 1.0f);
        res.push_back(run_bench("quat_slerp_batch", N, N * 52, [&]() {
            escape_ptr(a.data()); escape_ptr(b.data()); escape_ptr(t.data());
            for (size_t i = 0; i < N; ++i) out[i] = a[i].slerp(t[i], b[i]);
            escape_ptr(out.data());
        }, [&]() { return sum_vec4s(out); }));
    }

    // 19. quat_to_mat4_batch
    {
        constexpr size_t N = 16384; Rng rng(19);
        QVec q(N); M4Vec out(N); float qt[4];
        for (size_t i = 0; i < N; ++i) { rng.unit_quat(qt); q[i] = Quaternionf(qt[3], qt[0], qt[1], qt[2]); }
        res.push_back(run_bench("quat_to_mat4_batch", N, N * 80, [&]() {
            escape_ptr(q.data());
            for (size_t i = 0; i < N; ++i) {
                Matrix4f m = Matrix4f::Identity();
                m.block<3, 3>(0, 0) = q[i].toRotationMatrix();
                out[i] = m;
            }
            escape_ptr(out.data());
        }, [&]() { return sum_mat4s(out); }));
    }

    // 20. mat4_from_trs_batch
    {
        constexpr size_t N = 16384; Rng rng(20);
        std::vector<Vector3f> t(N), s(N); QVec q(N); M4Vec out(N); float vt[3], qt[4];
        for (size_t i = 0; i < N; ++i) { rng.vec3(-50, 50, vt); t[i] = Vector3f(vt[0], vt[1], vt[2]); }
        for (size_t i = 0; i < N; ++i) { rng.unit_quat(qt); q[i] = Quaternionf(qt[3], qt[0], qt[1], qt[2]); }
        for (size_t i = 0; i < N; ++i) { rng.vec3(0.5f, 2.5f, vt); s[i] = Vector3f(vt[0], vt[1], vt[2]); }
        res.push_back(run_bench("mat4_from_trs_batch", N, N * 104, [&]() {
            escape_ptr(t.data()); escape_ptr(q.data()); escape_ptr(s.data());
            for (size_t i = 0; i < N; ++i) out[i] = from_trs(t[i], q[i], s[i]);
            escape_ptr(out.data());
        }, [&]() { return sum_mat4s(out); }));
    }

    // 21. skinning_pipeline
    {
        constexpr size_t N = 16384; Rng rng(21);
        M4Vec parent(N); std::vector<Vector3f> t(N), s(N), v(N), out(N); QVec q(N);
        float mt[16], vt[3], qt[4];
        for (size_t i = 0; i < N; ++i) { rng.mat4_affine(mt); parent[i] = make_mat4(mt); }
        for (size_t i = 0; i < N; ++i) { rng.vec3(-50, 50, vt); t[i] = Vector3f(vt[0], vt[1], vt[2]); }
        for (size_t i = 0; i < N; ++i) { rng.unit_quat(qt); q[i] = Quaternionf(qt[3], qt[0], qt[1], qt[2]); }
        for (size_t i = 0; i < N; ++i) { rng.vec3(0.5f, 2.5f, vt); s[i] = Vector3f(vt[0], vt[1], vt[2]); }
        for (size_t i = 0; i < N; ++i) { rng.vec3(-10, 10, vt); v[i] = Vector3f(vt[0], vt[1], vt[2]); }
        res.push_back(run_bench("skinning_pipeline", N, N * 128, [&]() {
            escape_ptr(parent.data()); escape_ptr(t.data()); escape_ptr(q.data()); escape_ptr(s.data()); escape_ptr(v.data());
            for (size_t i = 0; i < N; ++i) {
                Matrix4f local = from_trs(t[i], q[i], s[i]);
                Matrix4f world = parent[i] * local;
                out[i].noalias() = world.block<3, 3>(0, 0) * v[i] + world.block<3, 1>(0, 3);
            }
            escape_ptr(out.data());
        }, [&]() { return sum_vec3s(out); }));
    }

    // 22. frustum_cull_spheres
    {
        constexpr size_t N = 65536; float praw[6][4]; gen_frustum_planes_ref(praw);
        Vector4f planes[6];
        for (int p = 0; p < 6; ++p) planes[p] = Vector4f(praw[p][0], praw[p][1], praw[p][2], praw[p][3]);
        Rng rng(22); V4Vec spheres(N);
        for (size_t i = 0; i < N; ++i) {
            float cx = rng.range(-120, 120), cy = rng.range(-80, 80), cz = rng.range(-250, 50), r = rng.range(0.5f, 8.0f);
            spheres[i] = Vector4f(cx, cy, cz, r);
        }
        uint32_t last_count = 0;
        res.push_back(run_bench("frustum_cull_spheres", N, N * 16 + 96, [&]() {
            escape_ptr(spheres.data()); escape_ptr(planes);
            uint32_t count = 0;
            for (size_t i = 0; i < N; ++i) {
                Vector3f c = spheres[i].head<3>(); float r = spheres[i].w();
                bool vis = true;
                for (int p = 0; p < 6; ++p) {
                    if (planes[p].head<3>().dot(c) + planes[p].w() < -r) { vis = false; break; }
                }
                count += vis ? 1u : 0u;
            }
            escape_u32(count); last_count = count;
        }, [&]() { return std::make_pair((double)last_count, (double)last_count); }));
    }

    // 23. aabb_transform_batch
    {
        constexpr size_t N = 16384; Rng rng(23);
        M4Vec m(N); std::vector<Vector3f> bmin(N), bmax(N), omin(N), omax(N); float mt[16], vt[3];
        for (size_t i = 0; i < N; ++i) { rng.mat4_affine(mt); m[i] = make_mat4(mt); }
        for (size_t i = 0; i < N; ++i) { rng.vec3(-20, 0, vt); bmin[i] = Vector3f(vt[0], vt[1], vt[2]); }
        for (size_t i = 0; i < N; ++i) { rng.vec3(0.5f, 10.0f, vt); bmax[i] = bmin[i] + Vector3f(vt[0], vt[1], vt[2]); }
        res.push_back(run_bench("aabb_transform_batch", N, N * 112, [&]() {
            escape_ptr(m.data()); escape_ptr(bmin.data()); escape_ptr(bmax.data());
            for (size_t i = 0; i < N; ++i) {
                Vector3f c = (bmin[i] + bmax[i]) * 0.5f;
                Vector3f e = (bmax[i] - bmin[i]) * 0.5f;
                const auto& mat = m[i];
                Vector3f nc = mat.block<3, 3>(0, 0) * c + mat.block<3, 1>(0, 3);
                Vector3f ne = mat.block<3, 3>(0, 0).cwiseAbs() * e;
                omin[i] = nc - ne; omax[i] = nc + ne;
            }
            escape_ptr(omin.data()); escape_ptr(omax.data());
        }, [&]() {
            auto a1 = sum_vec3s(omin); auto a2 = sum_vec3s(omax);
            return std::make_pair(a1.first + a2.first, a1.second + a2.second);
        }));
    }

    char notes[256];
    std::snprintf(notes, sizeof(notes),
        "EIGEN_VECTORIZE=%d NEON=%d FMA=%d SME=%d, Eigen::Affine3f::inverse(Affine), custom RH_ZO perspective",
#ifdef EIGEN_VECTORIZE
        1,
#else
        0,
#endif
#ifdef EIGEN_VECTORIZE_NEON
        1,
#else
        0,
#endif
#ifdef EIGEN_VECTORIZE_FMA
        1,
#else
        0,
#endif
#ifdef EIGEN_VECTORIZE_SME
        1
#else
        0
#endif
    );
    emit_json("eigen", "5.0.1-dev-8e63be5", notes, res);
    return 0;
}
