import Darwin
import Foundation
import simd

let SEED_BASE: UInt32 = 0x1357_9B00
let RIVAL_PI: Float = 3.14159265358979323846
let RIVAL_TWO_PI: Float = 2.0 * RIVAL_PI
let WARMUP_SAMPLES = 5
let TIMED_SAMPLES = 15
let TARGET_SAMPLE_NS: Double = 2_500_000.0

@inline(__always)
func nowNs() -> UInt64 {
    clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW)
}

struct Rng {
    var state: UInt32
    init(_ id: UInt32) { state = SEED_BASE &+ id }

    @inline(__always)
    mutating func nextU32() -> UInt32 {
        var x = state
        x ^= x &<< 13
        x ^= x &>> 17
        x ^= x &<< 5
        state = x
        return x
    }

    @inline(__always)
    mutating func nextF32_01() -> Float {
        Float(nextU32() >> 8) * (1.0 / 16777216.0)
    }

    @inline(__always)
    mutating func range(_ lo: Float, _ hi: Float) -> Float {
        lo + (hi - lo) * nextF32_01()
    }

    @inline(__always)
    mutating func vec3(_ lo: Float, _ hi: Float) -> SIMD3<Float> {
        let x = range(lo, hi)
        let y = range(lo, hi)
        let z = range(lo, hi)
        return SIMD3<Float>(x, y, z)
    }

    @inline(__always)
    mutating func vec3NonZero(_ lo: Float, _ hi: Float) -> SIMD3<Float> {
        var v = vec3(lo, hi)
        if v.x * v.x + v.y * v.y + v.z * v.z < 0.01 {
            v.x += 1.0
        }
        return v
    }

    @inline(__always)
    mutating func vec4(_ lo: Float, _ hi: Float) -> SIMD4<Float> {
        let x = range(lo, hi)
        let y = range(lo, hi)
        let z = range(lo, hi)
        let w = range(lo, hi)
        return SIMD4<Float>(x, y, z, w)
    }

    @inline(__always)
    mutating func unitQuat() -> simd_quatf {
        let u1 = nextF32_01()
        let u2 = range(0.0, RIVAL_TWO_PI)
        let u3 = range(0.0, RIVAL_TWO_PI)
        let r1 = sqrtf(1.0 - u1)
        let r2 = sqrtf(u1)
        return simd_quatf(ix: r1 * sinf(u2), iy: r1 * cosf(u2), iz: r2 * sinf(u3), r: r2 * cosf(u3))
    }

    @inline(__always)
    mutating func quatNonZero() -> simd_quatf {
        var v = vec4(-10.0, 10.0)
        if v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w < 0.01 {
            v.w += 1.0
        }
        return simd_quatf(vector: v)
    }

    @inline(__always)
    mutating func mat4NonAffineInv() -> simd_float4x4 {
        var cols: [SIMD4<Float>] = [SIMD4<Float>(), SIMD4<Float>(), SIMD4<Float>(), SIMD4<Float>()]
        for c in 0..<4 {
            var col = SIMD4<Float>()
            for r in 0..<4 {
                col[r] = (c == r) ? range(2.0, 3.5) : range(-0.4, 0.4)
            }
            cols[c] = col
        }
        return simd_float4x4(cols[0], cols[1], cols[2], cols[3])
    }

    @inline(__always)
    mutating func quatToMat4Ref(_ q: simd_quatf) -> simd_float4x4 {
        let x = q.imag.x, y = q.imag.y, z = q.imag.z, w = q.real
        let x2 = x + x, y2 = y + y, z2 = z + z
        let xx = x * x2, xy = x * y2, xz = x * z2
        let yy = y * y2, yz = y * z2, zz = z * z2
        let wx = w * x2, wy = w * y2, wz = w * z2
        return simd_float4x4(
            SIMD4<Float>(1 - (yy + zz), xy + wz, xz - wy, 0),
            SIMD4<Float>(xy - wz, 1 - (xx + zz), yz + wx, 0),
            SIMD4<Float>(xz + wy, yz - wx, 1 - (xx + yy), 0),
            SIMD4<Float>(0, 0, 0, 1)
        )
    }

    @inline(__always)
    mutating func mat4Affine() -> simd_float4x4 {
        let t = vec3(-50.0, 50.0)
        let q = unitQuat()
        let s = vec3(0.5, 2.5)
        var m = quatToMat4Ref(q)
        m.columns.0 *= s.x
        m.columns.1 *= s.y
        m.columns.2 *= s.z
        m.columns.3 = SIMD4<Float>(t.x, t.y, t.z, 1.0)
        return m
    }

    @inline(__always)
    mutating func mat4Rot() -> simd_float4x4 {
        quatToMat4Ref(unitQuat())
    }
}

@inline(__always)
func perspectiveRHZO(_ fovY: Float, _ aspect: Float, _ zn: Float, _ zf: Float) -> simd_float4x4 {
    let f = 1.0 / tanf(fovY * 0.5)
    return simd_float4x4(
        SIMD4<Float>(f / aspect, 0, 0, 0),
        SIMD4<Float>(0, f, 0, 0),
        SIMD4<Float>(0, 0, zf / (zn - zf), -1),
        SIMD4<Float>(0, 0, (zn * zf) / (zn - zf), 0)
    )
}

@inline(__always)
func lookAtRH(_ eye: SIMD3<Float>, _ center: SIMD3<Float>, _ up: SIMD3<Float>) -> simd_float4x4 {
    let f = simd_normalize(center - eye)
    let s = simd_normalize(simd_cross(f, up))
    let u = simd_cross(s, f)
    return simd_float4x4(
        SIMD4<Float>(s.x, u.x, -f.x, 0),
        SIMD4<Float>(s.y, u.y, -f.y, 0),
        SIMD4<Float>(s.z, u.z, -f.z, 0),
        SIMD4<Float>(-simd_dot(s, eye), -simd_dot(u, eye), simd_dot(f, eye), 1)
    )
}

@inline(__always)
func fromTRS(_ t: SIMD3<Float>, _ q: simd_quatf, _ s: SIMD3<Float>) -> simd_float4x4 {
    var m = simd_matrix4x4(q)
    m.columns.0 *= s.x
    m.columns.1 *= s.y
    m.columns.2 *= s.z
    m.columns.3 = SIMD4<Float>(t.x, t.y, t.z, 1.0)
    return m
}

@inline(__always)
func inverseAffine(_ m: simd_float4x4) -> simd_float4x4 {
    let r = simd_float3x3(
        SIMD3<Float>(m.columns.0.x, m.columns.0.y, m.columns.0.z),
        SIMD3<Float>(m.columns.1.x, m.columns.1.y, m.columns.1.z),
        SIMD3<Float>(m.columns.2.x, m.columns.2.y, m.columns.2.z)
    )
    let invR = simd_inverse(r)
    let t = SIMD3<Float>(m.columns.3.x, m.columns.3.y, m.columns.3.z)
    let invT = -simd_mul(invR, t)
    return simd_float4x4(
        SIMD4<Float>(invR.columns.0.x, invR.columns.0.y, invR.columns.0.z, 0),
        SIMD4<Float>(invR.columns.1.x, invR.columns.1.y, invR.columns.1.z, 0),
        SIMD4<Float>(invR.columns.2.x, invR.columns.2.y, invR.columns.2.z, 0),
        SIMD4<Float>(invT.x, invT.y, invT.z, 1)
    )
}

func genFrustumPlanes() -> [SIMD4<Float>] {
    let proj = perspectiveRHZO(1.04719755, 16.0 / 9.0, 0.1, 500.0)
    let view = lookAtRH(SIMD3<Float>(0, 5, 20), SIMD3<Float>(0, 0, 0), SIMD3<Float>(0, 1, 0))
    let vp = simd_mul(proj, view)
    func row(_ k: Int) -> SIMD4<Float> {
        SIMD4<Float>(vp.columns.0[k], vp.columns.1[k], vp.columns.2[k], vp.columns.3[k])
    }
    let r0 = row(0), r1 = row(1), r2 = row(2), r3 = row(3)
    var planes = [r3 + r0, r3 - r0, r3 + r1, r3 - r1, r2, r3 - r2]
    for i in 0..<6 {
        let l = sqrtf(planes[i].x * planes[i].x + planes[i].y * planes[i].y + planes[i].z * planes[i].z)
        planes[i] /= l
    }
    return planes
}

struct BenchResult {
    let name: String
    let n: Int
    let innerReps: Int
    let ws: Int
    let medianNs: Double
    let minNs: Double
    let p95Ns: Double
    let checksum: Double
    let absSum: Double
    let samples: [Double]
}

func runBench(
    _ name: String,
    _ n: Int,
    _ ws: Int,
    _ body: () -> Void,
    _ sumFn: () -> (Double, Double)
) -> BenchResult {
    body()
    let t0 = nowNs()
    body()
    let dt = nowNs() - t0
    let singleNs = Double(dt > 0 ? dt : 1)
    var reps = Int(ceil(TARGET_SAMPLE_NS / singleNs))
    if reps < 1 { reps = 1 }
    if reps > 100_000 { reps = 100_000 }

    for _ in 0..<WARMUP_SAMPLES {
        for _ in 0..<reps { body() }
    }

    var samples = [Double]()
    samples.reserveCapacity(TIMED_SAMPLES)
    for _ in 0..<TIMED_SAMPLES {
        let st = nowNs()
        for _ in 0..<reps { body() }
        let el = nowNs() - st
        samples.append(Double(el) / (Double(reps) * Double(n)))
    }

    let (cs, ab) = sumFn()
    let sorted = samples.sorted()
    let med = sorted[sorted.count / 2]
    let mn = sorted[0]
    let p95 = sorted[Int(0.95 * Double(sorted.count - 1))]
    return BenchResult(name: name, n: n, innerReps: reps, ws: ws, medianNs: med, minNs: mn, p95Ns: p95, checksum: cs, absSum: ab, samples: samples)
}

func sumFloats(_ arr: UnsafeBufferPointer<Float>) -> (Double, Double) {
    var s = 0.0, a = 0.0
    for v in arr { let d = Double(v); s += d; a += abs(d) }
    return (s, a)
}

func sumVec3s(_ arr: UnsafeBufferPointer<SIMD3<Float>>) -> (Double, Double) {
    var s = 0.0, a = 0.0
    for v in arr {
        let x = Double(v.x), y = Double(v.y), z = Double(v.z)
        s += x + y + z; a += abs(x) + abs(y) + abs(z)
    }
    return (s, a)
}

func sumVec4s(_ arr: UnsafeBufferPointer<SIMD4<Float>>) -> (Double, Double) {
    var s = 0.0, a = 0.0
    for v in arr {
        let x = Double(v.x), y = Double(v.y), z = Double(v.z), w = Double(v.w)
        s += x + y + z + w; a += abs(x) + abs(y) + abs(z) + abs(w)
    }
    return (s, a)
}

func sumQuats(_ arr: UnsafeBufferPointer<simd_quatf>) -> (Double, Double) {
    var s = 0.0, a = 0.0
    for q in arr {
        let v = q.vector
        let x = Double(v.x), y = Double(v.y), z = Double(v.z), w = Double(v.w)
        s += x + y + z + w; a += abs(x) + abs(y) + abs(z) + abs(w)
    }
    return (s, a)
}

func sumMat4s(_ arr: UnsafeBufferPointer<simd_float4x4>) -> (Double, Double) {
    var s = 0.0, a = 0.0
    for m in arr {
        for c in [m.columns.0, m.columns.1, m.columns.2, m.columns.3] {
            let x = Double(c.x), y = Double(c.y), z = Double(c.z), w = Double(c.w)
            s += x + y + z + w; a += abs(x) + abs(y) + abs(z) + abs(w)
        }
    }
    return (s, a)
}

func allocBuf<T>(_ count: Int, _ val: T) -> UnsafeMutableBufferPointer<T> {
    let buf = UnsafeMutableBufferPointer<T>.allocate(capacity: count)
    buf.initialize(repeating: val)
    return buf
}

let args = CommandLine.arguments
let libName = args.count > 1 ? args[1] : "swift_simd"
let optNote = args.count > 2 ? args[2] : "swiftc -O -whole-module-optimization"

var results = [BenchResult]()
results.reserveCapacity(23)

let v3Stride = MemoryLayout<SIMD3<Float>>.stride
let v4Stride = MemoryLayout<SIMD4<Float>>.stride
let m4Stride = MemoryLayout<simd_float4x4>.stride
let qStride = MemoryLayout<simd_quatf>.stride

// 1. vec3_dot_batch
do {
    let N = 65536; var rng = Rng(1)
    let a = allocBuf(N, SIMD3<Float>.zero), b = allocBuf(N, SIMD3<Float>.zero), out = allocBuf(N, Float(0))
    for i in 0..<N { a[i] = rng.vec3(-10, 10) }
    for i in 0..<N { b[i] = rng.vec3(-10, 10) }
    results.append(runBench("vec3_dot_batch", N, N * (2 * v3Stride + 4), {
        rival_escape_ptr(a.baseAddress); rival_escape_ptr(b.baseAddress)
        for i in 0..<N { out[i] = simd_dot(a[i], b[i]) }
        rival_escape_ptr(out.baseAddress)
    }, { sumFloats(UnsafeBufferPointer(out)) }))
    a.deallocate(); b.deallocate(); out.deallocate()
}

// 2. vec3_cross_batch
do {
    let N = 65536; var rng = Rng(2)
    let a = allocBuf(N, SIMD3<Float>.zero), b = allocBuf(N, SIMD3<Float>.zero), out = allocBuf(N, SIMD3<Float>.zero)
    for i in 0..<N { a[i] = rng.vec3(-10, 10) }
    for i in 0..<N { b[i] = rng.vec3(-10, 10) }
    results.append(runBench("vec3_cross_batch", N, N * 3 * v3Stride, {
        rival_escape_ptr(a.baseAddress); rival_escape_ptr(b.baseAddress)
        for i in 0..<N { out[i] = simd_cross(a[i], b[i]) }
        rival_escape_ptr(out.baseAddress)
    }, { sumVec3s(UnsafeBufferPointer(out)) }))
    a.deallocate(); b.deallocate(); out.deallocate()
}

// 3. vec3_normalize_batch
do {
    let N = 65536; var rng = Rng(3)
    let a = allocBuf(N, SIMD3<Float>.zero), out = allocBuf(N, SIMD3<Float>.zero)
    for i in 0..<N { a[i] = rng.vec3NonZero(-10, 10) }
    results.append(runBench("vec3_normalize_batch", N, N * 2 * v3Stride, {
        rival_escape_ptr(a.baseAddress)
        for i in 0..<N { out[i] = simd_normalize(a[i]) }
        rival_escape_ptr(out.baseAddress)
    }, { sumVec3s(UnsafeBufferPointer(out)) }))
    a.deallocate(); out.deallocate()
}

// 4. vec4_dot_batch
do {
    let N = 65536; var rng = Rng(4)
    let a = allocBuf(N, SIMD4<Float>.zero), b = allocBuf(N, SIMD4<Float>.zero), out = allocBuf(N, Float(0))
    for i in 0..<N { a[i] = rng.vec4(-10, 10) }
    for i in 0..<N { b[i] = rng.vec4(-10, 10) }
    results.append(runBench("vec4_dot_batch", N, N * (2 * v4Stride + 4), {
        rival_escape_ptr(a.baseAddress); rival_escape_ptr(b.baseAddress)
        for i in 0..<N { out[i] = simd_dot(a[i], b[i]) }
        rival_escape_ptr(out.baseAddress)
    }, { sumFloats(UnsafeBufferPointer(out)) }))
    a.deallocate(); b.deallocate(); out.deallocate()
}

// 5. vec4_fma_batch
do {
    let N = 65536; var rng = Rng(5)
    let a = allocBuf(N, SIMD4<Float>.zero), b = allocBuf(N, SIMD4<Float>.zero)
    let c = allocBuf(N, SIMD4<Float>.zero), out = allocBuf(N, SIMD4<Float>.zero)
    for i in 0..<N { a[i] = rng.vec4(-10, 10) }
    for i in 0..<N { b[i] = rng.vec4(-10, 10) }
    for i in 0..<N { c[i] = rng.vec4(-10, 10) }
    results.append(runBench("vec4_fma_batch", N, N * 4 * v4Stride, {
        rival_escape_ptr(a.baseAddress); rival_escape_ptr(b.baseAddress); rival_escape_ptr(c.baseAddress)
        for i in 0..<N { out[i] = c[i].addingProduct(a[i], b[i]) }
        rival_escape_ptr(out.baseAddress)
    }, { sumVec4s(UnsafeBufferPointer(out)) }))
    a.deallocate(); b.deallocate(); c.deallocate(); out.deallocate()
}

// 6. mat4_mul_chain
do {
    let N = 1_048_576; var rng = Rng(6)
    let table = allocBuf(64, matrix_identity_float4x4)
    for i in 0..<64 { table[i] = rng.mat4Rot() }
    var last = matrix_identity_float4x4
    results.append(runBench("mat4_mul_chain", N, 64 * m4Stride, {
        rival_escape_ptr(table.baseAddress)
        var acc = matrix_identity_float4x4
        withUnsafePointer(to: &acc) { rival_escape_ptr($0) }
        for i in 0..<N { acc = simd_mul(acc, table[i & 63]) }
        withUnsafePointer(to: &acc) { rival_escape_ptr($0) }
        last = acc
    }, {
        var s = 0.0, a = 0.0
        for c in [last.columns.0, last.columns.1, last.columns.2, last.columns.3] {
            for v in [c.x, c.y, c.z, c.w] { let d = Double(v); s += d; a += abs(d) }
        }
        return (s, a)
    }))
    table.deallocate()
}

// 7. mat4_mul_batch
do {
    let N = 16384; var rng = Rng(7)
    let a = allocBuf(N, matrix_identity_float4x4), b = allocBuf(N, matrix_identity_float4x4), out = allocBuf(N, matrix_identity_float4x4)
    for i in 0..<N { a[i] = rng.mat4Affine() }
    for i in 0..<N { b[i] = rng.mat4Affine() }
    results.append(runBench("mat4_mul_batch", N, N * 3 * m4Stride, {
        rival_escape_ptr(a.baseAddress); rival_escape_ptr(b.baseAddress)
        for i in 0..<N { out[i] = simd_mul(a[i], b[i]) }
        rival_escape_ptr(out.baseAddress)
    }, { sumMat4s(UnsafeBufferPointer(out)) }))
    a.deallocate(); b.deallocate(); out.deallocate()
}

// 8. mat4_mul_vec4_batch
do {
    let N = 100_000; var rng = Rng(8)
    let mats = allocBuf(64, matrix_identity_float4x4)
    for i in 0..<64 { mats[i] = rng.mat4Affine() }
    let v = allocBuf(N, SIMD4<Float>.zero), out = allocBuf(N, SIMD4<Float>.zero)
    for i in 0..<N { v[i] = rng.vec4(-100, 100) }
    results.append(runBench("mat4_mul_vec4_batch", N, 64 * m4Stride + N * 2 * v4Stride, {
        rival_escape_ptr(mats.baseAddress); rival_escape_ptr(v.baseAddress)
        for i in 0..<N { out[i] = simd_mul(mats[i & 63], v[i]) }
        rival_escape_ptr(out.baseAddress)
    }, { sumVec4s(UnsafeBufferPointer(out)) }))
    mats.deallocate(); v.deallocate(); out.deallocate()
}

// 9. mat4_transform_point3_batch
do {
    let N = 100_000; var rng = Rng(9)
    let mats = allocBuf(64, matrix_identity_float4x4)
    for i in 0..<64 { mats[i] = rng.mat4Affine() }
    let p = allocBuf(N, SIMD3<Float>.zero), out = allocBuf(N, SIMD3<Float>.zero)
    for i in 0..<N { p[i] = rng.vec3(-100, 100) }
    results.append(runBench("mat4_transform_point3_batch", N, 64 * m4Stride + N * 2 * v3Stride, {
        rival_escape_ptr(mats.baseAddress); rival_escape_ptr(p.baseAddress)
        for i in 0..<N {
            let r = simd_mul(mats[i & 63], SIMD4<Float>(p[i], 1.0))
            out[i] = SIMD3<Float>(r.x, r.y, r.z)
        }
        rival_escape_ptr(out.baseAddress)
    }, { sumVec3s(UnsafeBufferPointer(out)) }))
    mats.deallocate(); p.deallocate(); out.deallocate()
}

// 10. mat4_inverse_general_batch
do {
    let N = 16384; var rng = Rng(10)
    let a = allocBuf(N, matrix_identity_float4x4), out = allocBuf(N, matrix_identity_float4x4)
    for i in 0..<N { a[i] = rng.mat4NonAffineInv() }
    results.append(runBench("mat4_inverse_general_batch", N, N * 2 * m4Stride, {
        rival_escape_ptr(a.baseAddress)
        for i in 0..<N { out[i] = simd_inverse(a[i]) }
        rival_escape_ptr(out.baseAddress)
    }, { sumMat4s(UnsafeBufferPointer(out)) }))
    a.deallocate(); out.deallocate()
}

// 11. mat4_inverse_affine_batch
do {
    let N = 16384; var rng = Rng(11)
    let a = allocBuf(N, matrix_identity_float4x4), out = allocBuf(N, matrix_identity_float4x4)
    for i in 0..<N { a[i] = rng.mat4Affine() }
    results.append(runBench("mat4_inverse_affine_batch", N, N * 2 * m4Stride, {
        rival_escape_ptr(a.baseAddress)
        for i in 0..<N { out[i] = inverseAffine(a[i]) }
        rival_escape_ptr(out.baseAddress)
    }, { sumMat4s(UnsafeBufferPointer(out)) }))
    a.deallocate(); out.deallocate()
}

// 12. mat4_transpose_batch
do {
    let N = 16384; var rng = Rng(12)
    let a = allocBuf(N, matrix_identity_float4x4), out = allocBuf(N, matrix_identity_float4x4)
    for i in 0..<N { a[i] = rng.mat4NonAffineInv() }
    results.append(runBench("mat4_transpose_batch", N, N * 2 * m4Stride, {
        rival_escape_ptr(a.baseAddress)
        for i in 0..<N { out[i] = simd_transpose(a[i]) }
        rival_escape_ptr(out.baseAddress)
    }, { sumMat4s(UnsafeBufferPointer(out)) }))
    a.deallocate(); out.deallocate()
}

// 13. mat4_perspective_look_at_batch
do {
    struct Cam { var eye, center: SIMD3<Float>; var fov, aspect, zn, zf: Float }
    let N = 16384; var rng = Rng(13)
    let cams = allocBuf(N, Cam(eye: .zero, center: .zero, fov: 1, aspect: 1, zn: 0.1, zf: 100))
    let out = allocBuf(N, matrix_identity_float4x4)
    for i in 0..<N {
        let eye = rng.vec3(-50, 50)
        let yaw = rng.range(0, RIVAL_TWO_PI)
        let pitch = rng.range(-0.8, 0.8)
        let dist = rng.range(5, 30)
        let fov = rng.range(0.5, 1.8)
        let aspect = rng.range(1.0, 2.5)
        let zn = rng.range(0.05, 1.0)
        let zf = rng.range(50, 1000)
        let center = eye + SIMD3<Float>(cosf(pitch) * cosf(yaw), sinf(pitch), cosf(pitch) * sinf(yaw)) * dist
        cams[i] = Cam(eye: eye, center: center, fov: fov, aspect: aspect, zn: zn, zf: zf)
    }
    let up = SIMD3<Float>(0, 1, 0)
    results.append(runBench("mat4_perspective_look_at_batch", N, N * (MemoryLayout<Cam>.stride + m4Stride), {
        rival_escape_ptr(cams.baseAddress)
        for i in 0..<N {
            let c = cams[i]
            out[i] = simd_mul(perspectiveRHZO(c.fov, c.aspect, c.zn, c.zf), lookAtRH(c.eye, c.center, up))
        }
        rival_escape_ptr(out.baseAddress)
    }, { sumMat4s(UnsafeBufferPointer(out)) }))
    cams.deallocate(); out.deallocate()
}

// 14. quat_mul_chain
do {
    let N = 1_048_576; var rng = Rng(14)
    let table = allocBuf(64, simd_quatf(ix: 0, iy: 0, iz: 0, r: 1))
    for i in 0..<64 { table[i] = rng.unitQuat() }
    var last = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
    results.append(runBench("quat_mul_chain", N, 64 * qStride, {
        rival_escape_ptr(table.baseAddress)
        var acc = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
        withUnsafePointer(to: &acc) { rival_escape_ptr($0) }
        for i in 0..<N { acc = simd_mul(acc, table[i & 63]) }
        withUnsafePointer(to: &acc) { rival_escape_ptr($0) }
        last = acc
    }, {
        let v = last.vector
        return (Double(v.x)+Double(v.y)+Double(v.z)+Double(v.w),
                abs(Double(v.x))+abs(Double(v.y))+abs(Double(v.z))+abs(Double(v.w)))
    }))
    table.deallocate()
}

// 15. quat_mul_batch
do {
    let N = 65536; var rng = Rng(15)
    let id = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
    let a = allocBuf(N, id), b = allocBuf(N, id), out = allocBuf(N, id)
    for i in 0..<N { a[i] = rng.unitQuat() }
    for i in 0..<N { b[i] = rng.unitQuat() }
    results.append(runBench("quat_mul_batch", N, N * 3 * qStride, {
        rival_escape_ptr(a.baseAddress); rival_escape_ptr(b.baseAddress)
        for i in 0..<N { out[i] = simd_mul(a[i], b[i]) }
        rival_escape_ptr(out.baseAddress)
    }, { sumQuats(UnsafeBufferPointer(out)) }))
    a.deallocate(); b.deallocate(); out.deallocate()
}

// 16. quat_normalize_batch
do {
    let N = 65536; var rng = Rng(16)
    let id = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
    let a = allocBuf(N, id), out = allocBuf(N, id)
    for i in 0..<N { a[i] = rng.quatNonZero() }
    results.append(runBench("quat_normalize_batch", N, N * 2 * qStride, {
        rival_escape_ptr(a.baseAddress)
        for i in 0..<N { out[i] = simd_normalize(a[i]) }
        rival_escape_ptr(out.baseAddress)
    }, { sumQuats(UnsafeBufferPointer(out)) }))
    a.deallocate(); out.deallocate()
}

// 17. quat_rotate_vec3_batch
do {
    let N = 65536; var rng = Rng(17)
    let q = allocBuf(N, simd_quatf(ix: 0, iy: 0, iz: 0, r: 1))
    let v = allocBuf(N, SIMD3<Float>.zero), out = allocBuf(N, SIMD3<Float>.zero)
    for i in 0..<N { q[i] = rng.unitQuat() }
    for i in 0..<N { v[i] = rng.vec3(-10, 10) }
    results.append(runBench("quat_rotate_vec3_batch", N, N * (qStride + 2 * v3Stride), {
        rival_escape_ptr(q.baseAddress); rival_escape_ptr(v.baseAddress)
        for i in 0..<N { out[i] = simd_act(q[i], v[i]) }
        rival_escape_ptr(out.baseAddress)
    }, { sumVec3s(UnsafeBufferPointer(out)) }))
    q.deallocate(); v.deallocate(); out.deallocate()
}

// 18. quat_slerp_batch
do {
    let N = 65536; var rng = Rng(18)
    let id = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
    let a = allocBuf(N, id), b = allocBuf(N, id), t = allocBuf(N, Float(0)), out = allocBuf(N, id)
    for i in 0..<N { a[i] = rng.unitQuat() }
    for i in 0..<N { b[i] = rng.unitQuat() }
    for i in 0..<N { t[i] = rng.range(0, 1) }
    results.append(runBench("quat_slerp_batch", N, N * (3 * qStride + 4), {
        rival_escape_ptr(a.baseAddress); rival_escape_ptr(b.baseAddress); rival_escape_ptr(t.baseAddress)
        for i in 0..<N { out[i] = simd_slerp(a[i], b[i], t[i]) }
        rival_escape_ptr(out.baseAddress)
    }, { sumQuats(UnsafeBufferPointer(out)) }))
    a.deallocate(); b.deallocate(); t.deallocate(); out.deallocate()
}

// 19. quat_to_mat4_batch
do {
    let N = 16384; var rng = Rng(19)
    let q = allocBuf(N, simd_quatf(ix: 0, iy: 0, iz: 0, r: 1))
    let out = allocBuf(N, matrix_identity_float4x4)
    for i in 0..<N { q[i] = rng.unitQuat() }
    results.append(runBench("quat_to_mat4_batch", N, N * (qStride + m4Stride), {
        rival_escape_ptr(q.baseAddress)
        for i in 0..<N { out[i] = simd_matrix4x4(q[i]) }
        rival_escape_ptr(out.baseAddress)
    }, { sumMat4s(UnsafeBufferPointer(out)) }))
    q.deallocate(); out.deallocate()
}

// 20. mat4_from_trs_batch
do {
    let N = 16384; var rng = Rng(20)
    let t = allocBuf(N, SIMD3<Float>.zero), s = allocBuf(N, SIMD3<Float>.zero)
    let q = allocBuf(N, simd_quatf(ix: 0, iy: 0, iz: 0, r: 1))
    let out = allocBuf(N, matrix_identity_float4x4)
    for i in 0..<N { t[i] = rng.vec3(-50, 50) }
    for i in 0..<N { q[i] = rng.unitQuat() }
    for i in 0..<N { s[i] = rng.vec3(0.5, 2.5) }
    results.append(runBench("mat4_from_trs_batch", N, N * (2 * v3Stride + qStride + m4Stride), {
        rival_escape_ptr(t.baseAddress); rival_escape_ptr(q.baseAddress); rival_escape_ptr(s.baseAddress)
        for i in 0..<N { out[i] = fromTRS(t[i], q[i], s[i]) }
        rival_escape_ptr(out.baseAddress)
    }, { sumMat4s(UnsafeBufferPointer(out)) }))
    t.deallocate(); q.deallocate(); s.deallocate(); out.deallocate()
}

// 21. skinning_pipeline
do {
    let N = 16384; var rng = Rng(21)
    let parent = allocBuf(N, matrix_identity_float4x4)
    let t = allocBuf(N, SIMD3<Float>.zero), s = allocBuf(N, SIMD3<Float>.zero)
    let v = allocBuf(N, SIMD3<Float>.zero), out = allocBuf(N, SIMD3<Float>.zero)
    let q = allocBuf(N, simd_quatf(ix: 0, iy: 0, iz: 0, r: 1))
    for i in 0..<N { parent[i] = rng.mat4Affine() }
    for i in 0..<N { t[i] = rng.vec3(-50, 50) }
    for i in 0..<N { q[i] = rng.unitQuat() }
    for i in 0..<N { s[i] = rng.vec3(0.5, 2.5) }
    for i in 0..<N { v[i] = rng.vec3(-10, 10) }
    results.append(runBench("skinning_pipeline", N, N * (m4Stride + 4 * v3Stride + qStride), {
        rival_escape_ptr(parent.baseAddress); rival_escape_ptr(t.baseAddress)
        rival_escape_ptr(q.baseAddress); rival_escape_ptr(s.baseAddress); rival_escape_ptr(v.baseAddress)
        for i in 0..<N {
            let local = fromTRS(t[i], q[i], s[i])
            let world = simd_mul(parent[i], local)
            let r = simd_mul(world, SIMD4<Float>(v[i], 1.0))
            out[i] = SIMD3<Float>(r.x, r.y, r.z)
        }
        rival_escape_ptr(out.baseAddress)
    }, { sumVec3s(UnsafeBufferPointer(out)) }))
    parent.deallocate(); t.deallocate(); q.deallocate(); s.deallocate(); v.deallocate(); out.deallocate()
}

// 22. frustum_cull_spheres
do {
    let N = 65536; var rng = Rng(22)
    let planesArr = genFrustumPlanes()
    let planes = allocBuf(6, SIMD4<Float>.zero)
    for p in 0..<6 { planes[p] = planesArr[p] }
    let spheres = allocBuf(N, SIMD4<Float>.zero)
    for i in 0..<N {
        let cx = rng.range(-120, 120), cy = rng.range(-80, 80)
        let cz = rng.range(-250, 50), r = rng.range(0.5, 8.0)
        spheres[i] = SIMD4<Float>(cx, cy, cz, r)
    }
    var lastCount: UInt32 = 0
    results.append(runBench("frustum_cull_spheres", N, N * v4Stride + 6 * v4Stride, {
        rival_escape_ptr(spheres.baseAddress); rival_escape_ptr(planes.baseAddress)
        var count: UInt32 = 0
        for i in 0..<N {
            let s = spheres[i]
            let c = SIMD3<Float>(s.x, s.y, s.z)
            let r = s.w
            var vis = true
            for p in 0..<6 {
                let pl = planes[p]
                let n = SIMD3<Float>(pl.x, pl.y, pl.z)
                if simd_dot(n, c) + pl.w < -r { vis = false; break }
            }
            if vis { count &+= 1 }
        }
        rival_escape_u32(count)
        lastCount = count
    }, { (Double(lastCount), Double(lastCount)) }))
    planes.deallocate(); spheres.deallocate()
}

// 23. aabb_transform_batch
do {
    let N = 16384; var rng = Rng(23)
    let m = allocBuf(N, matrix_identity_float4x4)
    let bmin = allocBuf(N, SIMD3<Float>.zero), bmax = allocBuf(N, SIMD3<Float>.zero)
    let omin = allocBuf(N, SIMD3<Float>.zero), omax = allocBuf(N, SIMD3<Float>.zero)
    for i in 0..<N { m[i] = rng.mat4Affine() }
    for i in 0..<N { bmin[i] = rng.vec3(-20, 0) }
    for i in 0..<N { bmax[i] = bmin[i] + rng.vec3(0.5, 10.0) }
    results.append(runBench("aabb_transform_batch", N, N * (m4Stride + 4 * v3Stride), {
        rival_escape_ptr(m.baseAddress); rival_escape_ptr(bmin.baseAddress); rival_escape_ptr(bmax.baseAddress)
        for i in 0..<N {
            let c = (bmin[i] + bmax[i]) * 0.5
            let e = (bmax[i] - bmin[i]) * 0.5
            let mat = m[i]
            let nc4 = simd_mul(mat, SIMD4<Float>(c, 1.0))
            let nc = SIMD3<Float>(nc4.x, nc4.y, nc4.z)
            let c0 = SIMD3<Float>(mat.columns.0.x, mat.columns.0.y, mat.columns.0.z)
            let c1 = SIMD3<Float>(mat.columns.1.x, mat.columns.1.y, mat.columns.1.z)
            let c2 = SIMD3<Float>(mat.columns.2.x, mat.columns.2.y, mat.columns.2.z)
            let ne = simd_abs(c0) * e.x + simd_abs(c1) * e.y + simd_abs(c2) * e.z
            omin[i] = nc - ne
            omax[i] = nc + ne
        }
        rival_escape_ptr(omin.baseAddress); rival_escape_ptr(omax.baseAddress)
    }, {
        let a1 = sumVec3s(UnsafeBufferPointer(omin))
        let a2 = sumVec3s(UnsafeBufferPointer(omax))
        return (a1.0 + a2.0, a1.1 + a2.1)
    }))
    m.deallocate(); bmin.deallocate(); bmax.deallocate(); omin.deallocate(); omax.deallocate()
}

let notes = "\(optNote), Apple simd (SIMD3 stride=\(v3Stride)B, SIMD4=\(v4Stride)B, float4x4=\(m4Stride)B, quatf=\(qStride)B), inverse_affine uses simd_float3x3 inverse"
print("{")
print("  \"libraries\": {")
print("    \"\(libName)\": {")
print("      \"version\": \"swift-6.4.2-apple-simd\",")
print("      \"notes\": \"\(notes)\",")
print("      \"workloads\": {")
for (idx, r) in results.enumerated() {
    let comma = (idx + 1 < results.count) ? "," : ""
    print("        \"\(r.name)\": {")
    print("          \"n\": \(r.n),")
    print("          \"inner_reps\": \(r.innerReps),")
    print("          \"working_set_bytes\": \(r.ws),")
    print(String(format: "          \"median_ns_per_op\": %.6f,", r.medianNs))
    print(String(format: "          \"min_ns_per_op\": %.6f,", r.minNs))
    print(String(format: "          \"p95_ns_per_op\": %.6f,", r.p95Ns))
    print(String(format: "          \"checksum\": %.9e,", r.checksum))
    print(String(format: "          \"abs_sum\": %.9e,", r.absSum))
    let sList = r.samples.map { String(format: "%.6f", $0) }.joined(separator: ", ")
    print("          \"samples_ns_per_op\": [\(sList)]")
    print("        }\(comma)")
}
print("      }")
print("    }")
print("  }")
print("}")
