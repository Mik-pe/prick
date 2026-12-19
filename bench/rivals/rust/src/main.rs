mod common;
mod bench_glam;
mod bench_nalgebra;

use common::emit_json;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let target = args.get(1).map(|s| s.as_str()).unwrap_or("all");

    println!("{{");
    println!("  \"libraries\": {{");

    let run_glam = target == "all" || target == "glam";
    let run_glam3a = target == "all" || target == "glam_vec3a";
    let run_nalgebra = target == "all" || target == "nalgebra";

    let mut emitted = false;
    if run_glam {
        let r = bench_glam::run_all(false);
        emit_json("glam", "0.34.3", "default features (aarch64 NEON), Vec3 (12B), Affine3A::from_mat4 inverse", &r);
        emitted = true;
    }
    if run_glam3a {
        if emitted { println!(","); }
        let r = bench_glam::run_all(true);
        emit_json("glam_vec3a", "0.34.3", "default features (aarch64 NEON), Vec3A (16B) & Affine3A", &r);
        emitted = true;
    }
    if run_nalgebra {
        if emitted { println!(","); }
        let r = bench_nalgebra::run_all();
        emit_json("nalgebra", "0.35.0", "default features, Matrix4/Vector3/UnitQuaternion", &r);
    }

    println!("\n  }}");
    println!("}}");
}
