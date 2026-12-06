//! Driver for the active nematic comparison in `bench/active`.
//!
//! Runs the library's 3D active nematic runners from an initial `Q` read off
//! a `.npy` file, so every code in the comparison starts from the same field.
//!
//! ```text
//! active_compare PARAMS.json IC.npy wet|dry STEPS SNAP_EVERY OUT_DIR
//! ```
//!
//! `PARAMS.json` is an object whose keys override
//! `ActiveNematicParams3D::default_test()`; the grid is taken from the
//! initial field. The runner writes `q_*.npy` (and `u_*.npy` for a wet run)
//! every `SNAP_EVERY` steps into `OUT_DIR`. The last line printed is
//! `WALL_S <seconds> STEPS <n> SITES <n>`, the time spent inside the runner.

use std::path::Path;
use std::time::Instant;

use volterra_core::{ActiveNematicParams3D, QField3D};
use volterra_fd::runner_3d::{run_dry_active_nematic_3d, run_wet_active_nematic_3d};

/// Read a little-endian `f64` `.npy` of shape `(nx, ny, nz, 5)`.
fn read_q_npy(path: &Path, dx: f64) -> QField3D {
    let bytes = std::fs::read(path).expect("read the initial field");
    assert_eq!(&bytes[..6], b"\x93NUMPY", "not a .npy file");
    let (hlen, start) = if bytes[6] == 1 {
        (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10)
    } else {
        (
            u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
            12,
        )
    };
    let header = std::str::from_utf8(&bytes[start..start + hlen]).expect("header");
    assert!(header.contains("'<f8'"), "expected little-endian f64");
    assert!(header.contains("False"), "expected C order");
    let shape_txt = header
        .split("'shape': (")
        .nth(1)
        .and_then(|s| s.split(')').next())
        .expect("shape");
    let dims: Vec<usize> = shape_txt
        .split(',')
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.trim().parse().expect("shape entry"))
        .collect();
    assert_eq!(dims.len(), 4, "expected (nx, ny, nz, 5)");
    assert_eq!(dims[3], 5, "expected five Q components");
    let (nx, ny, nz) = (dims[0], dims[1], dims[2]);
    let data = &bytes[start + hlen..];
    assert_eq!(data.len(), nx * ny * nz * 5 * 8, "data length");
    let mut q = QField3D::zeros(nx, ny, nz, dx);
    for (k, site) in q.q.iter_mut().enumerate() {
        for (c, v) in site.iter_mut().enumerate() {
            let o = (k * 5 + c) * 8;
            *v = f64::from_le_bytes(data[o..o + 8].try_into().unwrap());
        }
    }
    q
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 7 {
        eprintln!("usage: active_compare PARAMS.json IC.npy wet|dry STEPS SNAP_EVERY OUT_DIR");
        std::process::exit(2);
    }
    let overrides: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&args[1]).expect("read params"))
            .expect("params json");
    let mut merged = serde_json::to_value(ActiveNematicParams3D::default_test()).unwrap();
    for (k, v) in overrides.as_object().expect("params object") {
        assert!(merged.get(k).is_some(), "unknown parameter {k}");
        merged[k] = v.clone();
    }
    let mut p: ActiveNematicParams3D = serde_json::from_value(merged).expect("params");
    let q0 = read_q_npy(Path::new(&args[2]), p.dx);
    p.nx = q0.nx;
    p.ny = q0.ny;
    p.nz = q0.nz;
    let wet = match args[3].as_str() {
        "wet" => true,
        "dry" => false,
        other => panic!("model must be wet or dry, got {other}"),
    };
    let steps: usize = args[4].parse().expect("steps");
    let snap: usize = args[5].parse().expect("snap_every");
    let out = Path::new(&args[6]);
    std::fs::create_dir_all(out).expect("out dir");

    let t0 = Instant::now();
    if wet {
        run_wet_active_nematic_3d(&q0, &p, steps, snap, out, false);
    } else {
        run_dry_active_nematic_3d(&q0, &p, steps, snap, out, false);
    }
    let wall = t0.elapsed().as_secs_f64();
    println!("WALL_S {wall:.6} STEPS {steps} SITES {}", q0.len());
}
