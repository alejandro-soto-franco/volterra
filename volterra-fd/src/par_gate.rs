//! Parallelism threshold, by grid size, with env-var overrides.
//!
//! # Threshold
//!
//! Kernels run the rayon parallel path only when the grid has at least
//! `PAR_THRESHOLD` cells.  At 100×100 = 10 000 cells the per-row spawn/join
//! overhead dominates (rayon overhead ~µs per task, stencil ~ns per cell), so
//! we stay on the serial path.  At 512×512 = 262 144 cells parallelism wins.
//!
//! # Chunk sizing
//!
//! Instead of one row per rayon task (the previous approach that regressed at
//! small grids), we split into `~threads * 4` tasks so each task handles
//! `rows_per_chunk` consecutive rows.  This amortises spawn overhead while
//! still allowing work-stealing between cores.
//!
//! ```text
//! rows_per_chunk = max(1, lx / (rayon::current_num_threads() * 4))
//! ```
//!
//! # Env overrides (read once at first use)
//!
//! - `FD_FORCE_PARALLEL=1`: always use rayon regardless of grid size
//! - `FD_FORCE_SERIAL=1`: always use serial regardless of grid size

use std::sync::{Arc, Mutex, OnceLock};

/// Minimum grid cell count to engage the rayon parallel paths.
pub const PAR_THRESHOLD: usize = 250_000;

// ---------------------------------------------------------------------------
// Env-var overrides (read once)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum Override {
    None,
    ForceParallel,
    ForceSerial,
}

static OVERRIDE: OnceLock<Override> = OnceLock::new();

fn get_override() -> Override {
    *OVERRIDE.get_or_init(|| {
        if std::env::var("FD_FORCE_PARALLEL").as_deref() == Ok("1") {
            Override::ForceParallel
        } else if std::env::var("FD_FORCE_SERIAL").as_deref() == Ok("1") {
            Override::ForceSerial
        } else {
            Override::None
        }
    })
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Returns `true` if the kernel should use the rayon parallel path.
#[inline]
pub fn use_parallel(lx: usize, ly: usize) -> bool {
    match get_override() {
        Override::ForceParallel => true,
        Override::ForceSerial => false,
        Override::None => lx * ly >= PAR_THRESHOLD,
    }
}

/// Number of consecutive rows per rayon chunk.
///
/// Targets `~threads * 4` tasks so work-stealing has room but spawn overhead
/// is amortised.  Always at least 1.
#[inline]
pub fn rows_per_chunk(lx: usize) -> usize {
    let threads = rayon::current_num_threads();
    (lx / (threads * 4)).max(1)
}

/// Returns `true` if a kernel over `sites` cells should take its rayon path,
/// for kernels that set their own `threshold` (the 3D slab kernels use
/// `mol_field_3d::PAR_THRESHOLD_3D`). The env overrides apply as for
/// [`use_parallel`].
#[inline]
pub fn use_parallel_sites(sites: usize, threshold: usize) -> bool {
    match get_override() {
        Override::ForceParallel => true,
        Override::ForceSerial => false,
        Override::None => sites >= threshold,
    }
}

/// Physical cores of the machine: distinct `core_cpus_list` entries of the
/// online CPUs on Linux, else `std::thread::available_parallelism`.
pub fn physical_cores() -> usize {
    static CORES: OnceLock<usize> = OnceLock::new();
    *CORES.get_or_init(|| {
        let logical = std::thread::available_parallelism().map_or(1, |n| n.get());
        let mut cores = std::collections::HashSet::new();
        for cpu in 0..logical {
            let path = format!("/sys/devices/system/cpu/cpu{cpu}/topology/core_cpus_list");
            match std::fs::read_to_string(path) {
                Ok(s) => {
                    cores.insert(s.trim().to_owned());
                }
                Err(_) => return logical,
            }
        }
        cores.len().clamp(1, logical)
    })
}

/// Run `f` on rayon workers, at most `workers` of them and at most one per
/// physical core.
///
/// The bandwidth-bound 3D sweeps gain nothing from the second hardware thread
/// of a core, and a sweep split into `k` chunks keeps only `k` workers busy.
/// Idle workers spin between short sweeps and slow the busy ones. When the
/// current pool is larger than needed, `f` runs on a private pool of the
/// needed size, built on first use and kept. Either way `f` starts on a worker
/// thread, so the parallel sweeps inside it queue their jobs locally.
pub fn on_sized_pool<R: Send>(workers: usize, f: impl FnOnce() -> R + Send) -> R {
    static POOLS: Mutex<Vec<Option<Arc<rayon::ThreadPool>>>> = Mutex::new(Vec::new());
    let want = workers.min(physical_cores()).max(1);
    let private = if rayon::current_num_threads() > want {
        let mut pools = POOLS.lock().unwrap_or_else(|e| e.into_inner());
        if pools.len() <= want {
            pools.resize(want + 1, None);
        }
        if pools[want].is_none() {
            pools[want] = rayon::ThreadPoolBuilder::new()
                .num_threads(want)
                .thread_name(|i| format!("volterra-sweep-{i}"))
                .build()
                .ok()
                .map(Arc::new);
        }
        pools[want].clone()
    } else {
        None
    };
    match private {
        Some(pool) => pool.install(f),
        None => rayon::scope(|_| f()),
    }
}
