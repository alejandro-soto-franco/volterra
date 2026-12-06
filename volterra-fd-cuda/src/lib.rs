//! Double-precision CUDA path for volterra's 2D confined active-nematic
//! solver, built with cuda-oxide. As in `cartan-cuda` and `volterra-cuda`,
//! kernels are ordinary Rust compiled to PTX by `rustc-codegen-cuda`.
//!
//! `volterra_fd` is the CPU reference. Every kernel here ports one of its
//! functions and is checked against it on the same input by this crate's
//! `validate` phase, before anything is composed out of them.
//!
//! # Motivation
//!
//! The golden and silver braid runs are 100x100 grids stepped 750,000 and
//! 500,000 times, and `volterra_fd` takes the serial path at that size
//! (`par_gate::PAR_THRESHOLD` is 250,000 cells). They run on one core in
//! 484 s and 379 s. A 10,000-cell grid does not fill a modern device on its
//! own; the design that pays is a batch: a parameter sweep over `q` and
//! seeds shares one set of launches across every run in it.
//!
//! # State
//!
//! Every stage of `volterra_fd::step::update_step_inner` has a kernel here,
//! and each is checked against its CPU counterpart by the `validate` phase:
//! the molecular field and co-rotation, the four boundary conditions, the two
//! stresses, the pressure right-hand side and its Jacobi sweep, the Q and
//! velocity updates, and the integrator. The three differential operators are
//! exposed separately as well, since several stages are built from them.
//!
//! [`DeviceState`] has every field on the device and runs a whole step
//! across them, stage for stage against `update_step_inner`. Nothing crosses
//! the bus during a step except the pressure loop's convergence measure, which
//! its stopping rule needs on the host. The measure is summed over fixed
//! spans and added in index order with no device atomics. The sweep count
//! therefore cannot vary between runs of the same binary.
//!
//! Over 5,000 steps from the golden run's own initial condition, the device
//! and the CPU agree to around `1e-15` of each field's own range, a bound that stays flat over the run, and the sweep count matches on every step.
//!
//! The batch dimension remains to be built. One 100x100 grid is 10,000 cells
//! and does not fill this device. A sweep over `q` and seeds as a batch
//! dimension would share one set of launches across every run in it.
//!
//! # Agreement
//!
//! Bit for bit where the arithmetic allows it: the three operators, the Jacobi
//! sweep, and the no-slip condition. Elsewhere the device contracts multiplies
//! and adds into single instructions and rounds once where the host rounds
//! twice. Its transcendentals also differ from the host libm's. Both appear as
//! a difference in the last bits. The harness measures in units in the last
//! place and a real defect, being larger, stays visible.
//!
//! Two inputs mislead. A random field is the worst case for a 9-point stencil,
//! whose weights nearly cancel: at `K = 16384` a last-bit difference in the
//! terms reads as a hundred ulp in the result; the physics kernels are
//! therefore checked on smooth fields. `Pi_A` cancels by construction and is measured
//! against the size of the two products it differences.

mod device;
mod error;
mod kernels;
mod state;

pub use device::{Device, DeviceBoundary};
pub use error::CudaError;
pub use state::{DeviceState, StepParams};
