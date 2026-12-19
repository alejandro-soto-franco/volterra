//! Inlet and outlet cut into the wall of a confined domain.
//!
//! # Ports
//!
//! In the stream-function formulation a boundary curve is a streamline exactly
//! when `psi` is constant along it. Hence a closed wall with no through-flow takes
//! one value everywhere. Cutting a port into the wall does one thing to that
//! picture: `psi` ramps across the port's own span. The two wall segments
//! either side of it sit at values differing by the flux the port passes. The
//! normal velocity at the wall is the tangential derivative of `psi`. Therefore the
//! ramp IS the inlet profile. The profile integrates to the flux by
//! construction, with no quadrature residue.
//!
//! Round the whole circuit `psi` must return to where it started: what enters
//! leaves. [`Ports::new`] refuses a set of ports that does not balance. An
//! unbalanced set gives a multivalued `psi` and a solve that reports success.
//!
//! # Profile
//!
//! Across a port spanning `[u0, u1]` of the curve parameter, with
//! `x = (u - u0) / (u1 - u0)`,
//!
//! ```text
//! psi(x) = psi(u0) + sigma (3 x^2 - 2 x^3),      v_n(x) = 6 sigma x (1 - x) / w.
//! ```
//!
//! The profile vanishes at both corners, where the port meets a no-slip wall,
//! so the prescribed data is compatible with the wall it is cut into. A plug
//! profile would drive a finite velocity into the corner and the solve would
//! spend its resolution on that singularity.
//!
//! `x` runs in the curve parameter. Arclength agrees with it on a
//! straight port, as on [`LobeChain`]'s end walls, which are parametrised
//! affinely in `y`. On a curved port they differ. The profile is then a
//! shape chosen in the parametrisation. The flux it passes is exactly `sigma`
//! either way. The solve depends on that.
//!
//! [`LobeChain`]: crate::lobe_chain::LobeChain

/// Which way a port drives the flow.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PortRole {
    /// Fluid enters the domain here.
    Inlet,
    /// Fluid leaves the domain here.
    Outlet,
}

impl PortRole {
    /// Change in `psi` across the port per unit flux, in the direction of
    /// increasing curve parameter.
    ///
    /// The velocity recovery is `v = n x grad psi`. Thus with an anticlockwise
    /// wall and an outward normal `N = (T_y, -T_x)` the outward flux density is
    /// `v . N = -dpsi/ds`. An outlet therefore lowers `psi` along the circuit
    /// and an inlet raises it. `tests/ported_stokes.rs` measures the direction
    /// against the mesher's own inward normals.
    fn sigma(self) -> f64 {
        match self {
            PortRole::Inlet => 1.0,
            PortRole::Outlet => -1.0,
        }
    }
}

/// A port, as an interval of the wall curve's parameter.
#[derive(Debug, Clone, Copy)]
pub struct PortSpan {
    pub role: PortRole,
    /// Parameter at which the port begins, inclusive.
    pub from: f64,
    /// Parameter at which it ends, exclusive.
    pub to: f64,
}

/// Boundary data for a chamber with through-flow.
///
/// Built once per geometry from the mesher's ordered boundary. Everything it
/// reports is in units of one unit of volumetric flux. Hence a run scales it by
/// the flux it wants and a sweep over flux costs one solve.
#[derive(Debug)]
pub struct Ports {
    boundary: Vec<usize>,
    psi_unit: Vec<f64>,
    wall: Vec<usize>,
    ports: Vec<Vec<usize>>,
    spans: Vec<PortSpan>,
}

impl Ports {
    /// Partition an ordered boundary against a set of port spans.
    ///
    /// `boundary` and `params` are the mesher's boundary vertices and their
    /// curve parameters in nondecreasing order. Spans may arrive in any order.
    /// Reject nonfinite parameters and reversed traversal before the sweep.
    pub fn new(boundary: &[usize], params: &[f64], spans: &[PortSpan]) -> Result<Self, String> {
        if boundary.len() != params.len() {
            return Err(format!(
                "{} boundary vertices against {} parameters",
                boundary.len(),
                params.len()
            ));
        }
        if params.iter().any(|x| !x.is_finite()) || params.windows(2).any(|p| p[0] > p[1]) {
            return Err("boundary parameters must be finite and nondecreasing".into());
        }
        let mut spans = spans.to_vec();
        // Validated before the sort, which compares the same parameters.
        for s in &spans {
            if !s.from.is_finite() || !s.to.is_finite() || s.to <= s.from {
                return Err(format!(
                    "a port spans [{}, {}), which is empty or not a pair of parameters",
                    s.from, s.to
                ));
            }
        }
        spans.sort_by(|a, b| {
            a.from
                .partial_cmp(&b.from)
                .expect("port spans were checked finite")
        });
        for w in spans.windows(2) {
            if w[1].from < w[0].to {
                return Err(format!(
                    "ports [{}, {}) and [{}, {}) overlap",
                    w[0].from, w[0].to, w[1].from, w[1].to
                ));
            }
        }
        let net: f64 = spans.iter().map(|s| s.role.sigma()).sum();
        if net != 0.0 {
            return Err(format!(
                "the ports do not balance: their fluxes sum to {net} rather than zero, \
                 which leaves psi multivalued round the circuit"
            ));
        }

        let n = boundary.len();
        let mut psi_unit = vec![0.0_f64; n];
        let mut wall = Vec::new();
        let mut ports = vec![Vec::new(); spans.len()];
        // One pass up the circuit. `run` is the wall value reached after every
        // port already passed. Therefore a wall vertex reads it directly and a port
        // vertex ramps off it.
        let mut run = 0.0_f64;
        let mut k = 0usize;
        for i in 0..n {
            let u = params[i];
            while k < spans.len() && u >= spans[k].to {
                run += spans[k].role.sigma();
                k += 1;
            }
            match spans.get(k) {
                Some(s) if u >= s.from => {
                    let x = (u - s.from) / (s.to - s.from);
                    psi_unit[i] = run + s.role.sigma() * ramp(x);
                    ports[k].push(boundary[i]);
                }
                _ => {
                    psi_unit[i] = run;
                    wall.push(boundary[i]);
                }
            }
        }
        Ok(Self {
            boundary: boundary.to_vec(),
            psi_unit,
            wall,
            ports,
            spans,
        })
    }

    /// Boundary vertices, in the order the parameters were given.
    pub fn boundary(&self) -> &[usize] {
        &self.boundary
    }

    /// `psi` at each boundary vertex per unit flux, aligned to [`Self::boundary`].
    pub fn psi_unit(&self) -> &[f64] {
        &self.psi_unit
    }

    /// Integrated outward flux on each anticlockwise boundary edge at unit flow.
    ///
    /// Entry `i` runs from boundary vertex `i` to its cyclic successor. The
    /// recovery convention gives `-d psi` along that edge. The closing edge
    /// is included, so the sum telescopes. An empty boundary yields no entries.
    /// Match two chambers by reversing the common edge order and adding their
    /// outward fluxes. A source-free interface has zero sum on each edge.
    pub fn outward_edge_flux_unit(&self) -> impl Iterator<Item = f64> + '_ {
        let psi = &self.psi_unit;
        psi.iter()
            .zip(psi.iter().cycle().skip(1))
            .map(|(start, end)| start - end)
    }

    /// Boundary vertices that stay no-slip.
    pub fn wall_vertices(&self) -> &[usize] {
        &self.wall
    }

    /// Boundary vertices of port `k`, ports ordered by parameter.
    pub fn port_vertices(&self, k: usize) -> &[usize] {
        &self.ports[k]
    }

    /// Role of port `k`.
    pub fn role(&self, k: usize) -> PortRole {
        self.spans[k].role
    }

    pub fn n_ports(&self) -> usize {
        self.spans.len()
    }
}

/// Smoothstep, the integral of the parabola that vanishes at both corners.
fn ramp(x: f64) -> f64 {
    x * x * (3.0 - 2.0 * x)
}
