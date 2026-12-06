#!/usr/bin/env bash
# Ludwig passive nematic relaxation with lattice Boltzmann hydrodynamics, for
# the per-step cross-code row of BENCHMARKS.md. Called by run_all.sh:
#
#     ludwig.sh EXE N REPS WORKDIR QUICK
#
# Ludwig reads a file called `input` in the working directory. The Landau-de
# Gennes parameters are those of Ludwig's own regression inputs
# (tests/regression/d3q19-short/serial-anch-cn1.inp) with a random initial Q
# and no colloid. The timed quantity is Ludwig's own "Time step loop" total.
set -u
exe="$1"; n="$2"; reps="$3"; work="$4"; quick="$5"
steps=20
[ "$quick" = 1 ] && steps=10
mkdir -p "$work"
cat > "$work/input" <<INP
N_cycles $steps
size ${n}_${n}_${n}
grid 1_1_1
free_energy lc_blue_phase
fd_gradient_calculation 3d_7pt_fluid
lc_a0 0.01
lc_gamma 3.0
lc_q0 0.0
lc_kappa0 0.000533333
lc_kappa1 0.000533333
lc_xi 0.7
lc_Gamma 0.5
lc_activity no
lc_q_initialisation random
lc_q_init_amplitude 0.333333333333333
freq_statistics $steps
config_at_end no
random_seed 8361235
INP
cd "$work" || exit 1
threads_list="32 1"
[ "$quick" = 1 ] && threads_list="4"
for t in $threads_list; do
  for rep in $(seq 0 $((reps - 1))); do
    echo "@@ run code=ludwig n=$n steps=$steps threads=$t rep=$rep"
    OMP_NUM_THREADS=$t /usr/bin/time -f 'TIME wall=%e rss_kb=%M' "$exe" 2>&1 < /dev/null \
      | grep -E 'Time step loop|^ +Total:|Ludwig finished|TIME|rror'
  done
done
