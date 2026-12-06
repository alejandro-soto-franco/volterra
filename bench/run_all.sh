#!/usr/bin/env bash
# Reproduces every number in BENCHMARKS.md on the machine it runs on.
#
# Run from anywhere:
#
#     bench/run_all.sh                    full run, results in bench/results
#     bench/run_all.sh --quick            smoke test: tiny grids, one repeat
#     bench/run_all.sh --section matched  one section (repeatable)
#     bench/run_all.sh --list             list the section names
#
# Options: --results DIR   where raw logs and CSVs go (default bench/results,
#                          or $BENCH_SCRATCH/quick with --quick)
#          --no-render     skip regenerating BENCHMARKS.md
#
# Needs: an NVIDIA GPU with the CUDA toolkit and cargo-oxide (volterra-cuda is
# its own workspace on a pinned nightly), a built open-Qmin checkout with a
# CUDA build directory, MPI (mpirun), uv, python3 and /usr/bin/time.
# open-Qmin must provide the FIRE constants flags --fireDeltaTInc,
# --fireAlphaDec and --fireNMin (a local, benchmark-only patch: upstream
# hardcodes them). The script builds a CPU-only open-Qmin of the same checkout
# in $BENCH_SCRATCH and never modifies the checkout.
#
# Environment (all optional):
#   OQMIN_DIR            open-Qmin checkout          (default ~/open-Qmin)
#   OQMIN_CUDA_BIN       its CUDA-enabled openQmin   (default $OQMIN_DIR/build-cuda/openQmin)
#   LUDWIG_EXE           Ludwig.exe                  (default ~/ludwig/src/Ludwig.exe)
#   BENCH_SCRATCH        build trees, venv, wheels   (default ~/.cache/volterra-bench)
#   CARGO_TARGET_DIR     target dir of the stable workspace
#   CUDA_TARGET_DIR      target dir of volterra-cuda (default $ROOT/volterra-cuda/target)
#   BENCH_ALLOW_BUSY_GPU=1   time even when another process is using the GPU.
#                            Set automatically by --quick. Rows are then not valid.
#
# Methodology, kept from every earlier pass:
#   - Before each GPU timing, nvidia-smi --query-compute-apps must list no
#     process. The row waits and retries, then is skipped and logged.
#   - volterra-cuda validates the GPU result against the CPU reference before
#     it times anything and exits non-zero if the check fails.
#   - 6 timed repeats per GPU row and 3 per CPU row, after one untimed warm-up
#     where the tool has one. The report gives mean, min and max.
#   - CPU rows wait for the one-minute load average to fall under 3.
#
# House style for prose in this file: British English, no em dashes.

set -u -o pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BENCH="$ROOT/bench"
BENCH_SCRATCH="${BENCH_SCRATCH:-$HOME/.cache/volterra-bench}"
OQMIN_DIR="${OQMIN_DIR:-$HOME/open-Qmin}"
OQMIN_CUDA_BIN="${OQMIN_CUDA_BIN:-$OQMIN_DIR/build-cuda/openQmin}"
OQMIN_CPU_DIR="$BENCH_SCRATCH/oqmin-cpu"
OQMIN_CPU_BIN="$OQMIN_CPU_DIR/openQmin"
LUDWIG_EXE="${LUDWIG_EXE:-$HOME/ludwig/src/Ludwig.exe}"
WS_TARGET="${CARGO_TARGET_DIR:-$ROOT/target}"
CUDA_TARGET="${CUDA_TARGET_DIR:-$ROOT/volterra-cuda/target}"
VENV="$BENCH_SCRATCH/venv"
WHEELS="$BENCH_SCRATCH/wheels"

SECTIONS=(machine build matched throughput kernels scaling memory convergence braid ludwig active)

QUICK=0
RENDER=1
RESULTS=""
SELECTED=()
while [ $# -gt 0 ]; do
  case "$1" in
    --quick) QUICK=1 ;;
    --section) shift; SELECTED+=("$1") ;;
    --results) shift; RESULTS="$1" ;;
    --no-render) RENDER=0 ;;
    --list) printf '%s\n' "${SECTIONS[@]}"; exit 0 ;;
    -h|--help) sed -n '2,45p' "$0"; exit 0 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
  shift
done
[ ${#SELECTED[@]} -eq 0 ] && SELECTED=("${SECTIONS[@]}")

if [ "$QUICK" = 1 ]; then
  RESULTS="${RESULTS:-$BENCH_SCRATCH/quick}"
  R_GPU=1; R_CPU=1
  N_MAIN=24; N_CONV=20
  THROUGHPUT_NS="20:20,30:20"
  SCALING_STEPS=3; SCALING_THREADS="1 4"
  export BENCH_ALLOW_BUSY_GPU="${BENCH_ALLOW_BUSY_GPU:-1}"
  export BENCH_N=24 BENCH_REPEATS=1 BENCH_NS="20:20,30:20"
  EULER_MAX=2000
else
  RESULTS="${RESULTS:-$BENCH/results}"
  R_GPU=6; R_CPU=3
  N_MAIN=100; N_CONV=50
  THROUGHPUT_NS="20:1000,30:1000,50:500,75:200,100:100,150:40,200:20"
  SCALING_STEPS=50; SCALING_THREADS="1 2 4 8 16 32"
  export BENCH_ALLOW_BUSY_GPU="${BENCH_ALLOW_BUSY_GPU:-0}"
  export BENCH_N=100 BENCH_REPEATS=6 BENCH_NS="$THROUGHPUT_NS"
  EULER_MAX=20000
fi
RAW="$RESULTS/raw"
mkdir -p "$RAW" "$BENCH_SCRATCH/tmp"
# Scratch space for tools that write to temp_dir(). /tmp is tmpfs here.
export TMPDIR="$BENCH_SCRATCH/tmp"

# open-Qmin FIRE constants, as tuned by the sweep recorded in BENCHMARKS.md.
OQ_TUNED=(--fireDeltaTInc 2.0 --fireAlphaDec 0.99 --fireNMin 0)
OQ_DEFAULT=()
OQ_COMMON=(-g 0 -z 0 -f 1e-3 -i 2000 -v)

log() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }
FAILED=()

section_start() { SEC="$1"; SEC_T0=$(date +%s); : > "$RAW/$SEC.log"; log "section $SEC: start"; }
section_end() {
  local dt=$(( $(date +%s) - SEC_T0 ))
  echo "$SEC $dt" >> "$RESULTS/elapsed.txt"
  log "section $SEC: done in ${dt}s"
}
mark() { echo "@@ $*" >> "$RAW/$SEC.log"; }
# run_logged LABEL... -- CMD...: append a marker line, then the command output.
run_logged() {
  local label=()
  while [ "$1" != "--" ]; do label+=("$1"); shift; done
  shift
  mark "${label[@]}"
  "$@" >> "$RAW/$SEC.log" 2>&1 < /dev/null
  local rc=$?
  [ $rc -ne 0 ] && { mark "exit_code=$rc"; log "  nonzero exit $rc: ${label[*]}"; }
  return $rc
}

# GPU must be free before every timing. The first busy row retries for two
# minutes. Later rows check once, so a GPU held for the whole run costs a few
# seconds a row and not two minutes a row.
GPU_GAVE_UP=0
gpu_wait() {
  [ "${BENCH_ALLOW_BUSY_GPU:-0}" = 1 ] && { mark "gpu_check=skipped_allow_busy"; return 0; }
  local try out tries=6
  [ "$GPU_GAVE_UP" = 1 ] && tries=1
  for try in $(seq 1 $tries); do
    out="$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>&1)"
    if [ -z "$out" ]; then mark "gpu_check=free"; return 0; fi
    log "  GPU busy (try $try): $out"
    [ "$try" -lt "$tries" ] && sleep 20
  done
  GPU_GAVE_UP=1
  mark "gpu_check=busy skipped_row=1 apps=$(echo "$out" | tr '\n' ';')"
  return 1
}

# CPU rows wait for an idle machine (one-minute load under 3, six checks).
load_wait() {
  [ "$QUICK" = 1 ] && return 0
  local ok=0 waited=0 l
  while [ $ok -lt 6 ] && [ $waited -lt 300 ]; do
    l=$(cut -d' ' -f1 /proc/loadavg)
    if awk -v l="$l" 'BEGIN{exit !(l<3.0)}'; then ok=$((ok+1)); else ok=0; fi
    sleep 5; waited=$((waited+5))
  done
  mark "load1=$(cut -d' ' -f1 /proc/loadavg) load_ok=$([ $ok -ge 6 ] && echo 1 || echo 0)"
}

TIME_BIN=/usr/bin/time
wtime() { "$TIME_BIN" -f 'TIME wall=%e rss_kb=%M' "$@"; }

ws_bin() { echo "$WS_TARGET/release/examples/$1"; }
CUDA_BIN() { echo "$CUDA_TARGET/release/volterra-cuda"; }

# ---------------------------------------------------------------------------

sec_machine() {
  python3 "$BENCH/report.py" machine --out "$RESULTS" --root "$ROOT" --oqmin "$OQMIN_DIR" \
    --oqmin-cuda-bin "$OQMIN_CUDA_BIN" --ludwig "$LUDWIG_EXE" >> "$RAW/machine.log" 2>&1
  cat "$RESULTS/machine.txt"
}

sec_build() {
  local cc arch
  cc="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.')"
  arch="sm_${cc}"
  mark "build volterra workspace examples"
  (cd "$ROOT" && CARGO_TARGET_DIR="$WS_TARGET" cargo build --release \
     -p volterra-fd --example bench_cpu -p volterra-braid --example bench_braid) \
     >> "$BENCH_SCRATCH/build.log" 2>&1 || { FAILED+=("build:workspace"); return; }
  mark "build volterra-cuda for $arch"
  (cd "$ROOT/volterra-cuda" && CARGO_TARGET_DIR="$CUDA_TARGET" cargo oxide build --arch "$arch") \
     >> "$BENCH_SCRATCH/build.log" 2>&1 || FAILED+=("build:volterra-cuda")
  if [ ! -x "$OQMIN_CPU_BIN" ]; then
    mark "build open-Qmin CPU-only in $OQMIN_CPU_DIR"
    (cmake -S "$OQMIN_DIR" -B "$OQMIN_CPU_DIR" -DCMAKE_BUILD_TYPE=Release -DDISABLE_CUDA=ON \
       && cmake --build "$OQMIN_CPU_DIR" -j"$(nproc)") >> "$BENCH_SCRATCH/build.log" 2>&1 \
       || FAILED+=("build:oqmin-cpu")
  fi
  mark "build volterra Python wheel"
  if [ ! -x "$VENV/bin/python" ]; then uv venv "$VENV" >> "$BENCH_SCRATCH/build.log" 2>&1; fi
  rm -rf "$WHEELS"; mkdir -p "$WHEELS"
  (cd "$ROOT" && CARGO_TARGET_DIR="$WS_TARGET" uvx maturin build --release \
     -i "$VENV/bin/python" -o "$WHEELS") >> "$BENCH_SCRATCH/build.log" 2>&1 \
     && uv pip install --python "$VENV/bin/python" numpy "$WHEELS"/*.whl >> "$BENCH_SCRATCH/build.log" 2>&1 \
     || FAILED+=("build:wheel")
  # Build is not a measurement: its log is for debugging only.
}

# One open-Qmin run: CODE DEVICE PRESET N REPS EXTRA_ARGS... (device gpu|cpu)
oq_rows() {
  local device="$1" preset="$2" n="$3" reps="$4"; shift 4
  local bin consts rep gflag
  if [ "$device" = gpu ]; then bin="$OQMIN_CUDA_BIN"; gflag=0; else bin="$OQMIN_CPU_BIN"; gflag=-1; fi
  if [ "$preset" = tuned ]; then consts=("${OQ_TUNED[@]}"); else consts=("${OQ_DEFAULT[@]}"); fi
  for rep in $(seq 0 $((reps - 1))); do
    if [ "$device" = gpu ]; then gpu_wait || continue; fi
    run_logged run code=openqmin device=$device preset=$preset n=$n rep=$rep "$@" -- \
      wtime "$bin" -l "$n" -g $gflag -z 0 -f "${TARGET:-1e-3}" -i "${MAXIT:-2000}" -v "${consts[@]}"
  done
}

mpi_works() {
  [ -n "${MPI_OK:-}" ] && return "$MPI_OK"
  timeout 25 mpirun -np 2 "$OQMIN_CPU_BIN" -l 8 -g -1 -z 0 -f 1e-3 -i 2000 -v > "$RAW/mpi_probe.log" 2>&1 < /dev/null
  MPI_OK=$?
  [ $MPI_OK -ne 0 ] && log "  mpirun probe failed (see raw/mpi_probe.log); skipping MPI rows"
  mark "mpi_probe_rc=$MPI_OK"
  return $MPI_OK
}

sec_matched() {
  local bin; bin="$(CUDA_BIN)"
  # volterra GPU: validation first (inside the phases), then 6 timed repeats.
  gpu_wait && run_logged run code=volterra device=gpu phase=matched -- wtime "$bin" matched
  gpu_wait && run_logged run code=volterra device=gpu phase=bookkeeping -- wtime "$bin" bookkeeping
  # open-Qmin GPU and CPU, 1 rank, both FIRE settings.
  oq_rows gpu defaults "$N_MAIN" "$R_GPU"
  oq_rows gpu tuned "$N_MAIN" "$R_GPU"
  load_wait
  oq_rows cpu defaults "$N_MAIN" "$R_CPU"
  oq_rows cpu tuned "$N_MAIN" "$R_CPU"
  # open-Qmin CPU over MPI: the same global grid, per-rank box scaled down.
  if mpi_works; then
    local spec ranks lx ly lz rep
    for spec in "2 50 100 100" "4 50 50 100" "8 50 50 50" "16 25 50 50"; do
      read -r ranks lx ly lz <<< "$spec"
      [ "$QUICK" = 1 ] && { lx=$((lx/5)); ly=$((ly/5)); lz=$((lz/5)); [ "$ranks" -gt 4 ] && continue; }
      for rep in $(seq 0 $((R_CPU - 1))); do
        run_logged run code=openqmin device=cpu preset=tuned n=$N_MAIN ranks=$ranks rep=$rep -- \
          wtime mpirun -np "$ranks" "$OQMIN_CPU_BIN" --Lx "$lx" --Ly "$ly" --Lz "$lz" -g -1 -z 0 \
            -f 1e-3 -i 2000 -v "${OQ_TUNED[@]}"
      done
    done
  fi
  # volterra CPU, tuned and defaults.
  local b; b="$(ws_bin bench_cpu)"
  load_wait
  local t
  for t in 1 16 32; do
    RAYON_NUM_THREADS=$t run_logged run code=volterra device=cpu preset=tuned n=$N_MAIN threads=$t -- \
      "$b" fire-target "$N_MAIN" tuned "$R_CPU"
  done
  RAYON_NUM_THREADS=16 run_logged run code=volterra device=cpu preset=defaults n=$N_MAIN threads=16 -- \
    "$b" fire-target "$N_MAIN" defaults "$R_CPU"
  RAYON_NUM_THREADS=1 run_logged run code=volterra device=cpu preset=defaults n=$N_MAIN threads=1 -- \
    "$b" fire-target "$N_MAIN" defaults "$R_CPU"
}

sec_throughput() {
  local bin pair n steps b; bin="$(CUDA_BIN)"; b="$(ws_bin bench_cpu)"
  gpu_wait && run_logged run code=volterra device=gpu phase=throughput -- wtime "$bin" throughput
  load_wait
  for pair in ${THROUGHPUT_NS//,/ }; do
    n="${pair%%:*}"; steps="${pair##*:}"
    run_logged run code=volterra device=cpu kind=euler n=$n steps=$steps -- \
      "$b" euler-steps "$n" "$steps" "$R_CPU"
    run_logged run code=volterra device=cpu kind=fire n=$n steps=$steps -- \
      "$b" fire-steps "$n" "$steps" tuned "$R_CPU"
    TARGET=0 MAXIT=$steps oq_rows gpu tuned "$n" "$R_GPU" n_steps=$steps
    TARGET=0 MAXIT=$steps oq_rows cpu tuned "$n" "$R_CPU" n_steps=$steps
  done
  run_logged run code=volterra device=cpu kind=runner n=$N_MAIN steps=10 -- \
    "$b" runner-steps "$N_MAIN" 10 "$R_CPU"
}

sec_kernels() {
  local bin; bin="$(CUDA_BIN)"
  gpu_wait && run_logged run code=volterra device=gpu phase=roofline -- wtime "$bin" roofline
  gpu_wait && run_logged run code=volterra device=gpu phase=kernels -- wtime "$bin" kernels
  # Startup samples: every invocation prints its own context + module load time.
  local i
  for i in 1 2 3; do
    gpu_wait && run_logged run code=volterra device=gpu phase=roofline_startup rep=$i -- wtime "$bin" roofline
  done
}

sec_scaling() {
  local b t; b="$(ws_bin bench_cpu)"
  load_wait
  for t in $SCALING_THREADS; do
    RAYON_NUM_THREADS=$t run_logged run code=volterra device=cpu kind=euler n=$N_MAIN threads=$t steps=$SCALING_STEPS -- \
      "$b" euler-steps "$N_MAIN" "$SCALING_STEPS" "$R_CPU"
    RAYON_NUM_THREADS=$t run_logged run code=volterra device=cpu kind=fire n=$N_MAIN threads=$t -- \
      "$b" fire-target "$N_MAIN" tuned "$R_CPU"
  done
}

sec_memory() {
  local b bin rep; b="$(ws_bin bench_cpu)"; bin="$(CUDA_BIN)"
  load_wait
  for rep in $(seq 0 $((R_CPU - 1))); do
    run_logged run code=volterra device=cpu what=memory n=$N_MAIN rep=$rep -- \
      wtime "$b" fire-target "$N_MAIN" tuned 1
    oq_rows cpu tuned "$N_MAIN" 1 what=memory
  done
  oq_rows gpu tuned "$N_MAIN" "$R_CPU" what=memory
  for rep in $(seq 0 $((R_CPU - 1))); do
    gpu_wait && BENCH_NS="$N_MAIN:20" BENCH_REPEATS=1 run_logged run code=volterra device=gpu what=memory n=$N_MAIN rep=$rep -- \
      wtime "$bin" throughput
  done
}

sec_convergence() {
  local b; b="$(ws_bin bench_cpu)"
  load_wait
  local target
  for target in 1e-3 1e-4; do
    TARGET=$target oq_rows cpu defaults "$N_CONV" "$R_CPU" target=$target
    TARGET=$target oq_rows gpu defaults "$N_CONV" "$R_GPU" target=$target
    run_logged run code=volterra device=cpu preset=defaults n=$N_CONV target=$target -- \
      "$b" fire-target "$N_CONV" defaults "$R_CPU" "$target"
    run_logged run code=volterra device=cpu preset=tuned n=$N_CONV target=$target -- \
      "$b" fire-target "$N_CONV" tuned "$R_CPU" "$target"
  done
  run_logged run code=volterra device=cpu kind=euler n=$N_CONV target=1e-3 -- \
    "$b" euler-target "$N_CONV" "$EULER_MAX" 1
}

sec_braid() {
  local b rep; b="$(ws_bin bench_braid)"
  for rep in $(seq 0 $((R_CPU - 1))); do
    run_logged run code=volterra kind=braid_native rep=$rep -- "$b"
    if [ -x "$VENV/bin/python" ]; then
      (cd "$ROOT/volterra-braid/oracle" && run_logged run code=volterra kind=braid_python rep=$rep -- \
        "$VENV/bin/python" bench_braid.py)
    fi
  done
}

sec_ludwig() {
  if [ ! -x "$LUDWIG_EXE" ]; then mark "ludwig_missing=1"; log "  Ludwig.exe not found, skipping"; return; fi
  bash "$BENCH/ludwig.sh" "$LUDWIG_EXE" "$N_MAIN" "$R_CPU" "$BENCH_SCRATCH/ludwig" "$QUICK" \
    >> "$RAW/ludwig.log" 2>&1 || FAILED+=("ludwig")
}

# Active nematics against Ludwig and Dedalus (bench/active). Builds its own
# driver example and a Python environment with Dedalus in $BENCH_SCRATCH, runs
# every code single-rank (Ludwig and volterra with ACTIVE_THREADS threads).
# Writes csv/active_*.csv directly; the raw log is raw/active.log.
sec_active() {
  local exe py q=()
  exe="$WS_TARGET/release/examples/active_compare"
  py="$BENCH_SCRATCH/dedalus-venv/bin/python"
  (cd "$ROOT" && CARGO_TARGET_DIR="$WS_TARGET" cargo build --release -p volterra-fd --example active_compare) \
     >> "$BENCH_SCRATCH/build.log" 2>&1 || { FAILED+=("build:active"); return 1; }
  bash "$BENCH/active/setup_dedalus.sh" "$BENCH_SCRATCH/dedalus-venv" >> "$BENCH_SCRATCH/build.log" 2>&1 \
     || { mark "dedalus_setup_failed=1"; log "  Dedalus environment failed; see build.log"; return 1; }
  if [ ! -x "$LUDWIG_EXE" ]; then mark "ludwig_missing=1"; log "  Ludwig.exe not found, skipping"; return 1; fi
  [ "$QUICK" = 1 ] && q=(--quick)
  ACTIVE_THREADS="${ACTIVE_THREADS:-8}" "$py" -I "$BENCH/active/run_active.py" --results "$RESULTS" \
    --scratch "$BENCH_SCRATCH/active" --volterra "$exe" --ludwig "$LUDWIG_EXE" \
    --dedalus-python "$py" "${q[@]}" >> "$RAW/active.log" 2>&1
}

# ---------------------------------------------------------------------------

: > "$RESULTS/elapsed.txt"
T_ALL=$(date +%s)
for s in "${SELECTED[@]}"; do
  case " ${SECTIONS[*]} " in *" $s "*) ;; *) echo "unknown section $s" >&2; exit 2 ;; esac
  section_start "$s"
  "sec_$s" || FAILED+=("$s")
  section_end
done
echo "total $(( $(date +%s) - T_ALL ))" >> "$RESULTS/elapsed.txt"

if [ "$RENDER" = 1 ]; then
  # The full run regenerates BENCHMARKS.md. Other runs write beside their results.
  OUT_MD="$RESULTS/BENCHMARKS.generated.md"
  [ "$RESULTS" = "$BENCH/results" ] && OUT_MD="$ROOT/BENCHMARKS.md"
  python3 "$BENCH/report.py" collect --results "$RESULTS" || FAILED+=("report")
  if [ -f "$RESULTS/machine.json" ]; then
    python3 "$BENCH/report.py" render --results "$RESULTS" --template "$BENCH/BENCHMARKS.template.md" \
      --out "$OUT_MD" || FAILED+=("report")
  else
    log "no machine.json in $RESULTS (the machine section did not run); skipping the document"
  fi
fi

log "total $(( $(date +%s) - T_ALL ))s"
if [ ${#FAILED[@]} -gt 0 ]; then log "failed: ${FAILED[*]}"; echo "failed ${FAILED[*]}" >> "$RESULTS/elapsed.txt"; fi
echo "BENCH_COMPLETE" >> "$RESULTS/elapsed.txt"
[ ${#FAILED[@]} -eq 0 ]
