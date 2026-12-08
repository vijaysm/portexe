#!/bin/bash
# Multi GPU binding and GPU aware MPI check for portex on Perlmutter
# (2 GPU nodes, 4 x A100 each, cray-mpich over Slingshot).
#
#   sbatch [-A <account>] scripts/perlmutter/portex_gpu_check.sbatch
#   cat $SCRATCH_DIR/summary.txt           (printed at the end of the job log)
#
# Optional environment (pass with sbatch --export=ALL,...):
#   PORTEX_SRC   clone to use      (default $PSCRATCH/portexe, cloned if missing)
#   PORTEX_REF   commit or branch  (default origin/main)
#   MOAB_DIR     .../lib/cmake/MOAB of a cray-mpich MOAB (default: searched under
#                $PSCRATCH/fuse/deps/moab-master; without one the MOAB steps are skipped)
#   MESH_DIR     MOAB MeshFiles/unittest (default: searched next to that MOAB)
#   ENV_SCRIPT   environment to source (default ~/bin/e3sm-gnugpu-envs.sh, else modules)
#
# Steps (each logged; summary.txt has one PASS/FAIL line per step):
#   build      CUDA sm_80, nvcc -ccbin=CC, cray-mpich GTL linked explicitly
#   ctest      full suite, host staged halos
#   bind_*     test_halo_mpi binding table: 4 ranks / 1 node with all GPUs
#              visible and with --gpus-per-task=1, 8 ranks / 2 nodes, and 8
#              ranks on 4 GPUs; each must report the expected distinct GPUs
#   aware_*    PORTEX_GPU_AWARE_MPI=1 + MPICH_GPU_SUPPORT_ENABLED=1:
#              test_halo_mpi (1 and 2 nodes), mpi_smoothing direct vs staged
#              (identical rms), moab_mpi_halo staged and direct on 2 nodes
#
# PORTEX_CHECK_LOCAL=1 runs the same steps on a workstation (mpiexec, no
# Slurm, no modules, environment already set up) to test this script.
#
# Status: written and run locally (single GPU); not yet run on Perlmutter.
#SBATCH -J portex-gpu-check
#SBATCH -A e3sm_g
#SBATCH -C gpu
#SBATCH -q debug
#SBATCH -N 2
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH -t 00:30:00
#SBATCH -o portex-gpu-check-%j.out

set +e
LOCAL=${PORTEX_CHECK_LOCAL:-0}
SRC=${PORTEX_SRC:-${PSCRATCH:-$HOME}/portexe}
REF=${PORTEX_REF:-origin/main}
OUT=${SCRATCH_DIR:-${PSCRATCH:-/tmp}/portex-gpu-check-${SLURM_JOB_ID:-local}}
mkdir -p "$OUT"
SUMMARY=$OUT/summary.txt
: > "$SUMMARY"
note() { echo "$*" | tee -a "$SUMMARY"; }
# record <step> <status> [detail]
record() { printf "%-26s %-5s %s\n" "$1" "$2" "$3" | tee -a "$SUMMARY"; }

# ------------------------------------------------------------------ env
if [ "$LOCAL" != 1 ]; then
  if [ -n "${ENV_SCRIPT:-}" ] || [ -f ~/bin/e3sm-gnugpu-envs.sh ]; then
    # shellcheck disable=SC1090
    source "${ENV_SCRIPT:-$HOME/bin/e3sm-gnugpu-envs.sh}" > /dev/null 2>&1
  else
    module load PrgEnv-gnu cudatoolkit craype-accel-nvidia80 cmake > /dev/null 2>&1
  fi
  module load cmake > /dev/null 2>&1
  export CC=cc CXX=CC
  HOSTCXX=CC
else
  HOSTCXX=${CXX:-g++}
fi
{
  echo "== environment"; date; hostname
  [ "$LOCAL" != 1 ] && module list 2>&1
  nvcc --version | tail -2; $HOSTCXX --version | head -1; cmake --version | head -1
  echo "MPICH_DIR=${MPICH_DIR:-} CRAY_MPICH_VERSION=${CRAY_MPICH_VERSION:-}"
  echo "GTL: ${PE_MPICH_GTL_DIR_nvidia80:-} ${PE_MPICH_GTL_LIBS_nvidia80:-}"
  nvidia-smi -L
} > "$OUT/env.log" 2>&1
note "portex GPU check, job ${SLURM_JOB_ID:-local}, $(date), output in $OUT"
note "nodes: ${SLURM_JOB_NODELIST:-$(hostname)}; cray-mpich ${CRAY_MPICH_VERSION:-n/a}; $(nvcc --version | tail -1)"

# --------------------------------------------------------------- source
if [ ! -d "$SRC/.git" ]; then git clone -q https://github.com/vijaysm/portexe "$SRC"; fi
if [ "$LOCAL" != 1 ]; then git -C "$SRC" fetch -q origin && git -C "$SRC" checkout -q --detach "$REF"; fi
note "portex $(git -C "$SRC" log --oneline -1)"

# ----------------------------------------------------------------- MOAB
if [ -z "${MOAB_DIR:-}" ] && [ -d "${PSCRATCH:-/nonexistent}/fuse/deps/moab-master" ]; then
  cfg=$(find "$PSCRATCH/fuse/deps/moab-master" -name MOABConfig.cmake -path '*lib*' 2> /dev/null | head -1)
  [ -n "$cfg" ] && MOAB_DIR=$(dirname "$cfg")
fi
if [ -n "${MOAB_DIR:-}" ] && [ -z "${MESH_DIR:-}" ]; then
  MESH_DIR=$(sed -n 's/^set(MOAB_MESH_DIR "\(.*\)")/\1/p' "$MOAB_DIR/MOABConfig.cmake")
  if [ ! -d "$MESH_DIR" ]; then
    MESH_DIR=$(find "$(dirname "$(dirname "$(dirname "$(dirname "$MOAB_DIR")")")")" -type d -path '*MeshFiles/unittest' 2> /dev/null | head -1)
  fi
fi
WITH_MOAB=OFF
[ -n "${MOAB_DIR:-}" ] && [ -f "$MOAB_DIR/MOABConfig.cmake" ] && WITH_MOAB=ON
note "MOAB: ${MOAB_DIR:-none} (meshes: ${MESH_DIR:-none})"

# ---------------------------------------------------------------- build
B=$OUT/build
link_flags="${PE_MPICH_GTL_DIR_nvidia80:-} ${PE_MPICH_GTL_LIBS_nvidia80:-}"
launcher=(srun)
preflags="-N;1;--gpus-per-node=4;-c;32"
if [ "$LOCAL" = 1 ]; then launcher=(mpiexec); preflags=""; fi
cmake -S "$SRC" -B "$B" -DCMAKE_BUILD_TYPE=Release -DPORTEX_DEVICE=CUDA -DCMAKE_CUDA_ARCHITECTURES=80 \
  -DCMAKE_CXX_COMPILER="$HOSTCXX" -DCMAKE_CUDA_HOST_COMPILER="$HOSTCXX" -DCMAKE_EXE_LINKER_FLAGS="$link_flags" \
  -DPORTEX_ENABLE_MPI=ON -DPORTEX_ENABLE_MOAB=$WITH_MOAB ${MOAB_DIR:+-DMOAB_DIR=$MOAB_DIR} \
  ${MESH_DIR:+-DPORTEX_MOAB_MESH_DIR=$MESH_DIR} \
  -DMPIEXEC_EXECUTABLE="$(command -v "${launcher[0]}")" -DMPIEXEC_NUMPROC_FLAG=-n -DMPIEXEC_PREFLAGS="$preflags" \
  > "$OUT/configure.log" 2>&1 &&
  cmake --build "$B" -j 32 > "$OUT/build.log" 2>&1
rc=$?
if [ $rc -ne 0 ]; then
  record build FAIL "see configure.log / build.log"
  cat "$SUMMARY"
  exit 1
fi
record build PASS "MOAB=$WITH_MOAB"

# Launch helper: run <nodes> <ranks> <extra launcher args...> -- <command...>
run() {
  local nodes=$1 ranks=$2
  shift 2
  local extra=()
  while [ "$1" != "--" ]; do extra+=("$1"); shift; done
  shift
  if [ "$LOCAL" = 1 ]; then
    mpiexec -n "$ranks" "$@"
  else
    srun -N "$nodes" -n "$ranks" -c $((128 * nodes / ranks > 64 ? 64 : 128 * nodes / ranks)) "${extra[@]}" "$@"
  fi
}
NODES=${SLURM_JOB_NUM_NODES:-1}

# ---------------------------------------------------------------- ctest
export MPICH_GPU_SUPPORT_ENABLED=0
unset PORTEX_GPU_AWARE_MPI
(cd "$B" && OMP_NUM_THREADS=4 ctest --output-on-failure -j 4 > "$OUT/ctest.log" 2>&1)
rc=$?
record ctest "$([ $rc -eq 0 ] && echo PASS || echo FAIL)" "$(grep -E 'tests passed' "$OUT/ctest.log")"

# ------------------------------------------------------- binding (gap 1)
# bind_step <name> <nodes> <ranks> <expected distinct GPUs per node> <launcher args...>
bind_step() {
  local name=$1 nodes=$2 ranks=$3 expect=$4
  shift 4
  local log=$OUT/$name.log
  run "$nodes" "$ranks" "$@" -- "$B/tests/test_halo_mpi" > "$log" 2>&1
  local rc=$?
  local got
  got=$(grep -oE 'binding: node .*' "$log" | sed 's/binding: //' | tr '\n' ';')
  local ok=1
  [ $rc -ne 0 ] && ok=0
  grep -q 'binding errors' "$log" && ok=0
  if [ "$LOCAL" != 1 ]; then
    while read -r n; do [ "$n" = "$expect" ] || ok=0; done < <(grep -oE 'on [0-9]+ distinct' "$log" | awk '{print $2}')
    [ "$(grep -c 'distinct GPU' "$log")" -eq "$nodes" ] || ok=0
  fi
  record "$name" "$([ $ok = 1 ] && echo PASS || echo FAIL)" "rc=$rc expect $expect GPU(s)/node: $got"
}
bind_step bind_1n4r_all_visible 1 4 4 --gpus-per-node=4 --gpu-bind=none
bind_step bind_1n4r_per_task 1 4 4 --gpus-per-task=1
bind_step bind_1n8r_oversub 1 8 4 --gpus-per-node=4 --gpu-bind=none
[ "$NODES" -ge 2 ] && bind_step bind_2n8r_all_visible 2 8 4 --gpus-per-node=4 --gpu-bind=none

# ------------------------------------------------------ GPU aware (gap 2)
export MPICH_GPU_SUPPORT_ENABLED=1
aware_halo() {
  local name=$1 nodes=$2 ranks=$3
  local log=$OUT/$name.log
  PORTEX_GPU_AWARE_MPI=1 run "$nodes" "$ranks" --gpus-per-node=4 --gpu-bind=none -- "$B/tests/test_halo_mpi" > "$log" 2>&1
  local rc=$?
  record "$name" "$([ $rc -eq 0 ] && echo PASS || echo FAIL)" \
    "rc=$rc; $(grep -oE 'MPI device buffer support: [a-z]+' "$log" | head -1)"
}
aware_halo aware_halo_1n4r 1 4
[ "$NODES" -ge 2 ] && aware_halo aware_halo_2n8r 2 8

# Same smoothing, staged and direct: rms history must be identical, and the
# direct run must report "direct" transfers.
SN=$NODES
SR=$((4 * NODES))
run "$SN" "$SR" --gpus-per-node=4 --gpu-bind=none -- "$B/examples/mpi_smoothing" 512 384 40 "$OUT/sm_staged" \
  > "$OUT/smooth_staged.log" 2>&1
r1=$?
PORTEX_GPU_AWARE_MPI=1 run "$SN" "$SR" --gpus-per-node=4 --gpu-bind=none -- "$B/examples/mpi_smoothing" 512 384 40 \
  "$OUT/sm_direct" > "$OUT/smooth_direct.log" 2>&1
r2=$?
same=$(diff <(grep rms "$OUT/smooth_staged.log") <(grep rms "$OUT/smooth_direct.log") > /dev/null && echo yes || echo no)
direct=$(grep -c '(direct)' "$OUT/smooth_direct.log")
ok=$([ $r1 -eq 0 ] && [ $r2 -eq 0 ] && [ "$same" = yes ] && [ "$direct" -ge 1 ] && echo PASS || echo FAIL)
record aware_smoothing_${SN}n${SR}r "$ok" "rc=$r1/$r2 identical rms: $same; direct: $direct; $(grep -h 'per iteration' "$OUT"/smooth_*.log | tr '\n' ' ')"

if [ "$WITH_MOAB" = ON ] && [ -d "${MESH_DIR:-/nonexistent}" ]; then
  for f in mpas_p8.h5m 64bricks_512hex_256part.h5m 64bricks_12ktet.h5m; do
    [ -f "$MESH_DIR/$f" ] || continue
    for mode in staged direct; do
      log=$OUT/moab_${mode}_${f%.h5m}.log
      if [ $mode = direct ]; then export PORTEX_GPU_AWARE_MPI=1; else unset PORTEX_GPU_AWARE_MPI; fi
      run "$SN" "$SR" --gpus-per-node=4 --gpu-bind=none -- "$B/examples/moab_mpi_halo" "$MESH_DIR/$f" 20 > "$log" 2>&1
      rc=$?
      res=$(grep -E '^(PASS|FAIL)$' "$log")
      record "moab_${mode}_${f%.h5m}" "$([ $rc -eq 0 ] && [ "$res" = PASS ] && echo PASS || echo FAIL)" \
        "rc=$rc $(grep -oE 'serial\| = [0-9.e+-]+' "$log") $(grep -oE '(host staged|GPU aware) halo' "$log")"
    done
  done
  unset PORTEX_GPU_AWARE_MPI
else
  record moab_mpi_halo SKIP "no MOAB_DIR / MESH_DIR"
fi

note "== done $(date)"
echo
cat "$SUMMARY"
