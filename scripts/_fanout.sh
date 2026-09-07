# Round-robin a list of jobs over (GPU x slot) lanes. Sourced, not run.
#
# WHY SLOTS AND NOT JUST GPUS. These jobs do not saturate an A6000: the encoder
# is 5.6M parameters at 128px and the measured utilisation is 59-75%, with 2.9 GB
# of 48 GB used. The idle fraction is host-side -- indexing the in-RAM uint8 pool,
# the resize, the Python loop -- so a second process on the same device fills the
# gaps rather than competing for them. SLOTS=2 is the default for that reason;
# SLOTS=1 restores one-job-per-GPU if something else is sharing the machine.
#
# The caller defines `run_job <device> <job>` and then calls
#
#   fanout "<gpu list>" <slots> <log prefix> "<job>" "<job>" ...
#
# Each lane gets its own log, and `fanout` returns when every lane is done.
fanout () {
  local gpus_s=$1 slots=$2 prefix=$3
  shift 3
  local jobs=("$@")
  local gpus=($gpus_s)
  # Lanes are (slot x gpu) so consecutive jobs land on DIFFERENT devices: with
  # slot-major order the first two jobs would share one GPU while the other idled.
  local lanes=() s g
  for ((s = 0; s < slots; s++)); do
    for g in "${gpus[@]}"; do lanes+=("$g"); done
  done
  local n=${#lanes[@]} lane
  echo "[$(date +%H:%M:%S)] ${#jobs[@]} job(s) over $n lane(s): ${lanes[*]}"
  for ((lane = 0; lane < n; lane++)); do
    (
      local i=0
      for job in "${jobs[@]}"; do
        if ((i % n == lane)); then
          echo "[$(date +%H:%M:%S)] lane $lane cuda:${lanes[$lane]} <- $job"
          run_job "cuda:${lanes[$lane]}" $job || echo "FAILED: $job"
        fi
        i=$((i + 1))
      done
    ) > "${prefix}_lane${lane}.log" 2>&1 &
  done
  wait
}
