#!/usr/bin/env bash
# usage: run_k08procar.sh GPU DIR ; fixed-ion SCF of a k08 four state with LORBIT=11 (PROCAR)
R=$WORK/spinel/leverage
W=$WORK/spinel/k08_procar
source $R/env_gpu.sh
export CUDA_VISIBLE_DEVICES=$1; d=$2
cd "$W/$d" || exit 1
echo "$(date -u +%FT%TZ) start $d gpu=$1" >> $W/RUNLOG
nice -n 10 "$MPI_ROOT/bin/mpirun" -np 1 --bind-to none "$VASP_GPU" > vasp.log 2>&1 < /dev/null
rc=$?
if grep -q "General timing" OUTCAR; then touch DONE; else touch FAILED; fi
rm -f WAVECAR CHG CHGCAR
echo "$(date -u +%FT%TZ) end $d gpu=$1 exit=$rc" >> $W/RUNLOG
