#!/usr/bin/env bash
#  Copyright (c) 2026 Anshuman Agrawal
#
#  SPDX-License-Identifier: BSL-1.0
#  Distributed under the Boost Software License, Version 1.0. (See accompanying
#  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

# Benchmarks all 10 collectives on Rostam (100% HPX-only + MPI reference floor):
#   base_flat, base_hier (async fixed), proto_rd2, shmp_rd2, shmp_r4, shmp_binomial
#   vs mpi_floor (MPI_THREAD_SINGLE).
#
#   sbatch -p buran -N <nodes> --ntasks-per-node=16 rostam/all10.sbatch
#
#SBATCH --job-name=hpx-all10-coll
#SBATCH --cpus-per-task=2
#SBATCH --exclusive
#SBATCH --time=01:30:00
#SBATCH --output=hpx-all10-coll-%j.log

src=${SRC:-$SLURM_SUBMIT_DIR}
build=${BUILD:-$src/build}
results=${RESULTS:-$src/results-rostam-all10}
sizes=${SIZES:-8,4096}
repeats=${REPEATS:-3}
limit=${LIMIT:-300}

module purge
module load cmake
module load gcc/14
module load boost/1.85.0-release
module load hwloc
module load openmpi

# Use UCX-mt if installed (for clean MPI_THREAD_MULTIPLE comparisons).
if [ -d /work/aagrawal/ucx-mt/install/lib ]; then
    export LD_LIBRARY_PATH="/work/aagrawal/ucx-mt/install/lib:${LD_LIBRARY_PATH:-}"
fi

export SRUN_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK
export SLURM_CPU_BIND=cores
export SLURM_MPI_TYPE=pmix

localities=$SLURM_NTASKS
mkdir -p "$results"
echo "nodes=$SLURM_JOB_NUM_NODES localities=$localities nodelist=$SLURM_JOB_NODELIST"

ops="all_reduce,reduce,broadcast,all_gather,gather,scatter,all_to_all,inclusive_scan,exclusive_scan,barrier"
algos=${ALGOS:-base_flat,base_hier,proto_rd2,shmp_rd2,shmp_r4,shmp_binomial}
inflight_algos=${INFLIGHT_ALGOS:-base_hier,proto_rd2,shmp_rd2}
selftest="--no-selftest"
[ "$localities" -le 32 ] && selftest=""

run() {
    local csv=$1
    shift
    timeout "$limit" srun -n "$localities" "$build/lowlevel_bench" \
        --hpx:localities="$localities" --hpx:threads=1 \
        --hpx:ini=hpx.parcel.mpi.priority=1000 \
        --hpx:ini=hpx.parcel.mpi.enable=1 \
        --hpx:ini=hpx.parcel.bootstrap=mpi \
        --csv="$csv" --timing=local --iterations=300 $selftest \
        --ops="$ops" --sizes="$sizes" "$@" 2>&1 |
        grep -E "^parcelport|^selftest|^result check|rror|what" | head -10
    echo "rc=${PIPESTATUS[0]} $(basename "$csv") $*"
}

serial="--hpx:ini=hpx.parcel.mpi.multithreaded=0"

for r in $(seq "$repeats"); do
    tag="loc${localities}_r${r}"
    rm -f "$results"/*_"$tag".csv*

    MPI_FLOOR_THREAD=single timeout "$limit" srun -n "$localities" \
        "$build/mpi_floor" "$sizes" "$ops" \
        > "$results/mpi_single_${tag}.csv"
    echo "rc=$? mpi_floor single r${r}"

    # HPX default (MPI_THREAD_MULTIPLE, suspend wait)
    run "$results/default_${tag}.csv" --algos="$algos"

    # HPX progress wait + serialized MPI (fastest HPX-only parcel polling mode)
    run "$results/serialized_progress_${tag}.csv" $serial --wait=progress --algos="$algos"

    # In-flight concurrency check (inflight=16, proving async overlap across all 10 ops)
    run "$results/inflight16_${tag}.csv" $serial --wait=progress --inflight=16 \
        --algos="$inflight_algos"
done

echo "DONE"
