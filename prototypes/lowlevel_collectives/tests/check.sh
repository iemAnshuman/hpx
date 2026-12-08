#!/usr/bin/env bash
#  Copyright (c) 2026 Anshuman Agrawal
#
#  SPDX-License-Identifier: BSL-1.0
#  Distributed under the Boost Software License, Version 1.0. (See accompanying
#  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

# Runs the self-test and the per-row result check on one machine, with
# LOWLEVEL_SHM_GROUP splitting the localities into simulated nodes.
#
#   tests/check.sh <build-dir>

set -euo pipefail

build=${1:?usage: check.sh <build-dir>}
out=$(mktemp -d)
algos=base_flat,base_hier,proto_rd2,shmp_rd2,shmp_r4,shmp_binomial
failed=0

check() {
    local name=$1 localities=$2 group=$3
    shift 3
    local csv=$out/$name.csv log=$out/$name.log
    if ! LOWLEVEL_SHM_GROUP=$group timeout 300 mpirun --oversubscribe \
        -n "$localities" "$build/lowlevel_bench" \
        --hpx:threads=1 --hpx:ini=hpx.parcel.mpi.enable=1 \
        --hpx:ini=hpx.parcel.bootstrap=mpi \
        --hpx:ini=hpx.parcel.mpi.multithreaded=0 \
        --iterations=20 --sizes=8,4096 --algos="$algos" --csv="$csv" \
        "$@" > "$log" 2>&1; then
        echo "FAIL $name: exit code, see $log"
        failed=1
        return
    fi
    if ! grep -q '^selftest.*: OK$' "$log"; then
        echo "FAIL $name: selftest, see $log"
        failed=1
        return
    fi
    local bad
    bad=$(awk -F, 'NR > 1 && $15 != "OK"' "$csv" | wc -l)
    local rows
    rows=$(($(wc -l < "$csv") - 1))
    if [ "$bad" -ne 0 ] || [ "$rows" -eq 0 ]; then
        echo "FAIL $name: $bad of $rows rows not OK, see $csv"
        failed=1
        return
    fi
    echo "ok   $name ($rows rows)"
}

check one_node      4 4 --wait=progress
check two_nodes     8 4 --wait=progress
check uneven_nodes  5 2 --wait=progress --root=1
check inflight      8 4 --wait=progress --inflight=4
check suspend_wait  4 2 --wait=suspend
check common_timing 4 2 --wait=progress --timing=common

echo "logs in $out"
exit $failed
