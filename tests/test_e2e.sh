#!/usr/bin/env bash
set -euo pipefail

e2e=build/benchmarks/e2e
common=(--extent-size 4096 --threads 1 --seed 42 --repetitions 10)

check_strategy() {
    local code=$1 strategy=$2 output
    shift 2
    output=$("$e2e" "${common[@]}" --node-failures 1 --code "$code" "$@")
    grep -F "($code), strategy=$strategy" <<< "$output"
    grep -E 'measured=10, successes=[1-9]' <<< "$output"
    if grep -q 'Wall-clock' <<< "$output"; then
        echo "Unexpected wall-clock report" >&2
        exit 1
    fi
}

check_strategy rs rack-aggregation
check_strategy replica direct --parity 3
check_strategy azure local
check_strategy cauchy hedged --strategy hedged --extra-reads 2

output=$("$e2e" "${common[@]}")
grep -F 'Attempts=10, skipped=0, measured=10, successes=10, failures=0' <<< "$output"
grep -Fx 'Run: repetitions=10, threads=1, seed=42' <<< "$output"
grep -Fx 'Network: racks=4, machines=16, machine=1 kb/us, rack=2 kb/us, background=uniform[0, 0.5]' <<< "$output"
grep -Fx 'Storage: 12 data + 4 parity, extents=1, bytes/extent=4096, disk=off' <<< "$output"
grep -q 'Cross-rack success traffic: n=10, mean=0 KiB' <<< "$output"

output=$("$e2e" "${common[@]}" --node-failures 1 --rack-failure-probability 1 --failure-metrics)
grep -F 'measured=10, successes=0, failures=10' <<< "$output"
grep -q 'Simulated failure latency: n=10' <<< "$output"
grep -q 'Cross-rack failure traffic: n=10' <<< "$output"

output=$("$e2e" "${common[@]}" --node-failure-probability 0.125 --strategy direct --wall-clock --disk-read med \
    --machine-speed 2 --rack-speed 3 --background-min 0.1 --background-max 0.6)
grep -F 'strategy=direct' <<< "$output"
grep -F 'disk=med, node failure probability=0.125' <<< "$output"
grep -F 'machine=2 kb/us, rack=3 kb/us, background=uniform[0.1, 0.6]' <<< "$output"
grep -q 'Wall-clock success' <<< "$output"

reject() {
    if "$e2e" "${common[@]}" "$@" >/dev/null 2>&1; then
        echo "Unexpectedly accepted $*" >&2
        exit 1
    fi
}

reject --node-failures 1 --code rs --strategy local
reject --node-failures 1 --strategy direct --extra-reads 1
reject --node-failures 1 --code unknown
reject --node-failures 1 --strategy unknown
reject --node-failures 1 --disk-read unknown
reject --node-failures 1 --background-min 0.7 --background-max 0.5
reject --node-failures 1 --background-max 1
reject --node-failures -1
reject --rack-failures 1.5
reject --node-failures 17
reject --rack-failures 5
for flag in --machine-speed --rack-speed; do
    reject --node-failures 1 "$flag" 0
    reject --node-failures 1 "$flag" nan
done
for flag in --background-min --background-max; do
    reject --node-failures 1 "$flag" -1
    reject --node-failures 1 "$flag" 1.1
done
for flag in --node-failure-probability --rack-failure-probability; do
    reject "$flag" -1
    reject "$flag" 1.1
done
