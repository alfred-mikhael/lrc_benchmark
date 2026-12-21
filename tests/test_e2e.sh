#!/usr/bin/env bash
set -euo pipefail

e2e=build/benchmarks/e2e
common=(--extent-size 4096 --threads 1 --seed 42 --repetitions 10)

check_strategy() {
    local code=$1 strategy=$2 output
    shift 2
    output=$("$e2e" "${common[@]}" --code "$code" "$@")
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

output=$("$e2e" "${common[@]}" --strategy direct --wall-clock --disk-read med \
    --machine-speed 2 --rack-speed 3 --background-min 0.1 --background-max 0.6)
grep -F 'strategy=direct, disk=med' <<< "$output"
grep -F 'machine=2 kb/us, rack=3 kb/us, background=uniform[0.1, 0.6]' <<< "$output"
grep -q 'Wall-clock success' <<< "$output"

reject() {
    if "$e2e" "${common[@]}" "$@" >/dev/null 2>&1; then
        echo "Unexpectedly accepted $*" >&2
        exit 1
    fi
}

reject --code rs --strategy local
reject --strategy direct --extra-reads 1
reject --code unknown
reject --strategy unknown
reject --disk-read unknown
reject --background-min 0.7 --background-max 0.5
reject --background-max 1
reject --node-failure 0 --rack-failure 0
for flag in --machine-speed --rack-speed; do
    reject "$flag" 0
    reject "$flag" nan
done
for flag in --node-failure --rack-failure --background-min --background-max; do
    reject "$flag" -1
    reject "$flag" 1.1
done
