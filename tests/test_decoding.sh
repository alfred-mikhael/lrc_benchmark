#!/usr/bin/env bash
set -euo pipefail

decoding=build/benchmarks/decoding
common=(--data 4 --parity 3 --extent-size 4096 --seed 42 --threads 1)

check_decoding() {
    local output
    output=$("$decoding" "${common[@]}" "$@" --repetitions 3)
    grep -F 'Attempts=3, skipped=0, measured=3, successes=3, failures=0' <<< "$output"

    output=$("$decoding" "${common[@]}" "$@" --node-failure-probability 0.4 --repetitions 32)
    grep -E 'measured=32, successes=[1-9][0-9]*, failures=[1-9][0-9]*' <<< "$output"

    output=$("$decoding" "${common[@]}" "$@" --rack-failure-probability 1 --repetitions 2)
    grep -F 'measured=2, successes=0, failures=2' <<< "$output"

    output=$("$decoding" "${common[@]}" "$@" --node-failures 1 --repetitions 3)
    grep -F 'measured=3, successes=3, failures=0' <<< "$output"

    output=$("$decoding" "${common[@]}" "$@" --rack-failures 1 --node-failures 1 --repetitions 3)
    grep -F 'measured=3, successes=0, failures=3' <<< "$output"
}

check_decoding
check_decoding --cauchy
