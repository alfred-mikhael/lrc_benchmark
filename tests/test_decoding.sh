#!/usr/bin/env bash
set -euo pipefail

decoding=build/benchmarks/decoding
common=(--data 4 --parity 3 --extent-size 4096 --seed 42 --threads 1)

check_decoding() {
    local output
    output=$("$decoding" "${common[@]}" "$@" --node-failure 0.4 --repetitions 32)
    grep -E 'measured=32, successes=[1-9][0-9]*, failures=[1-9][0-9]*' <<< "$output"

    output=$("$decoding" "${common[@]}" "$@" --node-failure 0 --rack-failure 1 --repetitions 2)
    grep -F 'measured=2, successes=0, failures=2' <<< "$output"
}

check_decoding
check_decoding --cauchy
