#!/usr/bin/env bash
# Runs one of the bolero harnesses under a coverage-guided fuzzer: libFuzzer
# with AddressSanitizer, driven by cargo-bolero. Each harness is a test that
# `cargo test` also runs on random inputs; here the fuzzer keeps and mutates
# the inputs that reach new code. The targets:
#   cord_matches_vec_oracle     (tests/model.rs, the default) Cord operations
#   cursor_matches_slice_oracle (tests/cursor_model.rs) Cursor reads and seeks
#   buffer_matches_vec_oracle   (tests/buffer_model.rs) CordBuffer, append
#                                buffers and CordWriter
#
#   scripts/fuzz.sh [TARGET] [cargo bolero test arguments...]
#
# Inputs the fuzzer finds interesting go to .fuzz/TARGET/corpus (git-ignored,
# reused by the next run). Failing ones go to tests/__fuzz__/TARGET/crashes,
# which `cargo test` replays on every run. The corpus stays out of
# tests/__fuzz__ because `cargo test` (and so scripts/miri.sh) would replay
# all of it too.
#
# Runs for FUZZ_TIME (default 10min; any duration cargo-bolero's -T accepts,
# such as 30s or 1h). CI runs each target for 5 minutes on every push, and
# for 45 minutes on all cores nightly (--jobs N: N workers at once, each
# logging to fuzz-<n>.log; see .github/workflows/fuzz-nightly.yml). Needs
# nightly and cargo-bolero (development only -- using the crate needs stable):
#   rustup toolchain install nightly
#   cargo install cargo-bolero --locked --no-default-features
set -euo pipefail
cd "$(dirname "$0")/.."
target=cord_matches_vec_oracle
if [[ $# -gt 0 && $1 != -* ]]; then
  target=$1
  shift
fi
# libFuzzer runs `-jobs=N` on at most min(N, cores/2) workers at a time, each
# job for the whole FUZZ_TIME, so `--jobs 4` on a 4-core machine would run two
# rounds back to back and take twice as long. Make N jobs mean N workers at
# once.
workers=()
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
  case ${args[i]} in
    -j | --jobs) workers=(--engine-args="-workers=${args[i + 1]:-}") ;;
    -j=* | --jobs=*) workers=(--engine-args="-workers=${args[i]#*=}") ;;
  esac
done
# 16 KiB matches MAX_INPUT_LEN in tests/bolero_support/mod.rs: the most a
# single input can draw from the generator.
cargo +nightly bolero test "$target" \
  --all-features \
  --max-input-length 16384 \
  --corpus-dir ".fuzz/$target/corpus" \
  -T "${FUZZ_TIME:-10min}" \
  "${workers[@]}" \
  "$@"
