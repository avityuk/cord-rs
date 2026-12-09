#!/usr/bin/env bash
# Runs the model test's harness (tests/model.rs) under a coverage-guided
# fuzzer: libFuzzer with AddressSanitizer, driven by cargo-bolero. The harness
# is the same one `cargo test` runs on random inputs; here the fuzzer keeps
# and mutates the inputs that reach new code. Inputs it finds interesting go
# to .fuzz/corpus (git-ignored, reused by the next run). Failing ones go to
# tests/__fuzz__/cord_matches_vec_oracle/crashes, which `cargo test` replays
# on every run. The corpus stays out of tests/__fuzz__ because `cargo test`
# (and so scripts/miri.sh) would replay all of it too.
#
# Runs for FUZZ_TIME (default 10min; any duration cargo-bolero's -T accepts,
# such as 30s or 1h); extra arguments go to `cargo bolero test`. CI runs it
# for 5 minutes. Needs nightly and cargo-bolero (development only -- using the
# crate needs stable):
#   rustup toolchain install nightly
#   cargo install cargo-bolero --locked --no-default-features
set -euo pipefail
cd "$(dirname "$0")/.."
# 16 KiB matches MAX_INPUT_LEN in tests/model.rs: the most a single input can
# draw from the generator.
cargo +nightly bolero test cord_matches_vec_oracle \
  --all-features \
  --max-input-length 16384 \
  --corpus-dir .fuzz/corpus \
  -T "${FUZZ_TIME:-10min}" \
  "$@"
