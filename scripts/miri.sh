#!/usr/bin/env bash
# Runs the unit, API, model and feature tests under Miri with strict
# provenance, plus a release-mode rerun of the unit tests (see below).
# Required before pushing (CI enforces it); takes about 40-50 min. Needs a
# nightly toolchain (development only -- using the crate needs stable):
#   rustup toolchain install nightly --component miri
#
# MIRI_GROUP runs one group of legs instead of all of them: `lib` (the unit
# tests, debug and release), `api` (the public-API suites) or `harnesses`
# (the bolero harnesses, `features` and `panics`). CI runs the groups as
# parallel jobs, so that no single job comes near its time limit.
set -euo pipefail
cd "$(dirname "$0")/.."
export MIRIFLAGS="${MIRIFLAGS:--Zmiri-strict-provenance}"
group=${MIRI_GROUP:-all}
case $group in
  all | lib | api | harnesses) ;;
  *)
    echo "MIRI_GROUP must be all, lib, api or harnesses, not '$group'" >&2
    exit 2
    ;;
esac
in_group() { [[ $group == all || $group == "$1" ]]; }

if in_group lib; then
  cargo +nightly miri test --all-features --lib "$@"
fi
if in_group api; then
  cargo +nightly miri test --all-features --test cord "$@"
  cargo +nightly miri test --all-features --test cord_buffer "$@"
fi
# The model test's bolero harness first replays any saved crash inputs under
# tests/__fuzz__/, and looking for that directory is file-system access Miri's
# isolation forbids, so this one leg runs with isolation disabled, strict
# provenance kept. Under Miri the main model test only replays those saved
# inputs and skips random ones; the random run is `miri_short_sequences`, 8
# cases of shorter sequences (see MIRI_ITERATIONS in tests/model.rs).
# BOLERO_RANDOM_ITERATIONS changes only that short run's count (and the
# cursor and buffer harnesses' below).
if in_group harnesses; then
  MIRIFLAGS="$MIRIFLAGS -Zmiri-disable-isolation" cargo +nightly miri test --all-features --test model "$@"
fi
# The cursor and buffer harnesses (same isolation caveat) run a few short
# random cases each under Miri, after any saved crash inputs: 4 and 16 (see
# ITERATIONS in each), a few minutes in all. BOLERO_RANDOM_ITERATIONS
# overrides both counts.
if in_group harnesses; then
  MIRIFLAGS="$MIRIFLAGS -Zmiri-disable-isolation" cargo +nightly miri test --all-features --test cursor_model "$@"
  MIRIFLAGS="$MIRIFLAGS -Zmiri-disable-isolation" cargo +nightly miri test --all-features --test buffer_model "$@"
  cargo +nightly miri test --all-features --test features "$@"
  cargo +nightly miri test --all-features --test panics "$@"
fi

# Required: a release-mode rerun of the unit tests, which exercise the rep
# layer's debug_assert!-guarded contracts. In every leg above, a violated
# debug_assert! panics before Miri ever reaches the unsafe operation it
# guards, so the actual undefined behavior stays invisible to debug Miri;
# release mode compiles those assertions away, so Miri reports the UB
# itself instead of a panic.
if in_group lib; then
  cargo +nightly miri test --release --all-features --lib "$@"
fi

# Optional: additionally execute the lib and public-API (`tests/cord/`,
# `tests/cord_buffer.rs`) legs under Miri for a second, foreign target -- e.g.
# a big-endian one, to interpret (not just build) src/buffer.rs's
# cfg(target_endian)-conditional layout, the crate's only one. Miri can run
# foreign targets without that target's toolchain component installed, since
# it interprets rather than compiles for it. Off by default: it roughly
# doubles the run, so it is not part of the required set above; opt in
# locally with, e.g.:
#   MIRI_TARGET=s390x-unknown-linux-gnu scripts/miri.sh
# MIRI_GROUP applies here too: `lib` runs the lib leg, `api` the other two.
if [[ -n "${MIRI_TARGET:-}" ]]; then
  if in_group lib; then
    cargo +nightly miri test --all-features --lib --target "$MIRI_TARGET" "$@"
  fi
  if in_group api; then
    cargo +nightly miri test --all-features --test cord --target "$MIRI_TARGET" "$@"
    cargo +nightly miri test --all-features --test cord_buffer --target "$MIRI_TARGET" "$@"
  fi
fi
