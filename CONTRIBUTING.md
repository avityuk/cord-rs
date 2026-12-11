# Developing cord-rs

## Prerequisites

- Stable Rust ≥ 1.95 (edition 2024): `rustup update stable`.
- `rustup target add wasm32-unknown-unknown`, so the pre-commit gate can
  compile the crate and the tests for a 32-bit target.
- `rustup target add aarch64-unknown-none`, so the pre-commit gate can check
  the `no_std` build against a target with no `std` at all.
- A nightly toolchain with Miri and `rust-src`, for the required pre-push
  soundness checks: `rustup toolchain install nightly --component miri rust-src`.

Nightly is a **development** requirement only: building and using the crate
needs nothing beyond stable ≥ 1.95.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/lib.rs` | Crate docs, re-exports, hidden `__internal` test hooks |
| `src/cord.rs`, `buffer.rs`, `iter.rs`, `source.rs`, `io.rs` | Public API (`Cord`, `CordBuffer`, iterators/cursor, input & comparison traits, std io/fmt) |
| `src/inline_data.rs` | The 16-byte inline/tree union behind `Cord` |
| `src/rep.rs`, `src/rep/*.rs` | The `unsafe` rep layer (`flat`, `external`, `btree`, `navigator`, `reader`, `analysis`) |
| `src/rep/*_tests.rs`, `src/rep/test_util.rs` | Internal rep-layer test suites (unit tests: they need `pub(crate)` access) |
| `src/bytes_impl.rs`, `src/serde_impl.rs` | Feature-gated integrations |
| `tests/` | Public-API suites, by area: `cord/` (one binary — `construct.rs`, `edit.rs`, `slice.rs`, `compare.rs`, `iterate.rs`, `memory.rs`, `stress.rs` for heavy structural workloads), `cord_buffer.rs` (the `CordBuffer` API), `panics.rs` (documented panic paths), `features.rs` (the optional integrations) and `common/mod.rs` (helpers shared by the test binaries), plus the bolero harnesses, which double as fuzz targets (see Fuzzing): `model.rs` (`Cord` operations vs `Vec<u8>` oracles), `cursor_model.rs` (`Cursor`), `buffer_model.rs` (`CordBuffer`), their shared `bolero_support/mod.rs`, and their saved inputs under `__fuzz__/` |
| `benches/cord.rs` | Criterion benchmarks |
| `scripts/` | `check.sh` (fast gate), `miri.sh`, `sanitize.sh`, `fuzz.sh`, `hooks/pre-commit` |
| `ci/no_std_bin/` | A standalone crate (own `[workspace]`, not a member of this one): a real linked bare-metal `no_std` binary, see "The `no_std` binary" below |
| `AGENTS.md` (`CLAUDE.md` and `GEMINI.md` link to it) | Short guidance for AI coding agents: the commands and conventions from this file that matter most |

## Before every commit

Run the fast gate — it takes about a minute and is exactly what CI's `test` and
`lint` jobs run:

```sh
scripts/check.sh
```

It runs, in order: `cargo fmt --check`; `cargo clippy --all-targets -- -D warnings`
(the crate enables `clippy::pedantic`, so **zero warnings** is the bar) and
`cargo check`/`cargo doc` with `-D warnings`, each across all five
combinations of the `std` default feature and the two optional features
(`bytes`, `serde`): none, `bytes` alone, `serde` alone, default features
(`std` alone — what most users build), and all features; `cargo test` with
all features, default features, and no features; and, for `wasm32`, a
compile of the crate plus every test binary and a clippy run, so 32-bit-only
errors (such as constants that only fit in 64 bits) are caught before CI's
`i686` job. `wasm32` still links `std`, though, so it proves nothing about
`no_std`; a further step checks the lib — across the four feature
combinations with `std` off — and runs clippy against
`aarch64-unknown-none`, a target with no `std` at all, so a `no_std`
regression is caught locally before CI's `no_std` job. CI's `features` job
goes further still, running `cargo hack --feature-powerset` (with
`--no-dev-deps` for the `check` leg, since `serde` here is both an optional
feature and a dev-dependency and could otherwise mask lib code that only
compiles because the dev-dependency happens to be present) across the full
feature powerset, not just the two features in isolation.

To make this automatic, install the hook once per clone:

```sh
git config core.hooksPath scripts/hooks
```

`git commit --no-verify` (or `SKIP_CHECKS=1 git commit`) skips it for one
commit — use that only for work-in-progress commits on a branch.

Fix formatting with `cargo fmt`; most clippy findings can be auto-applied with
`cargo clippy --fix --all-features --all-targets`.

## Before pushing / opening a PR

The `unsafe` core must stay sound, so the soundness checks are required in
addition to the gate (CI enforces all of them; they are faster to iterate on
locally):

```sh
scripts/miri.sh        # Miri with strict provenance: the unit tests (debug and release) and every integration suite (~40-50 min)
scripts/sanitize.sh    # AddressSanitizer + ThreadSanitizer builds of the whole suite (~5 min)
BOLERO_RANDOM_ITERATIONS=3000 cargo test --all-features --release --test model   # longer model run
```

`MIRI_GROUP` runs one group of Miri legs instead of all of them: `lib` (the
unit tests, debug and release), `api` (the public-API suites) or `harnesses`
(the bolero harnesses, `features` and `panics`). CI runs each group as its own
job:

```sh
MIRI_GROUP=harnesses scripts/miri.sh   # e.g. after changing only a harness
```

Useful narrowing while iterating:

```sh
# One test under Miri (name filters work as with cargo test):
MIRIFLAGS=-Zmiri-strict-provenance cargo +nightly miri test --all-features --lib -- navigator
# Miri on one public-API area only (the `cord` binary's `edit` module):
MIRIFLAGS=-Zmiri-strict-provenance cargo +nightly miri test --all-features --test cord -- edit::
# Loops in the internal suites are scaled down under `cfg(miri)`; keep that
# pattern when adding heavy tests.
```

`src/buffer.rs` has the crate's only `cfg(target_endian)`-conditional layout,
and CI's `cross` job only *builds* big-endian (`powerpc64`), never runs it.
Miri can interpret a foreign target without that target's toolchain
component installed (it never compiles for the target, only interprets), so
`scripts/miri.sh` takes an optional `MIRI_TARGET` environment variable that
additionally runs the lib and public-API (`tests/cord/`, `tests/cord_buffer.rs`)
legs for a second target:

```sh
MIRI_TARGET=s390x-unknown-linux-gnu scripts/miri.sh   # + big-endian lib/API legs (~30 min more)
```

This is not part of the required set above (it would roughly double every
local pre-push run); CI runs it unconditionally instead, as its own
`miri (s390x)` job.

## Commit and pull request titles

Titles follow [Conventional Commits](https://www.conventionalcommits.org/):

```text
<type>[(<scope>)][!]: <description>
```

| Type | For | Version bump (below 1.0) |
|---|---|---|
| `fix` | a bug fix, including a soundness fix | patch |
| `feat` | a new public API or behavior | patch (minor from 1.0) |
| `perf` | a speed or memory improvement with no behavior change | none on its own |
| `refactor` | restructuring with no behavior change | none |
| `test` | tests, harnesses, fuzz targets | none |
| `docs` | documentation only, including rustdoc | none |
| `ci` | workflows and `scripts/` | none |
| `build` | `Cargo.toml`, dependencies, lockfiles | none |
| `chore` | anything else, such as a release's version bump | none |

- **Breaking changes** add `!` after the type or scope (`feat!: ...`), plus
  a `BREAKING CHANGE: ...` footer in the body saying what breaks and how
  to migrate. Below 1.0 that means a minor release (0.1.x to 0.2.0).
- **Scope** is optional: an area of the crate, such as `serde`, `bytes`,
  `cursor`, `buffer`, `rep` or `fuzz` (`fix(serde): ...`).
- **Description:** imperative, lowercase first word, no trailing period, and
  say what changes for a user of the crate, not how (`fix: keep
  make_contiguous's contents when a released owner panics`).
- **Pull requests:** the PR title follows the same rules. It becomes the
  commit title on main when the PR is squash-merged, and it's the line the
  generated release notes list. Give every commit on a branch a
  conventional title too.

## Benchmarks

```sh
cargo bench                                   # everything (several minutes)
cargo bench -- append/                        # one group (regex filter on the benchmark id)
cargo bench -- --save-baseline before         # record a baseline ...
cargo bench -- --baseline before              # ... and compare after a change
cargo bench -- --warm-up-time 0.5 --measurement-time 1.5   # quick smoke run
```

Results (with history) are under `target/criterion/`. Benchmarks are
Criterion-based and exercise construction, clone, append/prepend, slicing,
iteration, comparison, search, flattening, hashing and two "diabolical"
workloads, each with a `Vec<u8>` baseline where a comparison is meaningful.

## The `no_std` binary (`ci/no_std_bin/`)

`cargo check --lib --target aarch64-unknown-none` (what the `no_std` CI job
and `scripts/check.sh`'s bare-metal step otherwise run) proves the crate
*compiles* against `core` + `alloc` alone, but `check` never links, never
monomorphizes generic code that nothing instantiates, and never involves an
allocator — so it can't prove the crate actually *works* with no `std`.

`ci/no_std_bin/` closes that gap: a small standalone crate (its own
`[workspace]` table, so it is not a member of this repository's workspace,
is excluded from `cargo package`'s output, and is invisible to a plain
`cargo clippy --all-targets`/`cargo test` run at the root) that builds a real
`#![no_std] #![no_main]` executable for `aarch64-unknown-none`, a target with
no operating system at all. It supplies its own `#[panic_handler]` (loops)
and `#[global_allocator]` (a bump allocator over a static byte array — the
simplest allocator that is still a real one), then its entry point
(`src/exercise.rs`) exercises a broad slice of the public API — construction
from a slice and an owned `Vec`, `append`/`prepend` large enough to force the
inline → flat → btree transitions, `slice`/`get`, `chunks()`/`bytes()` sums,
comparison, `find`, `CordBuffer` `put_slice`/`append`,
`estimated_memory_usage`, `Hash`, and (behind the crate's own `bytes`/`serde`
features) `Buf`/`Bytes` and a hand-rolled `no_std` serializer — and writes a
checksum plus a failure count into a `static` the linker cannot strip, so
the optimizer cannot delete the work.

Build it (from the repository root):

```sh
cargo build --manifest-path ci/no_std_bin/Cargo.toml --target aarch64-unknown-none            # debug
cargo build --manifest-path ci/no_std_bin/Cargo.toml --target aarch64-unknown-none --release   # release
cargo build --manifest-path ci/no_std_bin/Cargo.toml --features bytes,serde --target aarch64-unknown-none            # + bytes/serde
cargo build --manifest-path ci/no_std_bin/Cargo.toml --features bytes,serde --target aarch64-unknown-none --release
```

A successful build already proves the interesting part: rustc had to
resolve every symbol `cord-rs` references (allocation, panicking, atomics)
against this crate's own `no_std` shims, with zero undefined symbols in the
linked ELF (`nm -u target/aarch64-unknown-none/release/no_std_bin`). Actually
*running* the image (e.g. under QEMU) is not part of this gate.

Its `Cargo.lock` is committed, like the crate's own.

## Fuzzing

Three tests are [bolero](https://crates.io/crates/bolero) harnesses, so each
also runs as a fuzz target:

| Target | File | Checks |
|---|---|---|
| `cord_matches_vec_oracle` | `tests/model.rs` | `Cord` operation sequences (editing, conversions in and out, serde, iteration from both ends, ranges, comparisons, memory accounting) against `Vec<u8>` oracles |
| `cursor_matches_slice_oracle` | `tests/cursor_model.rs` | `Cursor` reads, seeks and `read_cord` against a position in a `Vec<u8>` |
| `buffer_matches_vec_oracle` | `tests/buffer_model.rs` | `CordBuffer` writes and capacities, `take_append_buffer`, `CordWriter` |

`cargo test` feeds each one random inputs (a few hundred by default;
`BOLERO_RANDOM_ITERATIONS` overrides). `scripts/fuzz.sh` runs one under
libFuzzer with AddressSanitizer, which keeps and mutates the inputs that reach
new code. It needs nightly and `cargo-bolero`:

```sh
cargo install cargo-bolero --version 0.13.5 --locked --no-default-features
scripts/fuzz.sh                                  # the model test, 10 minutes
scripts/fuzz.sh cursor_matches_slice_oracle      # another target
FUZZ_TIME=1h scripts/fuzz.sh                     # longer
scripts/fuzz.sh cord_matches_vec_oracle -j 4     # 4 workers at once (logs in fuzz-*.log)
```

The fuzzer's working corpus goes to `.fuzz/<target>/corpus/` (git-ignored),
and the next run starts from it. A failing input goes to
`tests/__fuzz__/<target>/crashes/`, and `cargo test` (Miri and the sanitizer
runs included) replays everything in that directory before its random inputs.
Commit the crash file together with its fix so it stays a regression test. A
saved input is decoded by the harness's generators (its `Input` and the types
under it, and `Data` in `tests/bolero_support/mod.rs`), so changing them
reinterprets old files; they still run, but no longer replay the original
failure.

CI fuzzes in two places. On every push and pull request, `ci.yml`'s `fuzz`
job runs each target for 5 minutes. Every night,
`.github/workflows/fuzz-nightly.yml` runs each target for 45 minutes on all
of the runner's cores, then drops corpus entries that add no coverage
(`cargo bolero reduce`). Both start from the corpus the last run left in the
Actions cache, so the short pull-request runs build on the nightly ones. A
nightly crash uploads the input as an artifact and opens an issue titled
"Nightly fuzzing failed: <target>", assigned to the repository's owner (or
comments on the open one). To fuzz
longer on demand, run the workflow from the Actions tab with a different
`fuzz_time`. GitHub disables scheduled workflows in a public repository after
60 days without activity; re-enable it from the Actions tab.

A failure from the random run prints the shrunk input and a
`BOLERO_RANDOM_SEED=...` line; set that variable to replay the same inputs.

## Continuous integration

`.github/workflows/ci.yml` runs on every push and pull request:

- `test`: `cargo test` with all features, default features, and no features on Linux, macOS and Windows, plus a 2000-input run of each bolero harness in release.
- `lint`: `cargo fmt --check`, pedantic clippy (both feature configurations), docs with `-D warnings`, an MSRV (1.95) check (all features, no features, and no-default-features with `bytes,serde`), and, on nightly, `cargo doc` with `--cfg docsrs` (what `[package.metadata.docs.rs]` passes) so a docs.rs-only failure — the nightly-only `doc_cfg` feature that badges `#[cfg(feature = "std")]` items, say — is caught in CI instead of after publishing; the plain stable `cargo doc` step above can't reproduce it. It also fails if any workflow uses an action by tag or branch instead of a full commit SHA: write `uses: owner/action@<sha> # v1.2.3` (the SHA of that version tag). Actions that select what they install by ref take it as an input instead: `dtolnay/rust-toolchain` as `toolchain:`, `taiki-e/install-action` as `tool:`.
- `features`: `cargo hack --feature-powerset` for `check` (`--no-dev-deps`), `clippy -- -D warnings` and `doc` (`RUSTDOCFLAGS=-D warnings`), covering every combination of the optional features rather than just none/all.
- `minimal versions`: `cargo minimal-versions check --direct --feature-powerset` on the MSRV (1.95), which builds the library against exactly the minimum versions `Cargo.toml` declares for its dependencies (dev-dependencies removed). A dependent's lockfile can legitimately pick those versions, while every other job uses `Cargo.lock`'s newer ones. If it fails after a change, raise the floor in `Cargo.toml` to the release that added what the code now uses. Locally: `cargo install cargo-hack cargo-minimal-versions --locked`, then the same command.
- `cross`: the full test suite on `i686` (32-bit), plus `powerpc64` (big-endian) and `wasm32` builds.
- `no_std`: `cargo check --lib --no-default-features` across the four combinations of `bytes`/`serde` with `std` off, plus a clippy run with both, on `aarch64-unknown-none`, a target with no `std` at all (unlike the `wasm32` build above, which still links it) — then, on top of that, four real linked builds of `ci/no_std_bin/` (debug/release × default/`bytes,serde`; see "The `no_std` binary" above).
- `fuzz`: `scripts/fuzz.sh` for 5 minutes per target (one job each), starting from the corpus the previous run left in the Actions cache; on failure the crash inputs are uploaded as an artifact. The longer nightly runs are in `fuzz-nightly.yml` (see Fuzzing).
- `deny`: `cargo deny check` (configured in `deny.toml`) on the crate and on `ci/no_std_bin`. The license, ban and source checks must pass: shipped dependencies may only use the licenses `deny.toml` allows, and may come only from crates.io. The advisory check (RustSec vulnerabilities, unmaintained crates, yanked versions in a lockfile) reports without failing the run, since a new advisory can appear with no change here; Dependabot alerts notify the owner about vulnerabilities instead. Locally: `cargo install cargo-deny --locked`, then `cargo deny check`.
- `miri` and `sanitizers`: `scripts/miri.sh` and `scripts/sanitize.sh` on nightly. Miri runs as four parallel jobs: `miri (lib)`, `miri (api)` and `miri (harnesses)`, one per `MIRI_GROUP`, and `miri (s390x)`, which runs the lib and public-API (`tests/cord/`, `tests/cord_buffer.rs`) legs for `s390x-unknown-linux-gnu` (big-endian) — see `scripts/miri.sh`'s `MIRI_TARGET` option above. As one job it took about 80 minutes, close enough to its time limit that run-to-run variance in the random legs could push it over. Required, like every other job.

Dependabot (`.github/dependabot.yml`) opens weekly pull requests: one for the minor and patch updates of each lockfile (`Cargo.lock`, `ci/no_std_bin/Cargo.lock`), one per semver-incompatible release, and one for GitHub Actions. It raises a requirement in `Cargo.toml` only when a new release falls outside it, so the declared minimum versions stay as low as they can be. It can't see the `cargo-bolero` version CI installs, which is bumped by hand together with `bolero`.

`.github/workflows/release.yml` publishes a release when a merge to main bumps
the version (see Releasing), and `.github/workflows/fuzz-nightly.yml` fuzzes main
every night (see Fuzzing). `.github/workflows/pr-title.yml` checks that a pull
request's title follows Conventional Commits (see "Commit and pull request
titles"); it reruns when the title is edited, so fixing the title is enough.

## Conventions

- **Preserve properties, not exact tree shape.** Rep functions taking a rep
  adopt a reference and functions returning one transfer it. Tree shape may
  change when that minimizes the tree or is neutral, provided it never adds
  nodes, preserves or improves sharing, keeps content identical, and passes
  `validate()`. The contract is O(1) clone, cheap slicing, balance and sharing,
  not a particular arrangement of nodes. Note meaningful structural changes
  in the commit. Rep-layer unit tests live under `src/rep/*_tests.rs`; public
  API tests under `tests/` are grouped by behavior. Tests can use
  `cord_rs::__internal::validate` to check structural invariants and
  `cord_rs::__internal::dump` to inspect a tree while debugging.
- **`unsafe` discipline.** Raw-pointer code lives under `src/rep/` and in
  `src/rep.rs`'s typed handle layer; the `unsafe` remaining in
  `cord.rs`/`iter.rs`/`buffer.rs`/`inline_data.rs` is now almost entirely
  calls into that layer's safe methods (see "Typed handles carry the
  invariant" below). `unsafe_op_in_unsafe_fn` is `deny`d, so every unsafe
  operation needs an explicit `unsafe {}` block. Derive data pointers from
  the allocation pointer, never from a reference to the header (Stacked
  Borrows), and derive pointers into owned buffers only after the owner
  reached its final address.
  - **Typed handles carry the invariant.** `src/rep.rs` defines `RepRef<'a>`
    (Copy borrowed view), `OwnedRep` (RAII refcount owner), `RepView<'a>`
    (checked tag dispatch), `UniqueRep<'a>` (refcount==1 mutation witness),
    and per-kind `FlatRef`/`ExternalRef`/`BtreeRef`. Each has exactly *one*
    `unsafe fn from_raw` constructor documenting the type's invariant
    (liveness, well-formedness, and — for `UniqueRep` — exclusivity); every
    other method on the type is safe because it needs nothing beyond that
    invariant. New code that reads or transfers a rep should go through
    these types (or add a safe method to one) rather than reach for a raw
    `*mut CordRep` / the low-level `RepPtr` trait directly — `RepPtr` still
    exists, but it's the handles' implementation detail and deep btree
    surgery's escape hatch, not a general-purpose API.
  - **`UniqueRep<'a>` is `&mut`-only.** It may only be constructed from a
    `&mut` path that has already proven exclusivity — never from a `Copy`
    `RepRef` (two copies of the same handle could each observe
    `ref_is_one()` and each mint a "unique" view of the same node). Exactly
    three call sites are permitted: `OwnedRep::try_unique(&mut self)`,
    `InlineData::tree_unique(&mut self)`, and `CordBuffer`'s internal
    `Rep::view_mut` (sound without a dynamic check because its flat is
    unconditionally exclusive by construction). A fourth call site needs the
    same `&mut`-borrow argument as the existing three, not just a passing
    refcount check.
  - **Handles vs. raw pointers.** Use the handle types for anything that
    reads a rep, transfers ownership, or mutates through a proven-exclusive
    witness. Deep btree surgery (`StackOperations`, merge/split/rebuild,
    copy_prefix/suffix) stays on raw `NonNull`/`RepPtr` on purpose: it
    tracks share-depth *dynamically* (the same node is exclusive below
    `share_depth`, shared above it), which no static witness type can
    express without lying — forcing it through a handle would be
    relabeling, not a safety win.
  - **Hot-path rule: no enum dispatch or `unwrap` in per-chunk/per-byte
    loops.** Use the debug-asserted *unchecked* downcasts there, not
    `RepRef::view()`'s checked match. This isn't hypothetical: an early
    draft ran `view()`'s tag dispatch on the clone path and cost +211% on
    `clone/inline` in A/B benchmarking; reverting to the direct tag-test
    fast path restored parity. Benchmark (`cargo bench -- <filter>` against
    a saved baseline) before landing anything on a path `benches/cord.rs`
    covers.
  - Every `unsafe fn` gets a `/// # Safety` doc section, but *centralize*:
    when several methods share an invariant (e.g. a trait's "self must point
    to a live, well-formed node"), state it once at the trait/module level
    and have individual methods reference it, spelling out only the delta a
    given method adds (an extra bound, an exclusivity requirement). Don't
    duplicate the trait's contract onto its impls — an impl method with no
    doc comment of its own is documented by its trait declaration already.
  - `// SAFETY:` comments are mandatory in safe fns that call into unsafe
    code, and in unsafe fns only where a specific operation needs a local
    argument that isn't already covered by the fn's own `# Safety` section
    (a loop invariant, an arithmetic bound, a tag-based cast, an aliasing
    argument) — never as a bare echo of the doc a few lines above. If an
    `unsafe fn`'s whole body is one block discharging exactly its own
    documented contract, it needs no block comment at all.
  - Never write `# Safety: None`. If a function genuinely has no
    precondition, either make it a safe fn that wraps its own unsafe
    operations internally (the common case for test helpers), or, if it must
    stay `unsafe` for signature uniformity with sibling methods, drop the
    `# Safety` heading and say so in a plain sentence instead.
  - Tests: SAFETY comments on ordinary `unsafe {}` blocks inside `#[test] fn`
    bodies are optional — add one only for a genuinely non-obvious setup
    (e.g. overlapping-buffer bounds); a routine "freshly allocated, unreffed
    once" note is not worth writing, the test demonstrates it by construction
    and runs under Miri.
  - **Current unsafe footprint.** Exact counts here have drifted stale twice
    already, so this note gives the shape of the result and how to measure
    it yourself, not a snapshot. Qualitatively: upper-layer call sites
    (`cord.rs`, `iter.rs`, `io.rs`, `buffer.rs`, `inline_data.rs`, `lib.rs`)
    essentially never need to *be* `unsafe fn` anymore — nearly all of that
    surface now lives in the rep layer (`rep.rs` plus `rep/*.rs`),
    concentrated exactly where the effort intended: audited once, in one
    place, with deep btree surgery (`btree.rs`) as the largest single piece.
    `unsafe {}` *block* counts in the upper layers didn't shrink the same
    way, and that's expected, not a miss — the raw operations moved rather
    than vanished, now living inside the handle constructors and
    `InlineData`'s editing helpers in `rep.rs`/`inline_data.rs`, often split
    into more, smaller, individually-justified blocks than the one big block
    they replaced.

    To reproduce the comparison, count `unsafe fn` and `unsafe {` per file —
    as a whole, including any inline `#[cfg(test)]` module it carries (e.g.
    `inline_data.rs`'s) — excluding the dedicated `*_tests.rs` /
    `test_util.rs` files under `src/rep/`:

    ```sh
    for f in src/cord.rs src/iter.rs src/io.rs src/buffer.rs src/inline_data.rs src/lib.rs \
             src/rep.rs src/rep/analysis.rs src/rep/btree.rs src/rep/external.rs src/rep/flat.rs \
             src/rep/navigator.rs src/rep/reader.rs; do
      printf '%-24s fn=%-4s block=%-4s\n' "$f" "$(grep -c 'unsafe fn' "$f")" "$(grep -c 'unsafe {' "$f")"
    done
    ```

    The first six files are the upper layers; the rest are the rep layer.
- **`#[inline]` propagation.** A private function on the hot path of an
  `#[inline]` public function must itself be `#[inline]`. A public
  function's body is only inlined into a downstream crate when its callees
  are also available for inlining there; otherwise the "inlined" caller
  still ends up making an out-of-line call back into this crate (this is
  why `byte_ref`, `new_tree` and `copy_from_slice` carry `#[inline]`, and
  why benchmarks — a separate crate — see the effect while crate-internal
  code may not). `#[inline(always)]` stays reserved for measured cases,
  paired with `#[expect(clippy::inline_always, reason = "...")]`, matching
  the `substring_impl` precedent in `src/rep.rs`.
- **Lints.** `clippy::pedantic` is on. Justify deliberate casts with
  `#[expect(clippy::..., reason = "...")]` (checked helpers such as
  `small_u8`, `height_to_isize`), not blanket `allow`s. Test files may allow the
  small-integer cast lints at file level with a reason.
- **API.** Idiomatic Rust modeled on the `bytes` crate; out-of-range indices and
  ranges panic, with `get` as the non-panicking form (covering both indices and
  ranges via the sealed `CordIndex` trait). New public items need docs and,
  where useful, a doctest.
- **Portability.** Keep 32-bit and big-endian targets working: no assumptions
  about pointer width beyond what `InlineData`/`CordBuffer` encode explicitly.
- **`no_std`.** `std` is a default feature, but library code must compile
  without it — the crate is `#![no_std]` plus `alloc`. Use `core::`/`alloc::`
  paths, not `std::`, in code that isn't itself behind
  `#[cfg(feature = "std")]`. Gate any `std::io` (or other `std`-only)
  integration with `#[cfg(feature = "std")]`, paired with the
  `#[cfg_attr(docsrs, doc(cfg(feature = "std")))]` badge so docs.rs shows the
  requirement. Keep intra-doc links to `std` items out of docs that aren't
  themselves feature-gated on `std` — they dangle when the crate is
  documented without it. Integration tests that need `std` (`tests/*.rs`)
  must gate that code with `#[cfg(feature = "std")]` too, so the suite still
  builds with `--no-default-features`.

## Before a release

Manual, occasional checks — not part of day-to-day `scripts/check.sh`, and
the tools aren't installed by default. The release workflow runs
`cargo semver-checks check-release` and `cargo publish --dry-run` itself, so
these are the rest:

- `cargo public-api diff` — review the public surface for anything that
  shouldn't have changed.
- `cargo +nightly minimal-versions check --all-features` (or
  `cargo +nightly -Zminimal-versions check --all-features` if
  `cargo-minimal-versions` isn't installed) — verify the declared dependency
  floors actually build.
- `cargo package --list` — compare the packaged file list against the
  `include` allowlist in `Cargo.toml`.

## Releasing

Publishing is done by `.github/workflows/release.yml` when a merge to main
bumps the version in `Cargo.toml`. There is no crates.io token to keep: the
workflow gets a short-lived one through crates.io trusted publishing, which
the crate's settings on crates.io allow only for this repository,
`release.yml` and the `release` environment.

1. In a pull request titled `chore: release vX.Y.Z`, bump `version` in
   `Cargo.toml` (below 1.0, a breaking change means 0.1.x → 0.2.0), update
   the README if the API changed, and run `scripts/check.sh` so
   `ci/no_std_bin/Cargo.lock` picks up the new version.
2. Merge it. That's all: don't tag anything by hand.
3. The workflow runs on every merge that changes `Cargo.toml`. If the version
   there already has a `vX.Y.Z` tag, it stops. Otherwise its `verify` job
   waits for the full CI run on that commit to pass (Miri and the sanitizers
   included), then runs `cargo semver-checks check-release` against the
   latest crates.io version and `cargo publish --dry-run`. Only then does the
   `publish` job run `cargo publish`, tag the commit `vX.Y.Z` and create the
   GitHub release, with notes generated from the merged pull requests
   (marked as a pre-release for a version like `0.2.0-rc.1`).

The tag is created only after publishing, so an untagged version is an
unreleased one. Don't push `vX.Y.Z` tags yourself: the workflow would take
that version as released and skip it. Releases run one at a time, in the
order they were merged.

If `verify` fails before anything is published, fix it on main, then either
run the workflow again from the Actions tab ("Run workflow" on main, which
releases main's current version) or bump to the next version. If `publish`
fails after the crate is on crates.io, "Re-run failed jobs" skips the
publish and finishes the tag and the GitHub release. A version already on
crates.io counts as published only from the released commit itself (the
`.cargo_vcs_info.json` in the published package records its commit); from
any other commit `verify` fails, because crates.io versions can't be deleted
or overwritten, only yanked (`cargo yank --version X.Y.Z`). Release the next
version instead.
