# cord-rs: notes for AI coding agents

`CLAUDE.md` and `GEMINI.md` are symlinks to this file, so every agent reads
the same notes.
CONTRIBUTING.md is the full reference (layout, conventions, every command);
this file is the part to keep in mind on every change.

cord-rs is a Rust port of Abseil's `absl::Cord` (upstream:
`absl/strings/cord.{h,cc}` and `absl/strings/internal/cord_*` in
abseil-cpp), a port with changes rather than a line-for-line copy. Design
decisions:
- a typed-handle rep layer (`RepRef`, `OwnedRep`, `RepView`, `UniqueRep`)
  over a raw-pointer btree core;
- an idiomatic, `bytes`-style API;
- no Cordz and no CRC;
- panics on out-of-range indices;
- support for 64- and 32-bit, little- and big-endian targets.

Tree shape may differ from Abseil's when that keeps the tree smaller or
makes no difference. The contract is the properties (O(1) clone, cheap
slicing, balance, sharing), not the shape.

## Before every commit

```sh
scripts/check.sh   # fmt, pedantic clippy, checks, tests, docs, 32-bit and no_std builds (~1 min, stable)
```

Zero clippy warnings is the bar: `clippy::pedantic` is on crate-wide. To run
this automatically: `git config core.hooksPath scripts/hooks`.

## Before pushing

All three are required (the full list, with timings and narrower variants, is
in CONTRIBUTING.md, "Before pushing / opening a PR"):

```sh
scripts/miri.sh        # Miri with strict provenance (nightly; MIRI_GROUP=lib|api|harnesses runs one part)
scripts/sanitize.sh    # AddressSanitizer + ThreadSanitizer (nightly + rust-src)
BOLERO_RANDOM_ITERATIONS=3000 cargo test --all-features --release --test model   # longer model run
```

Nightly is for validation only. The crate itself must keep building on
stable, MSRV 1.95.

## Commit and pull request titles

[Conventional Commits](https://www.conventionalcommits.org/):
`<type>[(<scope>)][!]: <description>`.
- Types: `fix`, `feat`, `perf`, `refactor`, `test`, `docs`, `ci`, `build`,
  `chore`.
- A breaking API change adds `!` and a `BREAKING CHANGE:` footer.
- The description is imperative, starts lowercase, and has no trailing
  period. It says what changes for a user of the crate.

CONTRIBUTING.md's "Commit and pull request titles" has the details.

## Conventions that matter here

- **References:** rep functions adopt and transfer references exactly as
  Abseil's do.
- **Tree invariants:** check them in tests with
  `cord_rs::__internal::validate`, and inspect a tree with
  `cord_rs::__internal::dump`.
- **Pointer provenance:**
  - derive data pointers from the allocation pointer, never from a
    reference to the header;
  - derive pointers into owned buffers only after the owner is at its final
    address.
- **Unsafe blocks:** `unsafe_op_in_unsafe_fn` is denied, so every unsafe
  operation needs its own `unsafe {}` block.
- **Lint exceptions:** justify casts and other exceptions with
  `#[expect(clippy::..., reason = "...")]`, never `allow`.
- **Miri:** scale heavy test loops down under `cfg(miri)`.
- **Tests:**
  - public-API tests go in `tests/`, grouped by behavior;
  - rep-layer unit tests go in `src/rep/*_tests.rs`;
  - property tests and fuzz targets are bolero harnesses
    (`tests/model.rs`, `cursor_model.rs`, `buffer_model.rs`) that compare
    against `Vec<u8>` oracles.
- **Dependencies:** keep them minimal, with `default-features = false`.
  `Cargo.toml` declares the lowest versions the crate works with, so raise
  a floor when code starts needing a newer release.
