# Changelog

All notable changes to cord-rs are documented in this file. The format is
based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the
crate follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html)
(below 1.0, a breaking change bumps the minor version).

## [0.1.4](https://github.com/avityuk/cord-rs/releases/tag/v0.1.4) - 2026-12-11

No changes to the library's code or API.

### Added

- `CHANGELOG.md`, also included in the published package ([#73](https://github.com/avityuk/cord-rs/pull/73))

## [0.1.3](https://github.com/avityuk/cord-rs/releases/tag/v0.1.3) - 2026-12-11

### Fixed

- Fix a use-after-free when `take_append_buffer` collapses onto a shared left edge ([#10](https://github.com/avityuk/cord-rs/pull/10))
- Fix a use-after-free and double free when a `from_owner` destructor panics in `advance` or `truncate` ([#12](https://github.com/avityuk/cord-rs/pull/12))
- Check for `usize` length overflow on every append and prepend path ([#13](https://github.com/avityuk/cord-rs/pull/13))
- Cover all 16 `InlineData` bytes when storing a tree on 32-bit targets ([#14](https://github.com/avityuk/cord-rs/pull/14))
- Visit each shared node once in `TotalMorePrecise` memory accounting ([#15](https://github.com/avityuk/cord-rs/pull/15))
- Fix `CordWriter` `BufMut` edge cases ([#16](https://github.com/avityuk/cord-rs/pull/16))
- Keep the btree navigator and reader valid at EOF and on huge counts ([#17](https://github.com/avityuk/cord-rs/pull/17))
- Harden internal unsafe boundaries and memory-usage accounting ([#20](https://github.com/avityuk/cord-rs/pull/20))
- Keep `make_contiguous`'s contents when a released owner panics ([#31](https://github.com/avityuk/cord-rs/pull/31))
- Don't leak a built result when an owner's destructor panics ([#32](https://github.com/avityuk/cord-rs/pull/32))
- Keep `Cord::from` chunking when a serde length hint under-reports ([#33](https://github.com/avityuk/cord-rs/pull/33))

### Performance

- Skip deduplication of unshared nodes in `TotalMorePrecise` accounting ([#21](https://github.com/avityuk/cord-rs/pull/21))
- Make `ends_with` compare in the last chunk and skip shared chunks ([#36](https://github.com/avityuk/cord-rs/pull/36))
- Speed up inline-sized construction, small slices and inline comparison ([#37](https://github.com/avityuk/cord-rs/pull/37))
- Walk `ends_with` backward from the last chunk, like Abseil ([#39](https://github.com/avityuk/cord-rs/pull/39))
- Read btree edges unchecked in `BtreePtr::edge`, like Abseil ([#49](https://github.com/avityuk/cord-rs/pull/49))
- Speed up `Cord` byte indexing like Abseil's `Cord::operator[]` ([#50](https://github.com/avityuk/cord-rs/pull/50))
- Store a tree's tag word in one write ([#51](https://github.com/avityuk/cord-rs/pull/51))
- Build inline values from two `u64` words ([#52](https://github.com/avityuk/cord-rs/pull/52))
- Position `ends_with`'s backward walkers in place ([#53](https://github.com/avityuk/cord-rs/pull/53))
- Release `truncate`'s deferred items in place instead of moving them ([#54](https://github.com/avityuk/cord-rs/pull/54))
- Build a tree clone from its pointer instead of rereading the source ([#55](https://github.com/avityuk/cord-rs/pull/55))
- Check owned append and prepend lengths in place ([#58](https://github.com/avityuk/cord-rs/pull/58))

### Documentation

- Document that `Bytes` ↔ `Cord` round trips nest wrappers ([#28](https://github.com/avityuk/cord-rs/pull/28))

## [0.1.2](https://github.com/avityuk/cord-rs/releases/tag/v0.1.2) - 2026-09-05

### Documentation

- Reword the `no_std` feature description so rustdoc doesn't render it as a nested list

## [0.1.1](https://github.com/avityuk/cord-rs/tree/v0.1.1) - 2026-09-04

### Documentation

- Correct the `std` feature description: `CordWriter` implements `std::io::Write` only when both `bytes` and `std` are enabled

## [0.1.0](https://github.com/avityuk/cord-rs/tree/v0.1.0) - 2026-09-04

Initial release.
