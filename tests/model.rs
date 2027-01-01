//! Model test: random operation sequences on `Cord`s are checked against
//! `Vec<u8>` oracles, with tree validation after every step.
//!
//! The operations cover editing (append, prepend, slice, split, advance,
//! truncate, clear, `Extend`, including an `Extend<u8>` that unwinds partway),
//! every way of building a cord (zero-copy adoption of `Vec`, `Box`, `Arc`,
//! `Cow`, `String` and `'static` data, `FromStr`, `fmt::Write`,
//! `FromIterator`), conversions back out (`Vec<u8>`, `String`, `Box<[u8]>`,
//! `bytes::Bytes`, the `bytes::Buf` impl), serde (a JSON round trip, and a
//! byte-sequence deserializer with wrong size hints and injected errors), and
//! cursor reads. The interleaved deep checks compare against the oracle, from
//! both ends, the iterators (`chunks`, `bytes`, mixing `next`, `next_back` and
//! `nth`), `get`/`slice` with every range form, comparisons with `Cord` and
//! the other byte types, hashing, `Debug`, and the bounds
//! `estimated_memory_usage` must keep in each `MemoryAccounting` mode.
//!
//! This is a [bolero] harness, so one test serves two purposes:
//!
//! - `cargo test` runs it on random inputs (200 by default;
//!   `BOLERO_RANDOM_ITERATIONS` overrides), and first replays any failing
//!   inputs saved under `tests/__fuzz__/cord_matches_vec_oracle/crashes`. A failure
//!   is shrunk and printed along with the `BOLERO_RANDOM_SEED` that reproduces
//!   it.
//! - `scripts/fuzz.sh` runs the same harness under a coverage-guided fuzzer
//!   (libFuzzer, with `AddressSanitizer` on by default) through `cargo bolero`.
//!
//! [bolero]: https://crates.io/crates/bolero
// bolero seeds its random engine from the OS RNG (getrandom), which does not
// build on wasm targets (see Cargo.toml).
#![cfg(not(target_family = "wasm"))]

mod bolero_support;

use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::hash_map::DefaultHasher;
use std::fmt::Write as _;
use std::hash::{Hash, Hasher};
use std::ops::Bound;
use std::panic::{self, AssertUnwindSafe};
use std::sync::Arc;

use bolero::{Driver, TypeGenerator, ValueGenerator, check, produce};
use bolero_support::{Data, MAX_INPUT_LEN, SHRINK_TIME, index, range};
use cord_rs::{__internal as internal, Cord, CordBuffer, MemoryAccounting};

/// Number of cords (and oracles) an operation sequence works on.
const SLOTS: u8 = 4;

/// Upper bound (exclusive) on the operations in one input, and on the deep
/// checks interleaved with them. This shapes how bolero decodes input bytes,
/// so it must not vary by configuration (Miri included): a saved crash input
/// has to decode to the same case everywhere it is replayed.
const MAX_STEPS: usize = 120;

/// Random inputs per `cargo test` run when `BOLERO_RANDOM_ITERATIONS` is unset.
/// Under Miri, which interprets every step, this test only replays saved crash
/// inputs, and `miri_short_sequences` does the random run instead. The 0 here
/// only avoids generating inputs that would be skipped: `BOLERO_RANDOM_ITERATIONS`
/// takes precedence over it, so [`bolero_support::replays_here`] is what keeps
/// full-length random cases out of Miri.
const ITERATIONS: usize = if cfg!(miri) { 0 } else { 200 };

/// Upper bound (exclusive) on the operations in `miri_short_sequences`'s
/// inputs. Full-length sequences build cords large enough that 2 cases take
/// Miri over 20 minutes; 8 cases of these take about 5.
const MIRI_MAX_STEPS: usize = 24;

/// Random inputs for `miri_short_sequences` (`BOLERO_RANDOM_ITERATIONS`
/// overrides).
const MIRI_ITERATIONS: usize = 8;

/// Most bytes `deep_check`'s byte-by-byte checks (`Debug`, iterating from
/// both ends) look at: a window of the cord, not all of it.
const WINDOW: usize = 64 << 10;

/// Both cross-chunk search and the slice oracle can do quadratic work on
/// repetitive inputs. A single near miss on a multi-megabyte cord can take
/// minutes under libFuzzer, exhausting its budget during corpus replay (#90).
const SEARCH_WINDOW: usize = 8 << 10;

/// Cap on any one cord's length. A short sequence that keeps appending a cord
/// to itself doubles it every step, which would soon run the oracles (and the
/// deep checks' copies) out of memory, and the fuzzer would report that as a
/// crash. A growth operation whose result would exceed the cap is skipped. In
/// random runs no cord gets near it (the longest in 2000 cases was about
/// 1 MiB); it only stops the fuzzer's runaway doubling.
const MAX_CORD_LEN: usize = 4 << 20;

/// Index of one of the `SLOTS` cords.
#[derive(Debug, Clone, Copy)]
struct Slot(u8);

impl TypeGenerator for Slot {
    fn generate<D: Driver>(driver: &mut D) -> Option<Self> {
        Some(Slot((0..SLOTS).generate(driver)?))
    }
}

/// The payload for `ExtendBytes`, which feeds the cord one byte at a time, so
/// it stays short.
#[derive(Debug, Clone, Copy)]
struct ShortData(Data);

impl TypeGenerator for ShortData {
    fn generate<D: Driver>(driver: &mut D) -> Option<Self> {
        Some(ShortData(Data::generate_with_len(&(0u16..700), driver)?))
    }
}

/// How `Convert` turns its bytes into a cord: every public way of building
/// one from bytes that the other operations do not already use. The
/// string-based ways take the bytes through `String::from_utf8_lossy`, so
/// the oracle is the lossy string's bytes.
#[derive(Debug, Clone, Copy, TypeGenerator)]
enum Source {
    Vec,
    BoxSlice,
    String,
    BoxStr,
    ArcSlice,
    ArcStr,
    ArcVec,
    ArcString,
    CowBytes {
        owned: bool,
    },
    CowStr {
        owned: bool,
    },
    /// `Cord::from_static`, over a window of [`STATIC`].
    Static,
    CopyFromSlice,
    FromStr,
    /// `fmt::Write`; in append mode it writes straight into the target.
    FmtWrite,
    /// `FromIterator<u8>`.
    CollectBytes,
    /// `FromIterator<Vec<u8>>`, the bytes split into pieces.
    CollectPieces,
    /// `From<bytes::Bytes>` (a `Vec` without the `bytes` feature).
    Bytes,
}

/// What `IntoOwned` converts a cord into.
#[derive(Debug, Clone, Copy, TypeGenerator)]
enum Owned {
    Vec,
    BoxSlice,
    String,
}

/// The `size_hint` `Deserialize`'s sequence reports, relative to the true
/// length where that matters: serde's hint is only a hint, and the visitor
/// must build the same cord whatever it says.
#[derive(Debug, Clone, Copy, TypeGenerator)]
enum Hint {
    None,
    Exact,
    Under(u16),
    Over(u16),
    Raw(u32),
}

impl Hint {
    fn resolve(self, len: usize) -> Option<usize> {
        match self {
            Hint::None => None,
            Hint::Exact => Some(len),
            Hint::Under(n) => Some(len.saturating_sub(usize::from(n))),
            Hint::Over(n) => Some(len + usize::from(n)),
            Hint::Raw(n) => Some(n as usize),
        }
    }
}

/// Backing for `Source::Static`: `Cord::from_static` needs `'static` bytes,
/// and leaking a fresh allocation per operation would read as a leak under
/// the fuzzer's sanitizer.
const STATIC_LEN: usize = 8192;
static STATIC: [u8; STATIC_LEN] = {
    let mut bytes = [0u8; STATIC_LEN];
    let mut i = 0;
    while i < STATIC_LEN {
        bytes[i] = (i.wrapping_mul(31) ^ (i >> 7)).to_le_bytes()[0];
        i += 1;
    }
    bytes
};

/// The unwind payload `ExtendUnwind`'s iterator raises. It unwinds with
/// `resume_unwind`, which skips the panic hook: bolero's hook records every
/// panic as a test failure.
struct Unwind;

/// `t` is the slot an operation writes to, `s` the slot it reads from.
/// Positions (`frac`, `a`, `b`) are fractions of the current length, scaled
/// from the full `u32` range by [`index`].
#[derive(Debug, Clone, TypeGenerator)]
enum Op {
    AppendSlice {
        t: Slot,
        data: Data,
    },
    AppendOwned {
        t: Slot,
        data: Data,
    },
    AppendOwner {
        t: Slot,
        data: Data,
    },
    AppendCord {
        t: Slot,
        s: Slot,
    },
    AppendOwnedClone {
        t: Slot,
        s: Slot,
    },
    AppendBuffer {
        t: Slot,
        data: Data,
        reuse: bool,
    },
    PrependSlice {
        t: Slot,
        data: Data,
    },
    PrependOwned {
        t: Slot,
        data: Data,
    },
    PrependOwner {
        t: Slot,
        data: Data,
    },
    PrependCord {
        t: Slot,
        s: Slot,
    },
    PrependOwnedClone {
        t: Slot,
        s: Slot,
    },
    Advance {
        t: Slot,
        frac: u32,
    },
    Truncate {
        t: Slot,
        frac: u32,
    },
    Slice {
        t: Slot,
        s: Slot,
        a: u32,
        b: u32,
    },
    SplitOff {
        t: Slot,
        s: Slot,
        frac: u32,
    },
    SplitTo {
        t: Slot,
        s: Slot,
        frac: u32,
    },
    Clone {
        t: Slot,
        s: Slot,
    },
    FromOwner {
        t: Slot,
        data: Data,
    },
    Clear {
        t: Slot,
    },
    MakeContiguous {
        t: Slot,
    },
    CursorRead {
        t: Slot,
        s: Slot,
        a: u32,
        b: u32,
    },
    ExtendBytes {
        t: Slot,
        data: ShortData,
    },
    /// Builds a cord from `data` through `source`; appends it to the target,
    /// or replaces the target with it.
    Convert {
        t: Slot,
        data: Data,
        source: Source,
        append: bool,
    },
    /// Converts slot `s` into an owned `into`, by value, or from a clone
    /// when `keep` (so the conversion must not take over a buffer the kept
    /// cord still uses), then makes the target a cord of the result again.
    IntoOwned {
        t: Slot,
        s: Slot,
        into: Owned,
        keep: bool,
    },
    /// The same round trip through `bytes::Bytes`.
    BytesRoundTrip {
        t: Slot,
        s: Slot,
        keep: bool,
    },
    /// `bytes::Buf` on a clone of slot `s`: advance to `a`, check `chunk`,
    /// then `copy_to_bytes` up to `b` into the target.
    BufRead {
        t: Slot,
        s: Slot,
        a: u32,
        b: u32,
    },
    /// `Extend<u8>` with an iterator that unwinds after `at` bytes (if `at`
    /// is within the data): the bytes it yielded must still be appended.
    ExtendUnwind {
        t: Slot,
        data: ShortData,
        at: u16,
    },
    /// Deserializes `data` from a byte sequence with the given `size_hint`,
    /// failing at element `fail` if that is within the data.
    Deserialize {
        t: Slot,
        data: Data,
        hint: Hint,
        fail: Option<u16>,
    },
    /// `Serialize` slot `s` to JSON and deserialize it into the target.
    SerdeRoundTrip {
        t: Slot,
        s: Slot,
    },
}

impl Op {
    /// The slot a growth operation writes to and the most bytes it can add to
    /// it, given the current oracles; `None` for operations that do not grow
    /// their target (they replace it, or shrink or only read it).
    fn growth(&self, oracles: &[Vec<u8>]) -> Option<(usize, usize)> {
        let slot = |slot: Slot| usize::from(slot.0);
        let data_len = |data: Data| usize::from(data.len);
        match *self {
            Op::AppendSlice { t, data }
            | Op::AppendOwned { t, data }
            | Op::AppendOwner { t, data }
            | Op::AppendBuffer { t, data, .. }
            | Op::PrependSlice { t, data }
            | Op::PrependOwned { t, data }
            | Op::PrependOwner { t, data }
            | Op::ExtendBytes { t, data: ShortData(data) }
            | Op::ExtendUnwind { t, data: ShortData(data), .. } => Some((slot(t), data_len(data))),
            // A lossy string replaces each invalid byte with three.
            Op::Convert { t, data, append: true, .. } => Some((slot(t), 3 * data_len(data))),
            Op::AppendCord { t, s }
            | Op::AppendOwnedClone { t, s }
            | Op::PrependCord { t, s }
            | Op::PrependOwnedClone { t, s } => Some((slot(t), oracles[slot(s)].len())),
            Op::Advance { .. }
            | Op::Truncate { .. }
            | Op::Slice { .. }
            | Op::SplitOff { .. }
            | Op::SplitTo { .. }
            | Op::Clone { .. }
            | Op::FromOwner { .. }
            | Op::Clear { .. }
            | Op::MakeContiguous { .. }
            | Op::CursorRead { .. }
            | Op::Convert { append: false, .. }
            | Op::IntoOwned { .. }
            | Op::BytesRoundTrip { .. }
            | Op::BufRead { .. }
            | Op::Deserialize { .. }
            | Op::SerdeRoundTrip { .. } => None,
        }
    }
}

/// `Input` with shorter sequences, for the random run under Miri. A separate
/// type (and test) rather than a Miri-specific `MAX_STEPS`, so that `Input`
/// decodes saved bytes the same way everywhere.
#[derive(Debug, Clone, TypeGenerator)]
struct ShortInput {
    #[generator(produce::<Vec<Op>>().with().len(1usize..MIRI_MAX_STEPS))]
    ops: Vec<Op>,
    #[generator(produce::<Vec<(u32, u32)>>().with().len(1usize..MIRI_MAX_STEPS))]
    checks: Vec<(u32, u32)>,
}

/// One test case: the operations to apply, and the positions for the deep
/// check that follows step `i` (for each `i < checks.len()`).
#[derive(Debug, Clone, TypeGenerator)]
struct Input {
    #[generator(produce::<Vec<Op>>().with().len(1usize..MAX_STEPS))]
    ops: Vec<Op>,
    #[generator(produce::<Vec<(u32, u32)>>().with().len(1usize..MAX_STEPS))]
    checks: Vec<(u32, u32)>,
}

#[derive(Debug)]
struct ModelOwner(Box<[u8]>);

impl AsRef<[u8]> for ModelOwner {
    fn as_ref(&self) -> &[u8] {
        &self.0
    }
}

fn hash<H: Hash>(h: &H) -> u64 {
    let mut s = DefaultHasher::new();
    h.hash(&mut s);
    s.finish()
}

fn check(cord: &Cord, expected: &[u8], step: usize) {
    if let Err(e) = internal::validate(cord) {
        panic!("step {step}: invalid tree: {e}\n{}", internal::dump(cord, false));
    }
    assert_eq!(cord.len(), expected.len(), "step {step}: len");
    assert!(cord == expected, "step {step}: content differs");
    let joined: Vec<u8> = cord
        .chunks()
        .inspect(|c| assert!(!c.is_empty(), "step {step}: empty chunk"))
        .flatten()
        .copied()
        .collect();
    assert_eq!(joined, expected, "step {step}: chunks");
    if let Some(flat) = cord.as_contiguous() {
        assert_eq!(flat, expected, "step {step}: as_contiguous");
    }
}

/// Center the search on the generated slice start, sliding the window
/// inward at either end. Short cords keep their original search ranges.
fn search_window(len: usize, x: usize) -> std::ops::Range<usize> {
    let size = len.min(SEARCH_WINDOW);
    let start = x.saturating_sub(size / 2).min(len - size);
    start..start + size
}

fn deep_check(cord: &Cord, expected: &[u8], step: usize, a: u32, b: u32) {
    let len = expected.len();
    assert_eq!(cord.to_vec(), expected, "step {step}: to_vec");
    let bytes: Vec<u8> = cord.bytes().collect();
    assert_eq!(bytes, expected, "step {step}: bytes()");
    if len > 0 {
        let i = index(a, len - 1);
        assert_eq!(cord[i], expected[i], "step {step}: index {i}");
        assert_eq!(cord.get(i), Some(expected[i]));
    }
    assert_eq!(cord.get(len), None);
    let (x, y) = range(a, b, len);
    let sub = cord.slice(x..y);
    assert!(sub == expected[x..y], "step {step}: slice {x}..{y}");
    assert!(cord.starts_with(&expected[..x]), "step {step}: starts_with");
    assert!(cord.ends_with(&expected[y..]), "step {step}: ends_with");

    let window = search_window(len, x);
    let haystack = cord.slice(window.clone());
    let flat = &expected[window];
    let (lo, hi) = range(a, b, flat.len());
    let needle = &flat[lo..hi];
    let oracle =
        if needle.is_empty() { Some(0) } else { flat.windows(needle.len()).position(|w| w == needle) };
    assert_eq!(haystack.find(needle), oracle, "step {step}: find {lo}..{hi}");
    assert_eq!(haystack.find(&haystack.slice(lo..hi)), oracle, "step {step}: find cord {lo}..{hi}");
    assert_eq!(haystack.contains(needle), oracle.is_some());

    // The checks above only ever probe genuine prefixes/suffixes/substrings
    // of `expected`, so an implementation that just returned `true`
    // unconditionally would pass them. Corrupt each one (flip a byte, or
    // extend an empty needle past the boundary) and compare against the
    // `Vec` oracle's real (often negative) answer instead of a fixed
    // expectation.
    let mutate = |mut bytes: Vec<u8>| -> Vec<u8> {
        if bytes.is_empty() {
            bytes.push(0xA5); // extend an empty needle past the boundary
        } else {
            let mid = bytes.len() / 2;
            bytes[mid] ^= 0xFF; // flip a byte partway through
        }
        bytes
    };
    let bad_prefix = mutate(expected[..x].to_vec());
    assert_eq!(
        cord.starts_with(&bad_prefix),
        expected.starts_with(&bad_prefix[..]),
        "step {step}: starts_with mutated"
    );
    let bad_suffix = mutate(expected[y..].to_vec());
    assert_eq!(
        cord.ends_with(&bad_suffix),
        expected.ends_with(&bad_suffix[..]),
        "step {step}: ends_with mutated"
    );
    let bad_needle = mutate(needle.to_vec());
    let bad_oracle = flat.windows(bad_needle.len()).position(|w| w == bad_needle);
    assert_eq!(haystack.find(&bad_needle), bad_oracle, "step {step}: find mutated {lo}..{hi}");
    assert_eq!(haystack.contains(&bad_needle), bad_oracle.is_some(), "step {step}: contains mutated");

    let rebuilt = Cord::from(expected);
    assert_eq!(hash(cord), hash(&rebuilt), "step {step}: hash");
    assert_eq!(cord.cmp(&rebuilt), std::cmp::Ordering::Equal);
    let mut copy = vec![0u8; len / 2];
    assert_eq!(cord.copy_prefix_to(&mut copy), len / 2);
    assert_eq!(&copy[..], &expected[..len / 2]);
    assert_eq!(
        String::try_from(cord.clone()).ok(),
        String::from_utf8(expected.to_vec()).ok(),
        "step {step}: string"
    );

    check_comparisons(cord, expected, step, [&bad_prefix, &bad_needle, &bad_suffix]);
    check_ranges(cord, expected, step, x, y);
    check_window(cord, expected, step, (x, y), a ^ b.rotate_left(16));
    check_memory_usage(cord, step);
}

#[test]
fn cord_matches_vec_oracle() {
    check!()
        .with_type::<Input>()
        .with_iterations(ITERATIONS)
        .with_max_len(MAX_INPUT_LEN)
        .with_shrink_time(SHRINK_TIME)
        .for_each(|input: &Input| {
            if bolero_support::replays_here() {
                run(&input.ops, &input.checks);
            }
        });
}

#[test]
#[cfg_attr(not(miri), ignore = "Miri's random run; natively, `cord_matches_vec_oracle` covers it")]
fn miri_short_sequences() {
    check!()
        .with_type::<ShortInput>()
        .with_iterations(MIRI_ITERATIONS)
        .with_max_len(MAX_INPUT_LEN)
        .with_shrink_time(SHRINK_TIME)
        .for_each(|input: &ShortInput| run(&input.ops, &input.checks));
}

fn prepended(data: Vec<u8>, rest: &[u8]) -> Vec<u8> {
    let mut o = data;
    o.extend_from_slice(rest);
    o
}

/// `data` as a string, invalid UTF-8 replaced: the string-based sources'
/// input.
fn lossy(data: &[u8]) -> String {
    String::from_utf8_lossy(data).into_owned()
}

/// Builds a cord from `data` through `source`; returns it with its oracle.
fn build(source: Source, data: Data) -> (Cord, Vec<u8>) {
    let bytes = data.bytes();
    let string = || lossy(&bytes);
    match source {
        Source::Vec => (Cord::from(bytes.clone()), bytes),
        Source::BoxSlice => (Cord::from(bytes.clone().into_boxed_slice()), bytes),
        Source::String => (Cord::from(string()), string().into_bytes()),
        Source::BoxStr => (Cord::from(string().into_boxed_str()), string().into_bytes()),
        Source::ArcSlice => (Cord::from(Arc::<[u8]>::from(&bytes[..])), bytes),
        Source::ArcStr => (Cord::from(Arc::<str>::from(string())), string().into_bytes()),
        Source::ArcVec => (Cord::from(Arc::new(bytes.clone())), bytes),
        Source::ArcString => (Cord::from(Arc::new(string())), string().into_bytes()),
        Source::CowBytes { owned: false } => (Cord::from(Cow::Borrowed(&bytes[..])), bytes),
        Source::CowBytes { owned: true } => (Cord::from(Cow::<[u8]>::Owned(bytes.clone())), bytes),
        Source::CowStr { owned: false } => (Cord::from(Cow::Borrowed(&string()[..])), string().into_bytes()),
        Source::CowStr { owned: true } => (Cord::from(Cow::<str>::Owned(string())), string().into_bytes()),
        Source::Static => {
            let len = usize::from(data.len).min(STATIC_LEN);
            let start = data.seed as usize % (STATIC_LEN - len + 1);
            let window: &'static [u8] = &STATIC[start..start + len];
            (Cord::from_static(window), window.to_vec())
        }
        Source::CopyFromSlice => (Cord::copy_from_slice(&bytes), bytes),
        Source::FromStr => {
            let cord: Cord = string().parse().expect("FromStr is infallible");
            (cord, string().into_bytes())
        }
        Source::FmtWrite => {
            let mut cord = Cord::new();
            write!(cord, "{}", string()).expect("fmt::Write for Cord is infallible");
            (cord, string().into_bytes())
        }
        Source::CollectBytes => (bytes.iter().copied().collect(), bytes),
        Source::CollectPieces => {
            let piece = 1 + data.seed as usize % 700;
            (bytes.chunks(piece).map(<[u8]>::to_vec).collect(), bytes)
        }
        #[cfg(feature = "bytes")]
        Source::Bytes => (Cord::from(bytes::Bytes::from(bytes.clone())), bytes),
        #[cfg(not(feature = "bytes"))]
        Source::Bytes => (Cord::from(bytes.clone()), bytes),
    }
}

/// A serde `Deserializer` handing over a byte sequence element by element,
/// with a chosen `size_hint` and optionally an error partway: unlike
/// `serde_json`'s (which give no hint), it can report a wrong length.
#[cfg(feature = "serde")]
mod byte_seq {
    use serde::de::value::Error;
    use serde::de::{self, DeserializeSeed, IntoDeserializer, SeqAccess, Visitor};

    pub(crate) struct ByteSeq<'a> {
        pub(crate) bytes: &'a [u8],
        pub(crate) hint: Option<usize>,
        pub(crate) fail_at: Option<usize>,
    }

    impl<'de> de::Deserializer<'de> for ByteSeq<'_> {
        type Error = Error;

        fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
            visitor.visit_seq(Access { seq: self, next: 0 })
        }

        serde::forward_to_deserialize_any! {
            bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
            bytes byte_buf option unit unit_struct newtype_struct seq tuple
            tuple_struct map struct enum identifier ignored_any
        }
    }

    struct Access<'a> {
        seq: ByteSeq<'a>,
        next: usize,
    }

    impl<'de> SeqAccess<'de> for Access<'_> {
        type Error = Error;

        fn next_element_seed<T: DeserializeSeed<'de>>(&mut self, seed: T) -> Result<Option<T::Value>, Error> {
            if self.seq.fail_at == Some(self.next) {
                return Err(de::Error::custom("injected failure"));
            }
            let Some(&byte) = self.seq.bytes.get(self.next) else { return Ok(None) };
            self.next += 1;
            seed.deserialize(byte.into_deserializer()).map(Some)
        }

        fn size_hint(&self) -> Option<usize> {
            self.seq.hint
        }
    }
}

/// Comparisons with the non-cord types, both ways round, against the
/// slice's own ordering: on the real bytes and on `bad`, the corrupted
/// prefix, needle and suffix `deep_check` builds.
fn check_comparisons(cord: &Cord, expected: &[u8], step: usize, bad: [&[u8]; 3]) {
    let [bad_prefix, bad_needle, bad_suffix] = bad;
    assert_eq!(cord.compare(expected), Ordering::Equal, "step {step}: compare slice");
    assert_eq!(cord.compare(bad_needle), expected.cmp(bad_needle), "step {step}: compare needle");
    assert_eq!(cord.partial_cmp(bad_prefix), Some(expected.cmp(bad_prefix)), "step {step}: partial_cmp");
    assert!(*expected == *cord && expected.to_vec() == *cord, "step {step}: slice == cord");
    assert_eq!(
        bad_suffix.to_vec().partial_cmp(cord),
        Some(bad_suffix.cmp(expected)),
        "step {step}: Vec vs cord"
    );
    let mut head = [0u8; 4];
    let n = expected.len().min(4);
    head[..n].copy_from_slice(&expected[..n]);
    assert_eq!(cord.compare(&head), expected.cmp(&head[..]), "step {step}: compare array");
    if let Ok(text) = std::str::from_utf8(expected) {
        assert!(*cord == *text && cord.compare(text) == Ordering::Equal, "step {step}: str");
    }
}

/// Every range form of `get` and `slice` at `x..y`, and ranges out of
/// bounds.
fn check_ranges(cord: &Cord, expected: &[u8], step: usize, x: usize, y: usize) {
    let len = expected.len();
    let same = |c: Option<Cord>, want: &[u8]| c.is_some_and(|c| c == *want);
    assert!(same(cord.get(x..y), &expected[x..y]), "step {step}: get {x}..{y}");
    assert!(same(cord.get(..y), &expected[..y]), "step {step}: get ..{y}");
    assert!(same(cord.get(x..), &expected[x..]), "step {step}: get {x}..");
    assert!(same(cord.get(..), expected), "step {step}: get ..");
    // Starts at x + 1, so past the end (None) when x == len, even when the
    // cord is empty.
    let excluded = cord.get((Bound::Excluded(x), Bound::Unbounded));
    assert!(
        match (excluded, expected.get(x + 1..)) {
            (Some(got), Some(want)) => got == *want,
            (got, want) => got.is_none() && want.is_none(),
        },
        "step {step}: get ({x}, unbounded) excluding the start"
    );
    if y > x {
        assert!(same(cord.get(x..=y - 1), &expected[x..y]), "step {step}: get {x}..={}", y - 1);
        assert!(same(cord.get(..=y - 1), &expected[..y]), "step {step}: get ..={}", y - 1);
        assert!(cord.get(y..x).is_none(), "step {step}: get {y}..{x} (reversed)");
    }
    assert!(cord.get(x..len + 1).is_none() && cord.get(..=len).is_none(), "step {step}: get past the end");
    assert!(cord.slice(..y) == expected[..y] && cord.slice(x..) == expected[x..], "step {step}: slice forms");
    assert!(cord.slice(..) == *expected, "step {step}: slice ..");
}

/// `Debug` and iterating from both ends, byte by byte: on a window of at
/// most `WINDOW` bytes starting at `x` (up to `y`), not the whole cord,
/// since on multi-megabyte cords they would push a long input past
/// libFuzzer's timeout. The window is itself a slice, so its first and last
/// chunks are partial. Only the chunk-level reverse walk covers the whole
/// cord.
fn check_window(cord: &Cord, expected: &[u8], step: usize, (x, y): (usize, usize), pattern: u32) {
    let end = y.min(x + WINDOW);
    let window = cord.slice(x..end);
    let window_expected = &expected[x..end];
    assert_eq!(
        format!("{window:?}"),
        format!("b\"{}\"", window_expected.escape_ascii()),
        "step {step}: Debug"
    );
    check_both_ends(&window, window_expected, step, pattern);
    let whole_back: Vec<u8> = cord.chunks().rev().flat_map(|c| c.iter().rev()).copied().collect();
    assert!(whole_back.iter().eq(expected.iter().rev()), "step {step}: chunks().rev()");
}

/// `Deserialize` promises the same chunking as `Cord::from(&[u8])` of the
/// same bytes whatever length hint the format reports, so the same chunk
/// lengths and the same allocation sizes.
#[cfg(feature = "serde")]
fn check_like_from_slice(cord: &Cord, data: &[u8], step: usize) {
    let reference = Cord::from(data);
    let lens = |c: &Cord| c.chunks().map(<[u8]>::len).collect::<Vec<_>>();
    assert_eq!(lens(cord), lens(&reference), "step {step}: deserialized chunking");
    assert_eq!(
        cord.estimated_memory_usage(MemoryAccounting::Total),
        reference.estimated_memory_usage(MemoryAccounting::Total),
        "step {step}: deserialized allocation sizes"
    );
}

/// Iterates `cord`'s chunks and bytes from both ends at once, taking from
/// the front or the back as the bits of `pattern` say, and checks that the
/// two halves meet exactly: every byte once, in order, no empty chunk, and
/// `Bytes::len` right throughout.
fn check_both_ends(cord: &Cord, expected: &[u8], step: usize, pattern: u32) {
    assert!(cord.bytes().rev().eq(expected.iter().rev().copied()), "step {step}: bytes().rev()");

    let mut chunks = cord.chunks();
    let (mut front, mut back) = (Vec::new(), Vec::new());
    for i in 0.. {
        let chunk = if pattern.rotate_left(i) & 1 == 0 { chunks.next() } else { chunks.next_back() };
        let Some(chunk) = chunk else { break };
        assert!(!chunk.is_empty(), "step {step}: empty chunk from both ends");
        if pattern.rotate_left(i) & 1 == 0 { front.push(chunk) } else { back.push(chunk) }
    }
    assert!(chunks.next().is_none() && chunks.next_back().is_none(), "step {step}: chunks not fused");
    let joined: Vec<u8> = front.into_iter().chain(back.into_iter().rev()).flatten().copied().collect();
    assert_eq!(joined, expected, "step {step}: chunks from both ends");

    // `nth` skips through the chunks between the two ends (`advance_bytes`
    // with a back position set), which plain `next`/`next_back` never do.
    // Chunk boundaries, so that some skips land exactly on, just before or
    // just after one: where an off-by-one in skipping would show.
    let boundaries: Vec<usize> = cord
        .chunks()
        .scan(0, |end, chunk| {
            *end += chunk.len();
            Some(*end)
        })
        .collect();
    let mut bytes = cord.bytes();
    let (mut lo, mut hi) = (0, expected.len());
    for i in 0.. {
        assert_eq!(bytes.len(), hi - lo, "step {step}: bytes().len() from both ends");
        match pattern.rotate_right(2 * i) & 3 {
            0 | 1 => {
                let Some(b) = bytes.next() else { break };
                assert_eq!(b, expected[lo], "step {step}: bytes().next() at {lo}");
                lo += 1;
            }
            2 => {
                let Some(b) = bytes.next_back() else { break };
                hi -= 1;
                assert_eq!(b, expected[hi], "step {step}: bytes().next_back() at {hi}");
            }
            _ => {
                // Mixed in u64: in usize this overflows on 32-bit targets,
                // and u64 keeps the skips the same on every pointer width.
                let random =
                    usize::try_from((u64::from(i) * 7919 + u64::from(pattern)) % 5000).expect("below 5000");
                let next_boundary = boundaries.iter().find(|&&end| end > lo).map_or(random, |&end| end - lo);
                let skip = match (i as usize + random) % 4 {
                    0 => random,
                    1 => next_boundary,
                    2 => next_boundary.saturating_sub(1),
                    _ => next_boundary + 1,
                };
                let got = bytes.nth(skip);
                if lo + skip < hi {
                    assert_eq!(got, Some(expected[lo + skip]), "step {step}: bytes().nth({skip}) at {lo}");
                    lo += skip + 1;
                } else {
                    assert_eq!(got, None, "step {step}: bytes().nth({skip}) past the back at {lo}");
                    lo = hi;
                    break;
                }
            }
        }
    }
    assert_eq!(lo, hi, "step {step}: bytes from both ends did not meet");
    assert!(bytes.next().is_none() && bytes.next_back().is_none(), "step {step}: bytes not fused");
}

/// `estimated_memory_usage` has no exact oracle, but every mode must walk
/// any tree the operations build without failing, and the modes must
/// agree with each other: deduplicating or splitting shared memory never
/// counts more than counting it in full, and a clone shares rather than
/// adds memory.
fn check_memory_usage(cord: &Cord, step: usize) {
    let usage = |c: &Cord| {
        (
            c.estimated_memory_usage(MemoryAccounting::Total),
            c.estimated_memory_usage(MemoryAccounting::TotalMorePrecise),
            c.estimated_memory_usage(MemoryAccounting::FairShare),
        )
    };
    let (total, precise, fair) = usage(cord);
    let base = std::mem::size_of::<Cord>();
    assert!(precise >= base && fair >= base, "step {step}: memory usage below the cord itself");
    assert!(precise <= total, "step {step}: TotalMorePrecise {precise} > Total {total}");
    assert!(fair <= total, "step {step}: FairShare {fair} > Total {total}");
    assert!(
        total >= base + cord.len() || cord.len() <= 15,
        "step {step}: Total {total} below the bytes held"
    );
    let clone = cord.clone();
    let (clone_total, clone_precise, clone_fair) = usage(&clone);
    assert_eq!((clone_total, clone_precise), (total, precise), "step {step}: a clone's usage differs");
    assert!(clone_fair <= fair, "step {step}: sharing raised FairShare");
}

#[expect(clippy::too_many_lines, reason = "one match arm per operation")]
// `allow`, not `expect`: clippy 1.100 no longer reports these assignments, but
// earlier versions do.
#[allow(
    clippy::assigning_clones,
    reason = "`t` and `s` index the same `Vec` and may be equal, so `clone_from` cannot borrow both"
)]
fn run(ops: &[Op], checks: &[(u32, u32)]) {
    let slot = |slot: Slot| usize::from(slot.0);
    let mut cords: Vec<Cord> = (0..SLOTS).map(|_| Cord::new()).collect();
    let mut oracles: Vec<Vec<u8>> = vec![Vec::new(); usize::from(SLOTS)];
    for (step, op) in ops.iter().enumerate() {
        if let Some((t, added)) = op.growth(&oracles)
            && oracles[t].len() + added > MAX_CORD_LEN
        {
            continue;
        }
        let t = match *op {
            Op::AppendSlice { t, data } => {
                let (t, data) = (slot(t), data.bytes());
                cords[t].append(&data[..]);
                oracles[t].extend_from_slice(&data);
                t
            }
            Op::AppendOwned { t, data } => {
                let (t, data) = (slot(t), data.bytes());
                cords[t].append(data.clone());
                oracles[t].extend_from_slice(&data);
                t
            }
            Op::AppendOwner { t, data } => {
                let (t, data) = (slot(t), data.bytes());
                cords[t].append(Cord::from_owner(ModelOwner(data.clone().into_boxed_slice())));
                oracles[t].extend_from_slice(&data);
                t
            }
            Op::AppendCord { t, s } => {
                let (t, s) = (slot(t), slot(s));
                let src = cords[s].clone();
                cords[t].append(&src);
                let o = oracles[s].clone();
                oracles[t].extend_from_slice(&o);
                t
            }
            Op::AppendOwnedClone { t, s } => {
                let (t, s) = (slot(t), slot(s));
                let src = cords[s].clone();
                cords[t].append(src);
                let o = oracles[s].clone();
                oracles[t].extend_from_slice(&o);
                t
            }
            Op::AppendBuffer { t, data, reuse } => {
                let (t, data) = (slot(t), data.bytes());
                let mut buffer = if reuse {
                    cords[t].take_append_buffer(data.len())
                } else {
                    CordBuffer::with_capacity(data.len())
                };
                let n = buffer.put_slice_partial(&data);
                cords[t].append(buffer);
                oracles[t].extend_from_slice(&data[..n]);
                t
            }
            Op::PrependSlice { t, data } => {
                let (t, data) = (slot(t), data.bytes());
                cords[t].prepend(&data[..]);
                oracles[t] = prepended(data, &oracles[t]);
                t
            }
            Op::PrependOwned { t, data } => {
                let (t, data) = (slot(t), data.bytes());
                cords[t].prepend(data.clone());
                oracles[t] = prepended(data, &oracles[t]);
                t
            }
            Op::PrependOwner { t, data } => {
                let (t, data) = (slot(t), data.bytes());
                cords[t].prepend(Cord::from_owner(ModelOwner(data.clone().into_boxed_slice())));
                oracles[t] = prepended(data, &oracles[t]);
                t
            }
            Op::PrependCord { t, s } => {
                let (t, s) = (slot(t), slot(s));
                let src = cords[s].clone();
                cords[t].prepend(&src);
                oracles[t] = prepended(oracles[s].clone(), &oracles[t]);
                t
            }
            Op::PrependOwnedClone { t, s } => {
                let (t, s) = (slot(t), slot(s));
                let src = cords[s].clone();
                cords[t].prepend(src);
                oracles[t] = prepended(oracles[s].clone(), &oracles[t]);
                t
            }
            Op::Advance { t, frac } => {
                let t = slot(t);
                let n = index(frac, oracles[t].len());
                cords[t].advance(n);
                oracles[t].drain(..n);
                t
            }
            Op::Truncate { t, frac } => {
                let t = slot(t);
                let n = index(frac, oracles[t].len());
                cords[t].truncate(n);
                oracles[t].truncate(n);
                t
            }
            Op::Slice { t, s, a, b } => {
                let (t, s) = (slot(t), slot(s));
                let (x, y) = range(a, b, oracles[s].len());
                cords[t] = cords[s].slice(x..y);
                oracles[t] = oracles[s][x..y].to_vec();
                t
            }
            Op::SplitOff { t, s, frac } => {
                let (t, s) = (slot(t), slot(s));
                let n = index(frac, oracles[s].len());
                let tail = cords[s].split_off(n);
                let otail = oracles[s].split_off(n);
                check(&cords[s], &oracles[s], step);
                cords[t] = tail;
                oracles[t] = otail;
                t
            }
            Op::SplitTo { t, s, frac } => {
                let (t, s) = (slot(t), slot(s));
                let n = index(frac, oracles[s].len());
                let head = cords[s].split_to(n);
                let ohead: Vec<u8> = oracles[s].drain(..n).collect();
                check(&cords[s], &oracles[s], step);
                cords[t] = head;
                oracles[t] = ohead;
                t
            }
            Op::Clone { t, s } => {
                let (t, s) = (slot(t), slot(s));
                cords[t] = cords[s].clone();
                oracles[t] = oracles[s].clone();
                t
            }
            Op::FromOwner { t, data } => {
                let (t, data) = (slot(t), data.bytes());
                cords[t] = Cord::from_owner(ModelOwner(data.clone().into_boxed_slice()));
                oracles[t] = data;
                t
            }
            Op::Clear { t } => {
                let t = slot(t);
                cords[t].clear();
                oracles[t].clear();
                t
            }
            Op::MakeContiguous { t } => {
                let t = slot(t);
                let flat = cords[t].make_contiguous().to_vec();
                assert_eq!(flat, oracles[t], "step {step}: make_contiguous");
                t
            }
            Op::CursorRead { t, s, a, b } => {
                let (t, s) = (slot(t), slot(s));
                let (x, y) = range(a, b, oracles[s].len());
                let mut cursor = cords[s].cursor();
                cursor.advance(x);
                let read = cursor.read_cord(y - x);
                assert_eq!(cursor.position(), y);
                assert_eq!(cursor.remaining(), oracles[s].len() - y);
                let rest: Vec<u8> = cursor.chunks().flatten().copied().collect();
                assert_eq!(rest, &oracles[s][y..], "step {step}: cursor rest");
                let rest_back: Vec<u8> =
                    cursor.chunks().rev().flat_map(|c| c.iter().rev()).copied().collect();
                assert!(
                    rest_back.iter().eq(oracles[s][y..].iter().rev()),
                    "step {step}: cursor rest backward"
                );
                cords[t] = read;
                oracles[t] = oracles[s][x..y].to_vec();
                t
            }
            Op::ExtendBytes { t, data } => {
                let (t, data) = (slot(t), data.0.bytes());
                cords[t].extend(data.iter().copied());
                oracles[t].extend_from_slice(&data);
                t
            }
            Op::Convert { t, data, source, append } => {
                let t = slot(t);
                if append && matches!(source, Source::FmtWrite) {
                    let string = lossy(&data.bytes());
                    write!(cords[t], "{string}").expect("fmt::Write for Cord is infallible");
                    oracles[t].extend_from_slice(string.as_bytes());
                } else {
                    let (cord, oracle) = build(source, data);
                    check(&cord, &oracle, step);
                    if append {
                        cords[t].append(cord);
                        oracles[t].extend_from_slice(&oracle);
                    } else {
                        cords[t] = cord;
                        oracles[t] = oracle;
                    }
                }
                t
            }
            Op::IntoOwned { t, s, into, keep } => {
                let (t, s) = (slot(t), slot(s));
                let oracle = oracles[s].clone();
                let cord = if keep { cords[s].clone() } else { std::mem::take(&mut cords[s]) };
                if !keep {
                    oracles[s].clear();
                }
                let owned = match into {
                    Owned::Vec => Vec::from(cord),
                    Owned::BoxSlice => Box::<[u8]>::from(cord).into_vec(),
                    Owned::String => match String::try_from(cord) {
                        Ok(string) => string.into_bytes(),
                        Err(e) => {
                            assert!(
                                std::str::from_utf8(&oracle).is_err(),
                                "step {step}: valid UTF-8 rejected"
                            );
                            e.into_bytes()
                        }
                    },
                };
                assert_eq!(owned, oracle, "step {step}: into {into:?}");
                // The source (kept or emptied) must be intact either way.
                check(&cords[s], &oracles[s], step);
                cords[t] = Cord::from(owned);
                oracles[t] = oracle;
                t
            }
            Op::BytesRoundTrip { t, s, keep } => {
                let (t, s) = (slot(t), slot(s));
                let oracle = oracles[s].clone();
                let cord = if keep { cords[s].clone() } else { std::mem::take(&mut cords[s]) };
                if !keep {
                    oracles[s].clear();
                }
                #[cfg(feature = "bytes")]
                let back = {
                    let shared = bytes::Bytes::from(cord);
                    assert!(shared == oracle[..], "step {step}: Bytes from cord");
                    assert!(shared == cords[s] || !keep, "step {step}: Bytes vs kept cord");
                    Cord::from(shared)
                };
                #[cfg(not(feature = "bytes"))]
                let back = Cord::from(Vec::from(cord));
                check(&cords[s], &oracles[s], step);
                cords[t] = back;
                oracles[t] = oracle;
                t
            }
            Op::BufRead { t, s, a, b } => {
                let (t, s) = (slot(t), slot(s));
                let (x, y) = range(a, b, oracles[s].len());
                #[cfg(feature = "bytes")]
                let read = {
                    use bytes::Buf;
                    let mut cord = cords[s].clone();
                    Buf::advance(&mut cord, x);
                    assert_eq!(Buf::remaining(&cord), oracles[s].len() - x, "step {step}: Buf::remaining");
                    let chunk = Buf::chunk(&cord);
                    assert!(oracles[s][x..].starts_with(chunk), "step {step}: Buf::chunk");
                    assert_eq!(chunk.is_empty(), x == oracles[s].len(), "step {step}: empty Buf::chunk");
                    let got = cord.copy_to_bytes(y - x);
                    assert!(got == oracles[s][x..y], "step {step}: copy_to_bytes");
                    assert!(cord == oracles[s][y..], "step {step}: Buf rest");
                    Cord::from(got)
                };
                #[cfg(not(feature = "bytes"))]
                let read = cords[s].slice(x..y);
                cords[t] = read;
                oracles[t] = oracles[s][x..y].to_vec();
                t
            }
            Op::ExtendUnwind { t, data, at } => {
                let (t, data) = (slot(t), data.0.bytes());
                let stop = usize::from(at) % (data.len() + 1);
                let iter = data.iter().enumerate().map(|(i, &byte)| {
                    if i == stop {
                        panic::resume_unwind(Box::new(Unwind));
                    }
                    byte
                });
                let result = panic::catch_unwind(AssertUnwindSafe(|| cords[t].extend(iter)));
                match result {
                    Ok(()) => assert_eq!(stop, data.len(), "step {step}: extend did not unwind"),
                    Err(payload) => assert!(payload.is::<Unwind>(), "step {step}: extend panicked itself"),
                }
                oracles[t].extend_from_slice(&data[..stop]);
                t
            }
            Op::Deserialize { t, data, hint, fail } => {
                let (t, data) = (slot(t), data.bytes());
                let fail_at = fail.map(usize::from).filter(|&at| at < data.len());
                #[cfg(feature = "serde")]
                {
                    use serde::Deserialize as _;
                    let seq = byte_seq::ByteSeq { bytes: &data, hint: hint.resolve(data.len()), fail_at };
                    match Cord::deserialize(seq) {
                        Ok(cord) => {
                            assert_eq!(fail_at, None, "step {step}: deserialize ignored an error");
                            check_like_from_slice(&cord, &data, step);
                            cords[t] = cord;
                            oracles[t] = data;
                        }
                        Err(_) => assert!(fail_at.is_some(), "step {step}: deserialize failed by itself"),
                    }
                }
                #[cfg(not(feature = "serde"))]
                {
                    let _ = (hint.resolve(data.len()), fail_at);
                    cords[t] = Cord::from(&data[..]);
                    oracles[t] = data;
                }
                t
            }
            Op::SerdeRoundTrip { t, s } => {
                let (t, s) = (slot(t), slot(s));
                #[cfg(feature = "serde")]
                let cord = {
                    let json = serde_json::to_vec(&cords[s]).expect("serialize a cord");
                    assert_eq!(json, serde_json::to_vec(&oracles[s]).unwrap(), "step {step}: serialize");
                    let cord = serde_json::from_slice::<Cord>(&json).expect("deserialize a cord");
                    check_like_from_slice(&cord, &oracles[s], step);
                    cord
                };
                #[cfg(not(feature = "serde"))]
                let cord = cords[s].clone();
                cords[t] = cord;
                oracles[t] = oracles[s].clone();
                t
            }
        };
        check(&cords[t], &oracles[t], step);
        if let Some(&(a, b)) = checks.get(step) {
            deep_check(&cords[t], &oracles[t], step, a, b);
        }
    }
    for i in 0..cords.len() {
        check(&cords[i], &oracles[i], usize::MAX);
        for j in 0..cords.len() {
            assert_eq!(cords[i].cmp(&cords[j]), oracles[i].cmp(&oracles[j]), "final cmp {i} {j}");
            assert_eq!(cords[i] == cords[j], oracles[i] == oracles[j]);
        }
    }
}

#[test]
fn search_window_is_bounded_and_reaches_both_ends() {
    for len in [0, SEARCH_WINDOW - 1, SEARCH_WINDOW, SEARCH_WINDOW + 1, MAX_CORD_LEN] {
        let size = len.min(SEARCH_WINDOW);
        assert_eq!(search_window(len, 0), 0..size);
        assert_eq!(search_window(len, len), len - size..len);
        let middle = search_window(len, len / 2);
        assert_eq!(middle.len(), size);
        assert_eq!(middle.start, len / 2 - size / 2);
    }
}

/// A cord appended to itself doubles every step; the cap must stop it well
/// before memory runs out, since the fuzzer finds such sequences quickly.
#[test]
#[cfg_attr(miri, ignore = "checks the harness's cap, not the cord; copying megabytes is too slow under Miri")]
fn self_append_growth_is_capped() {
    let data = Data { len: 20_000, seed: 1, narrow: false };
    let mut ops = vec![Op::AppendSlice { t: Slot(0), data }];
    ops.extend((1..MAX_STEPS).map(|_| Op::AppendCord { t: Slot(0), s: Slot(0) }));
    // No deep checks: the per-step checks are enough here, and keep it quick.
    run(&ops, &[]);
}
