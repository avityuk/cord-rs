//! Model test: random operation sequences on `Cord`s are checked against
//! `Vec<u8>` oracles, with tree validation after every step.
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

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::time::Duration;

use bolero::{Driver, TypeGenerator, ValueGenerator, check, produce};
use cord_rs::{__internal as internal, Cord, CordBuffer};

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
/// takes precedence over it, so [`replays_here`] is what keeps full-length
/// random cases out of Miri.
const ITERATIONS: usize = if cfg!(miri) { 0 } else { 200 };

/// Upper bound (exclusive) on the operations in `miri_short_sequences`'s
/// inputs. Full-length sequences build cords large enough that 2 cases take
/// Miri over 20 minutes; 8 cases of these take about 5.
const MIRI_MAX_STEPS: usize = 24;

/// Random inputs for `miri_short_sequences` (`BOLERO_RANDOM_ITERATIONS`
/// overrides).
const MIRI_ITERATIONS: usize = 8;

/// Cap on any one cord's length. A short sequence that keeps appending a cord
/// to itself doubles it every step, which would soon run the oracles (and the
/// deep checks' copies) out of memory, and the fuzzer would report that as a
/// crash. A growth operation whose result would exceed the cap is skipped. In
/// random runs no cord gets near it (the longest in 2000 cases was about
/// 1 MiB); it only stops the fuzzer's runaway doubling.
const MAX_CORD_LEN: usize = 4 << 20;

/// Cap on the bytes one input may draw from the generator. bolero's default
/// (4 KiB) can run out partway through a long sequence, after which every
/// remaining value comes out as zero. The same cap bounds the fuzzer's inputs.
const MAX_INPUT_LEN: usize = 16 * 1024;

/// How long a failure is shrunk before it is reported. bolero's default (1 s)
/// often leaves the reported input several times longer than it needs to be;
/// past about 10 s the result stops getting shorter. Only failing runs pay it.
const SHRINK_TIME: Duration = Duration::from_secs(10);

/// Index of one of the `SLOTS` cords.
#[derive(Debug, Clone, Copy)]
struct Slot(u8);

impl TypeGenerator for Slot {
    fn generate<D: Driver>(driver: &mut D) -> Option<Self> {
        Some(Slot((0..SLOTS).generate(driver)?))
    }
}

/// A byte buffer described by its length and a seed, and expanded on demand by
/// [`Data::bytes`]. Generating up to 20 KB of payload per operation would
/// make the fuzzer spend its mutations on payload bytes the model does not
/// care about; this keeps the input small and focused on the operation
/// sequence. `narrow` draws the bytes from a two-letter alphabet instead, so
/// that `find`/`starts_with`/`ends_with` meet partial matches across chunk
/// boundaries, and the UTF-8 conversion sees valid input.
#[derive(Debug, Clone, Copy)]
struct Data {
    len: u16,
    seed: u32,
    narrow: bool,
}

impl Data {
    fn bytes(self) -> Vec<u8> {
        let len = usize::from(self.len);
        let mut out = Vec::with_capacity(len);
        let mut state = u64::from(self.seed);
        while out.len() < len {
            // splitmix64
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let take = (len - out.len()).min(8);
            out.extend_from_slice(&z.to_le_bytes()[..take]);
        }
        if self.narrow {
            for b in &mut out {
                *b = b'a' + (*b & 1);
            }
        }
        out
    }

    fn generate_with_len<D: Driver, G: ValueGenerator<Output = u16>>(
        len: &G,
        driver: &mut D,
    ) -> Option<Self> {
        Some(Data { len: len.generate(driver)?, seed: driver.produce()?, narrow: driver.produce()? })
    }
}

/// Buffer sizes: mostly within one inline/flat node, some spanning several,
/// and a few large enough to build deep trees quickly.
impl TypeGenerator for Data {
    fn generate<D: Driver>(driver: &mut D) -> Option<Self> {
        match (0u8..10).generate(driver)? {
            0..=3 => Data::generate_with_len(&(0u16..40), driver),
            4..=6 => Data::generate_with_len(&(0u16..600), driver),
            7..=8 => Data::generate_with_len(&(0u16..5000), driver),
            _ => Data::generate_with_len(&(4000u16..20_000), driver),
        }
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

/// `t` is the slot an operation writes to, `s` the slot it reads from.
/// Positions (`frac`, `a`, `b`) are fractions of the current length, scaled
/// from the full `u32` range by [`index`].
#[derive(Debug, Clone, TypeGenerator)]
enum Op {
    AppendSlice { t: Slot, data: Data },
    AppendOwned { t: Slot, data: Data },
    AppendOwner { t: Slot, data: Data },
    AppendCord { t: Slot, s: Slot },
    AppendOwnedClone { t: Slot, s: Slot },
    AppendBuffer { t: Slot, data: Data, reuse: bool },
    PrependSlice { t: Slot, data: Data },
    PrependOwned { t: Slot, data: Data },
    PrependOwner { t: Slot, data: Data },
    PrependCord { t: Slot, s: Slot },
    PrependOwnedClone { t: Slot, s: Slot },
    Advance { t: Slot, frac: u32 },
    Truncate { t: Slot, frac: u32 },
    Slice { t: Slot, s: Slot, a: u32, b: u32 },
    SplitOff { t: Slot, s: Slot, frac: u32 },
    SplitTo { t: Slot, s: Slot, frac: u32 },
    Clone { t: Slot, s: Slot },
    FromOwner { t: Slot, data: Data },
    Clear { t: Slot },
    MakeContiguous { t: Slot },
    CursorRead { t: Slot, s: Slot, a: u32, b: u32 },
    ExtendBytes { t: Slot, data: ShortData },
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
            | Op::ExtendBytes { t, data: ShortData(data) } => Some((slot(t), data_len(data))),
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
            | Op::CursorRead { .. } => None,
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

/// Scales `frac` (a fraction of `u32::MAX`) to a position in `0..=len`.
fn index(frac: u32, len: usize) -> usize {
    let scaled = u64::from(frac) * len as u64 / u64::from(u32::MAX);
    usize::try_from(scaled).expect("at most `len`")
}

fn range(a: u32, b: u32, len: usize) -> (usize, usize) {
    let (x, y) = (index(a, len), index(b, len));
    if x <= y { (x, y) } else { (y, x) }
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
    let needle = &expected[x..y];
    let found = cord.find(needle);
    let oracle =
        if needle.is_empty() { Some(0) } else { expected.windows(needle.len()).position(|w| w == needle) };
    assert_eq!(found, oracle, "step {step}: find {x}..{y}");
    assert_eq!(cord.find(&sub), oracle, "step {step}: find cord {x}..{y}");
    assert!(cord.starts_with(&expected[..x]), "step {step}: starts_with");
    assert!(cord.ends_with(&expected[y..]), "step {step}: ends_with");
    assert_eq!(cord.contains(needle), oracle.is_some());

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
    let bad_oracle = expected.windows(bad_needle.len()).position(|w| w == bad_needle);
    assert_eq!(cord.find(&bad_needle), bad_oracle, "step {step}: find mutated {x}..{y}");
    assert_eq!(cord.contains(&bad_needle), bad_oracle.is_some(), "step {step}: contains mutated");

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
}

#[test]
fn cord_matches_vec_oracle() {
    check!()
        .with_type::<Input>()
        .with_iterations(ITERATIONS)
        .with_max_len(MAX_INPUT_LEN)
        .with_shrink_time(SHRINK_TIME)
        .for_each(|input: &Input| {
            if replays_here() {
                run(&input.ops, &input.checks);
            }
        });
}

/// Whether `cord_matches_vec_oracle` runs the current input: always natively,
/// and under Miri only saved crash inputs (read from a file), never random
/// ones, whatever `BOLERO_RANDOM_ITERATIONS` asks for.
fn replays_here() -> bool {
    !cfg!(miri) || bolero::current_context().is_some_and(|ctx| ctx.input.file.is_some())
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
