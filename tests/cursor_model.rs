//! Cursor model test: two cursors over a randomly built cord are driven
//! through `std::io::{Read, BufRead, Seek}`, `bytes::Buf` and their own
//! methods, and each is checked against a position in a `Vec<u8>` after
//! every step.
//!
//! A [bolero] harness like `tests/model.rs`: `cargo test` runs it on random
//! inputs (and replays saved failures from
//! `tests/__fuzz__/cursor_matches_slice_oracle/crashes`), and
//! `scripts/fuzz.sh cursor_matches_slice_oracle` fuzzes it.
//!
//! [bolero]: https://crates.io/crates/bolero
// bolero does not build on wasm targets (see Cargo.toml), and the `std::io`
// traits under test need the `std` feature.
#![cfg(all(not(target_family = "wasm"), feature = "std"))]

mod bolero_support;

use std::io::{self, BufRead, Read, Seek, SeekFrom};

use bolero::{Driver, TypeGenerator, ValueGenerator, check, produce};
use bolero_support::{Data, MAX_INPUT_LEN, SHRINK_TIME, index, range};
use cord_rs::iter::Cursor;
use cord_rs::{__internal as internal, Cord};

/// Upper bound (exclusive) on the operations that build the cord. Fixed in
/// every configuration, like everything that shapes decoding, so a saved
/// input decodes to the same case everywhere.
const MAX_BUILD: usize = 24;

/// Upper bound (exclusive) on the cursor operations.
const MAX_STEPS: usize = 100;

/// Random inputs per `cargo test` run (`BOLERO_RANDOM_ITERATIONS`
/// overrides). The inputs are short enough to run under Miri too, a few at a
/// time: a case takes it about 40 seconds on average.
const ITERATIONS: usize = if cfg!(miri) { 4 } else { 300 };

/// Cap on the cord's length: appending the cord to itself doubles it, and a
/// fuzzer would soon run out of memory. A build step that would exceed the
/// cap is skipped.
const MAX_CORD_LEN: usize = 1 << 20;

/// Operations that build the cord the cursors read. Positions are fractions
/// of the current length (see [`index`]).
#[derive(Debug, Clone, TypeGenerator)]
enum Build {
    Append(Data),
    Prepend(Data),
    /// An external node, whose bytes the cord does not own.
    AppendOwner(Data),
    /// Appends the cord to itself, so the tree shares nodes.
    AppendSelf,
    PrependSelf,
    /// Keeps `a..b`, often leaving substring nodes at the edges.
    Slice {
        a: u32,
        b: u32,
    },
    /// Appends a partly filled buffer, leaving a flat with spare capacity.
    AppendBuffer {
        data: Data,
        reuse: bool,
    },
}

/// Index of one of the two cursors.
#[derive(Debug, Clone, Copy)]
struct Which(u8);

impl TypeGenerator for Which {
    fn generate<D: Driver>(driver: &mut D) -> Option<Self> {
        Some(Which((0u8..2).generate(driver)?))
    }
}

/// A seek offset: either near the cord (a target from somewhat before its
/// start to somewhat past its end, as a fraction of that span) or any value
/// at all, to reach the overflow edges.
#[derive(Debug, Clone, Copy, TypeGenerator)]
enum Offset {
    Near(u32),
    Raw(i64),
}

#[derive(Debug, Clone, Copy, TypeGenerator)]
enum Whence {
    Start,
    End,
    Current,
}

/// Lengths are byte counts for buffers the caller supplies, and `frac` a
/// fraction of the bytes remaining (or, for `FillBuf`, of the chunk).
#[derive(Debug, Clone, TypeGenerator)]
enum Step {
    Read {
        c: Which,
        len: u16,
    },
    ReadExact {
        c: Which,
        len: u16,
    },
    ReadToEnd {
        c: Which,
    },
    ReadUntil {
        c: Which,
        delim: u8,
    },
    FillBuf {
        c: Which,
        frac: u32,
    },
    Advance {
        c: Which,
        frac: u32,
    },
    ReadCord {
        c: Which,
        frac: u32,
    },
    CopyToBytes {
        c: Which,
        frac: u32,
    },
    NextBytes {
        c: Which,
        n: u8,
    },
    Chunks {
        c: Which,
    },
    Seek {
        c: Which,
        whence: Whence,
        offset: Offset,
    },
    StreamPosition {
        c: Which,
    },
    /// `cursors[c] = cursors[from].clone()`.
    Fork {
        c: Which,
        from: Which,
    },
    /// Starts `c` over at the beginning.
    Restart {
        c: Which,
    },
}

#[derive(Debug, Clone, TypeGenerator)]
struct Input {
    #[generator(produce::<Vec<Build>>().with().len(0usize..MAX_BUILD))]
    build: Vec<Build>,
    #[generator(produce::<Vec<Step>>().with().len(1usize..MAX_STEPS))]
    steps: Vec<Step>,
}

#[derive(Debug)]
struct Owner(Box<[u8]>);

impl AsRef<[u8]> for Owner {
    fn as_ref(&self) -> &[u8] {
        &self.0
    }
}

fn build(ops: &[Build]) -> (Cord, Vec<u8>) {
    let mut cord = Cord::new();
    let mut oracle = Vec::new();
    for op in ops {
        let added = match *op {
            Build::Append(data)
            | Build::Prepend(data)
            | Build::AppendOwner(data)
            | Build::AppendBuffer { data, .. } => usize::from(data.len),
            Build::AppendSelf | Build::PrependSelf => oracle.len(),
            Build::Slice { .. } => 0,
        };
        if oracle.len() + added > MAX_CORD_LEN {
            continue;
        }
        match *op {
            Build::Append(data) => {
                let data = data.bytes();
                cord.append(&data[..]);
                oracle.extend_from_slice(&data);
            }
            Build::Prepend(data) => {
                let mut data = data.bytes();
                cord.prepend(&data[..]);
                data.extend_from_slice(&oracle);
                oracle = data;
            }
            Build::AppendOwner(data) => {
                let data = data.bytes();
                cord.append(Cord::from_owner(Owner(data.clone().into_boxed_slice())));
                oracle.extend_from_slice(&data);
            }
            Build::AppendSelf => {
                let copy = cord.clone();
                cord.append(&copy);
                oracle.extend_from_within(..);
            }
            Build::PrependSelf => {
                let copy = cord.clone();
                cord.prepend(&copy);
                oracle.extend_from_within(..);
            }
            Build::Slice { a, b } => {
                let (x, y) = range(a, b, oracle.len());
                cord = cord.slice(x..y);
                oracle = oracle[x..y].to_vec();
            }
            Build::AppendBuffer { data, reuse } => {
                let data = data.bytes();
                let mut buffer = if reuse {
                    cord.take_append_buffer(data.len())
                } else {
                    cord_rs::CordBuffer::with_capacity(data.len())
                };
                let n = buffer.put_slice_partial(&data);
                cord.append(buffer);
                oracle.extend_from_slice(&data[..n]);
            }
        }
    }
    internal::validate(&cord)
        .unwrap_or_else(|e| panic!("invalid tree: {e}\n{}", internal::dump(&cord, false)));
    assert!(cord == oracle[..], "built cord differs from its oracle");
    (cord, oracle)
}

/// The position a seek asks for, or `None` if it is negative or overflows.
/// Whether it is past the end is left to the caller.
fn seek_target(whence: Whence, offset: Offset, len: usize, pos: usize) -> (SeekFrom, Option<u64>) {
    let (len, pos) = (len as u64, pos as u64);
    let delta = match offset {
        Offset::Raw(raw) => raw,
        Offset::Near(frac) => {
            // A target in `-(len / 4 + 1)..=len + len / 4 + 1`, expressed
            // relative to `whence`'s base.
            let margin = len / 4 + 1;
            let span = len + 2 * margin;
            let target =
                i128::from(u64::from(frac)) * i128::from(span) / i128::from(u32::MAX) - i128::from(margin);
            let base = match whence {
                Whence::Start => 0,
                Whence::End => len,
                Whence::Current => pos,
            };
            i64::try_from(target - i128::from(base)).expect("small")
        }
    };
    match whence {
        // `SeekFrom::Start` cannot be negative: a negative raw offset becomes
        // a huge one instead.
        Whence::Start => (SeekFrom::Start(delta.cast_unsigned()), Some(delta.cast_unsigned())),
        Whence::End => (SeekFrom::End(delta), len.checked_add_signed(delta)),
        Whence::Current => (SeekFrom::Current(delta), pos.checked_add_signed(delta)),
    }
}

/// Checks everything a cursor reports about its position against the model.
fn check_cursor(cursor: &mut Cursor<'_>, oracle: &[u8], pos: usize, step: usize) {
    let rest = &oracle[pos..];
    assert_eq!(cursor.position(), pos, "step {step}: position");
    assert_eq!(cursor.remaining(), rest.len(), "step {step}: remaining");
    assert_eq!(cursor.has_remaining(), !rest.is_empty(), "step {step}: has_remaining");
    assert_eq!(cursor.peek(), rest.first().copied(), "step {step}: peek");
    let chunk = cursor.chunk();
    assert_eq!(chunk.is_empty(), rest.is_empty(), "step {step}: chunk empty only at the end");
    assert!(rest.starts_with(chunk), "step {step}: chunk is not the next bytes");
    assert_eq!(cursor.stream_position().unwrap(), pos as u64, "step {step}: stream_position");
}

#[expect(clippy::too_many_lines, reason = "one match arm per operation")]
fn run(input: &Input) {
    let (cord, oracle) = build(&input.build);
    let len = oracle.len();
    // Cords read out of the cursors, with the bytes they should hold: checked
    // again once the cursors and the source cord are gone, since they share
    // its nodes.
    let mut read_out: Vec<(Cord, Vec<u8>)> = Vec::new();
    {
        let mut cursors = [cord.cursor(), cord.cursor()];
        let mut pos = [0usize; 2];
        for (step, op) in input.steps.iter().enumerate() {
            let c = match *op {
                Step::Read { c, len: n } => {
                    let c = usize::from(c.0);
                    let mut buf = vec![0u8; usize::from(n)];
                    let got = cursors[c].read(&mut buf).unwrap();
                    let want = buf.len().min(len - pos[c]);
                    assert!(got <= want, "step {step}: read {got} of at most {want}");
                    assert!(got > 0 || want == 0, "step {step}: read nothing with {want} bytes to go");
                    assert_eq!(buf[..got], oracle[pos[c]..pos[c] + got], "step {step}: read bytes");
                    pos[c] += got;
                    c
                }
                Step::ReadExact { c, len: n } => {
                    let c = usize::from(c.0);
                    let mut buf = vec![0u8; usize::from(n)];
                    let result = cursors[c].read_exact(&mut buf);
                    if buf.len() <= len - pos[c] {
                        result.unwrap();
                        assert_eq!(buf, oracle[pos[c]..pos[c] + buf.len()], "step {step}: read_exact bytes");
                        pos[c] += buf.len();
                    } else {
                        let err = result.expect_err("read_exact past the end");
                        assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof, "step {step}: read_exact error");
                        // How much a failed `read_exact` consumes is
                        // unspecified: take the cursor's word for it.
                        let now = cursors[c].position();
                        assert!(
                            (pos[c]..=len).contains(&now),
                            "step {step}: position {now} after read_exact"
                        );
                        pos[c] = now;
                    }
                    c
                }
                Step::ReadToEnd { c } => {
                    let c = usize::from(c.0);
                    let mut out = b"prefix".to_vec();
                    let n = cursors[c].read_to_end(&mut out).unwrap();
                    assert_eq!(n, len - pos[c], "step {step}: read_to_end count");
                    assert_eq!(out[..6], *b"prefix", "step {step}: read_to_end overwrote");
                    assert_eq!(out[6..], oracle[pos[c]..], "step {step}: read_to_end bytes");
                    pos[c] = len;
                    c
                }
                Step::ReadUntil { c, delim } => {
                    let c = usize::from(c.0);
                    let mut out = Vec::new();
                    let n = cursors[c].read_until(delim, &mut out).unwrap();
                    let rest = &oracle[pos[c]..];
                    let want = rest.iter().position(|&b| b == delim).map_or(rest.len(), |i| i + 1);
                    assert_eq!(n, want, "step {step}: read_until count");
                    assert_eq!(out, rest[..want], "step {step}: read_until bytes");
                    pos[c] += want;
                    c
                }
                Step::FillBuf { c, frac } => {
                    let c = usize::from(c.0);
                    let buf = cursors[c].fill_buf().unwrap();
                    assert_eq!(buf.is_empty(), pos[c] == len, "step {step}: fill_buf empty only at the end");
                    assert!(oracle[pos[c]..].starts_with(buf), "step {step}: fill_buf bytes");
                    let n = index(frac, buf.len());
                    cursors[c].consume(n);
                    pos[c] += n;
                    c
                }
                Step::Advance { c, frac } => {
                    let c = usize::from(c.0);
                    let n = index(frac, len - pos[c]);
                    cursors[c].advance(n);
                    pos[c] += n;
                    c
                }
                Step::ReadCord { c, frac } => {
                    let c = usize::from(c.0);
                    let n = index(frac, len - pos[c]);
                    let out = cursors[c].read_cord(n);
                    let want = &oracle[pos[c]..pos[c] + n];
                    if let Err(e) = internal::validate(&out) {
                        panic!(
                            "step {step}: read_cord gave an invalid tree: {e}\n{}",
                            internal::dump(&out, false)
                        );
                    }
                    assert!(out == *want, "step {step}: read_cord bytes");
                    read_out.push((out, want.to_vec()));
                    pos[c] += n;
                    c
                }
                Step::CopyToBytes { c, frac } => {
                    let c = usize::from(c.0);
                    let n = index(frac, len - pos[c]);
                    let want = &oracle[pos[c]..pos[c] + n];
                    #[cfg(feature = "bytes")]
                    {
                        let out = bytes::Buf::copy_to_bytes(&mut cursors[c], n);
                        assert_eq!(out, want, "step {step}: copy_to_bytes");
                        read_out.push((Cord::from(out), want.to_vec()));
                    }
                    #[cfg(not(feature = "bytes"))]
                    {
                        let mut out = vec![0; n];
                        cursors[c].read_exact(&mut out).unwrap();
                        assert_eq!(out, want, "step {step}: read_exact for copy_to_bytes");
                    }
                    pos[c] += n;
                    c
                }
                Step::NextBytes { c, n } => {
                    let c = usize::from(c.0);
                    for _ in 0..n {
                        let got = cursors[c].next_byte();
                        assert_eq!(got, oracle.get(pos[c]).copied(), "step {step}: next_byte at {}", pos[c]);
                        pos[c] += usize::from(got.is_some());
                    }
                    c
                }
                Step::Chunks { c } => {
                    let c = usize::from(c.0);
                    let joined: Vec<u8> = cursors[c]
                        .chunks()
                        .inspect(|chunk| assert!(!chunk.is_empty(), "step {step}: empty chunk"))
                        .flatten()
                        .copied()
                        .collect();
                    assert_eq!(joined, oracle[pos[c]..], "step {step}: chunks");
                    c
                }
                Step::Seek { c, whence, offset } => {
                    let c = usize::from(c.0);
                    let (from, target) = seek_target(whence, offset, len, pos[c]);
                    let result = cursors[c].seek(from);
                    if let Some(t) = target.filter(|&t| t <= len as u64) {
                        assert_eq!(result.unwrap(), t, "step {step}: {from:?}");
                        pos[c] = usize::try_from(t).expect("at most `len`");
                    } else {
                        // Out of range: an error, and the position unchanged
                        // (`check_cursor` checks that below).
                        let err = result.expect_err("seek out of range");
                        assert_eq!(err.kind(), io::ErrorKind::InvalidInput, "step {step}: {from:?}");
                    }
                    c
                }
                Step::StreamPosition { c } => usize::from(c.0),
                Step::Fork { c, from } => {
                    let (c, from) = (usize::from(c.0), usize::from(from.0));
                    cursors[c] = cursors[from].clone();
                    pos[c] = pos[from];
                    c
                }
                Step::Restart { c } => {
                    let c = usize::from(c.0);
                    cursors[c] = cord.cursor();
                    pos[c] = 0;
                    c
                }
            };
            check_cursor(&mut cursors[c], &oracle, pos[c], step);
            // The other cursor reads the same cord: no step on one may
            // disturb the other.
            check_cursor(&mut cursors[1 - c], &oracle, pos[1 - c], step);
        }
    }
    drop(cord);
    for (i, (out, want)) in read_out.iter().enumerate() {
        if let Err(e) = internal::validate(out) {
            panic!("read {i}: invalid tree after the source dropped: {e}\n{}", internal::dump(out, false));
        }
        assert!(*out == want[..], "read {i}: bytes changed after the source dropped");
    }
}

#[test]
fn cursor_matches_slice_oracle() {
    check!()
        .with_type::<Input>()
        .with_iterations(ITERATIONS)
        .with_max_len(MAX_INPUT_LEN)
        .with_shrink_time(SHRINK_TIME)
        .for_each(run);
}
