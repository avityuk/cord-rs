//! `CordBuffer` model test: two buffers and two cords go through random
//! sequences of buffer writes, `take_append_buffer` and appends, and
//! `CordWriter` sessions, each checked against a `Vec<u8>` after every step.
//! Besides contents, it checks the documented capacity guarantees and that a
//! cord never hands out (or writes into) a buffer it shares with a clone.
//!
//! A [bolero] harness like `tests/model.rs`: `cargo test` runs it on random
//! inputs (and replays saved failures from
//! `tests/__fuzz__/buffer_matches_vec_oracle/crashes`), and
//! `scripts/fuzz.sh buffer_matches_vec_oracle` fuzzes it.
//!
//! [bolero]: https://crates.io/crates/bolero
// bolero does not build on wasm targets (see Cargo.toml), and the
// `std::io::Write` impls under test need the `std` feature.
#![cfg(all(not(target_family = "wasm"), feature = "std"))]

mod bolero_support;

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::io;

use bolero::{Driver, TypeGenerator, ValueGenerator, check, produce};
use bolero_support::{Data, MAX_INPUT_LEN, SHRINK_TIME, index};
use cord_rs::{__internal as internal, Cord, CordBuffer};

/// Upper bound (exclusive) on the operations in one input. Fixed in every
/// configuration, like everything that shapes decoding, so a saved input
/// decodes to the same case everywhere.
const MAX_STEPS: usize = 80;

/// Upper bound (exclusive) on the writes in one `CordWriter` session.
const MAX_WRITES: usize = 8;

/// Random inputs per `cargo test` run (`BOLERO_RANDOM_ITERATIONS`
/// overrides). The inputs are short enough to run under Miri too: 16 of them
/// take it about 2 minutes.
const ITERATIONS: usize = if cfg!(miri) { 16 } else { 300 };

/// Cap on a cord's length. A growth step that would exceed it is skipped.
const MAX_CORD_LEN: usize = 1 << 20;

/// Index of one of the two buffers.
#[derive(Debug, Clone, Copy)]
struct Buf(u8);

/// Index of one of the two cords.
#[derive(Debug, Clone, Copy)]
struct Slot(u8);

impl TypeGenerator for Buf {
    fn generate<D: Driver>(driver: &mut D) -> Option<Self> {
        Some(Buf((0u8..2).generate(driver)?))
    }
}

impl TypeGenerator for Slot {
    fn generate<D: Driver>(driver: &mut D) -> Option<Self> {
        Some(Slot((0u8..2).generate(driver)?))
    }
}

/// A requested capacity: small (inline), around one default flat, around the
/// largest block, or anything up to `usize::MAX` to reach the overflow edges.
#[derive(Debug, Clone, Copy)]
struct Capacity(usize);

impl TypeGenerator for Capacity {
    fn generate<D: Driver>(driver: &mut D) -> Option<Self> {
        let n = match (0u8..8).generate(driver)? {
            0..=1 => usize::from((0u16..32).generate(driver)?),
            2..=4 => usize::from((0u16..5000).generate(driver)?),
            5..=6 => (0usize..140_000).generate(driver)?,
            _ => usize::MAX - (0usize..4).generate(driver)?,
        };
        Some(Capacity(n))
    }
}

/// A block size for `with_capacity_and_block_size`: a power of two from the
/// smallest legal one (16) to past `MAX_BLOCK_SIZE`, which caps it.
#[derive(Debug, Clone, Copy)]
struct Block(usize);

impl TypeGenerator for Block {
    fn generate<D: Driver>(driver: &mut D) -> Option<Self> {
        Some(Block(1 << (4u32..=18).generate(driver)?))
    }
}

/// One write in a `CordWriter` session.
#[derive(Debug, Clone, Copy, TypeGenerator)]
enum Write {
    /// `BufMut::put_slice`.
    Put(Data),
    /// `io::Write::write`.
    Io(Data),
    /// Fills up to `len` bytes of `chunk_mut` with `byte`, then
    /// `advance_mut`s past them.
    Fill {
        len: u16,
        byte: u8,
    },
    Flush,
}

/// `b` is the buffer an operation works on, `c` the cord. Fractions (`frac`)
/// scale to positions as [`index`] does.
#[derive(Debug, Clone, TypeGenerator)]
enum Op {
    New {
        b: Buf,
    },
    WithCapacity {
        b: Buf,
        capacity: Capacity,
    },
    WithBlockSize {
        b: Buf,
        capacity: Capacity,
        block: Block,
    },
    /// `take_append_buffer`.
    Take {
        b: Buf,
        c: Slot,
        capacity: Capacity,
    },
    /// `take_append_buffer_with`, with no block size (0) unless `block` is
    /// set.
    TakeWith {
        b: Buf,
        c: Slot,
        block: Option<Block>,
        capacity: Capacity,
        min: Capacity,
    },
    /// `put_slice` of as much of `data` as fits.
    Put {
        b: Buf,
        data: Data,
    },
    PutPartial {
        b: Buf,
        data: Data,
    },
    IoWrite {
        b: Buf,
        data: Data,
    },
    /// `io::Write::write_all`, which fails once the buffer is full.
    IoWriteAll {
        b: Buf,
        data: Data,
    },
    /// `Extend<u8>` with as much of `data` as fits.
    Extend {
        b: Buf,
        data: Data,
    },
    /// Writes into `spare_capacity_mut`, then `set_len`.
    Spare {
        b: Buf,
        data: Data,
    },
    /// `BufMut::chunk_mut` and `advance_mut` (with the `bytes` feature).
    BufMut {
        b: Buf,
        data: Data,
    },
    /// Overwrites a byte through `as_mut_slice`.
    Poke {
        b: Buf,
        at: u32,
        byte: u8,
    },
    /// `truncate` to a fraction of up to twice the length: half the time
    /// a no-op.
    Truncate {
        b: Buf,
        frac: u32,
    },
    Clear {
        b: Buf,
    },
    /// `buffers[b] = buffers[from].clone()`.
    CloneBuf {
        b: Buf,
        from: Buf,
    },
    /// Appends the buffer to the cord, leaving an empty buffer behind.
    Append {
        b: Buf,
        c: Slot,
    },
    AppendSlice {
        c: Slot,
        data: Data,
    },
    PrependSlice {
        c: Slot,
        data: Data,
    },
    CordIoWrite {
        c: Slot,
        data: Data,
    },
    Advance {
        c: Slot,
        frac: u32,
    },
    TruncateCord {
        c: Slot,
        frac: u32,
    },
    /// `cords[c] = cords[from].clone()`: the two share every node.
    CloneCord {
        c: Slot,
        from: Slot,
    },
    /// A `CordWriter` session on `cords[c]` (with the `bytes` feature),
    /// ending in a drop or in `into_inner`.
    Writer {
        c: Slot,
        #[generator(produce::<Vec<Write>>().with().len(0usize..MAX_WRITES))]
        writes: Vec<Write>,
        into_inner: bool,
    },
}

#[derive(Debug, Clone, TypeGenerator)]
struct Input {
    #[generator(produce::<Vec<Op>>().with().len(1usize..MAX_STEPS))]
    ops: Vec<Op>,
}

fn hash<H: Hash + ?Sized>(h: &H) -> u64 {
    let mut s = DefaultHasher::new();
    h.hash(&mut s);
    s.finish()
}

/// Checks the capacity of a buffer fresh from `with_capacity(capacity)`, or
/// from `with_capacity_and_block_size(capacity, block)` if `block` is set.
/// Never more than the default limit or the block allows. With a block, a
/// request of at least the block size (both capped at `MAX_BLOCK_SIZE`) gets
/// the full block, as documented; a smaller one gets at least the request,
/// except that one over the default limit may round down to the highest power
/// of two below it (less the flat's header). Without a block, at least the
/// request, up to the default limit.
fn check_capacity(buffer: &CordBuffer, capacity: usize, block: Option<usize>, step: usize) {
    let got = buffer.capacity();
    let default = CordBuffer::DEFAULT_MAX_CAPACITY;
    let (max, min) = match block {
        Some(block) => {
            let max = CordBuffer::max_capacity_for(block);
            let want = capacity.min(CordBuffer::MAX_BLOCK_SIZE);
            if want >= block.min(CordBuffer::MAX_BLOCK_SIZE) {
                assert_eq!(got, max, "step {step}: capacity for {capacity} is not the full block {block}");
                return;
            }
            let min = if want <= default { want } else { want / 2 - internal::FLAT_OVERHEAD };
            (max, min.min(max))
        }
        None => (default.max(CordBuffer::new().capacity()), capacity.min(default)),
    };
    assert!(got <= max, "step {step}: capacity {got} over {max} for {capacity} (block {block:?})");
    assert!(got >= min, "step {step}: capacity {got} under {min} for {capacity} (block {block:?})");
}

fn check_cord(cord: &Cord, oracle: &[u8], what: &str, step: usize) {
    if let Err(e) = internal::validate(cord) {
        panic!("step {step}: {what}: invalid tree: {e}\n{}", internal::dump(cord, false));
    }
    assert!(*cord == oracle[..], "step {step}: {what} differs from its oracle");
}

/// The bytes the cord in `c` can still grow by before reaching the cap.
fn room(oracles: &[Vec<u8>; 2], c: usize) -> usize {
    MAX_CORD_LEN.saturating_sub(oracles[c].len())
}

#[expect(clippy::too_many_lines, reason = "one match arm per operation")]
// `allow`, not `expect`: clippy 1.100 no longer reports these assignments, but
// earlier versions do.
#[allow(
    clippy::assigning_clones,
    reason = "the two slots index the same array and may be equal, so `clone_from` cannot borrow both"
)]
fn run(input: &Input) {
    let mut buffers = [CordBuffer::new(), CordBuffer::new()];
    let mut expected: [Vec<u8>; 2] = [Vec::new(), Vec::new()];
    // Each buffer's capacity, which nothing but replacing the buffer changes.
    let mut capacities = [buffers[0].capacity(), buffers[1].capacity()];
    let mut cords = [Cord::new(), Cord::new()];
    let mut oracles: [Vec<u8>; 2] = [Vec::new(), Vec::new()];
    // Set when one cord is cloned from the other, and cleared when either
    // changes: while set, every node of each is shared with the other.
    let mut shared = false;
    for (step, op) in input.ops.iter().enumerate() {
        match *op {
            Op::New { b } => {
                let b = usize::from(b.0);
                buffers[b] = CordBuffer::new();
                expected[b].clear();
                capacities[b] = buffers[b].capacity();
            }
            Op::WithCapacity { b, capacity: Capacity(capacity) } => {
                let b = usize::from(b.0);
                buffers[b] = CordBuffer::with_capacity(capacity);
                expected[b].clear();
                capacities[b] = buffers[b].capacity();
                check_capacity(&buffers[b], capacity, None, step);
            }
            Op::WithBlockSize { b, capacity: Capacity(capacity), block: Block(block) } => {
                let b = usize::from(b.0);
                buffers[b] = CordBuffer::with_capacity_and_block_size(capacity, block);
                expected[b].clear();
                capacities[b] = buffers[b].capacity();
                check_capacity(&buffers[b], capacity, Some(block), step);
            }
            Op::Take { b, c, capacity: Capacity(capacity) } => {
                let (b, c) = (usize::from(b.0), usize::from(c.0));
                let taken = take(&mut cords[c], &mut oracles[c], shared, step, capacity, None, 16, |cord| {
                    cord.take_append_buffer(capacity)
                });
                (buffers[b], expected[b]) = taken;
                capacities[b] = buffers[b].capacity();
                shared = false;
            }
            Op::TakeWith { b, c, block, capacity: Capacity(capacity), min: Capacity(min) } => {
                let (b, c) = (usize::from(b.0), usize::from(c.0));
                let block = block.map(|Block(block)| block);
                let taken =
                    take(&mut cords[c], &mut oracles[c], shared, step, capacity, block, min, |cord| {
                        cord.take_append_buffer_with(block.unwrap_or(0), capacity, min)
                    });
                (buffers[b], expected[b]) = taken;
                capacities[b] = buffers[b].capacity();
                shared = false;
            }
            Op::Put { b, data } => {
                let b = usize::from(b.0);
                let data = data.bytes();
                let n = data.len().min(buffers[b].available());
                buffers[b].put_slice(&data[..n]);
                expected[b].extend_from_slice(&data[..n]);
            }
            Op::PutPartial { b, data } => {
                let b = usize::from(b.0);
                let data = data.bytes();
                let want = data.len().min(buffers[b].available());
                assert_eq!(buffers[b].put_slice_partial(&data), want, "step {step}: put_slice_partial");
                expected[b].extend_from_slice(&data[..want]);
            }
            Op::IoWrite { b, data } => {
                let b = usize::from(b.0);
                let data = data.bytes();
                let want = data.len().min(buffers[b].available());
                assert_eq!(io::Write::write(&mut buffers[b], &data).unwrap(), want, "step {step}: write");
                expected[b].extend_from_slice(&data[..want]);
            }
            Op::IoWriteAll { b, data } => {
                let b = usize::from(b.0);
                let data = data.bytes();
                let fits = data.len() <= buffers[b].available();
                let n = data.len().min(buffers[b].available());
                let result = io::Write::write_all(&mut buffers[b], &data);
                if fits {
                    result.unwrap();
                } else {
                    let err = result.expect_err("write_all past the capacity");
                    assert_eq!(err.kind(), std::io::ErrorKind::WriteZero, "step {step}: write_all error");
                }
                expected[b].extend_from_slice(&data[..n]);
            }
            Op::Extend { b, data } => {
                let b = usize::from(b.0);
                let data = data.bytes();
                let n = data.len().min(buffers[b].available());
                buffers[b].extend(data[..n].iter().copied());
                expected[b].extend_from_slice(&data[..n]);
            }
            Op::Spare { b, data } => {
                let b = usize::from(b.0);
                let data = data.bytes();
                let spare = buffers[b].spare_capacity_mut();
                assert_eq!(spare.len(), capacities[b] - expected[b].len(), "step {step}: spare capacity");
                let n = data.len().min(spare.len());
                for (slot, &byte) in spare.iter_mut().zip(&data[..n]) {
                    slot.write(byte);
                }
                let new_len = expected[b].len() + n;
                // SAFETY: the `n` bytes past the old length were just written.
                unsafe { buffers[b].set_len(new_len) };
                expected[b].extend_from_slice(&data[..n]);
            }
            Op::BufMut { b, data } => {
                let b = usize::from(b.0);
                let data = data.bytes();
                buf_mut_write(&mut buffers[b], &data, step);
                let n = data.len().min(capacities[b] - expected[b].len());
                expected[b].extend_from_slice(&data[..n]);
            }
            Op::Poke { b, at, byte } => {
                let b = usize::from(b.0);
                if !expected[b].is_empty() {
                    let i = index(at, expected[b].len() - 1);
                    buffers[b].as_mut_slice()[i] = byte;
                    expected[b][i] = byte;
                }
            }
            Op::Truncate { b, frac } => {
                let b = usize::from(b.0);
                let n = index(frac, 2 * expected[b].len());
                buffers[b].truncate(n);
                expected[b].truncate(n);
            }
            Op::Clear { b } => {
                let b = usize::from(b.0);
                buffers[b].clear();
                expected[b].clear();
            }
            Op::CloneBuf { b, from } => {
                let (b, from) = (usize::from(b.0), usize::from(from.0));
                let copy = buffers[from].clone();
                assert_eq!(copy.capacity(), capacities[from], "step {step}: clone's capacity");
                assert!(copy == buffers[from], "step {step}: clone differs");
                buffers[b] = copy;
                expected[b] = expected[from].clone();
                capacities[b] = capacities[from];
            }
            Op::Append { b, c } => {
                let (b, c) = (usize::from(b.0), usize::from(c.0));
                if expected[b].len() > room(&oracles, c) {
                    continue;
                }
                cords[c].append(std::mem::take(&mut buffers[b]));
                oracles[c].append(&mut expected[b]);
                capacities[b] = buffers[b].capacity();
                shared = false;
            }
            Op::AppendSlice { c, data } => {
                let c = usize::from(c.0);
                let data = data.bytes();
                if data.len() > room(&oracles, c) {
                    continue;
                }
                cords[c].append(&data[..]);
                oracles[c].extend_from_slice(&data);
                shared = false;
            }
            Op::PrependSlice { c, data } => {
                let c = usize::from(c.0);
                let mut data = data.bytes();
                if data.len() > room(&oracles, c) {
                    continue;
                }
                cords[c].prepend(&data[..]);
                data.extend_from_slice(&oracles[c]);
                oracles[c] = data;
                shared = false;
            }
            Op::CordIoWrite { c, data } => {
                let c = usize::from(c.0);
                let data = data.bytes();
                if data.len() > room(&oracles, c) {
                    continue;
                }
                assert_eq!(
                    io::Write::write(&mut cords[c], &data).unwrap(),
                    data.len(),
                    "step {step}: cord write"
                );
                oracles[c].extend_from_slice(&data);
                shared = false;
            }
            Op::Advance { c, frac } => {
                let c = usize::from(c.0);
                let n = index(frac, oracles[c].len());
                cords[c].advance(n);
                oracles[c].drain(..n);
                shared = false;
            }
            Op::TruncateCord { c, frac } => {
                let c = usize::from(c.0);
                let n = index(frac, oracles[c].len());
                cords[c].truncate(n);
                oracles[c].truncate(n);
                shared = false;
            }
            Op::CloneCord { c, from } => {
                let (c, from) = (usize::from(c.0), usize::from(from.0));
                if c != from {
                    cords[c] = cords[from].clone();
                    oracles[c] = oracles[from].clone();
                    shared = true;
                }
            }
            Op::Writer { c, ref writes, into_inner } => {
                let c = usize::from(c.0);
                let added: usize = writes
                    .iter()
                    .map(|w| match *w {
                        Write::Put(data) | Write::Io(data) => usize::from(data.len),
                        Write::Fill { len, .. } => usize::from(len),
                        Write::Flush => 0,
                    })
                    .sum();
                if added > room(&oracles, c) {
                    continue;
                }
                writer_session(&mut cords[c], &mut oracles[c], writes, into_inner);
                shared = false;
            }
        }
        for b in 0..2 {
            let buffer = &buffers[b];
            assert_eq!(buffer.capacity(), capacities[b], "step {step}: buffer {b}'s capacity changed");
            assert_eq!(buffer.as_slice(), expected[b], "step {step}: buffer {b}'s bytes");
            assert_eq!(buffer.len(), expected[b].len(), "step {step}: buffer {b}'s len");
            assert_eq!(
                buffer.available(),
                buffer.capacity() - buffer.len(),
                "step {step}: buffer {b}'s available"
            );
        }
        assert_eq!(buffers[0] == buffers[1], expected[0] == expected[1], "step {step}: eq");
        assert_eq!(buffers[0].cmp(&buffers[1]), expected[0].cmp(&expected[1]), "step {step}: cmp");
        assert_eq!(hash(&buffers[0]), hash(&expected[0][..]), "step {step}: hash");
        for c in 0..2 {
            check_cord(&cords[c], &oracles[c], if c == 0 { "cord 0" } else { "cord 1" }, step);
        }
    }
}

/// Takes the cord's append buffer with `f` and checks it: it holds the
/// cord's last bytes, which the cord no longer does; a buffer taken from a
/// tree has `min` bytes to spare; a new one meets the capacity guarantees for
/// `capacity` (and `block`); and while the cord shares its nodes with a clone
/// (`shared`), it takes nothing but inline data. Returns the buffer and its
/// bytes.
#[expect(clippy::too_many_arguments, reason = "the request's parameters, checked against its result")]
fn take(
    cord: &mut Cord,
    oracle: &mut Vec<u8>,
    shared: bool,
    step: usize,
    capacity: usize,
    block: Option<usize>,
    min: usize,
    f: impl FnOnce(&mut Cord) -> CordBuffer,
) -> (CordBuffer, Vec<u8>) {
    let was_tree = internal::is_tree(cord);
    let len = oracle.len();
    let taken = f(cord);
    let k = taken.len();
    assert!(k <= len, "step {step}: took {k} of {len} bytes");
    let tail = oracle.split_off(len - k);
    assert_eq!(taken.as_slice(), tail, "step {step}: taken bytes are not the cord's last");
    if was_tree {
        if k > 0 {
            assert!(!shared, "step {step}: took a buffer the cord shares with a clone");
            assert!(
                taken.available() >= min,
                "step {step}: reused a buffer with {} of {min} bytes to spare",
                taken.available()
            );
        } else {
            check_capacity(&taken, capacity, block, step);
        }
    } else {
        // Inline data (if any) moves into a new buffer, sized for it and
        // `capacity` more.
        assert_eq!(k, len, "step {step}: inline data left behind");
        check_capacity(&taken, capacity.saturating_add(len), block, step);
    }
    (taken, tail)
}

/// Writes as much of `data` as fits through `BufMut::chunk_mut` and
/// `advance_mut` (without the `bytes` feature, through `spare_capacity_mut`
/// and `set_len`, which back them).
fn buf_mut_write(buffer: &mut CordBuffer, data: &[u8], step: usize) {
    #[cfg(feature = "bytes")]
    {
        use bytes::BufMut;
        assert_eq!(buffer.remaining_mut(), buffer.available(), "step {step}: remaining_mut");
        let chunk = buffer.chunk_mut();
        let n = data.len().min(chunk.len());
        chunk[..n].copy_from_slice(&data[..n]);
        // SAFETY: the first `n` bytes of the chunk were just written.
        unsafe { buffer.advance_mut(n) };
    }
    #[cfg(not(feature = "bytes"))]
    {
        let _ = step;
        let spare = buffer.spare_capacity_mut();
        let n = data.len().min(spare.len());
        for (slot, &byte) in spare.iter_mut().zip(&data[..n]) {
            slot.write(byte);
        }
        let new_len = buffer.len() + n;
        // SAFETY: the `n` bytes past the old length were just written.
        unsafe { buffer.set_len(new_len) };
    }
}

/// A `CordWriter` session on `cord`: everything written must end up appended
/// to it, in order. Without the `bytes` feature the writes are appended
/// directly.
fn writer_session(cord: &mut Cord, oracle: &mut Vec<u8>, writes: &[Write], into_inner: bool) {
    #[cfg(feature = "bytes")]
    {
        use bytes::BufMut;
        let mut cord_writer = cord_rs::CordWriter::new(cord);
        for w in writes {
            match *w {
                Write::Put(data) => {
                    let data = data.bytes();
                    cord_writer.put_slice(&data);
                    oracle.extend_from_slice(&data);
                }
                Write::Io(data) => {
                    let data = data.bytes();
                    assert_eq!(
                        io::Write::write(&mut cord_writer, &data).unwrap(),
                        data.len(),
                        "CordWriter write"
                    );
                    oracle.extend_from_slice(&data);
                }
                Write::Fill { len, byte } => {
                    let chunk = cord_writer.chunk_mut();
                    let n = usize::from(len).min(chunk.len());
                    for i in 0..n {
                        chunk.write_byte(i, byte);
                    }
                    // SAFETY: the first `n` bytes of the chunk were just
                    // written.
                    unsafe { cord_writer.advance_mut(n) };
                    oracle.resize(oracle.len() + n, byte);
                }
                Write::Flush => cord_writer.flush(),
            }
        }
        if into_inner {
            let _: &mut Cord = cord_writer.into_inner();
        }
    }
    #[cfg(not(feature = "bytes"))]
    {
        let _ = into_inner;
        for w in writes {
            match *w {
                Write::Put(data) | Write::Io(data) => {
                    let data = data.bytes();
                    cord.append(&data[..]);
                    oracle.extend_from_slice(&data);
                }
                Write::Fill { len, byte } => {
                    let data = vec![byte; usize::from(len)];
                    cord.append(&data[..]);
                    oracle.extend_from_slice(&data);
                }
                Write::Flush => {}
            }
        }
    }
}

#[test]
fn buffer_matches_vec_oracle() {
    check!()
        .with_type::<Input>()
        .with_iterations(ITERATIONS)
        .with_max_len(MAX_INPUT_LEN)
        .with_shrink_time(SHRINK_TIME)
        .for_each(run);
}
