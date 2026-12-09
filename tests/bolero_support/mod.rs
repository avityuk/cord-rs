//! Pieces shared by the bolero harnesses (`model.rs`, `cursor_model.rs`,
//! `buffer_model.rs`): the payload generator, position scaling, and the
//! run settings every harness uses.
#![allow(dead_code, reason = "each harness uses a different subset")]

use std::time::Duration;

use bolero::{Driver, TypeGenerator, ValueGenerator};

/// Cap on the bytes one input may draw from the generator. bolero's default
/// (4 KiB) can run out partway through a long sequence, after which every
/// remaining value comes out as zero. The same cap bounds the fuzzer's inputs
/// (`scripts/fuzz.sh` passes it as `--max-input-length`).
pub(crate) const MAX_INPUT_LEN: usize = 16 * 1024;

/// How long a failure is shrunk before it is reported. bolero's default (1 s)
/// often leaves the reported input several times longer than it needs to be;
/// past about 10 s the result stops getting shorter. Only failing runs pay it.
pub(crate) const SHRINK_TIME: Duration = Duration::from_secs(10);

/// A byte buffer described by its length and a seed, and expanded on demand by
/// [`Data::bytes`]. Generating up to 20 KB of payload per operation would
/// make the fuzzer spend its mutations on payload bytes the harnesses do not
/// care about; this keeps the input small and focused on the operation
/// sequence. `narrow` draws the bytes from a two-letter alphabet instead, so
/// that searches meet partial matches across chunk boundaries, and the UTF-8
/// conversion sees valid input.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Data {
    pub(crate) len: u16,
    pub(crate) seed: u32,
    pub(crate) narrow: bool,
}

impl Data {
    pub(crate) fn bytes(self) -> Vec<u8> {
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

    pub(crate) fn generate_with_len<D: Driver, G: ValueGenerator<Output = u16>>(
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

/// Scales `frac` (a fraction of `u32::MAX`) to a position in `0..=len`.
pub(crate) fn index(frac: u32, len: usize) -> usize {
    let scaled = u64::from(frac) * len as u64 / u64::from(u32::MAX);
    usize::try_from(scaled).expect("at most `len`")
}

/// Scales `a` and `b` like [`index`] and orders them, giving a range within
/// `0..=len`.
pub(crate) fn range(a: u32, b: u32, len: usize) -> (usize, usize) {
    let (x, y) = (index(a, len), index(b, len));
    if x <= y { (x, y) } else { (y, x) }
}

/// Whether a harness that only replays saved inputs under Miri runs the
/// current input: always natively, and under Miri only saved inputs (read
/// from a file), never random ones, whatever `BOLERO_RANDOM_ITERATIONS` asks
/// for.
pub(crate) fn replays_here() -> bool {
    !cfg!(miri) || bolero::current_context().is_some_and(|ctx| ctx.input.file.is_some())
}
