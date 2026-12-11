//! `should_panic` coverage for the documented panic paths: out-of-range
//! indices and ranges, cursor over-reads, and capacity overflows.

use cord_rs::{__internal as internal, Cord, CordBuffer};

#[test]
#[should_panic(expected = "cannot advance past end")]
fn advance_out_of_bounds_panics() {
    let mut c = Cord::from("abc");
    c.advance(4);
}

#[test]
#[should_panic(expected = "range end index 4 out of range for slice of length 3")]
fn slice_out_of_bounds_panics() {
    let c = Cord::from("abc");
    let _ = c.slice(2..4);
}

#[test]
#[should_panic(expected = "index out of bounds")]
fn index_out_of_bounds_panics() {
    let c = Cord::from("abc");
    let _ = c[3];
}

#[test]
#[should_panic(expected = "cannot read past the end")]
fn cursor_read_cord_past_end_panics() {
    let cord = Cord::from(vec![b'x'; 2000]);
    let mut it = cord.cursor();
    let _ = it.read_cord(2001);
}

#[test]
#[should_panic(expected = "split_off index out of bounds")]
fn split_off_out_of_range_panics() {
    let mut c = Cord::from("abc");
    let _ = c.split_off(4);
}

#[test]
#[should_panic(expected = "split_to index out of bounds")]
fn split_to_out_of_range_panics() {
    let mut c = Cord::from("abc");
    let _ = c.split_to(4);
}

#[test]
#[should_panic(expected = "slice index starts at 5 but ends at 3")]
#[expect(clippy::reversed_empty_ranges, reason = "exercising the panic on a deliberately reversed range")]
fn slice_reversed_range_panics() {
    let c = Cord::from("hello world");
    let _ = c.slice(5..3);
}

#[test]
#[should_panic(expected = "cannot advance past the end of a Cord")]
fn cursor_advance_past_end_panics() {
    let c = Cord::from("abc");
    let mut cursor = c.cursor();
    cursor.advance(4);
}

#[test]
#[should_panic(expected = "exceeds capacity")]
fn cord_buffer_set_len_over_capacity_panics() {
    let mut buffer = CordBuffer::new();
    let cap = buffer.capacity();
    // SAFETY: the assertion panics before any bytes would be treated as
    // initialized; nothing here is ever read.
    unsafe { buffer.set_len(cap + 1) };
}

#[test]
#[should_panic(expected = "exceed the available capacity")]
fn put_slice_overflow_panics_on_heap_buffer() {
    // `with_capacity_and_block_size` always allocates through
    // `flat::new_large` (unlike `with_capacity`, which stays inline for
    // small requests), so this exercises `put_slice`'s heap (`Flat`) branch
    // specifically, not the inline `Short` branch the crate's own internal
    // unit test already covers.
    let mut buffer = CordBuffer::with_capacity_and_block_size(64, 64);
    let overflow = vec![0u8; buffer.capacity() + 1];
    buffer.put_slice(&overflow);
}

#[test]
#[should_panic(expected = "exceed the available capacity")]
fn cord_buffer_extend_overflow_panics_on_inline_buffer() {
    let mut buffer = CordBuffer::new();
    let overflow = vec![0u8; buffer.capacity() + 1];
    buffer.extend(overflow);
}

#[test]
fn cord_buffer_extend_overflow_keeps_bytes_written_before_it() {
    // Heap (`Flat`) buffer, to exercise the other representation than the
    // panicking test above.
    let mut buffer = CordBuffer::with_capacity(64);
    let cap = buffer.capacity();
    let overflow: Vec<u8> = std::iter::repeat(0..=u8::MAX).flatten().take(cap + 5).collect();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        buffer.extend(overflow.iter().copied());
    }));
    assert!(result.is_err(), "extend should propagate the capacity overflow as a panic");
    assert_eq!(buffer.as_slice(), &overflow[..cap], "bytes written before the overflow must be kept");
    assert_eq!(buffer.available(), 0);
}

#[cfg(feature = "bytes")]
#[test]
#[should_panic(expected = "cannot advance past the end of a Cord")]
fn copy_to_bytes_over_read_panics() {
    use bytes::Buf;
    let mut cord = Cord::from("short");
    let len = cord.len() + 1;
    let _ = cord.copy_to_bytes(len);
}

#[test]
#[should_panic(expected = "make_substring: len 21 out of range for src of length 20 at offset 0")]
fn make_substring_out_of_range_len_panics() {
    // Long enough to force a real tree node (`make_substring` requires
    // `src` to hold a flat/external node, not inline data); a release build
    // must reject this the same as debug, since the callee's own range
    // checks are `debug_assert!`s only.
    let c = Cord::from("longer than 15 bytes");
    let _ = internal::make_substring(&c, 0, c.len() + 1);
}

#[test]
fn make_substring_in_range_sanity() {
    let c = Cord::from("longer than 15 bytes");
    let sub = internal::make_substring(&c, 1, c.len() - 1);
    assert_eq!(sub, "onger than 15 bytes");
}

/// Length overflow (GitHub issue #3): structural sharing makes a cord's
/// length independent of the memory behind it, so on 32-bit targets a few
/// doublings of one shared 1 MiB buffer reach `usize::MAX`. Every way of
/// growing such a cord must panic instead of wrapping node lengths around
/// (which in release builds broke the tree's length invariants: UB). Not
/// reachable on 64-bit targets without gigabytes of real backing memory.
#[cfg(target_pointer_width = "32")]
mod length_overflow {
    use cord_rs::{Cord, CordBuffer};

    /// A cord of length `usize::MAX - 5`, sharing a single 1 MiB buffer.
    fn nearly_full() -> Cord {
        let mut cord = Cord::from(vec![b'x'; 1 << 20]);
        while cord.len() <= usize::MAX / 2 {
            let copy = cord.clone();
            cord.append(copy);
        }
        let rest = usize::MAX - 5 - cord.len();
        let tail = cord.slice(..rest);
        cord.append(tail);
        assert_eq!(cord.len(), usize::MAX - 5);
        cord
    }

    /// Asserts that `grow` panics with the length-overflow message, leaving
    /// the cord's length unchanged.
    fn assert_overflows(grow: impl FnOnce(&mut Cord)) {
        let mut cord = nearly_full();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| grow(&mut cord)));
        let payload = result.expect_err("growing past usize::MAX must panic");
        let message = payload.downcast_ref::<&str>().copied().unwrap_or_default();
        assert_eq!(message, "Cord length overflow");
        assert_eq!(cord.len(), usize::MAX - 5);
    }

    #[test]
    fn appending_or_prepending_past_usize_max_panics() {
        let mut cord = nearly_full();
        cord.append(b"12345");
        assert_eq!(cord.len(), usize::MAX);

        assert_overflows(|c| c.append(b"123456"));
        assert_overflows(|c| c.prepend(b"123456"));
        assert_overflows(|c| c.append(vec![b'v'; 4096]));
        assert_overflows(|c| c.prepend(vec![b'v'; 4096]));
        assert_overflows(|c| c.append(Cord::from_owner(vec![b'o'; 4096])));
        assert_overflows(|c| {
            let mut buffer = CordBuffer::with_capacity(4096);
            buffer.put_slice(&vec![b'b'; buffer.capacity()]);
            c.append(buffer);
        });
        assert_overflows(|c| {
            let mut buffer = CordBuffer::with_capacity(8);
            buffer.put_slice(b"12345678");
            c.prepend(buffer);
        });
        assert_overflows(|c| {
            use std::fmt::Write as _;
            let _ = c.write_str("123456");
        });
        #[cfg(feature = "std")]
        assert_overflows(|c| {
            use std::io::Write as _;
            let _ = c.write_all(b"123456");
        });
        assert_overflows(|c| c.extend(*b"123456"));
        assert_overflows(|c| c.append(Cord::from("123456")));
        assert_overflows(|c| c.prepend(Cord::from("123456")));
        assert_overflows(|c| c.append(Cord::from(vec![b't'; 4096])));
        assert_overflows(|c| c.prepend(Cord::from(vec![b't'; 4096])));
        assert_overflows(|c| {
            let copy = c.clone();
            c.append(&copy);
        });
    }

    /// An owner whose destructor panics.
    struct PanicOnDrop(Vec<u8>);

    impl AsRef<[u8]> for PanicOnDrop {
        fn as_ref(&self) -> &[u8] {
            &self.0
        }
    }

    impl Drop for PanicOnDrop {
        fn drop(&mut self) {
            panic!("owner drop");
        }
    }

    /// Runs `grow` on a nearly full cord and returns its panic message.
    fn panic_message(cord: &mut Cord, grow: impl FnOnce(&mut Cord)) -> String {
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| grow(cord)));
        let payload = result.expect_err("must panic");
        payload
            .downcast_ref::<&str>()
            .map(|s| (*s).to_owned())
            .or_else(|| payload.downcast_ref::<String>().cloned())
            .unwrap_or_default()
    }

    #[test]
    fn rejected_input_with_a_panicking_owner_does_not_abort() {
        // The overflow check used to panic while still holding the rejected
        // input, so its owner's panicking destructor ran during that unwind
        // and aborted the process. The input is now released first, and its
        // owner's panic propagates on its own.
        for append in [true, false] {
            let mut cord = nearly_full();
            let message = panic_message(&mut cord, |c| {
                let src = Cord::from_owner(PanicOnDrop(vec![b'o'; 4096]));
                if append { c.append(src) } else { c.prepend(src) }
            });
            assert_eq!(message, "owner drop");
            assert_eq!(cord.len(), usize::MAX - 5);

            // Large owners are adopted as a rep; small ones (at most
            // `MAX_BYTES_TO_COPY`) are copied while the owner is still live.
            #[cfg(feature = "bytes")]
            for size in [4096, 64] {
                let message = panic_message(&mut cord, |c| {
                    let src = bytes::Bytes::from_owner(PanicOnDrop(vec![b'b'; size]));
                    if append { c.append(src) } else { c.prepend(src) }
                });
                assert_eq!(message, "owner drop", "size {size}");
                assert_eq!(cord.len(), usize::MAX - 5);
            }
        }
    }

    #[test]
    fn extend_with_a_panicking_iterator_near_usize_max_does_not_abort() {
        // `Extend<u8>` flushes its buffered bytes when the iterator panics.
        // Flushing more than fits used to panic again (overflow) during that
        // unwind, aborting the process. Now the bytes that fit are kept and
        // the iterator's panic propagates.
        let mut cord = nearly_full();
        let message = panic_message(&mut cord, |c| {
            c.extend((0..10u8).map(|i| if i == 9 { panic!("iterator panic") } else { i }));
        });
        assert_eq!(message, "iterator panic");
        assert_eq!(cord.len(), usize::MAX);
    }
}
