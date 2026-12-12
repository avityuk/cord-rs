//! Exercises the front edge during repeated writes and after sharing and splitting.
use cord_rs::{__internal, Cord};

fn check(c: &Cord, expected: &[u8]) {
    __internal::validate(c).unwrap();
    assert_eq!(c.to_vec(), expected);
    for i in (0..expected.len()).step_by(127) {
        assert_eq!(c[i], expected[i]);
    }
}

#[test]
fn prepend_edit_and_share() {
    let sizes: &[usize] = if cfg!(miri) {
        &[16, 128]
    } else {
        &[
            1, 8, 15, 16, 17, 63, 64, 127, 128, 129, 255, 256, 257, 511, 512, 513, 999, 1000, 1024, 2040,
            2041, 2042, 4083, 4096, 8192,
        ]
    };
    for &n in sizes {
        let mut c = Cord::from_static(&[52; 96]);
        let mut want = vec![52; 96];
        for i in 0..if cfg!(miri) { 12u8 } else { 80u8 } {
            let piece = vec![i; n];
            let snapshot = match i % 13 {
                5 => Some(c.clone()),
                7 => Some(c.slice(..n)),
                9 => Some(c.slice(1..=n)),
                _ => None,
            };
            c.prepend(piece.as_slice());
            if let Some(old) = snapshot {
                let begin = usize::from(i % 13 == 9);
                check(&old, &want[begin..begin + old.len()]);
            }
            want.splice(..0, piece);
            check(&c, &want);
            if i % 13 == 10 {
                c.advance(n / 2);
                want.drain(..n / 2);
                let rest = c.split_off(n + 1);
                check(&rest, &want[n + 1..]);
                check(&c, &want[..=n]);
                c.prepend(&[11u8; 21][..]);
                want.splice(..0, [11; 21]);
                c.append(rest);
                c.truncate(want.len() - 4);
                want.truncate(want.len() - 4);
                check(&c, &want);
            }
        }
    }
}

#[test]
fn prepending_from_a_shared_flat_preserves_overlapping_slices() {
    let bytes: Vec<u8> = (0..=255).cycle().take(2048).collect();
    let full = Cord::from(&bytes[..]);
    let mut target = full.slice(800..1800);
    let aliased = full.slice(0..1000);
    drop(full);
    target.prepend(&aliased.chunks().next().unwrap()[..512]);
    check(&aliased, &bytes[..1000]);
    let mut expected = bytes[..512].to_vec();
    expected.extend_from_slice(&bytes[800..1800]);
    check(&target, &expected);
    drop(aliased);
    target.advance(512);
    target.prepend(&[42; 512][..]);
    expected[..512].fill(42);
    check(&target, &expected);
}

#[test]
fn alternating_writes_cross_flat_boundaries_during_sharing() {
    let mut cord = Cord::new();
    let mut expected = Vec::new();
    let sizes: &[usize] = if cfg!(miri) {
        &[64, 65, 128, 257, 31]
    } else {
        &[1, 15, 16, 63, 64, 65, 999, 1000, 1361, 4083, 4096, 4111, 8192, 16384]
    };
    for i in 0..if cfg!(miri) { 16u8 } else { 160u8 } {
        let input = vec![i; sizes[usize::from(i) % sizes.len()]];
        let snapshot = (i % 7 == 1).then(|| cord.clone());
        if i % 3 == 0 {
            cord.append(input.as_slice());
        } else {
            cord.prepend(input.as_slice());
        }
        if let Some(old) = snapshot {
            check(&old, &expected);
        }
        if i % 3 == 0 {
            expected.extend_from_slice(&input);
        } else {
            expected.splice(..0, input);
        }
        check(&cord, &expected);
        if i % 17 == 16 {
            let cut = expected.len() / 3;
            cord.advance(cut);
            expected.drain(..cut);
            check(&cord, &expected);
        }
    }
}

#[test]
fn holding_a_snapshot_does_not_reserve_a_full_flat_per_small_write() {
    for front in [false, true] {
        let mut c = Cord::new();
        let writes = if cfg!(miri) { 12 } else { 512 };
        for _ in 0..writes {
            let old = c.clone();
            if front {
                c.prepend(&[17; 16][..]);
            } else {
                c.append(&[17; 16][..]);
            }
            assert_eq!(old.len() + 16, c.len());
        }
        check(&c, &vec![17; 16 * writes]);
        assert!(c.estimated_memory_usage(cord_rs::MemoryAccounting::TotalMorePrecise) < 5 * c.len());
    }
}

#[test]
fn small_headers_and_trailers_on_shared_payloads_stay_compact() {
    use cord_rs::MemoryAccounting::TotalMorePrecise;

    let bytes = vec![19; 1400];
    for body in [Cord::copy_from_slice(&bytes), Cord::from(bytes.clone())] {
        let base = body.estimated_memory_usage(TotalMorePrecise);
        for pieces in [1, 6] {
            let mut message = body.clone();
            for _ in 0..pieces {
                message.prepend(&[27; 8][..]);
            }
            message.append(&[61; 16][..]);
            let mut expected = vec![27; 8 * pieces];
            expected.extend_from_slice(&bytes);
            expected.extend_from_slice(&[61; 16]);
            check(&message, &expected);
            check(&body, &bytes);

            // Allow room for the leaf, headers, trailer and allocation
            // rounding, but catch reserving a KiB for a single field.
            let total = message.estimated_memory_usage(TotalMorePrecise);
            assert!(total <= base + 512, "base {base}, framed {total}");
        }
    }
}
