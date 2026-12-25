#![cfg(feature = "experimental")]
use cord_rs::{__internal, Cord, experimental::PageCord as Candidate};

fn check(c: &Candidate, data: &[u8]) {
    assert_eq!(c.len(), data.len());
    assert_eq!(c.is_empty(), data.is_empty());
    let mut offset = 0;
    for part in c.chunks() {
        assert_ne!(part, []);
        assert_eq!(part, &data[offset..offset + part.len()]);
        offset += part.len();
    }
    assert_eq!(offset, data.len());
    for part in c.chunks().rev() {
        offset -= part.len();
        assert_eq!(part, &data[offset..offset + part.len()]);
    }
    assert_eq!(offset, 0);
    let frozen = c.clone().into_cord();
    __internal::validate(&frozen).unwrap();
    assert_eq!(frozen.to_vec(), data);
}

#[test]
fn experimental_snapshot_and_branch() {
    let mut data = vec![0; 1024];
    let mut c = Candidate::from(Cord::copy_from_slice(&data));
    let mut snapshots = Vec::new();
    for i in 0..if cfg!(miri) { 10 } else { 750 } {
        let saved = c.clone();
        if i % 7 == 0 {
            snapshots.push((saved.clone(), data.len()));
        }
        let v = u8::try_from(i % 239).unwrap();
        c.append(&[v; 16]);
        data.extend_from_slice(&[v; 16]);
        drop(saved);
    }
    check(&c, &data);
    for (mut branch, len) in snapshots {
        check(&branch, &data[..len]);
        branch.append(&[1; 16]);
        branch.prepend(&[2; 14]);
        branch.append(&[3; 800]);
        check(&branch, &[&[2; 14][..], &data[..len], &[1; 16], &[3; 800]].concat());
    }
    check(&c, &data);
}

#[test]
fn experimental_mixed_operations() {
    let mut c = Candidate::from(Cord::new());
    let mut data = Vec::new();
    let mut state = 77u32;
    for i in 0..if cfg!(miri) { 12 } else { 350 } {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let n = [0, 1, 15, 16, 22, 46, 47, 100, 512, 4064, 5000][i % 11];
        let chunk = vec![state.to_le_bytes()[1]; n];
        let snapshot = c.clone();
        match state >> 30 {
            0 => {
                c.prepend(&chunk);
                data.splice(..0, chunk);
            }
            1 => {
                c.append_block(Cord::from(chunk.clone()));
                data.extend(chunk);
            }
            _ => {
                c.append(&chunk);
                data.extend(chunk);
            }
        }
        drop(snapshot);
        if i % 17 == 0 {
            check(&c, &data);
        }
    }
    check(&c, &data);
}

#[test]
fn experimental_concurrent_snapshots() {
    let base = Cord::from(vec![1; 2048]);
    let mut writer = Candidate::from(base.clone());
    writer.append(&[2; 16]);
    let mut reader = writer.clone();
    std::thread::scope(|s| {
        s.spawn(|| {
            for _ in 0..if cfg!(miri) { 2 } else { 50 } {
                assert_eq!(reader.chunks().next_back().unwrap(), &[2; 16]);
            }
            reader.append(&[4; 16]);
        });
        for _ in 0..if cfg!(miri) { 3 } else { 254 } {
            writer.append(&[3; 16]);
        }
    });
    assert_eq!(base.len(), 2048);
    check(&reader, &[&[1; 2048][..], &[2; 16], &[4; 16]].concat());
    check(&writer, &[&[1; 2048][..], &[2; 16], &vec![3; if cfg!(miri) { 48 } else { 4064 }]].concat());
}

#[test]
fn experimental_tag_and_size() {
    assert_eq!(size_of::<Candidate>(), size_of::<Cord>());
    for n in 0..=16 {
        let data = vec![37; n];
        let c = Candidate::from(Cord::copy_from_slice(&data));
        let mut fork = c.clone();
        for _ in 0..8 {
            let snap = fork.clone();
            let old = fork.len();
            fork.append(&[91; 16]);
            assert_eq!(snap.len(), old);
            assert_eq!(snap.into_cord().len(), old);
        }
        check(&c, &data);
        check(&fork, &[data, vec![91; 128]].concat());
    }
}

#[test]
fn experimental_cache_keeps_distinct_bounds() {
    let base = Cord::from(vec![0; 8192]);
    let mut c = Candidate::from(base.clone());
    c.append(&[1; 16]);
    let first = c.clone();
    let mut sibling = first.clone();
    sibling.append(&[2; 16]);
    let mut other = c.clone();
    other.append(&[3; 16]);
    c.append(&[4; 16]);
    let mut later = c.clone();
    later.prepend(&[5; 16]);
    for (version, suffix) in [(&first, &[1u8][..]), (&sibling, &[1, 2]), (&other, &[1, 3]), (&c, &[1, 4])] {
        let expected: Vec<_> = suffix.iter().flat_map(|&v| [v; 16]).collect();
        check(version, &[base.to_vec(), expected].concat());
    }
    check(&later, &[vec![5; 16], base.to_vec(), vec![1; 16], vec![4; 16]].concat());
}
