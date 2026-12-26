//! The [`Cord`] type.

use core::cmp::Ordering;
use core::fmt;
use core::hash::{Hash, Hasher};
use core::marker::PhantomData;
use core::mem::MaybeUninit;
use core::ops::{Bound, Index, RangeBounds};
use core::ptr::NonNull;

use alloc::borrow::Cow;
use alloc::boxed::Box;
use alloc::string::{FromUtf8Error, String};
use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::buffer::{ConsumedBuffer, CordBuffer};
use crate::inline_data::{InlineData, Repr};
use crate::iter::{Bytes, Chunks, Cursor, ForwardChunks};
use crate::rep::btree::{BtreePtr, CordRepBtree, DeferredRelease, as_btree};
use crate::rep::external::{CordRepExternal, GlobalBytes, StableBytes};
use crate::rep::flat::{self, MAX_FLAT_LENGTH};
use crate::rep::navigator::CordRepBtreeNavigator;
use crate::rep::{
    self, CordRep, CordRepSubstring, MAX_BYTES_TO_COPY, MAX_INLINE, OwnedRep, RepPtr, RepRef, RepView,
    edge_data, unref,
};
use crate::source::{CordIndex, CordLike, CordSource};

/// Memory accounting modes for [`Cord::estimated_memory_usage`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum MemoryAccounting {
    /// Counts the *approximate* number of bytes held in full or in part by
    /// this cord. Cords that share memory are each "charged" independently
    /// for the same shared memory, and memory referenced more than once by
    /// the same cord is counted more than once.
    #[default]
    Total,
    /// Like [`Total`](Self::Total), except that memory referenced more than
    /// once by this cord is only counted once — e.g. appending the same
    /// cord to a cord twice counts the shared data twice under `Total` but
    /// once here. More expensive to compute when the cord shares memory,
    /// since references to shared nodes must be deduplicated; prefer
    /// [`Total`](Self::Total) or [`FairShare`](Self::FairShare) unless an
    /// estimate this precise is actually needed.
    TotalMorePrecise,
    /// Counts the *approximate* number of bytes held by this cord weighted by
    /// the sharing ratio of that data: memory shared by four cords is charged
    /// one quarter to each.
    FairShare,
}

/// A rope-like sequence of bytes with cheap append, prepend, slicing and
/// cloning.
///
/// A `Cord` stores its bytes either inline (up to 15 bytes, no allocation) or
/// in a reference counted B-tree of immutable buffers. This makes it well
/// suited for large byte sequences that are built incrementally, sliced, or
/// shared across API boundaries, e.g. wire-format messages that need a header
/// prepended or a payload appended.
///
/// The representation provides:
///
/// * `size_of::<Cord>() == 16` with a 15 byte small-value optimization.
/// * O(log n) append, prepend and slicing; O(1) clone (a handle copy for
///   inline cords or one reference-count increment for tree-backed cords).
/// * Amortized in-place appends into spare capacity of privately owned
///   buffers; small values are copied instead of shared to keep memory
///   overhead low.
/// * Zero-copy adoption of custom [`Cord::from_owner`] values and large
///   `Vec<u8>` / `String` / `Arc<[u8]>` / `&'static [u8]` values.
///
/// Cords should not be used for general string data: they have more overhead
/// than `Vec<u8>` and random access is O(log n).
///
/// # Thread safety
///
/// `Cord` is `Send + Sync`, with the thread safety of an ordinary Rust
/// value: any number of threads may hold `&Cord` at once, including clones
/// of the same cord, while mutating one requires `&mut Cord`. This holds
/// together with cheap cloning because tree-backed clones increment one
/// reference count — clones share the underlying buffers but behave as
/// independent values, since a buffer is only ever written in place while
/// exactly one cord references it, reference counts are atomic, and buffers
/// shared between cords are never modified. See the README's "Sharing and
/// mutation" section for the full picture.
///
/// # Bounds checking
///
/// Like `Vec` and `bytes::Bytes`, methods taking indices or ranges panic when
/// out of bounds; [`get`](Self::get) is the non-panicking variant, covering
/// both indices and ranges.
///
/// # Limits
///
/// A buffer or tree node can be referenced at most ~2^30 times (an `i32`
/// count): exceeding it aborts the process rather than risking
/// a use-after-free on overflow, exactly like `Arc`. This is not reachable
/// with ordinary use — only pathological self-sharing (repeatedly appending
/// a cord to itself) drives a single node's count that high.
///
#[repr(transparent)]
pub struct Cord {
    pub(crate) data: InlineData,
}

// SAFETY: a cord is either inline data or a pointer to reference counted
// nodes. Nodes shared between cords are immutable and reference counts are
// atomic. External owners are `Send`, are consulted only while constructing
// a node, and are exclusively dropped after its final reference is released;
// shared access reads only the cached immutable byte view.
unsafe impl Send for Cord {}
unsafe impl Sync for Cord {}

const _: () = assert!(core::mem::size_of::<Cord>() == 16);

// --- Free helpers on reps ---------------------------------------------------

/// Creates a new flat or btree out of `data`. Requires non-empty data.
#[inline]
fn new_tree(data: &[u8], alloc_hint: usize) -> OwnedRep {
    debug_assert_ne!(data, []);
    // SAFETY: `data` is non-empty (checked above), so both `flat::create`
    // calls (whole-`data` or the `MAX_FLAT_LENGTH`-sized first chunk) get a
    // non-empty slice, and `append_data` gets the (possibly empty)
    // remainder of an already non-empty `data`. Each constructor returns a
    // fresh rep with a refcount of one, adopted into the `OwnedRep`.
    unsafe {
        if data.len() <= MAX_FLAT_LENGTH {
            return OwnedRep::from_raw(flat::create(data, alloc_hint));
        }
        let first = flat::create(&data[..MAX_FLAT_LENGTH], 0);
        let root = CordRepBtree::create(first);
        let tree = CordRepBtree::append_data(root, &data[MAX_FLAT_LENGTH..], alloc_hint);
        OwnedRep::from_raw(tree.as_rep())
    }
}

/// Returns `rep` converted into a btree (a no-op if it already is one),
/// adopting `rep`'s reference.
#[inline]
fn force_btree(rep: OwnedRep) -> *mut CordRepBtree {
    let raw = rep.into_raw();
    // SAFETY: `raw` is `rep`'s just-transferred-out reference: if it's
    // already a btree it's returned unchanged (same reference), otherwise
    // `CordRepBtree::create` adopts it into a freshly created btree. Either
    // way the original reference is preserved, now represented by the
    // returned pointer.
    unsafe { if raw.is_btree() { raw.cast() } else { CordRepBtree::create(raw) } }
}

/// Creates a rep from a large owned buffer. Copies the data if the buffer is
/// small or wasteful, adopts it otherwise. Requires `len > MAX_INLINE`.
fn rep_from_owned<O: StableBytes>(owner: O, capacity: usize) -> OwnedRep {
    let bytes = owner.as_bytes();
    debug_assert!(bytes.len() > MAX_INLINE);
    if bytes.len() <= MAX_BYTES_TO_COPY || bytes.len() < capacity / 2 {
        // Short: copy to avoid the external node overhead.
        // Wasteful: copy to avoid pinning too much unused memory.
        let rep = new_tree(bytes, 0);
        // Drop the owner explicitly: if its destructor panics, a pending
        // return value would leak (rust-lang/rust#47949), but a local is
        // still dropped during the unwind.
        drop(owner);
        return rep;
    }
    // SAFETY: `CordRepExternal::create` returns a fresh non-empty rep.
    unsafe { OwnedRep::from_raw(CordRepExternal::create(owner)) }
}

/// Creates a rep from a standard global byte allocation. Copies the data if
/// the buffer is small or wasteful, and otherwise transfers the allocation
/// to the compact global external node. Requires `len > MAX_INLINE`.
fn rep_from_global<O: GlobalBytes>(owner: O) -> OwnedRep {
    let bytes = owner.as_bytes();
    let allocation_size = owner.allocation_size();
    debug_assert!(bytes.len() > MAX_INLINE);
    if bytes.len() <= MAX_BYTES_TO_COPY || bytes.len() < allocation_size / 2 {
        return new_tree(bytes, 0);
    }
    // SAFETY: the copy branch above returned for lengths at or below
    // `MAX_BYTES_TO_COPY`, so `owner` is non-empty. `create_global` returns a
    // fresh rep that is adopted by `OwnedRep`.
    unsafe { OwnedRep::from_raw(CordRepExternal::create_global(owner)) }
}

/// Attempts to append (a prefix of) `src` in place into the writable end of
/// `root`: `root`'s own spare flat capacity, or a non-full flat found at the
/// tree's right-most leaf. Returns the number of bytes copied.
#[inline]
fn prepare_append_region(root: &mut rep::UniqueRep<'_>, src: &[u8]) -> usize {
    if root.as_ref().is_btree() {
        // SAFETY: `root`'s uniqueness proves `ref_is_one()` at the top of
        // the tree, which is `get_append_buffer`'s precondition; it
        // establishes uniqueness of descendants dynamically as it walks
        // down, and (on success) returns a region already accounted for in
        // every node's length on the path, which this call fills
        // immediately.
        return unsafe {
            match CordRepBtree::get_append_buffer(root.as_ptr().cast(), src.len()) {
                Some((ptr, n)) => {
                    core::ptr::copy_nonoverlapping(src.as_ptr(), ptr, n);
                    n
                }
                None => 0,
            }
        };
    }
    if !root.as_ref().is_flat() {
        return 0;
    }
    let in_use = root.as_ref().len();
    // SAFETY: `root.as_ref().is_flat()` was just confirmed above.
    let spare = unsafe { root.flat_spare_capacity_mut() };
    let n = spare.len().min(src.len());
    if n == 0 {
        return 0;
    }
    // Vec-like order: fill the spare capacity, then commit the new length.
    spare[..n].write_copy_of_slice(&src[..n]);
    // SAFETY: `root` is a flat whose first `in_use + n` bytes are now
    // initialized, all within its capacity (`n <= spare.len()`).
    unsafe { root.set_len(in_use + n) };
    n
}

/// Returns the flat data of `rep` if it is a single contiguous buffer.
fn get_flat_aux(rep: RepRef<'_>) -> Option<&[u8]> {
    if rep.is_btree() {
        // SAFETY: tag checked on the line above.
        unsafe { rep.btree_unchecked() }.as_flat()
    } else {
        // SUBSTRING, EXTERNAL or FLAT: all are data edges.
        debug_assert!(rep.is_data_edge());
        // SAFETY: not BTREE (checked above) means SUBSTRING, EXTERNAL or
        // FLAT, all of which are data edges (see the comment above).
        Some(unsafe { rep.data() })
    }
}

/// `extract_append_buffer` for any rep type. Consumes `rep`'s reference,
/// which comes back split between the returned `ExtractResult`'s `tree` and
/// `extracted` fields: exactly one is non-`None` if extraction was possible
/// (repurposed as the extracted buffer, and whatever remains of the tree, if
/// any); otherwise `tree` alone carries the reference back unchanged.
fn extract_append_buffer(rep: OwnedRep, min_capacity: usize) -> rep::btree::ExtractResult {
    use rep::btree::ExtractResult;
    let raw = rep.into_raw();
    // SAFETY: `raw` is `rep`'s just-transferred reference (live per
    // `OwnedRep`'s invariant); reading its tag is a read-only query, and if
    // it is a btree, adopting it into `CordRepBtree::extract_append_buffer`
    // matches that fn's own contract.
    unsafe {
        if raw.is_btree() {
            return CordRepBtree::extract_append_buffer(as_btree(raw), min_capacity);
        }
    }
    // SAFETY: `raw` is a live rep (transferred from `rep` above); reading
    // its tag, refcount and (if flat) capacity are all read-only queries.
    unsafe {
        if raw.is_flat() && raw.ref_is_one() && flat::capacity(raw) - raw.length() >= min_capacity {
            return ExtractResult { tree: None, extracted: NonNull::new(raw) };
        }
    }
    ExtractResult { tree: NonNull::new(raw), extracted: None }
}

#[cold]
#[inline(never)]
#[track_caller]
fn length_overflow() -> ! {
    panic!("Cord length overflow")
}

impl Cord {
    /// Panics (via [`length_overflow`]) unless `self.len() + added` fits in a
    /// `usize`. Every path that grows a cord goes through one of
    /// `append_slice`, `prepend_slice`, `append_tree` or `prepend_tree`,
    /// which call this before touching the representation: node lengths are
    /// summed unchecked below this layer, and structural sharing makes a
    /// cord's length reachable near `usize::MAX` without that much memory.
    #[inline]
    fn check_length(&self, added: usize) {
        if added > usize::MAX - self.len() {
            length_overflow();
        }
    }

    /// [`check_length`](Self::check_length) for an owned `input` of length
    /// `added`, returned back unless it overflows. On overflow `input` is
    /// dropped *before* panicking: its owner's destructor may itself panic
    /// (`from_owner`), which during the overflow panic's unwind would abort
    /// the process; this way such a panic propagates on its own instead.
    #[inline]
    fn check_length_of<T>(&self, added: usize, input: T) -> T {
        if added > usize::MAX - self.len() {
            drop(input);
            length_overflow();
        }
        input
    }
}

// --- Internal representation helpers --------------------------------------

impl Cord {
    /// The tree, if this cord is not inline. Kept as a raw-pointer accessor
    /// for `lib.rs` call sites (`validate`/`dump`/`make_substring`) not yet
    /// converted to the handle types; new code should prefer
    /// [`tree_ref`](Self::tree_ref).
    #[inline]
    pub(crate) fn tree(&self) -> Option<*mut CordRep> {
        self.data.tree()
    }

    /// The tree, if this cord is not inline, as a borrowed [`RepRef`].
    #[inline]
    pub(crate) fn tree_ref(&self) -> Option<RepRef<'_>> {
        match self.data.view() {
            Repr::Tree(tree) => Some(tree),
            Repr::Inline(_) => None,
        }
    }

    #[inline]
    pub(crate) fn is_tree(&self) -> bool {
        self.data.is_tree()
    }

    /// The inline data. Requires `!is_tree()`.
    #[inline]
    pub(crate) fn inline_slice(&self) -> &[u8] {
        self.data.inline_slice()
    }

    /// Creates a cord holding `rep`, adopting its reference. Requires
    /// `rep.len() != 0`.
    #[inline]
    pub(crate) fn from_owned_rep(rep: OwnedRep) -> Self {
        // SAFETY: `rep` is a live rep per `OwnedRep`'s own invariant.
        unsafe { rep::debug_assert_nonempty_rep(rep.as_ref().as_ptr()) };
        Self { data: InlineData::from_tree(rep) }
    }

    /// Creates an inline cord. Requires `data.len() <= MAX_INLINE`.
    #[inline]
    pub(crate) fn from_inline(data: &[u8]) -> Self {
        Self { data: InlineData::inline_from(data) }
    }

    /// Commits `rep` as `self`'s new tree, or resets `self` to empty inline
    /// data if `rep` is `None`. Does *not* touch whatever tree `self` may
    /// have held before — the caller must have already accounted for its
    /// reference (used after `extract_append_buffer`, which repurposes it
    /// into `rep`'s fields itself).
    #[inline]
    fn set_tree_or_empty(&mut self, rep: Option<OwnedRep>) {
        match rep {
            Some(rep) => self.data.set_tree(rep),
            None => self.data = InlineData::new(),
        }
    }

    /// Creates a flat from the inline data with `extra` bytes of capacity.
    ///
    /// # Safety
    ///
    /// `self` must currently be inline (`!self.is_tree()`).
    unsafe fn make_flat_with_extra_capacity(&self, extra: usize) -> *mut CordRep {
        let len = self.data.inline_size();
        // SAFETY: `flat::new` returns a fresh flat with a refcount of one
        // and capacity `>= MIN_FLAT_LENGTH > MAX_INLINE` (see flat.rs's
        // const assertion), so the 15-byte inline tail always fits
        // regardless of `len`/`extra`; `set_length` and the payload pointer
        // below are sound because `result` is exclusively owned by this
        // call.
        unsafe {
            let result = flat::new(len + extra);
            result.set_length(len);
            let capacity = flat::capacity(result);
            let dst = core::slice::from_raw_parts_mut(flat::data(result).cast::<MaybeUninit<u8>>(), capacity);
            self.data.copy_max_inline_to(dst);
            result
        }
    }

    /// Appends `tree` (a non-empty rep) to `self`, folding it into `self`'s
    /// existing representation, adopting `tree`'s reference.
    fn append_tree(&mut self, tree: OwnedRep) {
        debug_assert!(tree.len() != 0);
        let tree = self.check_length_of(tree.len(), tree);
        if self.is_tree() {
            let cur = self.data.take_tree().expect("is_tree() checked above");
            // SAFETY: `append`'s raw result carries the reference that
            // `force_btree`'s consumed input transferred in; adopted here
            // and installed below.
            let owned = unsafe {
                let btree = force_btree(cur);
                let appended = CordRepBtree::append(btree, tree.into_raw());
                OwnedRep::from_raw(appended.as_rep())
            };
            self.data.set_tree(owned);
        } else {
            let mut tree = tree;
            if !self.data.is_empty() {
                // SAFETY: creates a fresh single-leaf btree from the inline
                // data and appends `tree` into it.
                tree = unsafe {
                    let flat = self.make_flat_with_extra_capacity(0);
                    let btree = CordRepBtree::create(flat);
                    let appended = CordRepBtree::append(btree, tree.into_raw());
                    OwnedRep::from_raw(appended.as_rep())
                };
            }
            self.data.set_tree(tree);
        }
    }

    /// Prepends `tree` (a non-empty rep) to `self`, folding it into `self`'s
    /// existing representation, adopting `tree`'s reference.
    fn prepend_tree(&mut self, tree: OwnedRep) {
        debug_assert!(tree.len() != 0);
        let tree = self.check_length_of(tree.len(), tree);
        if self.is_tree() {
            let cur = self.data.take_tree().expect("is_tree() checked above");
            // SAFETY: see `append_tree`.
            let owned = unsafe {
                let btree = force_btree(cur);
                let prepended = CordRepBtree::prepend(btree, tree.into_raw());
                OwnedRep::from_raw(prepended.as_rep())
            };
            self.data.set_tree(owned);
        } else {
            let mut tree = tree;
            if !self.data.is_empty() {
                // SAFETY: see `append_tree`.
                tree = unsafe {
                    let flat = self.make_flat_with_extra_capacity(0);
                    let btree = CordRepBtree::create(flat);
                    let prepended = CordRepBtree::prepend(btree, tree.into_raw());
                    OwnedRep::from_raw(prepended.as_rep())
                };
            }
            self.data.set_tree(tree);
        }
    }

    /// Appends `src`, using spare capacity in the last flat where possible.
    #[inline]
    pub(crate) fn append_slice(&mut self, mut src: &[u8]) {
        if src.is_empty() {
            return;
        }
        self.check_length(src.len());
        let owned_cur: OwnedRep;
        if let Some(mut unique) = self.data.tree_unique() {
            let appended = prepare_append_region(&mut unique, src);
            src = &src[appended..];
            if src.is_empty() {
                // In-place growth above already updated the existing tree;
                // `self.data`'s reference is untouched.
                return;
            }
            owned_cur = self.data.take_tree().expect("tree_unique() proved this is a tree");
        } else if self.is_tree() {
            owned_cur = self.data.take_tree().expect("is_tree() checked above");
        } else {
            // Try to fit in the inline buffer if possible.
            let inline_length = self.data.inline_size();
            if src.len() <= MAX_INLINE - inline_length {
                self.data.push_back_inline(src);
                return;
            }
            // Allocate a flat that is a perfect fit on the first append
            // exceeding the inline size. Subsequent growth is amortized
            // until we reach the maximum flat size.
            // SAFETY: creates a fresh flat and copies the existing inline
            // bytes plus as much of `src` as fits into it; the fresh flat's
            // single reference is adopted into `owned_cur` (sole owner).
            owned_cur = unsafe {
                let r = flat::new(inline_length + src.len());
                let appended = src.len().min(flat::capacity(r) - inline_length);
                core::ptr::copy_nonoverlapping(self.data.as_chars(), flat::data(r), inline_length);
                core::ptr::copy_nonoverlapping(src.as_ptr(), flat::data(r).add(inline_length), appended);
                r.set_length(inline_length + appended);
                src = &src[appended..];
                OwnedRep::from_raw(r)
            };
            if src.is_empty() {
                self.data.set_tree(owned_cur);
                return;
            }
        }

        // Limit spare tail capacity to roughly 10% of the cord's length.
        // SAFETY: `append_data`'s raw result carries the reference that
        // `force_btree`'s consumed input transferred in; adopted here and
        // installed below.
        let owned = unsafe {
            let tree = force_btree(owned_cur);
            let min_growth = (tree.length() / 10).max(src.len());
            let tree = CordRepBtree::append_data(tree, src, min_growth - src.len());
            OwnedRep::from_raw(tree.as_rep())
        };
        self.data.set_tree(owned);
    }

    /// Prepends `src`.
    pub(crate) fn prepend_slice(&mut self, src: &[u8]) {
        if src.is_empty() {
            return;
        }
        self.check_length(src.len());
        if !self.is_tree() {
            let cur_size = self.data.inline_size();
            if cur_size + src.len() <= MAX_INLINE {
                self.data.push_front_inline(src);
                return;
            }
            self.prepend_tree(new_tree(src, 0));
            return;
        }

        let owned_cur = self.data.take_tree().expect("is_tree() checked above");
        // Unlike append capacity, spare bytes at the end of a flat cannot
        // absorb a later prepend, so request no unusable extra capacity.
        // SAFETY: `prepend_data`'s raw result carries the reference that
        // `force_btree`'s consumed input transferred in; adopted here and
        // installed below.
        let owned = unsafe {
            let tree = force_btree(owned_cur);
            let tree = CordRepBtree::prepend_data(tree, src, 0);
            OwnedRep::from_raw(tree.as_rep())
        };
        self.data.set_tree(owned);
    }

    /// Appends `src` with precise sizing (no spare capacity is used or
    /// allocated). Requires `0 < src.len() <= MAX_FLAT_LENGTH`.
    ///
    /// # Safety
    ///
    /// `0 < src.len() <= MAX_FLAT_LENGTH` must hold (`flat::create`'s own
    /// precondition on the else branch).
    pub(crate) unsafe fn append_precise(&mut self, src: &[u8]) {
        debug_assert_ne!(src, []);
        debug_assert!(src.len() <= MAX_FLAT_LENGTH);
        if self.remaining_inline_capacity() >= src.len() {
            self.data.push_back_inline(src);
        } else {
            // SAFETY: `src.len() <= MAX_FLAT_LENGTH` per this fn's own
            // contract.
            self.append_tree(unsafe { OwnedRep::from_raw(flat::create(src, 0)) });
        }
    }

    /// Prepends `src` with precise sizing. Requires `0 < src.len() <= MAX_FLAT_LENGTH`.
    ///
    /// # Safety
    ///
    /// Same contract as [`append_precise`](Self::append_precise).
    unsafe fn prepend_precise(&mut self, src: &[u8]) {
        debug_assert_ne!(src, []);
        debug_assert!(src.len() <= MAX_FLAT_LENGTH);
        if self.remaining_inline_capacity() >= src.len() {
            self.data.push_front_inline(src);
        } else {
            // SAFETY: `src.len() <= MAX_FLAT_LENGTH` per this fn's own
            // contract.
            self.prepend_tree(unsafe { OwnedRep::from_raw(flat::create(src, 0)) });
        }
    }

    #[inline]
    fn remaining_inline_capacity(&self) -> usize {
        if self.is_tree() { 0 } else { MAX_INLINE - self.data.inline_size() }
    }

    /// Appends another cord (borrowed).
    pub(crate) fn append_cord(&mut self, src: &Cord) {
        if src.is_empty() {
            return;
        }
        self.check_length(src.len());
        if self.is_empty() {
            // The destination is empty: take the tree or copy inline data.
            match src.tree_ref() {
                Some(tree) => self.data.set_tree(tree.to_owned()),
                None => self.data = src.data,
            }
            return;
        }
        // For short cords it is faster to copy data if there is room.
        let src_size = src.len();
        if src_size <= MAX_BYTES_TO_COPY {
            match src.tree_ref() {
                None => self.append_slice(src.inline_slice()),
                Some(tree) if tree.is_flat() => self.append_slice(
                    // SAFETY: `tree.is_flat()` (match guard) implies `is_data_edge()`.
                    unsafe { tree.data() },
                ),
                Some(_) => {
                    let mut it = ForwardChunks::new(src);
                    while let Some(chunk) = it.next_chunk() {
                        self.append_slice(chunk);
                    }
                }
            }
            return;
        }
        // Guaranteed to be a tree (MAX_BYTES_TO_COPY > MAX_INLINE).
        self.append_tree(
            src.tree_ref().expect("cord larger than MAX_BYTES_TO_COPY must be a tree").to_owned(),
        );
    }

    /// Appends another cord (owned), stealing its tree.
    pub(crate) fn append_owned_cord(&mut self, mut src: Cord) {
        if src.is_empty() {
            return;
        }
        // Checked in place rather than through `check_length_of`: moving
        // `src` through it copies the argument as one 16-byte load, and a
        // fresh clone (`append(x.clone())`) was just stored as two 8-byte
        // halves (see `InlineData::clone_with_ref`), which the CPU cannot
        // forward into the wider load, so every such append stalled.
        if src.len() > usize::MAX - self.len() {
            drop(src);
            length_overflow();
        }
        if self.is_empty() {
            match src.data.take_tree() {
                Some(tree) => self.data.set_tree(tree),
                None => self.data = src.data,
            }
            return;
        }
        let src_size = src.len();
        if src_size <= MAX_BYTES_TO_COPY {
            match src.tree_ref() {
                None => self.append_slice(src.inline_slice()),
                Some(tree) if tree.is_flat() => self.append_slice(
                    // SAFETY: `tree.is_flat()` (match guard) implies `is_data_edge()`.
                    unsafe { tree.data() },
                ),
                Some(_) => {
                    let mut it = ForwardChunks::new(&src);
                    while let Some(chunk) = it.next_chunk() {
                        self.append_slice(chunk);
                    }
                }
            }
            return;
        }
        self.append_tree(src.data.take_tree().expect("cord larger than MAX_BYTES_TO_COPY must be a tree"));
    }

    /// Prepends another cord (borrowed).
    pub(crate) fn prepend_cord(&mut self, src: &Cord) {
        if src.is_empty() {
            return;
        }
        self.check_length(src.len());
        if let Some(tree) = src.tree_ref() {
            self.prepend_tree(tree.to_owned());
            return;
        }
        self.prepend_slice(src.inline_slice());
    }

    /// Prepends another cord (owned), stealing its tree.
    pub(crate) fn prepend_owned_cord(&mut self, mut src: Cord) {
        if src.is_empty() {
            return;
        }
        // Checked in place, as in `append_owned_cord`.
        if src.len() > usize::MAX - self.len() {
            drop(src);
            length_overflow();
        }
        if let Some(tree) = src.data.take_tree() {
            self.prepend_tree(tree);
            return;
        }
        self.prepend_slice(src.inline_slice());
    }

    /// Appends a large owned buffer, adopting it if worthwhile.
    pub(crate) fn append_owned<O: StableBytes>(&mut self, owner: O, capacity: usize) {
        let len = owner.as_bytes().len();
        // Checked here, while `owner` can still be dropped before the
        // overflow panic: the small path below copies from a live `owner`.
        let owner = self.check_length_of(len, owner);
        if len <= MAX_BYTES_TO_COPY {
            self.append_slice(owner.as_bytes());
        } else {
            self.append_tree(rep_from_owned(owner, capacity));
        }
    }

    /// Appends a standard globally allocated byte buffer, adopting its
    /// allocation when worthwhile.
    pub(crate) fn append_global<O: GlobalBytes>(&mut self, owner: O) {
        let len = owner.as_bytes().len();
        if len <= MAX_BYTES_TO_COPY {
            self.append_slice(owner.as_bytes());
        } else {
            self.append_tree(rep_from_global(owner));
        }
    }

    /// Prepends a large owned buffer, adopting it if worthwhile.
    pub(crate) fn prepend_owned<O: StableBytes>(&mut self, owner: O, capacity: usize) {
        let len = owner.as_bytes().len();
        // Checked here, while `owner` can still be dropped before the
        // overflow panic: the small path below copies from a live `owner`.
        let owner = self.check_length_of(len, owner);
        if len <= MAX_BYTES_TO_COPY {
            self.prepend_slice(owner.as_bytes());
        } else {
            self.prepend_tree(rep_from_owned(owner, capacity));
        }
    }

    /// Prepends a standard globally allocated byte buffer, adopting its
    /// allocation when worthwhile.
    pub(crate) fn prepend_global<O: GlobalBytes>(&mut self, owner: O) {
        let len = owner.as_bytes().len();
        if len <= MAX_BYTES_TO_COPY {
            self.prepend_slice(owner.as_bytes());
        } else {
            self.prepend_tree(rep_from_global(owner));
        }
    }

    /// Creates a cord from an owned buffer, adopting it if worthwhile.
    pub(crate) fn from_owned<O: StableBytes>(owner: O, capacity: usize) -> Self {
        let bytes = owner.as_bytes();
        if bytes.len() <= MAX_INLINE {
            return Self::from_inline(bytes);
        }
        Self::from_owned_rep(rep_from_owned(owner, capacity))
    }

    /// Creates a cord from a standard globally allocated byte buffer.
    pub(crate) fn from_global<O: GlobalBytes>(owner: O) -> Self {
        let bytes = owner.as_bytes();
        if bytes.len() <= MAX_INLINE {
            return Self::from_inline(bytes);
        }
        Self::from_owned_rep(rep_from_global(owner))
    }

    /// Appends the contents of a [`CordBuffer`].
    pub(crate) fn append_buffer(&mut self, buffer: CordBuffer) {
        if buffer.is_empty() {
            return;
        }
        match buffer.consume() {
            // SAFETY: a consumed buffer's rep is a fresh flat with a
            // refcount of one.
            ConsumedBuffer::Rep(rep) => self.append_tree(unsafe { OwnedRep::from_raw(rep) }),
            // SAFETY: a consumed short buffer's slice is at most
            // `MAX_FLAT_LENGTH`.
            ConsumedBuffer::Short(short) => unsafe { self.append_precise(short.as_slice()) },
        }
    }

    /// Prepends the contents of a [`CordBuffer`].
    pub(crate) fn prepend_buffer(&mut self, buffer: CordBuffer) {
        if buffer.is_empty() {
            return;
        }
        match buffer.consume() {
            // SAFETY: as in `append_buffer`.
            ConsumedBuffer::Rep(rep) => self.prepend_tree(unsafe { OwnedRep::from_raw(rep) }),
            // SAFETY: as in `append_buffer`.
            ConsumedBuffer::Short(short) => unsafe { self.prepend_precise(short.as_slice()) },
        }
    }

    /// Locates the last flat or external chunk without initializing an
    /// iterator, by descending the back edge of each btree level. Returns
    /// empty for an empty cord.
    #[inline]
    pub(crate) fn last_chunk(&self) -> &[u8] {
        let Some(node) = self.tree_ref() else {
            return self.data.inline_slice();
        };
        if !node.is_btree() {
            // FLAT, EXTERNAL or a SUBSTRING thereof: all are data edges.
            // SAFETY: see the comment above.
            return unsafe { node.data() };
        }
        // SAFETY: tag checked on the line above.
        let mut tree = unsafe { node.btree_unchecked() };
        let mut height = tree.height();
        while height > 0 {
            height -= 1;
            // SAFETY: as in `first_chunk`: a well-formed non-leaf node is
            // never empty and its back edge is a btree node of one lesser
            // height.
            tree = unsafe { tree.edge_at::<{ rep::btree::BACK }>().btree_unchecked() };
        }
        // SAFETY: `tree` is a non-empty leaf, so its back edge is a data
        // edge (FLAT, EXTERNAL or SUBSTRING) kept alive by the tree.
        unsafe { tree.edge_at::<{ rep::btree::BACK }>().data() }
    }

    /// Locates the first flat or external chunk without initializing an
    /// iterator. Returns empty for an empty cord.
    pub(crate) fn first_chunk(&self) -> &[u8] {
        let Some(node) = self.tree_ref() else {
            return self.data.inline_slice();
        };
        if !node.is_btree() {
            // FLAT, EXTERNAL or a SUBSTRING thereof: all are data edges.
            // SAFETY: see the comment above.
            return unsafe { node.data() };
        }
        // SAFETY: tag checked on the line above.
        let mut tree = unsafe { node.btree_unchecked() };
        let mut height = tree.height();
        while height > 0 {
            height -= 1;
            // SAFETY: this loop only reaches non-leaf nodes (`height > 0`
            // here); a well-formed btree node is never empty, so
            // `edge_at`'s non-empty requirement holds, and the returned
            // edge is itself a btree node of one lesser height, satisfying
            // `btree_unchecked`'s requirement.
            tree = unsafe { tree.edge_at::<{ rep::btree::FRONT }>().btree_unchecked() };
        }
        // SAFETY: the loop above runs until `height == 0`, so `tree` is a
        // leaf; a well-formed btree node is never empty, so `tree.begin()`
        // is a valid index in `[begin(), end())`.
        unsafe { tree.data(tree.begin()) }
    }

    /// Slow path of [`make_contiguous`](Self::make_contiguous).
    fn flatten_slow_path(&mut self) {
        let total_size = self.len();
        let new_tree = if total_size <= MAX_FLAT_LENGTH {
            // SAFETY: `flat::new` returns a fresh flat with a refcount of
            // one.
            let mut owned = unsafe { OwnedRep::from_raw(flat::new(total_size)) };
            let mut unique = owned.try_unique().expect("freshly allocated flat has refcount one");
            // SAFETY: `unique` wraps the flat just allocated by `flat::new`
            // above.
            let spare = unsafe { unique.flat_spare_capacity_mut() };
            self.copy_to_uninit(&mut spare[..total_size]);
            // SAFETY: the flat's first `total_size` bytes (within its
            // capacity: `spare` held them) were just initialized.
            unsafe { unique.set_len(total_size) };
            owned
        } else {
            let mut buffer: Vec<u8> = Vec::with_capacity(total_size);
            self.copy_to_uninit(buffer.spare_capacity_mut());
            // SAFETY: `copy_to_uninit` just initialized the first
            // `total_size` bytes (`buffer`'s full capacity) of `buffer`'s
            // spare capacity.
            unsafe { buffer.set_len(total_size) };
            // SAFETY: this is the `total_size > MAX_FLAT_LENGTH` branch, so
            // `buffer` is non-empty. `create_global` returns a fresh rep that
            // is adopted by `OwnedRep`.
            unsafe { OwnedRep::from_raw(CordRepExternal::create_global(buffer)) }
        };
        // Install the copy before releasing the old tree: releasing it may
        // run a `from_owner` destructor, and if that panics the cord must
        // still hold its contents rather than be left empty.
        let old = self.data.take_tree();
        self.data.set_tree(new_tree);
        drop(old);
    }

    /// Copies all bytes to `dst`, which must have room for `self.len()`
    /// bytes.
    fn copy_to_uninit(&self, dst: &mut [MaybeUninit<u8>]) {
        if let Some(chunk) = self.as_contiguous() {
            dst[..chunk.len()].write_copy_of_slice(chunk);
            return;
        }
        let mut dst = dst;
        let mut it = ForwardChunks::new(self);
        while let Some(chunk) = it.next_chunk() {
            let (head, tail) = dst.split_at_mut(chunk.len());
            head.write_copy_of_slice(chunk);
            dst = tail;
        }
    }
}

// --- Public API ---------------------------------------------------------------

impl Cord {
    /// Creates an empty cord. Does not allocate.
    ///
    /// ```
    /// use cord_rs::Cord;
    /// let cord = Cord::new();
    /// assert!(cord.is_empty());
    /// ```
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self { data: InlineData::new() }
    }

    /// Creates a cord backed by the byte storage exposed by `owner`, without
    /// copying those bytes into a separate payload allocation.
    ///
    /// The owner is moved into the cord and retained while any cord references
    /// its storage. It is dropped after the final such reference is released.
    /// The byte view is obtained during construction and cached; traversal
    /// does not call [`AsRef::as_ref`] again.
    ///
    /// Every non-empty owner is retained at construction, including owners
    /// exposing 15 bytes or less. An owner exposing an empty slice is dropped
    /// immediately and produces an empty cord. Later cord operations still
    /// follow the usual copying and coalescing policies: for example, a small
    /// slice can be copied inline, after which that slice does not retain the
    /// owner.
    ///
    /// Use the ordinary [`From`] implementations for `Vec<u8>`, `String` and
    /// `Box<[u8]>`; their compact representation can transfer a uniquely owned
    /// allocation back into a `Vec<u8>`, while converting a custom-owner cord
    /// to `Vec<u8>` or `String` copies its bytes.
    ///
    /// [`Self::estimated_memory_usage`] counts the exposed bytes and an
    /// approximate external-node overhead. It cannot account for other
    /// allocations or metadata retained inside an arbitrary owner.
    ///
    /// # Example
    ///
    /// ```
    /// use cord_rs::Cord;
    ///
    /// let cord = Cord::from_owner([b'x'; 32]);
    /// assert_eq!(cord, &[b'x'; 32]);
    /// ```
    #[must_use]
    pub fn from_owner<O>(owner: O) -> Self
    where
        O: AsRef<[u8]> + Send + 'static,
    {
        let Some(rep) = CordRepExternal::create_owner(owner) else {
            return Self::new();
        };
        // SAFETY: `create_owner` returned a fresh, non-empty external rep and
        // transferred its sole reference to this call.
        Self::from_owned_rep(unsafe { OwnedRep::from_raw(rep) })
    }

    /// Creates a cord referencing static data without copying it.
    ///
    /// Values of 15 bytes or less are stored inline instead. The `'static`
    /// lifetime makes the storage validity explicit in the type.
    ///
    /// ```
    /// use cord_rs::Cord;
    /// static PAYLOAD: [u8; 32] = [0xAB; 32];
    /// let cord = Cord::from_static(&PAYLOAD);
    /// assert_eq!(cord.as_contiguous(), Some(&PAYLOAD[..]));
    /// ```
    pub fn from_static<T: AsRef<[u8]> + ?Sized>(data: &'static T) -> Self {
        let bytes = data.as_ref();
        if bytes.len() <= MAX_INLINE {
            return Self::from_inline(bytes);
        }
        // SAFETY: `CordRepExternal::create` returns a fresh non-empty rep.
        Self::from_owned_rep(unsafe { OwnedRep::from_raw(CordRepExternal::create(bytes)) })
    }

    /// Creates a cord by copying `data`.
    ///
    /// Equivalent to `Cord::from(data)`.
    #[inline]
    #[must_use]
    pub fn copy_from_slice(data: &[u8]) -> Self {
        if data.len() <= MAX_INLINE {
            return Self::from_inline(data);
        }
        Self::copy_from_slice_to_tree(data)
    }

    /// The tree half of [`copy_from_slice`](Self::copy_from_slice), kept
    /// out of line: inlined, the whole tree builder lands in every caller
    /// and its register pressure costs the inline path a full prologue.
    #[inline(never)]
    fn copy_from_slice_to_tree(data: &[u8]) -> Self {
        Self::from_owned_rep(new_tree(data, 0))
    }

    /// Returns the number of bytes in the cord.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Returns `true` if the cord holds no bytes.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Releases the cord's data, making it empty. Any buffers shared with
    /// other cords have their reference counts decremented.
    #[inline]
    pub fn clear(&mut self) {
        // `take_tree` already resets `self.data` to empty inline data when
        // there was a tree to drop (unref); only the no-tree case (already
        // inline, possibly non-empty) still needs the explicit reset below,
        // so this never stores the empty value twice.
        if self.data.take_tree().is_none() {
            self.data = InlineData::new();
        }
    }

    /// Appends `src` to the cord.
    ///
    /// Accepts byte slices, strings, other cords (borrowed or owned), owned
    /// buffers (`Vec<u8>`, `String`, `Box<[u8]>`, `Arc<[u8]>`, ...) and
    /// [`CordBuffer`]s; see [`CordSource`]. Owned buffers larger than a few
    /// hundred bytes are adopted without copying; appending an owned `Cord`
    /// is a pointer move.
    ///
    /// # Small appends while a clone is alive
    ///
    /// Small appends normally fill spare capacity in the cord's last buffer.
    /// While a clone is alive, that buffer is shared and cannot be written to,
    /// so the append starts a new one, of up to 4 KiB. If this happens on every
    /// append, each buffer stays almost empty, and the cord keeps them all even
    /// after the clones are dropped. In the worst case, a 1 MiB cord built from
    /// 16-byte appends, each with a clone alive, holds about 264 MB.
    ///
    /// To avoid this, collect small pieces in a [`CordBuffer`] and append it once
    /// it is full, or clone less often. Clones do not contain what is still in
    /// the buffer. To compact a cord that is already built, use
    /// [`make_contiguous`](Self::make_contiguous), which copies it into a single
    /// buffer.
    ///
    /// # Panics
    ///
    /// Panics if the combined length would exceed `usize::MAX`. Only
    /// reachable through structural sharing (e.g. repeatedly appending a cord
    /// to itself), which makes a cord's length independent of the memory
    /// behind it — on 32-bit targets a few doublings of a 1 MiB cord get
    /// there.
    ///
    /// ```
    /// use cord_rs::Cord;
    /// let mut cord = Cord::from("hello");
    /// cord.append(", ");
    /// cord.append(String::from("world"));
    /// cord.append(&Cord::from("!"));
    /// assert_eq!(cord, "hello, world!");
    /// ```
    #[inline]
    pub fn append<S: CordSource>(&mut self, src: S) {
        src.append_to(self);
    }

    /// Prepends `src` to the cord. Accepts the same inputs as
    /// [`append`](Self::append).
    ///
    /// Unlike `append`, `prepend` does not currently amortize into spare
    /// front capacity across calls: each call allocates its own buffer for
    /// `src`, so repeated prepending is not O(1) amortized the way repeated
    /// appending is.
    ///
    /// # Panics
    ///
    /// Panics if the combined length would exceed `usize::MAX`. Only
    /// reachable through structural sharing; see [`append`](Self::append).
    ///
    /// ```
    /// use cord_rs::Cord;
    /// let mut cord = Cord::from("world");
    /// cord.prepend("hello ");
    /// assert_eq!(cord, "hello world");
    /// ```
    #[inline]
    pub fn prepend<S: CordSource>(&mut self, src: S) {
        src.prepend_to(self);
    }

    /// Returns a [`CordBuffer`] for appending, reusing spare capacity in the
    /// cord's last buffer if possible.
    ///
    /// Cords keep spare capacity in their last buffer to amortize repeated
    /// appends; this hands that spare capacity to the caller directly
    /// instead of requiring a copy into it. If the cord's last buffer is
    /// privately owned and has at least 16 bytes of spare capacity, that
    /// buffer is *removed* from the cord and returned together with its
    /// existing contents (so the returned buffer has a non-zero length and
    /// a capacity of at least `len + 16`). Otherwise — including when the
    /// cord's data is shared with another cord, since a shared buffer is
    /// never written to — a fresh, empty buffer of the requested `capacity`
    /// (capped at [`CordBuffer::DEFAULT_MAX_CAPACITY`]) is returned instead
    /// of stealing the shared tail. Either way the caller must
    /// [`append`](Self::append) the buffer back to restore the data.
    ///
    /// ```
    /// use cord_rs::Cord;
    /// fn append_random(cord: &mut Cord, mut n: usize) {
    ///     let mut first = true;
    ///     while n > 0 {
    ///         // Reuse the cord's own spare tail capacity on the first
    ///         // buffer only; after that the tail is whatever was just
    ///         // filled, so a plain allocation is just as good.
    ///         let mut buffer = if first {
    ///             cord.take_append_buffer(n)
    ///         } else {
    ///             cord_rs::CordBuffer::with_capacity(n)
    ///         };
    ///         let count = buffer.available().min(n);
    ///         let data = vec![42u8; count]; // e.g. fill from a random source
    ///         buffer.put_slice(&data);
    ///         cord.append(buffer);
    ///         n -= count;
    ///         first = false;
    ///     }
    /// }
    /// let mut cord = Cord::new();
    /// append_random(&mut cord, 10_000);
    /// assert_eq!(cord.len(), 10_000);
    /// ```
    #[inline]
    pub fn take_append_buffer(&mut self, capacity: usize) -> CordBuffer {
        if self.is_empty() {
            return CordBuffer::with_capacity(capacity);
        }
        self.take_append_buffer_slow_path(0, capacity, 16)
    }

    /// Like [`take_append_buffer`](Self::take_append_buffer) with explicit
    /// parameters: a newly allocated buffer uses
    /// [`CordBuffer::with_capacity_and_block_size`]`(capacity, block_size)`
    /// (or the default limit if `block_size` is 0), and an existing buffer is
    /// only reused if it has at least `min_capacity` bytes available.
    pub fn take_append_buffer_with(
        &mut self,
        block_size: usize,
        capacity: usize,
        min_capacity: usize,
    ) -> CordBuffer {
        if self.is_empty() {
            return if block_size != 0 {
                CordBuffer::with_capacity_and_block_size(capacity, block_size)
            } else {
                CordBuffer::with_capacity(capacity)
            };
        }
        self.take_append_buffer_slow_path(block_size, capacity, min_capacity)
    }

    fn take_append_buffer_slow_path(
        &mut self,
        block_size: usize,
        capacity: usize,
        min_capacity: usize,
    ) -> CordBuffer {
        if self.is_tree() {
            let owned = self.data.take_tree().expect("is_tree() checked above");
            let result = extract_append_buffer(owned, min_capacity);
            // On failure `result.tree` carries the taken reference back
            // unchanged; on success it is whatever remains. Reinstall it
            // either way before returning.
            // SAFETY: `result.tree`, when `Some`, carries exactly one
            // reference (`extract_append_buffer`'s contract), adopted here.
            self.set_tree_or_empty(result.tree.map(|t| unsafe { OwnedRep::from_raw(t.as_ptr()) }));
            if let Some(extracted) = result.extracted {
                // SAFETY: `extracted` is a uniquely owned flat with
                // refcount one, no longer referenced by the tree.
                return unsafe { CordBuffer::from_flat(extracted.as_ptr()) };
            }
            return if block_size != 0 {
                CordBuffer::with_capacity_and_block_size(capacity, block_size)
            } else {
                CordBuffer::with_capacity(capacity)
            };
        }
        // Inline: move the inline data into a new buffer.
        let size = self.data.inline_size();
        let max_capacity = usize::MAX - size;
        let capacity = capacity.min(max_capacity) + size;
        let mut buffer = if block_size != 0 {
            CordBuffer::with_capacity_and_block_size(capacity, block_size)
        } else {
            CordBuffer::with_capacity(capacity)
        };
        buffer.put_slice(self.data.inline_slice());
        self.data = InlineData::new();
        buffer
    }

    /// Removes the first `n` bytes.
    ///
    /// O(log n). Mutates the affected chunk in place when this cord
    /// uniquely owns it, otherwise builds a new substring node over the
    /// remainder instead.
    ///
    /// # Panics
    ///
    /// Panics if `n > self.len()`.
    ///
    /// ```
    /// use cord_rs::Cord;
    /// let mut cord = Cord::from("hello world");
    /// cord.advance(6);
    /// assert_eq!(cord, "world");
    /// ```
    #[track_caller]
    pub fn advance(&mut self, n: usize) {
        let len = self.len();
        assert!(n <= len, "cannot advance past end of Cord: n = {n}, len = {len}");
        let Some(tree) = self.tree_ref() else {
            self.data.drop_front_inline(n);
            return;
        };
        if n >= tree.len() {
            self.data.take_tree(); // Drops (unrefs) the old tree.
            return;
        }
        if tree.is_btree() {
            let raw = tree.as_ptr();
            // SAFETY: `sub_tree` borrows the live tree and returns a fresh
            // reference covering the requested suffix.
            let sub = unsafe { OwnedRep::from_raw(CordRepBtree::sub_tree(as_btree(raw), n, tree.len() - n)) };
            // Install the suffix before releasing the old tree: dropping the
            // discarded prefix may run a `from_owner` destructor, which may
            // panic, and `self` must not point at the old tree by then.
            // `set_tree` overwrites `self`'s reference on `raw` without
            // releasing it, so that reference is released here instead.
            self.data.set_tree(sub);
            // SAFETY: releases the reference `self` held on the old tree.
            unsafe { unref(raw) };
            return;
        }
        let tree_len = tree.len();
        let is_substring = tree.is_substring();
        let raw = tree.as_ptr();
        if is_substring && let Some(mut unique) = self.data.tree_unique() {
            // In-place mutation: shift the substring's start forward.
            // SAFETY: `unique` wraps `self.data`'s tree, the same rep `tree`
            // borrows, and `is_substring` (`tree.is_substring()` above)
            // confirms its tag is SUBSTRING.
            *unsafe { unique.substring_start_mut() } += n;
            // SAFETY: the substring now starts `n` bytes later and still ends
            // where it did, so `tree_len - n` bytes of its child remain; that
            // is nonzero (`n < tree_len` above), as a `Cord`'s tree must be.
            unsafe { unique.set_len(tree_len - n) };
            return;
        }
        // SAFETY: standard rep manipulation; `substring` returns a fresh
        // reference, `unref` releases `self`'s original one.
        let owned = unsafe {
            let rep = CordRepSubstring::substring(raw, n, tree_len - n);
            unref(raw);
            OwnedRep::from_raw(rep)
        };
        self.data.set_tree(owned);
    }

    /// Shortens the cord to `len` bytes, keeping the first `len`. Has no
    /// effect if `len >= self.len()`.
    ///
    /// O(log n). Mutates the affected chunk in place when this cord
    /// uniquely owns it, otherwise builds a new substring node over the
    /// kept prefix instead.
    ///
    /// ```
    /// use cord_rs::Cord;
    /// let mut cord = Cord::from("hello world");
    /// cord.truncate(5);
    /// assert_eq!(cord, "hello");
    /// ```
    pub fn truncate(&mut self, len: usize) {
        let current = self.len();
        if len >= current {
            return;
        }
        let n = current - len;
        let Some(tree) = self.tree_ref() else {
            self.data.truncate_inline(len);
            return;
        };
        if n >= tree.len() {
            self.data.take_tree(); // Drops (unrefs) the old tree.
            return;
        }
        if tree.is_btree() {
            // `remove_suffix` defers releasing the discarded suffix (which
            // may run a panicking `from_owner` destructor) to `released`,
            // dropped only once `self` holds the shortened tree again: on
            // such a panic `self` keeps the truncated contents, and nothing
            // leaks. (`take_tree` always returns the tree here: `tree_ref`
            // found one.)
            if let Some(cur) = self.data.take_tree() {
                let mut released = DeferredRelease::new();
                // SAFETY: `remove_suffix` adopts `cur`'s reference and returns
                // the shortened tree, so no separate `unref` is needed; that
                // tree is stored before `released` drops.
                let owned = unsafe {
                    OwnedRep::from_raw(CordRepBtree::remove_suffix(
                        as_btree(cur.into_raw()),
                        n,
                        &mut released,
                    ))
                };
                self.data.set_tree(owned);
                // `released` drops here, at the end of its scope, so the
                // pending releases run in place: `drop(released)` would
                // first move the whole buffer (over 400 bytes) into a copy.
            }
            return;
        }
        let tree_len = tree.len();
        let is_external = tree.is_external();
        let raw = tree.as_ptr();
        if !is_external && let Some(mut unique) = self.data.tree_unique() {
            debug_assert!(unique.as_ref().is_flat() || unique.as_ref().is_substring());
            // In-place mutation: shrink the length.
            // SAFETY: shrinking a flat or substring keeps its length within
            // the bytes it already held, and `n < tree_len` above keeps it
            // nonzero, as a `Cord`'s tree must be.
            unsafe { unique.set_len(tree_len - n) };
            return;
        }
        // SAFETY: standard rep manipulation; `substring` returns a fresh
        // reference, `unref` releases `self`'s original one.
        let owned = unsafe {
            let rep = CordRepSubstring::substring(raw, 0, tree_len - n);
            unref(raw);
            OwnedRep::from_raw(rep)
        };
        self.data.set_tree(owned);
    }

    /// Returns a new cord holding the bytes in `range`, sharing memory with
    /// this cord where possible.
    ///
    /// O(log n). The result references this cord's buffers and keeps them
    /// alive, except results of 15 bytes or fewer, which are copied into the
    /// returned cord's inline storage instead.
    ///
    /// Non-panicking version: [`get`](Self::get).
    ///
    /// # Panics
    ///
    /// Panics if the range is out of bounds or if `start > end`.
    ///
    /// ```
    /// use cord_rs::Cord;
    /// let cord = Cord::from("hello world");
    /// assert_eq!(cord.slice(6..), "world");
    /// assert_eq!(cord.slice(..5), "hello");
    /// assert_eq!(cord.slice(2..=3), "ll");
    /// ```
    #[track_caller]
    #[must_use]
    pub fn slice(&self, range: impl RangeBounds<usize>) -> Cord {
        let (pos, new_size) = resolve_range(range, self.len());
        self.subcord(pos, new_size)
    }

    /// Returns the `new_size` bytes starting at `pos`. Requires bounds to be
    /// checked.
    pub(crate) fn subcord(&self, pos: usize, new_size: usize) -> Cord {
        debug_assert!(pos <= self.len() && new_size <= self.len() - pos);
        if new_size == 0 {
            return Cord::new();
        }
        let Some(tree) = self.tree_ref() else {
            return Cord::from_inline(&self.data.inline_slice()[pos..pos + new_size]);
        };
        if new_size <= MAX_INLINE {
            return Cord { data: self.gather_inline_at(tree, pos, new_size) };
        }
        // SAFETY: `tree` is live; `sub_tree` / `substring` return a new
        // reference.
        let owned = unsafe {
            let raw = tree.as_ptr();
            let rep = if tree.is_btree() {
                CordRepBtree::sub_tree(as_btree(raw), pos, new_size)
            } else {
                CordRepSubstring::substring(raw, pos, new_size)
            };
            OwnedRep::from_raw(rep)
        };
        Cord::from_owned_rep(owned)
    }

    /// Copies the `n <= MAX_INLINE` bytes at `pos` of `tree` (`self`'s
    /// tree) into inline data. Descends straight to the data edge holding
    /// `pos` and copies from it and the edges after it in the same leaf;
    /// only a range that crosses into the next leaf pays for a general
    /// chunk position.
    fn gather_inline_at(&self, tree: RepRef<'_>, pos: usize, n: usize) -> InlineData {
        debug_assert!(n <= MAX_INLINE && pos + n <= tree.len());
        let RepView::Btree(mut node) = tree.view() else {
            // SAFETY: not a btree, so a data edge (FLAT, EXTERNAL or
            // SUBSTRING).
            let data = unsafe { tree.data() };
            return InlineData::inline_from(&data[pos..pos + n]);
        };
        let mut offset = pos;
        let (leaf, mut index) = loop {
            // SAFETY: `offset < node.len()`: it starts as `pos < pos + n <=
            // tree.len()` (n >= 1 here, as the caller returned early for an
            // empty range) and stays inside the edge `index_of` picked on
            // each step down.
            let position = unsafe { node.index_of(offset) };
            offset = position.n;
            if node.height() == 0 {
                break (node, position.index);
            }
            // SAFETY: a non-leaf's edges are btree nodes of one lesser
            // height, and `index_of` returned an index in `[begin(), end())`.
            node = unsafe { node.edge(position.index).btree_unchecked() };
        };
        // SAFETY: a leaf and an in-range index, as above.
        let chunk = unsafe { leaf.data(index) };
        if let Some(bytes) = chunk.get(offset..offset + n) {
            return InlineData::inline_from(bytes);
        }
        // The range crosses edges: collect it from this leaf's edges.
        let mut buffer = [0u8; MAX_INLINE];
        let mut filled = 0;
        let mut chunk = &chunk[offset..];
        loop {
            let k = chunk.len().min(n - filled);
            buffer[filled..filled + k].copy_from_slice(&chunk[..k]);
            filled += k;
            if filled == n {
                return InlineData::inline_from(&buffer[..n]);
            }
            index += 1;
            if index == leaf.end() {
                break;
            }
            // SAFETY: a leaf, and `index < end()` was just checked.
            chunk = unsafe { leaf.data(index) };
        }
        // It continues in the next leaf.
        let mut it = ForwardChunks::new(self);
        it.advance_bytes(pos);
        // `it` is discarded right here, so the final positioning update
        // would be dead work.
        it.gather_inline::<false>(n)
    }

    /// Splits the cord into two at `at`: `self` keeps `[0, at)` and the
    /// returned cord holds `[at, len)`.
    ///
    /// # Panics
    ///
    /// Panics if `at > self.len()`.
    #[track_caller]
    #[must_use = "the split off tail is dropped if unused; use `truncate` to just shorten"]
    pub fn split_off(&mut self, at: usize) -> Cord {
        let len = self.len();
        assert!(at <= len, "split_off index out of bounds: at = {at}, len = {len}");
        if at == len {
            return Cord::new();
        }
        if at == 0 {
            return core::mem::take(self);
        }
        let tail = self.subcord(at, len - at);
        self.truncate(at);
        tail
    }

    /// Splits the cord into two at `at`: the returned cord holds `[0, at)`
    /// and `self` keeps `[at, len)`.
    ///
    /// # Panics
    ///
    /// Panics if `at > self.len()`.
    #[track_caller]
    #[must_use = "the split off head is dropped if unused; use `advance` to just skip"]
    pub fn split_to(&mut self, at: usize) -> Cord {
        let len = self.len();
        assert!(at <= len, "split_to index out of bounds: at = {at}, len = {len}");
        if at == 0 {
            return Cord::new();
        }
        if at == len {
            return core::mem::take(self);
        }
        let head = self.subcord(0, at);
        self.advance(at);
        head
    }

    /// Returns the cord's bytes as a single slice if they are stored
    /// contiguously, `None` otherwise.
    ///
    /// A sub-cord of a single buffer — e.g. the result of
    /// [`slice`](Self::slice) on a cord backed by one flat — counts as
    /// contiguous too, so `Some` does not mean this cord's memory holds
    /// *only* these bytes: the rest of the source buffer can still be kept
    /// alive behind it.
    ///
    /// ```
    /// use cord_rs::Cord;
    /// let cord = Cord::from("contiguous");
    /// assert_eq!(cord.as_contiguous(), Some(&b"contiguous"[..]));
    /// ```
    #[inline]
    #[must_use]
    pub fn as_contiguous(&self) -> Option<&[u8]> {
        match self.data.view() {
            Repr::Inline(bytes) => Some(bytes),
            Repr::Tree(rep) => get_flat_aux(rep),
        }
    }

    /// Flattens the cord into a single contiguous buffer and returns it.
    ///
    /// A cord that is already contiguous — including a sub-cord of a single
    /// buffer, see [`as_contiguous`](Self::as_contiguous) — is returned
    /// untouched, so this does not shrink the memory such a sub-cord keeps
    /// alive; to force a compact copy instead, use
    /// `Cord::from(cord.to_vec())`. Flattening a non-contiguous cord copies
    /// every byte, and for cords above the largest chunk size backs the
    /// result with one large buffer; prefer [`chunks`](Self::chunks) when
    /// reading is all that's needed.
    ///
    /// ```
    /// use cord_rs::Cord;
    /// let mut cord = Cord::from(vec![b'a'; 5000]);
    /// cord.append(vec![b'b'; 5000]);
    /// assert!(cord.as_contiguous().is_none());
    /// assert_eq!(cord.make_contiguous().len(), 10_000);
    /// assert!(cord.as_contiguous().is_some());
    /// ```
    pub fn make_contiguous(&mut self) -> &[u8] {
        if self.as_contiguous().is_none() {
            self.flatten_slow_path();
        }
        self.as_contiguous().unwrap_or_default()
    }

    /// Copies the cord's bytes into a new `Vec<u8>`.
    ///
    /// To append into an existing `Vec` instead of allocating a new one,
    /// iterate [`chunks`](Self::chunks) and call `extend_from_slice` on
    /// each.
    #[must_use]
    pub fn to_vec(&self) -> Vec<u8> {
        let mut vec = Vec::with_capacity(self.len());
        self.copy_to_uninit(vec.spare_capacity_mut());
        // SAFETY: `copy_to_uninit` just initialized exactly `self.len()`
        // bytes (`vec`'s full capacity) of `vec`'s spare capacity.
        unsafe { vec.set_len(self.len()) };
        vec
    }

    /// Copies up to `dst.len()` bytes from the start of the cord into `dst`
    /// and returns the number of bytes copied. The cord is not modified.
    ///
    /// (With the `bytes` feature, `bytes::Buf::copy_to_slice` is the
    /// *consuming* variant.)
    pub fn copy_prefix_to(&self, dst: &mut [u8]) -> usize {
        if let Some(flat) = self.as_contiguous() {
            // Contiguous (inline or single flat): one memcpy.
            let n = flat.len().min(dst.len());
            dst[..n].copy_from_slice(&flat[..n]);
            return n;
        }
        let mut dst = dst;
        let result = self.len().min(dst.len());
        let mut it = ForwardChunks::new(self);
        while let Some(chunk) = it.next_chunk() {
            let n = chunk.len().min(dst.len());
            if n == 0 {
                break;
            }
            dst[..n].copy_from_slice(&chunk[..n]);
            dst = &mut dst[n..];
        }
        result
    }

    /// Returns an iterator over the contiguous chunks of the cord.
    ///
    /// Every yielded chunk is non-empty. Iterating chunks is the most
    /// efficient way to process a cord's data.
    ///
    /// `Cord` deliberately has no `IntoIterator` impl: a cord has two
    /// equally natural iteration units, bytes and chunks, so pick one
    /// explicitly with [`chunks`](Self::chunks) or [`bytes`](Self::bytes).
    ///
    /// ```
    /// use cord_rs::Cord;
    /// let cord = Cord::from("hello");
    /// let joined: Vec<u8> = cord.chunks().flatten().copied().collect();
    /// assert_eq!(joined, b"hello");
    /// ```
    #[inline]
    #[must_use]
    pub fn chunks(&self) -> Chunks<'_> {
        Chunks::new(self)
    }

    /// Returns an iterator over the bytes of the cord.
    ///
    /// Prefer [`chunks`](Self::chunks) for bulk processing.
    #[inline]
    #[must_use]
    pub fn bytes(&self) -> Bytes<'_> {
        Bytes::new(self)
    }

    /// Returns a [`Cursor`] positioned at the start of the cord, supporting
    /// byte-wise and chunk-wise reading, skipping and sub-cord extraction.
    /// See [`chunks`](Self::chunks) for bulk processing and
    /// [`bytes`](Self::bytes) for byte iteration.
    #[inline]
    #[must_use]
    pub fn cursor(&self) -> Cursor<'_> {
        Cursor::new(self)
    }

    /// Returns the byte at `index` (`usize`), or a sub-cord holding the
    /// bytes in `index` that shares memory with this cord (a range), or
    /// `None` if out of bounds.
    ///
    /// Byte access is O(log n) in the number of chunks; use iteration for
    /// sequential access. Range access is likewise O(log n).
    ///
    /// [`slice`](Self::slice) is the panicking counterpart; indexing with
    /// `cord[i]` (via [`Index`]) also panics on an out-of-range `i`.
    ///
    /// ```
    /// use cord_rs::Cord;
    /// let cord = Cord::from("hello");
    /// assert_eq!(cord.get(1), Some(b'e'));
    /// assert_eq!(cord.get(1..3), Some(Cord::from("el")));
    /// assert_eq!(cord.get(..), Some(Cord::from("hello")));
    /// assert_eq!(cord.get(5..), Some(Cord::from("")));
    /// assert_eq!(cord.get(10), None);
    /// assert_eq!(cord.get(10..12), None);
    /// ```
    #[inline]
    #[must_use]
    pub fn get<I: CordIndex>(&self, index: I) -> Option<I::Output> {
        index.get(self)
    }

    /// Returns the byte at `index`, or `None` if out of bounds. The `usize`
    /// arm of [`Cord::get`], reached through [`CordIndex`](crate::source::CordIndex).
    #[inline]
    pub(crate) fn get_byte(&self, index: usize) -> Option<u8> {
        if index >= self.len() {
            return None;
        }
        // SAFETY: `index < len()`, checked just above.
        Some(*unsafe { self.byte_ref(index) })
    }

    /// Returns a reference to the byte at `index`.
    ///
    /// # Safety
    ///
    /// `index < self.len()`. The final byte reads are unchecked and rely on
    /// it (only a `debug_assert!` checks it here).
    #[inline]
    unsafe fn byte_ref(&self, index: usize) -> &u8 {
        debug_assert!(index < self.len());
        let Some(mut rep) = self.tree_ref() else {
            // SAFETY: `index < len()` (this fn's precondition), and an inline
            // cord's `len()` is its inline slice's length.
            return unsafe { self.data.inline_slice().get_unchecked(index) };
        };
        let mut offset = index;
        // Invariant: `offset < rep.len()`. It holds on entry (`index <
        // len()`, the root rep's length), and each step below keeps it.
        loop {
            debug_assert!(offset < rep.len());
            let tag = rep.tag();
            // Flat first, like Abseil's `Cord::operator[]`: a flat (the
            // root, or a substring's child) is answered after one tag test.
            if tag >= rep::FLAT {
                // SAFETY: a flat is a data edge whose `data()` has
                // `rep.len()` bytes, and `offset < rep.len()` (the loop
                // invariant).
                return unsafe { rep.data().get_unchecked(offset) };
            }
            if tag == rep::BTREE {
                // SAFETY: tag == BTREE, checked immediately above.
                let mut node = unsafe { rep.btree_unchecked() };
                let mut height = node.height();
                loop {
                    // SAFETY: on the first iteration, `offset <
                    // rep.len() == node.len()` (the outer loop's
                    // `debug_assert` above, `node` being `rep` viewed as
                    // a btree); on later iterations, `offset` was just
                    // set to `front.n`, which `index_of`'s own
                    // postcondition keeps `< node.len()` for the
                    // reassigned `node` below.
                    let front = unsafe { node.index_of(offset) };
                    if height == 0 {
                        // SAFETY: `height == 0` means `node` is a leaf;
                        // `index_of` returned an in-range edge index, and
                        // `front.n` below that edge's length (its loop only
                        // stops once `offset < edge(index).length()`), which
                        // is the length of the edge's `data()`.
                        return unsafe { node.data(front.index).get_unchecked(front.n) };
                    }
                    height -= 1;
                    offset = front.n;
                    // SAFETY: every non-leaf edge of a well-formed btree is
                    // a btree node, and `front.index` is in range.
                    node = unsafe { node.edge(front.index).btree_unchecked() };
                }
            }
            if tag == rep::SUBSTRING {
                // SAFETY: tag == SUBSTRING, checked immediately above.
                let (start, child) = unsafe { rep.substring_unchecked() };
                // Keeps the invariant: `offset + start < child.len()`, as
                // a substring's `start + rep.len() <= child.len()`.
                offset += start;
                rep = child;
                continue;
            }
            // SAFETY: FLAT, BTREE and SUBSTRING were excluded above, so this
            // is an EXTERNAL data edge, whose `data()` has `rep.len()` bytes;
            // `offset < rep.len()` is the loop invariant.
            return unsafe { rep.data().get_unchecked(offset) };
        }
    }

    /// Returns the position of the first occurrence of `needle`, or `None`.
    /// An empty needle is found at position 0.
    ///
    /// Searches within each contiguous chunk using an optimized substring
    /// search and checks the few candidates that cross chunk boundaries
    /// without flattening either input. Pathological fragmentation can still
    /// produce O(n·m) work for a haystack of length n and needle length m.
    ///
    /// ```
    /// use cord_rs::Cord;
    /// let cord = Cord::from("hello world");
    /// assert_eq!(cord.find("world"), Some(6));
    /// assert_eq!(cord.find(&Cord::from("o w")), Some(4));
    /// assert_eq!(cord.find("xyz"), None);
    /// ```
    pub fn find<N: CordLike + ?Sized>(&self, needle: &N) -> Option<usize> {
        let needle_size = needle.len();
        if needle_size == 0 {
            return Some(0);
        }
        if needle_size > self.len() {
            return None;
        }
        if needle_size == self.len() {
            return if self.equals(needle) { Some(0) } else { None };
        }
        let needle_chunk = needle.first_chunk();
        let mut haystack = self.cursor();
        if needle_chunk.len() == needle_size {
            // Single chunk needle.
            return find_impl(&mut haystack, needle_chunk).then(|| haystack.position());
        }
        loop {
            if !find_impl(&mut haystack, needle_chunk) || haystack.remaining() < needle_size {
                return None;
            }
            // We found the first chunk of `needle`; check the remainder.
            let mut haystack_advanced = haystack.clone();
            let mut needle_it = needle.chunks();
            needle_it.next();
            haystack_advanced.advance(needle_chunk.len());
            if is_subcord_at(haystack_advanced.chunks_mut(), needle_it) {
                return Some(haystack.position());
            }
            haystack.advance(1);
            if haystack.remaining() < needle_size {
                return None;
            }
            if haystack.remaining() == needle_size {
                // Exactly `needle_size` bytes remain: the needle is either
                // here or not at all.
                let mut it = haystack.clone();
                return is_subcord_at(it.chunks_mut(), needle.chunks()).then(|| haystack.position());
            }
        }
    }

    /// Returns `true` if the cord contains `needle`.
    pub fn contains<N: CordLike + ?Sized>(&self, needle: &N) -> bool {
        needle.is_empty() || self.find(needle).is_some()
    }

    /// Returns `true` if the cord starts with `prefix`.
    ///
    /// Like [`ends_with`](Self::ends_with), this compares through chunk
    /// cursors without flattening or allocating.
    ///
    /// ```
    /// use cord_rs::Cord;
    /// let cord = Cord::from("hello world");
    /// assert!(cord.starts_with("hello"));
    /// assert!(cord.starts_with(&Cord::from("hello w")));
    /// assert!(!cord.starts_with("world"));
    /// ```
    pub fn starts_with<P: CordLike + ?Sized>(&self, prefix: &P) -> bool {
        let prefix_size = prefix.len();
        if self.len() < prefix_size {
            return false;
        }
        self.compare_prefix(prefix, prefix_size) == Ordering::Equal
    }

    /// Returns `true` if the cord ends with `suffix`.
    ///
    /// Compares without flattening or allocating, walking backward from the
    /// last chunk as far as the suffix reaches. A suffix that fits in the
    /// last chunk is compared there directly, and chunks that `self` and a
    /// `Cord` suffix share (at the same address) are not compared byte by
    /// byte.
    pub fn ends_with<S: CordLike + ?Sized>(&self, suffix: &S) -> bool {
        let my_size = self.len();
        let suffix_size = suffix.len();
        if my_size < suffix_size {
            return false;
        }
        if let Some(chunk) = suffix.single_chunk() {
            // Most suffixes fit in the last chunk: compare there directly,
            // without setting up a navigation stack. A suffix longer than
            // any flat could only fit in a large external chunk, so skip the
            // descent for it; the backward walk is correct either way.
            if suffix_size <= MAX_FLAT_LENGTH {
                let last = self.last_chunk();
                if suffix_size <= last.len() {
                    // A suffix sliced from this same chunk starts at the
                    // same address: equal without reading a byte.
                    let tail = &last[last.len() - suffix_size..];
                    return tail.as_ptr() == chunk.as_ptr() || tail == chunk;
                }
            }
            return ends_with_slice(self, chunk);
        }
        let Some(suffix_cord) = suffix.as_cord() else {
            // Every non-`Cord` `CordLike` is a single chunk; this forward walk
            // only keeps the method total.
            let mut position = ForwardChunks::new(self);
            position.advance_bytes(my_size - suffix_size);
            return is_subcord_at(&mut position, suffix.chunks());
        };
        self.data.is_same(&suffix_cord.data) || ends_with_cord(self, suffix_cord)
    }

    /// Compares the cord with `rhs` lexicographically as sequences of
    /// unsigned bytes.
    ///
    /// ```
    /// use core::cmp::Ordering;
    /// use cord_rs::Cord;
    /// let cord = Cord::from("abc");
    /// assert_eq!(cord.compare("abd"), Ordering::Less);
    /// assert_eq!(cord.compare(&Cord::from("abc")), Ordering::Equal);
    /// assert_eq!(cord.compare(b"ab"), Ordering::Greater);
    /// ```
    pub fn compare<R: CordLike + ?Sized>(&self, rhs: &R) -> Ordering {
        if let Some(rhs_cord) = rhs.as_cord() {
            if self.data.is_same(&rhs_cord.data) {
                return Ordering::Equal;
            }
            if !self.is_tree() && !rhs_cord.is_tree() {
                return self.data.compare(&rhs_cord.data);
            }
        }
        self.compare_general(rhs)
    }

    /// [`compare`](Self::compare) past its shared and inline fast paths,
    /// kept out of line so those stay free of this path's prologue.
    #[inline(never)]
    fn compare_general<R: CordLike + ?Sized>(&self, rhs: &R) -> Ordering {
        let lhs_size = self.len();
        let rhs_size = rhs.len();
        if lhs_size == rhs_size {
            return self.compare_prefix(rhs, lhs_size);
        }
        if lhs_size < rhs_size {
            let result = self.compare_prefix(rhs, lhs_size);
            return if result == Ordering::Equal { Ordering::Less } else { result };
        }
        let result = self.compare_prefix(rhs, rhs_size);
        if result == Ordering::Equal { Ordering::Greater } else { result }
    }

    /// Returns `true` if the cord's bytes equal those of `rhs`.
    ///
    /// Backs the `PartialEq` impls below; callers outside the crate should
    /// use `==` instead.
    pub(crate) fn equals<R: CordLike + ?Sized>(&self, rhs: &R) -> bool {
        let rhs_size = rhs.len();
        if self.len() != rhs_size {
            return false;
        }
        if let Some(rhs_cord) = rhs.as_cord()
            && self.data.is_same(&rhs_cord.data)
        {
            return true;
        }
        self.compare_prefix(rhs, rhs_size) == Ordering::Equal
    }

    /// Compares the first `size_to_compare` bytes of `self` and `rhs`. Both
    /// must hold at least that many bytes.
    fn compare_prefix<R: CordLike + ?Sized>(&self, rhs: &R, size_to_compare: usize) -> Ordering {
        let lhs_chunk = self.first_chunk();
        let rhs_chunk = rhs.first_chunk();
        let compared_size = lhs_chunk.len().min(rhs_chunk.len());
        debug_assert!(size_to_compare >= compared_size);
        let result = lhs_chunk[..compared_size].cmp(&rhs_chunk[..compared_size]);
        if compared_size == size_to_compare || result != Ordering::Equal {
            return result;
        }
        self.compare_slow_path(rhs, compared_size, size_to_compare)
    }

    #[inline(never)]
    fn compare_slow_path<R: CordLike + ?Sized>(
        &self,
        rhs: &R,
        compared_size: usize,
        mut size_to_compare: usize,
    ) -> Ordering {
        fn advance<'a>(mut next: impl FnMut() -> Option<&'a [u8]>, chunk: &mut &'a [u8]) -> bool {
            if !chunk.is_empty() {
                return true;
            }
            match next() {
                Some(next_chunk) => {
                    *chunk = next_chunk;
                    true
                }
                None => false,
            }
        }
        let mut lhs_it = ForwardChunks::new(self);
        let mut rhs_it = rhs.chunks();
        // `compared_size` is inside both first chunks.
        let mut lhs_chunk: &[u8] = lhs_it.next_chunk().unwrap_or(&[]);
        let mut rhs_chunk: &[u8] = rhs_it.next().unwrap_or(&[]);
        debug_assert!(compared_size <= lhs_chunk.len());
        debug_assert!(compared_size <= rhs_chunk.len());
        lhs_chunk = &lhs_chunk[compared_size..];
        rhs_chunk = &rhs_chunk[compared_size..];
        size_to_compare -= compared_size;

        while advance(|| lhs_it.next_chunk(), &mut lhs_chunk) && advance(|| rhs_it.next(), &mut rhs_chunk) {
            let n = lhs_chunk.len().min(rhs_chunk.len());
            debug_assert!(size_to_compare >= n);
            size_to_compare -= n;
            let result = lhs_chunk[..n].cmp(&rhs_chunk[..n]);
            if result != Ordering::Equal {
                return result;
            }
            lhs_chunk = &lhs_chunk[n..];
            rhs_chunk = &rhs_chunk[n..];
            if size_to_compare == 0 {
                return Ordering::Equal;
            }
        }
        match (rhs_chunk.is_empty(), lhs_chunk.is_empty()) {
            (true, false) => Ordering::Greater,
            (false, true) => Ordering::Less,
            _ => Ordering::Equal,
        }
    }

    /// Returns the *approximate* number of bytes held by this cord, including
    /// the cord itself. See [`MemoryAccounting`].
    ///
    /// This is not a cached field: every mode walks every node in the tree
    /// (O(nodes)), and [`TotalMorePrecise`](MemoryAccounting::TotalMorePrecise)
    /// additionally deduplicates references to shared nodes (nodes
    /// referenced more than once): each visit to one costs a set lookup,
    /// O(log shared) for `shared` distinct such nodes, and the set holds each
    /// of them once. A cord that shares nothing costs the same as in `Total`
    /// mode.
    #[must_use]
    pub fn estimated_memory_usage(&self, accounting: MemoryAccounting) -> usize {
        let mut result = core::mem::size_of::<Cord>();
        if let Some(rep) = self.tree_ref() {
            // SAFETY: `rep` is live for as long as this borrow of `self`,
            // which outlives this call.
            result = result.saturating_add(unsafe {
                match accounting {
                    MemoryAccounting::FairShare => {
                        rep::analysis::estimated_fair_share_memory_usage(rep.as_ptr())
                    }
                    MemoryAccounting::TotalMorePrecise => {
                        rep::analysis::more_precise_memory_usage(rep.as_ptr())
                    }
                    MemoryAccounting::Total => rep::analysis::estimated_memory_usage(rep.as_ptr()),
                }
            });
        }
        result
    }
}

/// Searches `needle` (a single chunk) starting at `it`; on success `it` is
/// positioned at the match. Requires a non-empty needle no longer than the
/// remaining haystack.
fn find_impl(it: &mut Cursor<'_>, needle: &[u8]) -> bool {
    debug_assert_ne!(needle, []);
    debug_assert!(it.remaining() >= needle.len());
    let finder = memchr::memmem::Finder::new(needle);
    while it.remaining() >= needle.len() {
        let haystack_chunk = it.chunk();
        debug_assert_ne!(haystack_chunk, []);

        // Search complete in-chunk matches with memmem. If none exists,
        // only the final `needle.len() - 1` positions can start a match that
        // crosses into the next chunk.
        if haystack_chunk.len() >= needle.len()
            && let Some(idx) = finder.find(haystack_chunk)
        {
            it.advance(idx);
            return true;
        }

        let mut offset = haystack_chunk.len().saturating_sub(needle.len() - 1);
        // Exclude starts too close to the end of the complete haystack to
        // hold `needle`, so `is_slice_at` never has to run off the end of
        // the haystack.
        let end = haystack_chunk.len().min(it.remaining() - needle.len() + 1);
        while offset < end {
            let Some(relative) = memchr::memchr(needle[0], &haystack_chunk[offset..end]) else {
                break;
            };
            let candidate = offset + relative;
            let mut position = it.clone();
            position.advance(candidate);
            if is_slice_at(position, needle) {
                it.advance(candidate);
                return true;
            }
            offset = candidate + 1;
        }
        it.advance(haystack_chunk.len());
    }
    false
}

/// Whether the bytes at `position` start with `needle`.
fn is_slice_at(mut position: Cursor<'_>, mut needle: &[u8]) -> bool {
    loop {
        let haystack_chunk = position.chunk();
        if haystack_chunk.is_empty() {
            // The haystack ran out before `needle` did.
            return false;
        }
        let min_length = haystack_chunk.len().min(needle.len());
        if haystack_chunk[..min_length] != needle[..min_length] {
            return false;
        }
        needle = &needle[min_length..];
        if needle.is_empty() {
            return true;
        }
        position.advance(min_length);
    }
}

/// The chunks of a cord from its last to its first, for `ends_with`.
///
/// Lighter than reversing [`Chunks`]: a single navigator positioned by
/// `init_last` and stepped back with `previous`, with no byte accounting.
/// Created empty and positioned in place by [`last`](Self::last), rather
/// than returned positioned: moving the navigator's path out of a
/// constructor costs a copy of the whole stack on every call.
struct BackwardChunks<'a> {
    /// Navigator over the cord's btree; empty for a cord of one chunk.
    navigator: CordRepBtreeNavigator,
    _cord: PhantomData<&'a Cord>,
}

impl<'a> BackwardChunks<'a> {
    /// A walker that `last` has not positioned yet.
    #[inline]
    const fn new() -> Self {
        Self { navigator: CordRepBtreeNavigator::new(), _cord: PhantomData }
    }

    /// Positions at the last chunk of `cord` and returns it. The last chunk
    /// is empty only for an empty cord.
    #[inline]
    fn last(&mut self, cord: &'a Cord) -> &'a [u8] {
        match cord.tree_ref() {
            None => cord.data.inline_slice(),
            // SAFETY: the tag was checked, and `cord` keeps the tree alive and
            // unmutated for `'a`. A tree rep is never empty, so `init_last`
            // returns a data edge (FLAT, EXTERNAL or SUBSTRING).
            Some(node) if node.is_btree() => unsafe {
                edge_data(self.navigator.init_last(node.btree_unchecked().as_ptr()))
            },
            // SAFETY: not a btree, so a data edge (FLAT, EXTERNAL or
            // SUBSTRING), kept alive by `cord`.
            Some(node) => unsafe { node.data() },
        }
    }

    /// The chunk before the last one returned, or empty before the first.
    #[inline]
    fn previous(&mut self) -> &'a [u8] {
        if !self.navigator.is_some() {
            return &[];
        }
        // SAFETY: `last` positioned the navigator on a btree that the borrowed
        // cord keeps alive and unmutated for `'a`. `previous` returns null
        // before the first edge and a data edge otherwise.
        unsafe {
            let edge = self.navigator.previous();
            if edge.is_null() { &[] } else { edge_data(edge) }
        }
    }
}

/// Whether `cord` ends with `suffix`, walking backward from its last chunk
/// (Abseil's `BtreeEndsWith` for a `string_view`). Requires
/// `cord.len() >= suffix.len()`.
fn ends_with_slice(cord: &Cord, mut suffix: &[u8]) -> bool {
    let mut chunks = BackwardChunks::new();
    let mut chunk = chunks.last(cord);
    // While the suffix is longer than the current chunk, the whole chunk
    // must match the end of the suffix.
    while suffix.len() > chunk.len() {
        if chunk.is_empty() {
            // Ran out of chunks: only reachable if the length precondition
            // does not hold. Returning here avoids looping forever.
            return false;
        }
        let (rest, tail) = suffix.split_at(suffix.len() - chunk.len());
        if tail.as_ptr() != chunk.as_ptr() && tail != chunk {
            return false;
        }
        suffix = rest;
        chunk = chunks.previous();
    }
    let tail = &chunk[chunk.len() - suffix.len()..];
    tail.as_ptr() == suffix.as_ptr() || tail == suffix
}

/// Whether `cord` ends with `suffix`, walking both backward from their last
/// chunks (Abseil's `BtreeEndsWith` for two trees). Pieces at the same
/// address are the same bytes, so a suffix sliced from `cord` costs about a
/// pointer comparison per chunk. Requires `cord.len() >= suffix.len()`.
fn ends_with_cord(cord: &Cord, suffix: &Cord) -> bool {
    let mut lhs_chunks = BackwardChunks::new();
    let mut rhs_chunks = BackwardChunks::new();
    let mut lhs = lhs_chunks.last(cord);
    let mut rhs = rhs_chunks.last(suffix);
    let mut remaining = suffix.len();
    while remaining > 0 {
        if lhs.is_empty() {
            lhs = lhs_chunks.previous();
        }
        if rhs.is_empty() {
            rhs = rhs_chunks.previous();
        }
        // As the chunk boundaries of the two cords may differ, each step
        // compares as many bytes as the shorter piece holds.
        let n = lhs.len().min(rhs.len());
        if n == 0 {
            // Ran out of chunks: only reachable if the length precondition
            // does not hold. Returning here avoids looping forever.
            return false;
        }
        let (lhs_rest, lhs_tail) = lhs.split_at(lhs.len() - n);
        let (rhs_rest, rhs_tail) = rhs.split_at(rhs.len() - n);
        if lhs_tail.as_ptr() != rhs_tail.as_ptr() && lhs_tail != rhs_tail {
            return false;
        }
        lhs = lhs_rest;
        rhs = rhs_rest;
        remaining -= n;
    }
    true
}

/// Whether the bytes at `haystack` start with the chunks of `needle`,
/// consuming matching bytes directly. The haystack position after `false` is
/// unspecified; callers must pass a disposable chunk position. `haystack` is
/// the crate-private, `Copy`-field forward position (never the public
/// `Chunks`) since every caller builds a disposable one for this; `needle`
/// stays generic over any chunk iterator so a `Chunks` from a generic
/// `CordLike` needle (the only kind available for a non-`Cord` needle) still
/// works.
#[inline]
fn is_subcord_at<'a>(haystack: &mut ForwardChunks<'_>, needle: impl Iterator<Item = &'a [u8]>) -> bool {
    for mut needle_chunk in needle {
        while !needle_chunk.is_empty() {
            let haystack_chunk = haystack.chunk();
            if haystack_chunk.is_empty() {
                // The haystack ran out before `needle` did.
                return false;
            }
            let n = haystack_chunk.len().min(needle_chunk.len());
            // Pieces at the same address are the same bytes: the two cords
            // share a chunk, so there is nothing to compare.
            if haystack_chunk.as_ptr() != needle_chunk.as_ptr() && haystack_chunk[..n] != needle_chunk[..n] {
                return false;
            }
            haystack.advance_bytes(n);
            needle_chunk = &needle_chunk[n..];
        }
    }
    true
}

#[track_caller]
fn resolve_range(range: impl RangeBounds<usize>, len: usize) -> (usize, usize) {
    let start = match range.start_bound() {
        Bound::Included(&s) => s,
        Bound::Excluded(&s) => s.checked_add(1).expect("range start overflow"),
        Bound::Unbounded => 0,
    };
    let end = match range.end_bound() {
        Bound::Included(&e) => e.checked_add(1).expect("range end overflow"),
        Bound::Excluded(&e) => e,
        Bound::Unbounded => len,
    };
    // Wording matches `[T]`'s range-indexing panics (`slice_index_order_fail`
    // / `slice_end_index_len_fail` in core::slice::index).
    assert!(start <= end, "slice index starts at {start} but ends at {end}");
    assert!(end <= len, "range end index {end} out of range for slice of length {len}");
    (start, end - start)
}

/// Like [`resolve_range`], but returns `None` instead of panicking when the
/// range is out of bounds. Used by [`CordIndex`](crate::source::CordIndex)'s
/// range impls, which back [`Cord::get`].
pub(crate) fn try_resolve_range(range: impl RangeBounds<usize>, len: usize) -> Option<(usize, usize)> {
    let start = match range.start_bound() {
        Bound::Included(&s) => s,
        Bound::Excluded(&s) => s.checked_add(1)?,
        Bound::Unbounded => 0,
    };
    let end = match range.end_bound() {
        Bound::Included(&e) => e.checked_add(1)?,
        Bound::Excluded(&e) => e,
        Bound::Unbounded => len,
    };
    (start <= end && end <= len).then(|| (start, end - start))
}

// --- Trait impls --------------------------------------------------------------

impl Default for Cord {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl Clone for Cord {
    /// Clones the cord in O(1) by sharing its buffers.
    #[inline]
    fn clone(&self) -> Self {
        Self { data: self.data.clone_with_ref() }
    }

    fn clone_from(&mut self, source: &Self) {
        if core::ptr::eq(self, source) {
            return;
        }
        if !self.is_tree() && !source.is_tree() {
            self.data = source.data;
            return;
        }
        // Increment `source`'s tree (if any) before releasing `self`'s old
        // one, so a tree shared between `self` and `source` never drops to
        // zero mid-reassignment.
        let old = self.data.take_tree();
        match source.tree_ref() {
            Some(src_tree) => self.data.set_tree(src_tree.to_owned()),
            None => self.data = source.data,
        }
        drop(old);
    }
}

impl Drop for Cord {
    #[inline]
    fn drop(&mut self) {
        self.data.release_for_drop();
    }
}

/// The out-of-bounds panic of `Cord`'s `Index<usize>`, kept out of line so
/// the formatting machinery stays off `index`'s hot path.
#[cold]
#[inline(never)]
#[track_caller]
fn index_out_of_bounds(index: usize, len: usize) -> ! {
    panic!("index out of bounds: the len is {len} but the index is {index}")
}

impl Index<usize> for Cord {
    type Output = u8;

    /// Returns the byte at `index`. O(log n); prefer iteration for
    /// sequential access.
    ///
    /// # Panics
    ///
    /// Panics if `index >= len()`.
    #[track_caller]
    #[inline]
    fn index(&self, index: usize) -> &u8 {
        let len = self.len();
        if index >= len {
            index_out_of_bounds(index, len);
        }
        // SAFETY: `index < len`, checked just above.
        unsafe { self.byte_ref(index) }
    }
}

impl Hash for Cord {
    /// Hashes the bytes of the cord independently of how they are chunked.
    ///
    /// The bytes are fed to the hasher as a length prefix followed by fixed
    /// size blocks, so equal cords hash equally regardless of their internal
    /// structure. The hash is *not* guaranteed to equal that of the
    /// equivalent `[u8]`.
    fn hash<H: Hasher>(&self, state: &mut H) {
        const BLOCK: usize = 1024;
        state.write_usize(self.len());
        if let Some(flat) = self.as_contiguous() {
            for block in flat.chunks(BLOCK) {
                state.write(block);
            }
            return;
        }
        // Re-block the chunks so the write sequence only depends on the data.
        let mut buffer = [0u8; BLOCK];
        let mut filled = 0;
        let mut it = ForwardChunks::new(self);
        while let Some(mut chunk) = it.next_chunk() {
            while !chunk.is_empty() {
                let n = chunk.len().min(BLOCK - filled);
                buffer[filled..filled + n].copy_from_slice(&chunk[..n]);
                filled += n;
                chunk = &chunk[n..];
                if filled == BLOCK {
                    state.write(&buffer);
                    filled = 0;
                }
            }
        }
        if filled > 0 {
            state.write(&buffer[..filled]);
        }
    }
}

impl<T: CordLike + ?Sized> PartialEq<T> for Cord {
    #[inline]
    fn eq(&self, other: &T) -> bool {
        self.equals(other)
    }
}

impl Eq for Cord {}

impl<T: CordLike + ?Sized> PartialOrd<T> for Cord {
    #[inline]
    fn partial_cmp(&self, other: &T) -> Option<Ordering> {
        Some(self.compare(other))
    }
}

impl Ord for Cord {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.compare(other)
    }
}

macro_rules! impl_reverse_eq {
    ($($t:ty),* $(,)?) => {$(
        impl PartialEq<Cord> for $t {
            #[inline]
            fn eq(&self, other: &Cord) -> bool {
                other.equals(self)
            }
        }
        impl PartialOrd<Cord> for $t {
            #[inline]
            fn partial_cmp(&self, other: &Cord) -> Option<Ordering> {
                Some(other.compare(self).reverse())
            }
        }
    )*};
}
impl_reverse_eq!([u8], &[u8], str, &str, Vec<u8>, String, CordBuffer);

impl<const N: usize> PartialEq<Cord> for [u8; N] {
    #[inline]
    fn eq(&self, other: &Cord) -> bool {
        other.equals(&self[..])
    }
}

impl<const N: usize> PartialOrd<Cord> for [u8; N] {
    #[inline]
    fn partial_cmp(&self, other: &Cord) -> Option<Ordering> {
        Some(other.compare(&self[..]).reverse())
    }
}

impl<const N: usize> PartialEq<Cord> for &[u8; N] {
    #[inline]
    fn eq(&self, other: &Cord) -> bool {
        other.equals(&self[..])
    }
}

impl<const N: usize> PartialOrd<Cord> for &[u8; N] {
    #[inline]
    fn partial_cmp(&self, other: &Cord) -> Option<Ordering> {
        Some(other.compare(&self[..]).reverse())
    }
}

impl fmt::Debug for Cord {
    /// Formats the bytes as a byte string literal, e.g. `b"hello\n"`.
    ///
    /// `Cord` has no `Display` impl: its contents are arbitrary bytes.
    /// Use `Debug`, or convert to a `String` explicitly
    /// ([`TryFrom<Cord>`](String) for lossless, `String::from_utf8_lossy`
    /// on [`to_vec`](Self::to_vec) for lossy).
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("b\"")?;
        let mut it = ForwardChunks::new(self);
        while let Some(chunk) = it.next_chunk() {
            write!(f, "{}", chunk.escape_ascii())?;
        }
        f.write_str("\"")
    }
}

impl fmt::Write for Cord {
    /// Appends `s` to the cord.
    ///
    /// This makes `write!(cord, ...)` work, but only when `fmt::Write` is
    /// the only `Write` trait in scope for `Cord` — with the `std` feature,
    /// `Cord` also implements `std::io::Write`, and with that trait imported
    /// too the macro's method lookup becomes ambiguous and fails to compile.
    /// Disambiguate with
    /// `fmt::Write::write_fmt(&mut cord, format_args!(...))`.
    #[inline]
    fn write_str(&mut self, s: &str) -> fmt::Result {
        self.append_slice(s.as_bytes());
        Ok(())
    }
}

// --- Conversions -----------------------------------------------------------------

impl From<&[u8]> for Cord {
    #[inline]
    fn from(data: &[u8]) -> Self {
        Self::copy_from_slice(data)
    }
}

impl From<&str> for Cord {
    #[inline]
    fn from(data: &str) -> Self {
        Self::copy_from_slice(data.as_bytes())
    }
}

impl From<&Vec<u8>> for Cord {
    #[inline]
    fn from(data: &Vec<u8>) -> Self {
        Self::copy_from_slice(data)
    }
}

impl From<&String> for Cord {
    #[inline]
    fn from(data: &String) -> Self {
        Self::copy_from_slice(data.as_bytes())
    }
}

impl<const N: usize> From<&[u8; N]> for Cord {
    #[inline]
    fn from(data: &[u8; N]) -> Self {
        Self::copy_from_slice(data)
    }
}

impl<const N: usize> From<[u8; N]> for Cord {
    #[inline]
    fn from(data: [u8; N]) -> Self {
        Self::copy_from_slice(&data)
    }
}

impl From<Vec<u8>> for Cord {
    /// Adopts the vector without copying if it is large (more than 511
    /// bytes) and not wasteful (at least half of its capacity is used);
    /// copies it otherwise.
    #[inline]
    fn from(data: Vec<u8>) -> Self {
        Self::from_global(data)
    }
}

impl From<String> for Cord {
    /// See `From<Vec<u8>>`.
    #[inline]
    fn from(data: String) -> Self {
        Self::from_global(data)
    }
}

impl From<Box<[u8]>> for Cord {
    /// Adopts the box without copying if it is more than 511 bytes.
    #[inline]
    fn from(data: Box<[u8]>) -> Self {
        Self::from_global(data)
    }
}

impl From<Box<str>> for Cord {
    /// See `From<Box<[u8]>>`.
    #[inline]
    fn from(data: Box<str>) -> Self {
        Self::from(data.into_boxed_bytes())
    }
}

impl From<Arc<[u8]>> for Cord {
    /// Shares the `Arc` without copying if it is more than 511 bytes.
    #[inline]
    fn from(data: Arc<[u8]>) -> Self {
        let capacity = data.len();
        Self::from_owned(data, capacity)
    }
}

impl From<Arc<str>> for Cord {
    /// See `From<Arc<[u8]>>`.
    #[inline]
    fn from(data: Arc<str>) -> Self {
        let capacity = data.len();
        Self::from_owned(data, capacity)
    }
}

impl From<Arc<Vec<u8>>> for Cord {
    /// See `From<Arc<[u8]>>`.
    #[inline]
    fn from(data: Arc<Vec<u8>>) -> Self {
        let capacity = data.len();
        Self::from_owned(data, capacity)
    }
}

impl From<Arc<String>> for Cord {
    /// See `From<Arc<[u8]>>`.
    #[inline]
    fn from(data: Arc<String>) -> Self {
        let capacity = data.len();
        Self::from_owned(data, capacity)
    }
}

impl From<CordBuffer> for Cord {
    #[inline]
    fn from(buffer: CordBuffer) -> Self {
        let mut cord = Cord::new();
        cord.append_buffer(buffer);
        cord
    }
}

impl From<Cow<'_, [u8]>> for Cord {
    /// Copies a borrowed slice (`From<&[u8]>`) or adopts an owned vector
    /// (`From<Vec<u8>>`).
    #[inline]
    fn from(data: Cow<'_, [u8]>) -> Self {
        match data {
            Cow::Borrowed(s) => Self::from(s),
            Cow::Owned(v) => Self::from(v),
        }
    }
}

impl From<Cow<'_, str>> for Cord {
    /// Copies a borrowed `&str` (`From<&str>`) or adopts an owned `String`
    /// (`From<String>`).
    #[inline]
    fn from(data: Cow<'_, str>) -> Self {
        match data {
            Cow::Borrowed(s) => Self::from(s),
            Cow::Owned(v) => Self::from(v),
        }
    }
}

impl core::str::FromStr for Cord {
    type Err = core::convert::Infallible;

    /// Never fails; equivalent to `Cord::from(s)`.
    #[inline]
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Ok(Self::from(s))
    }
}

/// Converts a cord into contiguous bytes, stealing a uniquely owned adopted
/// global allocation when possible. The returned vector's capacity may exceed
/// its length when the original allocation had spare capacity.
impl From<Cord> for Vec<u8> {
    #[inline]
    fn from(mut cord: Cord) -> Self {
        if let Some(root) = cord.tree_ref()
            && root.ref_is_one()
            && CordRepExternal::is_global(root)
        {
            let owned = cord.data.take_tree().expect("tree_ref returned Some");
            // SAFETY: `owned` is the same node as `root` above — `take_tree`
            // hands back `cord.data`'s tree pointer as-is, without touching
            // the refcount — so the checks just performed on `root` (a
            // refcount-one compact global external) still describe `owned`,
            // and `take_tree` transfers this call the final owned reference.
            return unsafe { CordRepExternal::into_global_vec(owned) };
        }
        let vec = cord.to_vec();
        // Drop the cord explicitly: if an owner's destructor panics, a
        // pending return value would leak (rust-lang/rust#47949), but a local
        // is still dropped during the unwind.
        drop(cord);
        vec
    }
}

/// Converts a cord into a boxed slice. Routes through the `Vec<u8>`
/// conversion, so a reclaimed allocation whose capacity already equals its
/// length (a `Box<[u8]>`-adopted node, or an exactly-sized `Vec`) converts
/// without copying; every other case shrinks the vector at worst.
impl From<Cord> for Box<[u8]> {
    #[inline]
    fn from(cord: Cord) -> Self {
        Vec::from(cord).into_boxed_slice()
    }
}

impl TryFrom<Cord> for String {
    type Error = FromUtf8Error;

    /// Converts the bytes into a `String`, failing if they are not valid UTF-8.
    /// A uniquely owned adopted global allocation is reused without copying,
    /// but its bytes are still validated as UTF-8. The result's capacity may
    /// exceed its length when the reclaimed allocation had spare capacity.
    /// For a lossy conversion use `String::from_utf8_lossy(&cord.to_vec())`.
    #[inline]
    fn try_from(cord: Cord) -> Result<Self, Self::Error> {
        String::from_utf8(Vec::from(cord))
    }
}

impl<S: CordSource> Extend<S> for Cord {
    fn extend<I: IntoIterator<Item = S>>(&mut self, iter: I) {
        for item in iter {
            self.append(item);
        }
    }
}

impl Extend<u8> for Cord {
    fn extend<I: IntoIterator<Item = u8>>(&mut self, iter: I) {
        // Buffers up to 256 bytes at a time before appending, so a
        // panicking `iter` (e.g. a user `Iterator::next` that panics
        // partway through) must not lose the up-to-255 already-consumed
        // bytes sitting in the buffer. `Guard::drop` flushes them on
        // unwinding. A panic there would abort the process, so the guard
        // never overflows: every flush zeroes `filled` *before* appending
        // (if an append itself panics with a length overflow, the guard must
        // not retry it), and the guard appends only the bytes that still fit
        // (a panicking iterator may leave more buffered than that).
        struct Guard<'a> {
            cord: &'a mut Cord,
            buffer: [u8; 256],
            filled: usize,
        }
        impl Drop for Guard<'_> {
            fn drop(&mut self) {
                let fits = self.filled.min(usize::MAX - self.cord.len());
                self.cord.append_slice(&self.buffer[..fits]);
            }
        }

        let mut guard = Guard { cord: self, buffer: [0u8; 256], filled: 0 };
        for byte in iter {
            guard.buffer[guard.filled] = byte;
            guard.filled += 1;
            if guard.filled == guard.buffer.len() {
                guard.filled = 0;
                guard.cord.append_slice(&guard.buffer);
            }
        }
        let filled = core::mem::take(&mut guard.filled);
        guard.cord.append_slice(&guard.buffer[..filled]);
    }
}

impl<S: CordSource> FromIterator<S> for Cord {
    fn from_iter<I: IntoIterator<Item = S>>(iter: I) -> Self {
        let mut cord = Cord::new();
        cord.extend(iter);
        cord
    }
}

impl FromIterator<u8> for Cord {
    fn from_iter<I: IntoIterator<Item = u8>>(iter: I) -> Self {
        let mut cord = Cord::new();
        cord.extend(iter);
        cord
    }
}
