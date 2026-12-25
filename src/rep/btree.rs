//! B-tree reps: the tree structure of a non-trivial cord.
//!
//! Data is stored at the leaf level only; non-leaf nodes contain down pointers
//! only. Allowed data edges are FLAT, EXTERNAL and SUBSTRINGs thereof. Data can
//! be added at either end of the tree only (no inserts), which yields good fill
//! ratios: all nodes except the outer "legs" are 100% full for trees built by
//! appending / prepending, and merged trees are typically well above 50%. All
//! operations are O(log n) or better and the tree never needs balancing.
//!
//! Reference counting follows the [module convention](super): functions taking
//! a tree or rep adopt a reference on it; functions returning one transfer a
//! reference back to the caller.
//!
use core::fmt;
use core::marker::PhantomData;
use core::ptr::NonNull;
use core::sync::atomic::{AtomicBool, Ordering};

use alloc::boxed::Box;
use alloc::format;
use alloc::string::{String, ToString};

use super::{
    BTREE, CordRep, CordRepSubstring, EXTERNAL, FLAT, RepPtr, SUBSTRING, abort, edge_data, flat,
    is_data_edge, ref_rep, small_u8, substring_impl, unref,
};

/// Converts a node height to the signed form used by the copy / sub-tree
/// algorithms, where `-1` denotes a data edge below the leaf level.
#[inline]
fn height_to_isize(height: usize) -> isize {
    debug_assert!(height <= MAX_HEIGHT);
    #[expect(clippy::cast_possible_wrap, reason = "heights are bounded by MAX_HEIGHT")]
    let signed = height as isize;
    signed
}

/// Inverse of [`height_to_isize`]. Requires `height >= 0`.
#[inline]
fn height_from_isize(height: isize) -> usize {
    debug_assert!(height >= 0);
    #[expect(clippy::cast_sign_loss, reason = "callers only convert non-negative heights")]
    let unsigned = height as usize;
    unsigned
}

/// Maximum number of edges per node. Chosen so a node is exactly 64 bytes on
/// 64-bit platforms (16 byte header + 6 pointers).
pub(crate) const MAX_CAPACITY: usize = 6;

/// Reasonable maximum depth of a btree. With a fill ratio of at least ~50% and
/// 4 edges per node this allows for ~16 million leaf nodes; navigation stacks
/// of `MAX_DEPTH` pointers fit comfortably on the stack.
pub(crate) const MAX_DEPTH: usize = 12;

/// Maximum `height` of a node (leaf nodes have height 0).
pub(crate) const MAX_HEIGHT: usize = MAX_DEPTH - 1;

/// `true` selects the back (append) edge, `false` the front (prepend) edge.
pub(crate) const BACK: bool = true;
/// See [`BACK`].
pub(crate) const FRONT: bool = false;

/// Effect of an operation on a node that must be propagated to its parents.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Action {
    /// The operation was performed directly on the node (it was privately
    /// owned); parents only need their `length` updated.
    InPlace,
    /// The operation was performed on a copy of the (shared) node; the parent
    /// must replace its down pointer with the copy.
    Copied,
    /// The node had no capacity; a new "leg" was created that must be added
    /// to the parent (cascading up, possibly growing the tree by one level).
    Popped,
}

/// Result of an operation on a node.
#[derive(Clone, Copy)]
pub(crate) struct OpResult {
    pub(crate) tree: *mut CordRepBtree,
    pub(crate) action: Action,
}

/// Result of `copy_prefix` / `copy_suffix`: an edge at some height, where
/// `-1` identifies a plain data edge.
#[derive(Clone, Copy)]
pub(crate) struct CopyResult {
    pub(crate) edge: *mut CordRep,
    pub(crate) height: isize,
}

/// Logical position inside a node: an edge index and a size or offset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Position {
    pub(crate) index: usize,
    pub(crate) n: usize,
}

/// Unwind guard for the btree release loops: when dropped, releases edges
/// `[next, end)` of `tree`, then (if `delete_node`) frees the node itself.
/// A loop arms one just before destroying an edge whose reference count
/// reached zero, and `mem::forget`s it once that returns; if destroying the
/// edge unwinds instead (a `from_owner` destructor may panic), the guard
/// releases the edges the loop had not reached yet and frees the node, so
/// the panic does not leak the rest of the tree, as `Vec` keeps dropping
/// its remaining elements. (A second panic while doing so aborts, as for
/// any panic during unwinding.) Armed only on that path, which frees memory
/// anyway, so the loops stay as cheap as before when edges are shared.
struct ReleaseEdges {
    tree: *mut CordRepBtree,
    next: usize,
    end: usize,
    delete_node: bool,
}

impl ReleaseEdges {
    /// Guards the edges after `index` (up to `end`) and the node `tree`
    /// itself, while the edge at `index` is being destroyed.
    ///
    /// # Safety
    ///
    /// `tree` must be a non-null pointer to a live, well-formed btree node
    /// whose reference count has reached zero, being destroyed by the
    /// caller, with `index < end <= tree.end()`, and edges `(index, end)`
    /// not yet released: if the guard drops, it consumes them and the node.
    #[inline]
    unsafe fn after(tree: *mut CordRepBtree, index: usize, end: usize) -> Self {
        Self { tree, next: index + 1, end, delete_node: true }
    }

    /// Hands the next edge's reference to the caller, if any edge is left.
    #[inline]
    fn next_edge(&mut self) -> Option<*mut CordRep> {
        if self.next == self.end {
            return None;
        }
        // SAFETY: `next < end <= capacity`, a slot whose reference this
        // guard still owns (the constructors' contract). Read the slot
        // directly: for a trim deferred by `remove_suffix` it lies past the
        // node's (already shortened) `end()`.
        let edge = unsafe { (*self.tree).edges[self.next] };
        self.next += 1;
        Some(edge)
    }
}

impl Drop for ReleaseEdges {
    #[inline]
    fn drop(&mut self) {
        while let Some(edge) = self.next_edge() {
            // SAFETY: `next_edge` handed over this guard's reference.
            unsafe { unref(edge) };
        }
        if self.delete_node {
            // SAFETY: the node is owned by this guard (constructors'
            // contract) and every edge reference it held has been released.
            unsafe { CordRepBtree::delete(self.tree) };
        }
    }
}

/// A release [`CordRepBtree::remove_suffix`] defers to its caller.
#[derive(Clone, Copy)]
enum Deferred {
    /// Releases one reference on a rep.
    Rep(*mut CordRep),
    /// Releases the references held in slots `[begin, end)` of `tree` (which
    /// may lie past the node's current `end()`: the node was trimmed in
    /// place), then frees the node itself if `delete_node`.
    Edges { tree: *mut CordRepBtree, begin: usize, end: usize, delete_node: bool },
}

impl Deferred {
    /// # Safety
    ///
    /// Consumes the references (and, for `delete_node`, the node) this item
    /// owns, per its variant's description; at most once per item.
    unsafe fn release(self) {
        unsafe {
            match self {
                Deferred::Rep(rep) => unref(rep),
                Deferred::Edges { tree, begin, end, delete_node } => {
                    // If releasing an edge unwinds, `rest` releases the others.
                    let mut rest = ReleaseEdges { tree, next: begin, end, delete_node };
                    while let Some(edge) = rest.next_edge() {
                        unref(edge);
                    }
                    drop(rest);
                }
            }
        }
    }
}

/// Upper bound on the releases one `remove_suffix` defers: at most one per
/// tree level (extracting its front, or trimming it), plus one final rep.
const MAX_DEFERRED: usize = MAX_DEPTH + 1;

/// The releases [`CordRepBtree::remove_suffix`] defers until its caller has
/// stored the shortened tree, performed when this is dropped.
///
/// Releasing a discarded edge may run a `from_owner` destructor, which may
/// panic. Deferring every release until the result is owned again means
/// such a panic neither leaks nor loses the retained tree, like
/// `Vec::truncate` keeping its prefix when an element's `drop` panics. On
/// such a panic the remaining releases still run (a second panic aborts, as
/// for any panic during unwinding).
pub(crate) struct DeferredRelease {
    items: [core::mem::MaybeUninit<Deferred>; MAX_DEFERRED],
    len: usize,
    next: usize,
}

impl DeferredRelease {
    #[inline]
    pub(crate) const fn new() -> Self {
        Self { items: [const { core::mem::MaybeUninit::uninit() }; MAX_DEFERRED], len: 0, next: 0 }
    }

    /// Takes ownership of `item`, to release it when `self` drops.
    ///
    /// # Safety
    ///
    /// `item` must own what it describes (see [`Deferred`]), and nothing
    /// else may release or reuse those references until `self` drops.
    #[inline]
    unsafe fn push(&mut self, item: Deferred) {
        debug_assert!(self.len < MAX_DEFERRED);
        if let Some(slot) = self.items.get_mut(self.len) {
            slot.write(item);
            self.len += 1;
        } else {
            // Unreachable per `MAX_DEFERRED`; releasing at once is still
            // sound, merely without the deferral's unwind guarantees.
            unsafe { item.release() };
        }
    }

    /// Performs the pending releases in order.
    fn release_all(&mut self) {
        while self.next < self.len {
            // SAFETY: `items[..len]` are initialized, and each is taken once
            // (`next` only grows).
            let item = unsafe { self.items[self.next].assume_init() };
            self.next += 1;
            // If releasing `item` unwinds, `rest` performs the others.
            let rest = ReleaseRest(self);
            // SAFETY: `push`'s contract: `self` owns `item`.
            unsafe { item.release() };
            core::mem::forget(rest);
        }
    }
}

impl Drop for DeferredRelease {
    #[inline]
    fn drop(&mut self) {
        self.release_all();
    }
}

/// Unwind guard for [`DeferredRelease::release_all`].
struct ReleaseRest<'a>(&'a mut DeferredRelease);

impl Drop for ReleaseRest<'_> {
    fn drop(&mut self) {
        self.0.release_all();
    }
}

/// Result of `extract_append_buffer`: the remaining tree (`None` if the
/// whole tree was consumed) and the extracted flat (`None` on failure).
#[derive(Clone, Copy)]
pub(crate) struct ExtractResult {
    pub(crate) tree: Option<NonNull<CordRep>>,
    pub(crate) extracted: Option<NonNull<CordRep>>,
}

// `Option<NonNull<T>>` is niche-optimized to the same size as `*mut T`, so
// the sentinel conversions in this module (`ExtractResult`, the `rebuild`
// stack) cost nothing over the raw pointers they replace.
const _: () =
    assert!(core::mem::size_of::<Option<NonNull<CordRep>>>() == core::mem::size_of::<*mut CordRep>());
const _: () = assert!(
    core::mem::size_of::<Option<NonNull<CordRepBtree>>>() == core::mem::size_of::<*mut CordRepBtree>()
);

/// A btree node. `storage[0..3]` of the header hold `height`, `begin`, `end`.
#[repr(C)]
pub(crate) struct CordRepBtree {
    pub(crate) rep: CordRep,
    pub(crate) edges: [*mut CordRep; MAX_CAPACITY],
}

const _: () = assert!(
    core::mem::size_of::<CordRepBtree>()
        == core::mem::size_of::<CordRep>() + MAX_CAPACITY * core::mem::size_of::<usize>()
);

static EXHAUSTIVE_VALIDATION: AtomicBool = AtomicBool::new(false);

/// Forces exhaustive (recursive) validation in `assert_valid` / `is_valid`.
pub(crate) fn set_exhaustive_validation(enabled: bool) {
    EXHAUSTIVE_VALIDATION.store(enabled, Ordering::Relaxed);
}

/// Returns whether exhaustive validation is enabled.
pub(crate) fn is_exhaustive_validation_enabled() -> bool {
    EXHAUSTIVE_VALIDATION.load(Ordering::Relaxed)
}

// --- Substring helpers (consuming variants) -------------------------------
//
// Both wrappers below delegate their actual node construction (and the
// substring-of-substring flattening) to `super::substring_impl::<true>`, the
// one core substring constructor shared crate-wide; see its doc for the
// full list of callers and the `ADOPT` semantics. Each wrapper keeps only
// the shortcut it is responsible for.

/// Returns `rep` if `n == rep.length`, null (unreffing `rep`) if `n == 0`,
/// else a substring. Adopts a reference on `rep`.
///
/// # Safety
///
/// `rep` must be a non-null pointer to a live flat, external, or substring
/// node with `offset + n <= rep.length()`. The caller donates its reference
/// on `rep`; the returned pointer (possibly null, possibly `rep` itself)
/// carries the resulting reference back to the caller.
#[inline]
unsafe fn make_substring(rep: *mut CordRep, offset: usize, n: usize) -> *mut CordRep {
    unsafe {
        if n == rep.length() {
            return rep;
        }
        if n == 0 {
            unref(rep);
            return core::ptr::null_mut();
        }
        substring_impl::<true>(rep, offset, n)
    }
}

/// `make_substring(rep, offset, rep.length - offset)`.
///
/// # Safety
///
/// Same as [`make_substring`]: `rep` must be a non-null pointer to a live
/// flat, external, or substring node with `offset <= rep.length()`. Adopts
/// and transfers a reference on `rep` exactly as `make_substring` does.
#[inline]
unsafe fn make_substring_from(rep: *mut CordRep, offset: usize) -> *mut CordRep {
    unsafe {
        if offset == 0 {
            return rep;
        }
        substring_impl::<true>(rep, offset, rep.length() - offset)
    }
}

/// Resizes `edge` to `length`, adopting a reference on `edge`. If
/// `is_mutable`, flats and substrings are resized in place; otherwise a new
/// substring is returned. Requires `0 < length <= edge.length`.
///
/// # Safety
///
/// `edge` must be a non-null pointer to a live data edge (`is_data_edge`)
/// with `0 < length <= edge.length()`. `is_mutable` must be `true` only if
/// the caller has verified `edge` is not shared with any other tree (e.g.
/// `edge.ref_is_one()`): a `true` value licenses this function to
/// mutate `edge`'s length in place, which would corrupt any other live
/// reference to `edge` if it were in fact shared. The caller donates its
/// reference on `edge`; the returned pointer (either `edge` itself or a new
/// substring) carries the resulting reference back to the caller.
unsafe fn resize_edge(edge: *mut CordRep, length: usize, is_mutable: bool) -> *mut CordRep {
    unsafe {
        debug_assert!(length > 0);
        debug_assert!(length <= edge.length());
        debug_assert!(is_data_edge(edge));
        if length >= edge.length() {
            return edge;
        }
        if is_mutable && (edge.tag() >= FLAT || edge.tag() == SUBSTRING) {
            edge.set_length(length);
            return edge;
        }
        substring_impl::<true>(edge, 0, length)
    }
}

/// Removes `n` bytes from the consumed end of `s`.
#[inline]
fn consume<const IS_BACK: bool>(s: &[u8], n: usize) -> &[u8] {
    if IS_BACK { &s[n..] } else { &s[..s.len() - n] }
}

/// Copies `n` bytes from the consumed end of `s` to `dst` and returns the rest.
///
/// # Safety
///
/// `dst` must be valid for writes of `n` bytes and must not overlap `s`'s
/// backing storage (the copy uses `copy_nonoverlapping`). Requires
/// `n <= s.len()`.
#[inline]
unsafe fn consume_copy<const IS_BACK: bool>(dst: *mut u8, s: &[u8], n: usize) -> &[u8] {
    unsafe {
        if IS_BACK {
            core::ptr::copy_nonoverlapping(s.as_ptr(), dst, n);
            &s[n..]
        } else {
            let offset = s.len() - n;
            core::ptr::copy_nonoverlapping(s.as_ptr().add(offset), dst, n);
            &s[..offset]
        }
    }
}

// --- Node accessors ---------------------------------------------------------

/// Accessors on raw btree node pointers.
///
/// # Safety
///
/// For every method in this trait, `self` must be a non-null pointer to a
/// live, well-formed `CordRepBtree`: `begin() <= end() <= capacity()`, and
/// for every `i` in `[begin(), end())`, `edges[i]` is a non-null pointer to
/// a live rep (a data edge if `height() == 0`, else a `CordRepBtree` of
/// height `self.height() - 1`). Read-only accessors (`as_rep`, `height`,
/// `begin`, `end`, `edge`, `length`, and everything built purely on those)
/// require only this well-formedness and a live borrow of `self`
/// for the call's duration — they never require exclusive access, and never
/// change `self`'s own reference count (it is always borrowed, never
/// adopted or transferred). Mutating accessors (`set_begin`, `set_end`,
/// `set_edge_ptr`, `set_length`, and everything built on them, e.g.
/// `add_length`, `sub_fetch_begin`, `fetch_add_end`) additionally require
/// the caller to hold the *only* outstanding reference to `self` (or
/// otherwise have exclusive access): mutating a node that is shared with
/// another tree corrupts every other reference to it.
pub(crate) trait BtreePtr: Copy {
    /// Reinterprets `self` as a `*mut CordRep`.
    fn as_rep(self) -> *mut CordRep;
    /// Reads `self`'s `height`.
    unsafe fn height(self) -> usize;
    /// Reads `self`'s `begin` cursor.
    unsafe fn begin(self) -> usize;
    /// Reads `self`'s `end` cursor.
    unsafe fn end(self) -> usize;
    /// Sets `self`'s `begin` cursor. Requires exclusive access (see the
    /// trait-level `# Safety`) and `begin <= end()`, so every other accessor
    /// relying on the trait's well-formedness invariant remains sound.
    unsafe fn set_begin(self, begin: usize);
    /// Sets `self`'s `end` cursor. Requires exclusive access (see the
    /// trait-level `# Safety`) and `begin() <= end <= capacity()`, so every
    /// other accessor relying on the trait's well-formedness invariant
    /// remains sound.
    unsafe fn set_end(self, end: usize);
    /// Reads the edge pointer at `index`. In addition to the trait-level
    /// `# Safety`, requires `begin() <= index < end()`.
    unsafe fn edge(self, index: usize) -> *mut CordRep;
    /// Overwrites the edge slot at `index` with `edge`, *without* unreffing
    /// the previous occupant or adopting a reference on `edge` — the caller
    /// is fully responsible for both reference counts. Requires exclusive
    /// access (see the trait-level `# Safety`) and `index < capacity()`.
    unsafe fn set_edge_ptr(self, index: usize, edge: *mut CordRep);

    /// Reads `self`'s `length`.
    #[inline]
    unsafe fn length(self) -> usize {
        unsafe { self.as_rep().length() }
    }
    /// Sets `self`'s `length`. Requires exclusive access (see the
    /// trait-level `# Safety`).
    #[inline]
    unsafe fn set_length(self, length: usize) {
        unsafe {
            self.as_rep().set_length(length);
        }
    }
    /// Increases `self`'s `length` by `delta`. Requires exclusive access
    /// (see the trait-level `# Safety`).
    #[inline]
    unsafe fn add_length(self, delta: usize) {
        unsafe {
            self.set_length(self.length() + delta);
        }
    }
    /// Decreases `self`'s `length` by `delta`. Requires exclusive access
    /// (see the trait-level `# Safety`) and `delta <= length()`.
    #[inline]
    unsafe fn sub_length(self, delta: usize) {
        unsafe {
            self.set_length(self.length() - delta);
        }
    }
    /// Index of the back edge.
    ///
    /// # Safety
    ///
    /// In addition to the trait-level `# Safety`, requires the node to be
    /// non-empty (`size() >= 1`), since this computes `end() - 1` with no
    /// underflow check.
    #[inline]
    unsafe fn back(self) -> usize {
        unsafe { self.end() - 1 }
    }
    /// `end() - begin()`.
    #[inline]
    unsafe fn size(self) -> usize {
        unsafe { self.end() - self.begin() }
    }
    /// Returns [`MAX_CAPACITY`]. Performs no pointer access, so this is a
    /// safe method despite the rest of the trait being unsafe.
    #[inline]
    fn capacity(self) -> usize {
        MAX_CAPACITY
    }
    /// Index of the front or back edge.
    ///
    /// # Safety
    ///
    /// In addition to the trait-level `# Safety`, requires the node to be
    /// non-empty when `IS_BACK` (see [`back`](Self::back)).
    #[inline]
    unsafe fn index<const IS_BACK: bool>(self) -> usize {
        unsafe { if IS_BACK { self.back() } else { self.begin() } }
    }
    /// The front or back edge.
    ///
    /// # Safety
    ///
    /// In addition to the trait-level `# Safety`, requires the node to be
    /// non-empty (`size() >= 1`).
    #[inline]
    unsafe fn edge_at<const IS_BACK: bool>(self) -> *mut CordRep {
        unsafe { self.edge(self.index::<IS_BACK>()) }
    }
    /// Decreases `begin` by `n` and returns the new value. Requires exclusive
    /// access (see the trait-level `# Safety`) and `n <= begin()`, so the new
    /// `begin` does not underflow and stays `<= end()`.
    #[inline]
    unsafe fn sub_fetch_begin(self, n: usize) -> usize {
        unsafe {
            let new_begin = self.begin() - n;
            self.set_begin(new_begin);
            new_begin
        }
    }
    /// Increases `end` by `n` and returns the previous value. Requires
    /// exclusive access (see the trait-level `# Safety`) and
    /// `end() + n <= capacity()`.
    #[inline]
    unsafe fn fetch_add_end(self, n: usize) -> usize {
        unsafe {
            let current = self.end();
            self.set_end(current + n);
            current
        }
    }
    /// Iterates the edges in `[begin, end)`, reading lazily.
    ///
    /// # Safety
    ///
    /// In addition to the trait-level `# Safety`, requires `self.begin() <=
    /// begin <= end <= self.end()`; the returned iterator borrows `self` and
    /// must not outlive it or be used after `self` is mutated.
    #[inline]
    unsafe fn edges_range(self, begin: usize, end: usize) -> impl Iterator<Item = *mut CordRep> {
        debug_assert!(begin <= end);
        // SAFETY: reading `self.begin()`/`self.end()` only requires `self` to
        // point at a live, well-formed node (trait-level `# Safety`), which
        // this method's own contract requires of its caller.
        debug_assert!(begin >= unsafe { self.begin() });
        debug_assert!(end <= unsafe { self.end() });
        // SAFETY: the closure is invoked only for `i` in `[begin, end)`,
        // which by this method's contract is within `[self.begin(),
        // self.end())`, so `self.edge(i)` meets `edge`'s bounds requirement.
        (begin..end).map(move |i| unsafe { self.edge(i) })
    }
    /// Iterates all edges.
    #[inline]
    unsafe fn edges(self) -> impl Iterator<Item = *mut CordRep> {
        unsafe { self.edges_range(self.begin(), self.end()) }
    }
    /// The data of the edge at `index`.
    ///
    /// # Safety
    ///
    /// In addition to the trait-level `# Safety`, requires a leaf node
    /// (`height() == 0`) and `begin() <= index < end()` (see
    /// [`edge`](Self::edge)). The returned slice borrows the edge's storage
    /// and must not outlive it or be read while the edge is being mutated in
    /// place.
    #[inline]
    unsafe fn data<'a>(self, index: usize) -> &'a [u8] {
        unsafe {
            debug_assert_eq!(self.height(), 0);
            edge_data(self.edge(index))
        }
    }

    /// Returns the index of the last edge starting on or before `offset` and
    /// the relative offset inside that edge.
    ///
    /// # Safety
    ///
    /// In addition to the trait-level `# Safety`, requires `offset <
    /// length()`: an out-of-range `offset` walks `index` past `end()`,
    /// violating `edge`'s bounds requirement.
    #[inline]
    unsafe fn index_of(self, mut offset: usize) -> Position {
        unsafe {
            debug_assert!(offset < self.length());
            let mut index = self.begin();
            while offset >= self.edge(index).length() {
                offset -= self.edge(index).length();
                index += 1;
            }
            Position { index, n: offset }
        }
    }

    /// `index_before(front.n + offset)` optimized to start at `front.index`.
    ///
    /// # Safety
    ///
    /// In addition to the trait-level `# Safety`, requires `front.index` to
    /// be a valid edge index (`begin() <= front.index < end()`), typically
    /// obtained from a prior `index_of`/`index_before`/`index_beyond` call on
    /// this same node, and `front.n + offset` to land within the edges from
    /// `front.index` up to `end()` (equivalently, `0 < front.n + offset <=`
    /// the total length from the start of `front.index` to `length()`).
    /// Otherwise `index` walks past `end()`, violating `edge`'s bounds
    /// requirement.
    #[inline]
    unsafe fn index_before_from(self, front: Position, offset: usize) -> Position {
        unsafe {
            let mut index = front.index;
            let mut offset = offset + front.n;
            while offset > self.edge(index).length() {
                offset -= self.edge(index).length();
                index += 1;
            }
            Position { index, n: offset }
        }
    }

    /// Returns the index of the edge ending at (or on) length `n` and the
    /// number of bytes inside that edge up to `n`.
    ///
    /// # Safety
    ///
    /// In addition to the trait-level `# Safety`, requires
    /// `0 < n <= length()` and the node to be non-empty (see
    /// [`back`](Self::back)): an out-of-range `n` (including `0`, which
    /// strips every edge) walks `index` below `begin()`, underflowing.
    #[inline]
    unsafe fn index_of_length(self, n: usize) -> Position {
        unsafe {
            debug_assert!(n > 0 && n <= self.length());
            let mut index = self.back();
            let mut strip = self.length() - n;
            while strip >= self.edge(index).length() {
                strip -= self.edge(index).length();
                index -= 1;
            }
            Position { index, n: self.edge(index).length() - strip }
        }
    }

    /// Returns the index of the edge directly beyond the edge containing
    /// `offset` and the distance of that edge from `offset`.
    ///
    /// # Safety
    ///
    /// In addition to the trait-level `# Safety`, requires `offset <=
    /// length()`; an `offset` greater than `length()` walks `index` past
    /// `end()`, violating `edge`'s bounds requirement. (`offset == length()`
    /// is allowed and yields `index == end()`, one past the last edge.)
    #[inline]
    unsafe fn index_beyond(self, offset: usize) -> Position {
        unsafe {
            let mut off = 0;
            let mut index = self.begin();
            while offset > off {
                off += self.edge(index).length();
                index += 1;
            }
            Position { index, n: off - offset }
        }
    }
}

impl BtreePtr for *mut CordRepBtree {
    #[inline]
    fn as_rep(self) -> *mut CordRep {
        // A `CordRepBtree` starts with its `rep: CordRep` field (`#[repr(C)]`),
        // so this cast is a plain pointer reinterpretation with no deref.
        self.cast()
    }
    #[inline]
    unsafe fn height(self) -> usize {
        unsafe { (*self).rep.storage[0] as usize }
    }
    #[inline]
    unsafe fn begin(self) -> usize {
        unsafe { (*self).rep.storage[1] as usize }
    }
    #[inline]
    unsafe fn end(self) -> usize {
        unsafe { (*self).rep.storage[2] as usize }
    }
    #[inline]
    unsafe fn set_begin(self, begin: usize) {
        unsafe {
            (*self).rep.storage[1] = small_u8(begin);
        }
    }
    #[inline]
    unsafe fn set_end(self, end: usize) {
        unsafe {
            (*self).rep.storage[2] = small_u8(end);
        }
    }
    #[inline]
    unsafe fn edge(self, index: usize) -> *mut CordRep {
        unsafe {
            debug_assert!(index >= self.begin());
            debug_assert!(index < self.end());
            // Also against the array itself: if `end` were ever corrupted past
            // `MAX_CAPACITY`, the two checks above would still pass.
            debug_assert!(index < MAX_CAPACITY);
            // SAFETY: the caller guarantees `begin() <= index < end()`, and
            // well-formedness gives `end() <= capacity() == MAX_CAPACITY`, so
            // `index` is inside `edges`. Unchecked like Abseil's `edges_[index]`:
            // `end` is a runtime byte LLVM cannot bound, so a checked index
            // would keep a bounds test (and its panic path) in every descent.
            (&raw const (*self).edges).cast::<*mut CordRep>().add(index).read()
        }
    }
    #[inline]
    unsafe fn set_edge_ptr(self, index: usize, edge: *mut CordRep) {
        unsafe {
            // Unlike `edge`'s `[begin(), end())` window, this is intentionally
            // just the array bound: many callers write a slot before bumping
            // `begin`/`end` to include it (or into a freshly `alloc`ed node
            // whose cursors are still `0..0`), which is well-formed usage that
            // a tighter `[begin(), end())` assert would wrongly reject.
            debug_assert!(index < self.capacity());
            (*self).edges[index] = edge;
        }
    }
}

/// Casts a rep known to be a btree node.
///
/// # Safety
///
/// `rep` must be a non-null pointer to a live rep with tag `BTREE`; it is
/// borrowed, not consumed.
#[inline]
pub(crate) unsafe fn as_btree(rep: *mut CordRep) -> *mut CordRepBtree {
    unsafe {
        debug_assert!(rep.is_btree());
        rep.cast()
    }
}

/// Copy handle borrowing a live btree node for `'a`.
///
/// Read-only shell by design, permanently: mutation and deep tree surgery
/// stay on [`BtreePtr`] / raw `*mut CordRepBtree` (see the [module
/// doc](self) on why that stays deliberately unsafe — `StackOperations`
/// tracks share-depth dynamically, which a static witness type can't
/// express). Grows more of `BtreePtr`'s read accessors as callers need them;
/// mutation is intentionally never added here.
///
/// # Invariant
///
/// The wrapped pointer is non-null and points to a live, well-formed
/// `CordRepBtree` (see [`BtreePtr`]'s trait-level `# Safety`) that is not
/// mutated — other than through its interior-mutable refcount — for the
/// duration of `'a` (this is what lets [`edges`](Self::edges) hand out
/// `RepRef<'a>` handles into its children). Established once, at the sole
/// constructor [`from_raw`](Self::from_raw).
#[derive(Clone, Copy)]
pub(crate) struct BtreeRef<'a> {
    ptr: NonNull<CordRepBtree>,
    _marker: PhantomData<&'a CordRepBtree>,
}

impl<'a> BtreeRef<'a> {
    /// Wraps `ptr` as a btree handle borrowed for `'a`.
    ///
    /// # Safety
    ///
    /// `ptr` must be non-null and point to a live, well-formed
    /// `CordRepBtree` that the caller guarantees stays live, and unmutated other than
    /// through its interior-mutable refcount, for `'a`.
    #[inline]
    pub(crate) unsafe fn from_raw(ptr: *mut CordRepBtree) -> Self {
        debug_assert!(!ptr.is_null());
        // SAFETY: non-null per the debug_assert above.
        Self { ptr: unsafe { NonNull::new_unchecked(ptr) }, _marker: PhantomData }
    }

    /// This node's `height`.
    #[inline]
    pub(crate) fn height(self) -> usize {
        // SAFETY: `self`'s invariant (struct doc) guarantees `self.ptr` is a
        // live, well-formed btree node for the call's duration.
        unsafe { self.ptr.as_ptr().height() }
    }

    /// This (sub)tree's total length.
    #[inline]
    pub(crate) fn len(self) -> usize {
        // SAFETY: see `height`.
        unsafe { self.ptr.as_ptr().length() }
    }

    /// Escape hatch to the raw pointer: a permanent, intentional interop
    /// point with the raw surgery layer, not a stopgap pending conversion to
    /// the handle types.
    #[inline]
    pub(crate) fn as_ptr(self) -> *mut CordRepBtree {
        self.ptr.as_ptr()
    }

    /// This handle reinterpreted as a plain [`super::RepRef`].
    #[inline]
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "API completeness for BtreeRef, exercised only by this module's tests")
    )]
    pub(crate) fn as_rep_ref(self) -> super::RepRef<'a> {
        // SAFETY: `self`'s invariant guarantees `self.ptr.as_rep()` (a plain
        // reinterpreting cast, see `BtreePtr::as_rep`) is a live rep for
        // `'a`.
        unsafe { super::RepRef::from_raw(self.ptr.as_ptr().as_rep()) }
    }

    /// Iterates the live `[begin, end)` edges of this node: children of one
    /// lesser height if `height() > 0`, otherwise data edges.
    #[inline]
    pub(crate) fn edges(self) -> impl Iterator<Item = super::RepRef<'a>> {
        let ptr = self.ptr.as_ptr();
        // SAFETY: `self`'s invariant makes `ptr` a live, well-formed node
        // for `'a`, satisfying `BtreePtr::edges`'s contract.
        unsafe { ptr.edges() }.map(|edge| {
            // SAFETY: by the well-formedness `BtreePtr::edges` relies on,
            // every yielded edge is a live rep for as long as the parent
            // node, i.e. for `'a`.
            unsafe { super::RepRef::from_raw(edge) }
        })
    }

    /// This node's `begin` cursor (index of the first live edge).
    #[inline]
    pub(crate) fn begin(self) -> usize {
        // SAFETY: see `height`.
        unsafe { self.ptr.as_ptr().begin() }
    }

    /// This node's `end` cursor (one past the index of the last live edge).
    #[inline]
    pub(crate) fn end(self) -> usize {
        // SAFETY: see `height`.
        unsafe { self.ptr.as_ptr().end() }
    }

    /// The edge at `index`, borrowed for `'a`.
    ///
    /// # Safety
    ///
    /// `begin() <= index < end()` must hold.
    #[inline]
    pub(crate) unsafe fn edge(self, index: usize) -> super::RepRef<'a> {
        // SAFETY: `self`'s invariant makes `self.ptr` a live, well-formed
        // node for `'a`; `index` is in bounds per this fn's precondition,
        // and the returned edge is kept live for at least as long as its
        // parent (this node holds a reference on it), i.e. for `'a`.
        unsafe { super::RepRef::from_raw(self.ptr.as_ptr().edge(index)) }
    }

    /// The front or back edge, borrowed for `'a`.
    ///
    /// # Safety
    ///
    /// The node must be non-empty (`begin() < end()`).
    #[inline]
    pub(crate) unsafe fn edge_at<const IS_BACK: bool>(self) -> super::RepRef<'a> {
        // SAFETY: see `edge`; non-emptiness is this fn's own precondition.
        unsafe { super::RepRef::from_raw(self.ptr.as_ptr().edge_at::<IS_BACK>()) }
    }

    /// The data of the leaf edge at `index`, borrowed for `'a`.
    ///
    /// # Safety
    ///
    /// This node must be a leaf (`height() == 0`) and `begin() <= index <
    /// end()` must hold.
    #[inline]
    pub(crate) unsafe fn data(self, index: usize) -> &'a [u8] {
        // SAFETY: see `edge`; `BtreePtr::data` re-checks the leaf
        // requirement itself (debug-only), which is this fn's own
        // precondition, and the returned slice borrows an edge kept live
        // for at least `'a` for the same reason.
        unsafe { self.ptr.as_ptr().data(index) }
    }

    /// Returns the index of the last edge starting on or before `offset`
    /// and the relative offset inside that edge.
    ///
    /// # Safety
    ///
    /// `offset < len()` must hold.
    #[inline]
    pub(crate) unsafe fn index_of(self, offset: usize) -> Position {
        // SAFETY: `self`'s invariant makes `self.ptr` a live, well-formed
        // node for `'a`; `offset < len()` is this fn's own precondition.
        unsafe { self.ptr.as_ptr().index_of(offset) }
    }

    /// The flat data of this (sub)tree if it is a single contiguous buffer.
    #[inline]
    pub(crate) fn as_flat(self) -> Option<&'a [u8]> {
        // SAFETY: `self`'s invariant makes `self.ptr` a live, well-formed
        // node for `'a`, and the returned slice (if any) borrows a data
        // edge kept alive by the tree for at least as long, i.e. for `'a`.
        unsafe { CordRepBtree::as_flat(self.ptr.as_ptr()) }
    }
}

/// The fewest flats that an append merges into one: with fewer, appends with a
/// clone alive on each would merge on nearly every one, with more, short flats
/// would stay behind in every leaf.
const MIN_MERGED_FLATS: usize = 3;

// --- Stack operations -------------------------------------------------------

/// Builds a left-most or right-most "leg" from the root to the leaf level and
/// propagates node changes back up.
struct StackOperations<const IS_BACK: bool> {
    /// Depth at which nodes become shared: 0 if the root is shared, 1 if the
    /// second node is shared, ..., `> depth` if no node is shared.
    share_depth: usize,
    /// Root-to-leaf path built by `build_stack`/`build_owned_stack`. Only
    /// `stack[0..depth]` (the `depth` passed to whichever built it) are
    /// meaningful; entries beyond that are left dangling
    /// (`NonNull::dangling()`) and must never be read. Plain `NonNull`
    /// (rather than `Option`) so reading a path entry within bounds never
    /// carries an extra branch.
    stack: [NonNull<CordRepBtree>; MAX_DEPTH],
}

impl<const IS_BACK: bool> StackOperations<IS_BACK> {
    #[inline]
    fn new() -> Self {
        Self { share_depth: 0, stack: [NonNull::dangling(); MAX_DEPTH] }
    }

    /// True if the node at `depth` and all of its parents are privately owned.
    #[inline]
    fn owned(&self, depth: usize) -> bool {
        depth < self.share_depth
    }

    /// Builds a `depth` levels deep stack starting at `tree`, recording where
    /// nodes become shared. Returns the node at `depth`.
    ///
    /// # Safety
    ///
    /// `tree` must be a non-null pointer to a live, well-formed btree node
    /// with `depth <= tree.height()`. `tree` is borrowed, not consumed: this
    /// only walks `IS_BACK`-edge down-pointers and records them in
    /// `self.stack`, it does not affect any refcount.
    #[inline]
    unsafe fn build_stack(&mut self, mut tree: *mut CordRepBtree, depth: usize) -> *mut CordRepBtree {
        unsafe {
            // SAFETY: `current_depth < depth <= tree.height()` is maintained by
            // both loops below, so `edge_at` always reads a down-pointer of a
            // non-leaf node, itself a live, well-formed btree node.
            debug_assert!(depth <= tree.height());
            let mut current_depth = 0;
            while current_depth < depth && tree.as_rep().ref_is_one() {
                self.stack[current_depth] = NonNull::new_unchecked(tree);
                current_depth += 1;
                tree = tree.edge_at::<IS_BACK>().cast();
            }
            self.share_depth = current_depth + usize::from(tree.as_rep().ref_is_one());
            while current_depth < depth {
                self.stack[current_depth] = NonNull::new_unchecked(tree);
                current_depth += 1;
                tree = tree.edge_at::<IS_BACK>().cast();
            }
            tree
        }
    }

    /// Builds a stack with the invariant that all nodes are privately owned.
    ///
    /// # Safety
    ///
    /// `tree` must be a non-null pointer to a live, well-formed, uniquely
    /// owned btree node (refcount one, and so is every node on its
    /// `IS_BACK`-edge path down to `height` levels) with `height <=
    /// MAX_HEIGHT`. `tree` is borrowed, not consumed.
    #[inline]
    unsafe fn build_owned_stack(&mut self, mut tree: *mut CordRepBtree, height: usize) {
        unsafe {
            // SAFETY: `depth < height`, so `edge_at` reads a down-pointer of a
            // non-leaf node at each step, itself a live, well-formed, uniquely
            // owned btree node per the loop's own `debug_assert` below.
            debug_assert!(height <= MAX_HEIGHT);
            let mut depth = 0;
            while depth < height {
                debug_assert!(tree.as_rep().ref_is_one());
                self.stack[depth] = NonNull::new_unchecked(tree);
                depth += 1;
                tree = tree.edge_at::<IS_BACK>().cast();
            }
            debug_assert!(tree.as_rep().ref_is_one());
            self.share_depth = depth + 1;
        }
    }

    /// Processes the final top level result action for the tree.
    ///
    /// # Safety
    ///
    /// `tree` and `result.tree` must be non-null pointers to live,
    /// well-formed btree nodes, consistent with `result.action` as produced
    /// by the same stack's earlier operations: `Copied` means `tree`'s old
    /// reference is being replaced by `result.tree` (so `tree` is unreffed
    /// here), `Popped` means `result.tree` is a new sibling leg to pair with
    /// `tree`, `InPlace` means `result.tree` already *is* `tree`.
    #[inline]
    unsafe fn finalize(tree: *mut CordRepBtree, result: OpResult) -> *mut CordRepBtree {
        unsafe {
            match result.action {
                Action::Popped => {
                    let tree = if IS_BACK {
                        CordRepBtree::new_pair(tree, result.tree)
                    } else {
                        CordRepBtree::new_pair(result.tree, tree)
                    };
                    if tree.height() > MAX_HEIGHT {
                        core::hint::cold_path();
                        let tree = CordRepBtree::rebuild(tree);
                        debug_assert!(tree.height() <= MAX_HEIGHT, "cord-rs: max btree height exceeded");
                        if tree.height() > MAX_HEIGHT {
                            // Never unwind out of tree surgery: by this point
                            // `tree` and `result.tree`'s references were
                            // already spliced into the pair node above and
                            // ancestor nodes further up the caller's
                            // `unwind`/`propagate` walk may already be
                            // mutated in place to depend on this result, so
                            // an escaping panic (if caught) would expose a
                            // torn tree; a `rebuild` that fails to fold back
                            // to `MAX_HEIGHT` is unrecoverable.
                            abort();
                        }
                        return tree;
                    }
                    tree
                }
                Action::Copied => {
                    unref(tree.as_rep());
                    result.tree
                }
                Action::InPlace => result.tree,
            }
        }
    }

    /// Propagates `result` up into all nodes of the stack starting at `depth`.
    /// `length` is the extra length added at the lowest level. If `PROPAGATE`
    /// is set, copied node values are updated into the stack for iterative
    /// processing on the same stack.
    ///
    /// # Safety
    ///
    /// `self.stack[0..depth]` must hold live, well-formed btree nodes as
    /// built by `build_stack`/`build_owned_stack`, with `self.share_depth`
    /// accurately marking which are privately owned. `tree` and `result`
    /// must be consistent with the deepest of those nodes, per `finalize`'s
    /// contract (this function is `finalize` generalized to unwind through
    /// the whole stack instead of a single level).
    #[inline]
    unsafe fn unwind<const PROPAGATE: bool>(
        &mut self,
        tree: *mut CordRepBtree,
        mut depth: usize,
        length: usize,
        mut result: OpResult,
    ) -> *mut CordRepBtree {
        unsafe {
            if depth != 0 {
                loop {
                    depth -= 1;
                    let node = self.stack[depth].as_ptr();
                    let owned = depth < self.share_depth;
                    match result.action {
                        Action::Popped => {
                            debug_assert!(!PROPAGATE);
                            result =
                                CordRepBtree::add_edge::<IS_BACK>(node, owned, result.tree.as_rep(), length);
                        }
                        Action::Copied => {
                            result =
                                CordRepBtree::set_edge::<IS_BACK>(node, owned, result.tree.as_rep(), length);
                            if PROPAGATE {
                                // SAFETY: `result.tree` (an `OpResult::tree`)
                                // is always a live, non-null node.
                                self.stack[depth] = NonNull::new_unchecked(result.tree);
                            }
                        }
                        Action::InPlace => {
                            let mut node = node;
                            node.add_length(length);
                            while depth > 0 {
                                depth -= 1;
                                node = self.stack[depth].as_ptr();
                                node.add_length(length);
                            }
                            return node;
                        }
                    }
                    if depth == 0 {
                        break;
                    }
                }
            }
            Self::finalize(tree, result)
        }
    }

    /// `unwind::<true>`: propagates `result`, updating `self.stack` in place.
    ///
    /// # Safety
    ///
    /// Same contract as [`unwind`](Self::unwind).
    #[inline]
    unsafe fn propagate(
        &mut self,
        tree: *mut CordRepBtree,
        depth: usize,
        length: usize,
        result: OpResult,
    ) -> *mut CordRepBtree {
        unsafe { self.unwind::<true>(tree, depth, length, result) }
    }
}

// --- Construction / destruction --------------------------------------------

impl CordRepBtree {
    /// Allocates a fresh, uninitialized-edges node.
    ///
    /// Ownership obligation on the result (not a precondition of calling):
    /// the caller must fill `edges[begin..end]` with live rep pointers
    /// before the node is dropped or treated as a well-formed tree —
    /// `destroy` dereferences every edge in the live window, and an
    /// unfilled window holds nulls (every caller fills the window
    /// immediately, before anything can observe or drop the node).
    ///
    /// # Aborts
    ///
    /// Aborts the process if `height > MAX_DEPTH` (it would otherwise be
    /// silently truncated by `small_u8`, corrupting the node's declared
    /// height) — a debug build's `debug_assert` just below will usually
    /// panic first, but the fallback is `abort`, not a recoverable panic:
    /// callers are mid tree-surgery with split ownership, so unwinding here
    /// is never safe. `MAX_DEPTH`, not `MAX_HEIGHT`, is the bound here:
    /// `finalize`'s `new_pair` of two `MAX_HEIGHT` children is a
    /// legitimate, if momentary, `MAX_DEPTH`-high tree that gets folded
    /// back down to `MAX_HEIGHT` by [`rebuild`](Self::rebuild) right after.
    #[inline]
    fn alloc(length: usize, height: usize, begin: usize, end: usize) -> *mut CordRepBtree {
        debug_assert!(height <= MAX_DEPTH, "cord-rs: height {height} exceeds MAX_DEPTH");
        if height > MAX_DEPTH {
            // Never unwind out of tree surgery (callers hold split
            // ownership mid-operation); a lying height corrupts navigation,
            // so this is unrecoverable.
            abort();
        }
        let mut rep = CordRep::new(length, BTREE);
        rep.storage = [small_u8(height), small_u8(begin), small_u8(end)];
        Box::into_raw(Box::new(CordRepBtree { rep, edges: [core::ptr::null_mut(); MAX_CAPACITY] }))
    }

    /// Creates a new empty node at `height`.
    ///
    /// # Aborts
    ///
    /// Aborts if `height` is too large for [`alloc`](Self::alloc) to accept
    /// (see there); callers are expected to keep `height <= MAX_HEIGHT` for
    /// the result to be a well-formed tree.
    #[inline]
    pub(crate) fn new_node(height: usize) -> *mut CordRepBtree {
        Self::alloc(0, height, 0, 0)
    }

    /// Creates a new node containing `rep`, at height `rep.height + 1` for a
    /// btree `rep` and 0 otherwise.
    ///
    /// # Safety
    ///
    /// `rep` must be a non-null pointer to a live rep; the caller donates its
    /// reference, which becomes the new node's sole edge.
    #[inline]
    pub(crate) unsafe fn new_with(rep: *mut CordRep) -> *mut CordRepBtree {
        unsafe {
            let height = if rep.is_btree() { as_btree(rep).height() + 1 } else { 0 };
            let tree = Self::alloc(rep.length(), height, 0, 1);
            tree.set_edge_ptr(0, rep);
            tree
        }
    }

    /// Creates a new node containing `front` and `back`, which must be of
    /// equal height.
    ///
    /// # Safety
    ///
    /// `front` and `back` must be non-null pointers to live btree nodes of
    /// equal height `<= MAX_HEIGHT`; the caller donates both references,
    /// which become the new node's two edges. The result's height is
    /// `front.height() + 1`, which is therefore normally `<= MAX_HEIGHT` but
    /// may transiently reach `MAX_DEPTH` when both children are already at
    /// `MAX_HEIGHT` — this is the legitimate, momentary case `alloc`'s doc
    /// blesses (`finalize` relies on it), and such a caller must fold the
    /// result back down to `<= MAX_HEIGHT` (via [`rebuild`](Self::rebuild))
    /// before treating it as a well-formed tree.
    #[inline]
    pub(crate) unsafe fn new_pair(front: *mut CordRepBtree, back: *mut CordRepBtree) -> *mut CordRepBtree {
        unsafe {
            debug_assert_eq!(front.height(), back.height());
            let tree = Self::alloc(front.length() + back.length(), front.height() + 1, 0, 2);
            tree.set_edge_ptr(0, front.as_rep());
            tree.set_edge_ptr(1, back.as_rep());
            tree
        }
    }

    /// Creates a btree from `rep`, adopting a reference. Returns `rep` if it
    /// already is a btree, else a new leaf containing the data edge `rep`.
    ///
    /// # Safety
    ///
    /// `rep` must be a non-null pointer to a live rep that is either a data
    /// edge or a btree node; the caller donates its reference, which
    /// transfers to the returned btree (as `rep` itself, or as its sole
    /// edge).
    #[inline]
    pub(crate) unsafe fn create(rep: *mut CordRep) -> *mut CordRepBtree {
        unsafe {
            if is_data_edge(rep) {
                return Self::new_with(rep);
            }
            // Entry boundary: no surgery has started and `rep` has not been
            // spliced into anything yet, so unwinding here only leaks the
            // donated reference — safe to leave unwinding, unlike the
            // mid-surgery asserts elsewhere in this file.
            assert!(rep.is_btree(), "cord-rs: unexpected node type {} in CordRepBtree::create", rep.tag());
            rep.cast()
        }
    }

    /// Frees the node itself (its `edges` are not touched: the caller must
    /// have already released or relocated every live edge).
    ///
    /// # Safety
    ///
    /// `tree` must be a non-null pointer previously returned by `alloc` (via
    /// `new_node`/`new_with`/`new_pair`/a copy helper), not read through any
    /// other pointer afterwards, and must not have any edge in
    /// `[begin, end)` that still needs unreffing.
    #[inline]
    pub(crate) unsafe fn delete(tree: *mut CordRepBtree) {
        unsafe {
            drop(Box::from_raw(tree));
        }
    }

    /// Destroys `tree`, whose reference count reached zero.
    ///
    /// # Safety
    ///
    /// `tree` must be a non-null pointer to a live, well-formed btree node
    /// whose reference count has just reached zero: the caller is
    /// relinquishing the last reference (not merely borrowing), so `tree`
    /// (and everything under it that isn't independently referenced
    /// elsewhere) must not be read through any other pointer afterwards.
    pub(crate) unsafe fn destroy(tree: *mut CordRepBtree) {
        unsafe {
            match tree.height() {
                0 => {
                    let end = tree.end();
                    for index in tree.begin()..end {
                        let edge = tree.edge(index);
                        if !edge.ref_dec() {
                            let rest = ReleaseEdges::after(tree, index, end);
                            super::destroy(edge);
                            core::mem::forget(rest);
                        }
                    }
                    Self::delete(tree);
                }
                1 => Self::destroy_tree::<1>(tree),
                _ => Self::destroy_tree::<2>(tree),
            }
        }
    }

    /// `destroy` for `tree.height() >= 1`. `SIZE == 1` selects leaf
    /// grandchildren (data edges), `SIZE != 1` selects btree grandchildren
    /// (recursing via `destroy`); this only walks one level further than
    /// `destroy` itself and relies on recursion (through `destroy`) or the
    /// data-edge case for anything deeper, so it does not need to know the
    /// exact height beyond "at least 1".
    ///
    /// # Safety
    ///
    /// Same contract as [`destroy`](Self::destroy): `tree` must be live,
    /// well-formed, with its reference count just reached zero, and
    /// `SIZE == 1` iff `tree.height() == 1`.
    unsafe fn destroy_tree<const SIZE: usize>(tree: *mut CordRepBtree) {
        unsafe {
            let tree_end = tree.end();
            for tree_index in tree.begin()..tree_end {
                let node = tree.edge(tree_index);
                if node.ref_dec() {
                    continue;
                }
                let tree_rest = ReleaseEdges::after(tree, tree_index, tree_end);
                let node = as_btree(node);
                let end = node.end();
                for index in node.begin()..end {
                    let edge = node.edge(index);
                    if edge.ref_dec() {
                        continue;
                    }
                    let rest = ReleaseEdges::after(node, index, end);
                    if SIZE == 1 {
                        super::destroy(edge);
                    } else {
                        Self::destroy(as_btree(edge));
                    }
                    core::mem::forget(rest);
                }
                Self::delete(node);
                core::mem::forget(tree_rest);
            }
            Self::delete(tree);
        }
    }

    // --- Copies -------------------------------------------------------------

    /// Raw copy of this node with `new_length`, copying all properties but
    /// without adding references to the edges.
    ///
    /// # Safety
    ///
    /// `this` must be a non-null pointer to a live, well-formed btree node;
    /// it is borrowed, not consumed. The result is a new, uniquely owned
    /// node whose `edges` are a bitwise copy of `this`'s (i.e. it does not
    /// yet own its own references on them — callers must `ref_rep` the
    /// edges they keep before the copy and `this` can be treated as
    /// independent).
    #[inline]
    unsafe fn copy_raw(this: *mut CordRepBtree, new_length: usize) -> *mut CordRepBtree {
        unsafe {
            let tree = Self::alloc(new_length, 0, 0, 0);
            // `tag`, `storage` (the height/begin/end triple) and `edges` are
            // plain data: copy them field by field. This is equivalent to
            // the previous single `copy_nonoverlapping` from `tag` onwards
            // but does not depend on there being no padding between fields.
            (*tree).rep.tag = (*this).rep.tag;
            (*tree).rep.storage = (*this).rep.storage;
            (*tree).edges = (*this).edges;
            tree
        }
    }

    /// Full copy of this node, adding a reference on all edges.
    ///
    /// # Safety
    ///
    /// `this` must be a non-null pointer to a live, well-formed btree node;
    /// it is borrowed, not consumed.
    #[inline]
    unsafe fn copy(this: *mut CordRepBtree) -> *mut CordRepBtree {
        unsafe {
            let tree = Self::copy_raw(this, this.length());
            for rep in this.edges() {
                ref_rep(rep);
            }
            tree
        }
    }

    /// Copy of the edges starting at `begin`, with `new_length`.
    ///
    /// # Safety
    ///
    /// `this` must be a non-null pointer to a live, well-formed btree node
    /// with `this.begin() <= begin <= this.end()`; it is borrowed, not
    /// consumed.
    #[inline]
    unsafe fn copy_to_end_from(
        this: *mut CordRepBtree,
        begin: usize,
        new_length: usize,
    ) -> *mut CordRepBtree {
        unsafe {
            debug_assert!(begin >= this.begin());
            debug_assert!(begin <= this.end());
            let tree = Self::copy_raw(this, new_length);
            tree.set_begin(begin);
            for edge in tree.edges() {
                ref_rep(edge);
            }
            tree
        }
    }

    /// Copy of the edges up to `end`, with `new_length`.
    ///
    /// # Safety
    ///
    /// `this` must be a non-null pointer to a live, well-formed btree node
    /// with `this.begin() <= end <= this.end()` (edges past `this.end()`
    /// are not live, so the copy must not ref them); it is borrowed, not
    /// consumed.
    #[inline]
    unsafe fn copy_begin_to(this: *mut CordRepBtree, end: usize, new_length: usize) -> *mut CordRepBtree {
        unsafe {
            debug_assert!(end <= this.end());
            debug_assert!(end >= this.begin());
            let tree = Self::copy_raw(this, new_length);
            tree.set_end(end);
            for edge in tree.edges() {
                ref_rep(edge);
            }
            tree
        }
    }

    /// Returns a tree containing edges `[begin, end)` with `new_length`,
    /// consuming `tree` (in place if privately owned).
    ///
    /// # Safety
    ///
    /// `tree` must be a non-null pointer to a live, well-formed btree node
    /// with `begin() < end <= tree.end()`; the caller donates its reference
    /// on `tree`, which is consumed by this call: reused in place, or
    /// released (via `released`) after being copied. The discarded edges'
    /// references are handed to `released` too, so this runs no destructor.
    unsafe fn consume_begin_to(
        tree: *mut CordRepBtree,
        end: usize,
        new_length: usize,
        released: &mut DeferredRelease,
    ) -> *mut CordRepBtree {
        unsafe {
            debug_assert!(end <= tree.end());
            if tree.as_rep().ref_is_one() {
                let old_end = tree.end();
                tree.set_end(end);
                tree.set_length(new_length);
                if end != old_end {
                    // The slots `[end, old_end)` keep their (discarded) edges.
                    released.push(Deferred::Edges { tree, begin: end, end: old_end, delete_node: false });
                }
                tree
            } else {
                let copy = Self::copy_begin_to(tree, end, new_length);
                released.push(Deferred::Rep(tree.as_rep()));
                copy
            }
        }
    }

    /// Extracts the front edge from `tree`, consuming `tree`.
    ///
    /// # Safety
    ///
    /// `tree` must be a non-null pointer to a live, well-formed, non-empty
    /// btree node; the caller donates its reference on `tree`, which is
    /// consumed by this call (released via `released`, so this runs no
    /// destructor). The returned edge carries its own, independent
    /// reference (either `tree`'s former reference to it, reused, or a
    /// freshly acquired one).
    unsafe fn extract_front(tree: *mut CordRepBtree, released: &mut DeferredRelease) -> *mut CordRep {
        unsafe {
            let front = tree.edge(tree.begin());
            if tree.as_rep().ref_is_one() {
                // `tree` is uniquely owned: its reference on `front` moves to
                // the caller, the others are released along with the node.
                let item =
                    Deferred::Edges { tree, begin: tree.begin() + 1, end: tree.end(), delete_node: true };
                released.push(item);
            } else {
                ref_rep(front);
                released.push(Deferred::Rep(tree.as_rep()));
            }
            front
        }
    }

    // --- Edge manipulation --------------------------------------------------

    /// Aligns existing edges to start at index 0.
    ///
    /// # Safety
    ///
    /// `this` must be a non-null pointer to a live, well-formed, uniquely
    /// owned btree node (edges are shifted in place).
    #[inline]
    unsafe fn align_begin(this: *mut CordRepBtree) {
        unsafe {
            let delta = this.begin();
            if delta != 0 {
                core::hint::cold_path();
                let new_end = this.end() - delta;
                this.set_begin(0);
                this.set_end(new_end);
                for i in 0..new_end {
                    // SAFETY: `i + delta` ranges over the *old* `[delta,
                    // old_end)` window (this loop's own `[0, new_end)` shifted
                    // by `delta`), which was `this`'s live `[begin(), end())`
                    // before the cursor update just above; now that `begin`/
                    // `end` have moved, that range sits above the *new*
                    // `end()`, so `edge`'s tighter `[begin(), end())` bound
                    // would wrongly reject it even though the slot is still
                    // live and in bounds (`< MAX_CAPACITY`).
                    this.set_edge_ptr(i, (*this).edges[i + delta]);
                }
            }
        }
    }

    /// Aligns existing edges to end at `capacity`.
    ///
    /// # Safety
    ///
    /// Same contract as [`align_begin`](Self::align_begin): `this` must be a
    /// non-null pointer to a live, well-formed, uniquely owned btree node.
    #[inline]
    unsafe fn align_end(this: *mut CordRepBtree) {
        unsafe {
            let delta = this.capacity() - this.end();
            if delta != 0 {
                let new_begin = this.begin() + delta;
                let new_end = this.end() + delta;
                this.set_begin(new_begin);
                this.set_end(new_end);
                let mut i = new_end;
                while i > new_begin {
                    i -= 1;
                    // SAFETY: `i - delta` ranges over the *old* `[old_begin,
                    // old_end)` window (this loop's `[new_begin, new_end)`
                    // shifted down by `delta`), which was `this`'s live
                    // `[begin(), end())` before the cursor update just above;
                    // now that `begin`/`end` have moved, that range sits below
                    // the *new* `begin()`, so `edge`'s tighter `[begin(),
                    // end())` bound would wrongly reject it even though the
                    // slot is still live and in bounds (`< MAX_CAPACITY`).
                    this.set_edge_ptr(i, (*this).edges[i - delta]);
                }
            }
        }
    }

    /// Adds `rep` at the back or front. Requires spare capacity.
    ///
    /// # Safety
    ///
    /// `this` must be a non-null pointer to a live, well-formed, uniquely
    /// owned btree node with `this.size() < MAX_CAPACITY`. `rep` must be a
    /// non-null pointer to a live rep; the caller donates its reference,
    /// which becomes one of `this`'s edges.
    #[inline]
    unsafe fn add<const IS_BACK: bool>(this: *mut CordRepBtree, rep: *mut CordRep) {
        unsafe {
            if IS_BACK {
                Self::align_begin(this);
                let idx = this.fetch_add_end(1);
                this.set_edge_ptr(idx, rep);
            } else {
                Self::align_end(this);
                let idx = this.sub_fetch_begin(1);
                this.set_edge_ptr(idx, rep);
            }
        }
    }

    /// Adds all edges of `src` at the back or front. Requires spare capacity.
    ///
    /// # Safety
    ///
    /// `this` must be a non-null pointer to a live, well-formed, uniquely
    /// owned btree node with `this.size() + src.size() <= MAX_CAPACITY`.
    /// `src` must be a non-null pointer to a live, well-formed btree node,
    /// borrowed (not consumed): the copied edge pointers become additional
    /// references shared with `src`, so the caller remains responsible for
    /// `src`'s own reference on each (typically by not separately unreffing
    /// them, e.g. when `src` itself is about to be `delete`d without
    /// unreffing its edges).
    #[inline]
    unsafe fn add_edges_from<const IS_BACK: bool>(this: *mut CordRepBtree, src: *mut CordRepBtree) {
        unsafe {
            let (sb, se) = (src.begin(), src.end());
            if IS_BACK {
                Self::align_begin(this);
                let mut new_end = this.end();
                for i in sb..se {
                    this.set_edge_ptr(new_end, src.edge(i));
                    new_end += 1;
                }
                this.set_end(new_end);
            } else {
                Self::align_end(this);
                let new_begin = this.begin() - (se - sb);
                this.set_begin(new_begin);
                for (dst, i) in (new_begin..).zip(sb..se) {
                    this.set_edge_ptr(dst, src.edge(i));
                }
            }
        }
    }

    /// Adds `edge` to `this` if possible: in place if `owned`, on a copy if
    /// shared, or as a new popped leg if at capacity.
    ///
    /// # Safety
    ///
    /// `this` must be a non-null pointer to a live, well-formed btree node;
    /// `owned` must accurately state whether `this` is privately owned
    /// (refcount one) and therefore safe to mutate in place. `add` (called
    /// on `to_op_result`'s output below) always runs on a uniquely owned
    /// node either way: `this` itself when `owned`, or the fresh copy
    /// `to_op_result` makes when it is not. `edge` must be a non-null
    /// pointer to a live rep; the caller donates its reference, which is
    /// incorporated into the result (as a new edge of `this` or of a fresh
    /// popped node).
    #[inline]
    unsafe fn add_edge<const IS_BACK: bool>(
        this: *mut CordRepBtree,
        owned: bool,
        edge: *mut CordRep,
        delta: usize,
    ) -> OpResult {
        unsafe {
            if this.size() >= MAX_CAPACITY {
                return OpResult { tree: Self::new_with(edge), action: Action::Popped };
            }
            let result = Self::to_op_result(this, owned);
            Self::add::<IS_BACK>(result.tree, edge);
            result.tree.add_length(delta);
            result
        }
    }

    /// Replaces the front or back edge with `edge`, in place if `owned` or on
    /// a copy otherwise. Adopts a reference on `edge`.
    ///
    /// # Safety
    ///
    /// `this` must be a non-null pointer to a live, well-formed, non-empty
    /// btree node; `owned` must accurately state whether `this` is privately
    /// owned (refcount one). `edge` must be a non-null pointer to a live
    /// rep; the caller donates its reference, which replaces the old front
    /// or back edge (whose reference is released via `unref`, in the
    /// `owned` case, or simply not copied into the new node otherwise).
    unsafe fn set_edge<const IS_BACK: bool>(
        this: *mut CordRepBtree,
        owned: bool,
        edge: *mut CordRep,
        delta: usize,
    ) -> OpResult {
        unsafe {
            let idx = this.index::<IS_BACK>();
            let result = if owned {
                // Install the new edge before releasing the old one, so the
                // node never holds a dangling edge, even if dropping the old
                // edge's owner panics.
                let old = this.edge(idx);
                this.set_edge_ptr(idx, edge);
                this.add_length(delta);
                unref(old);
                return OpResult { tree: this, action: Action::InPlace };
            } else {
                // Copy containing all unchanged edges: [begin, back) or
                // [begin + 1, end) depending on the edge type.
                let result = OpResult { tree: Self::copy_raw(this, this.length()), action: Action::Copied };
                let shift = usize::from(!IS_BACK);
                for r in this.edges_range(this.begin() + shift, this.back() + shift) {
                    ref_rep(r);
                }
                result
            };
            result.tree.set_edge_ptr(idx, edge);
            result.tree.add_length(delta);
            result
        }
    }

    /// Wraps `this` as an `OpResult` ready for in-place mutation: `InPlace`
    /// (reusing `this`) if `owned`, `Copied` (a fresh, uniquely owned copy)
    /// otherwise.
    ///
    /// # Safety
    ///
    /// `this` must be a non-null pointer to a live, well-formed btree node,
    /// borrowed (not consumed): the `InPlace` case reuses it directly, the
    /// `Copied` case leaves `this` untouched and returns an independent
    /// copy. `owned` must accurately state whether `this` is privately
    /// owned (refcount one).
    #[inline]
    unsafe fn to_op_result(this: *mut CordRepBtree, owned: bool) -> OpResult {
        unsafe {
            if owned {
                OpResult { tree: this, action: Action::InPlace }
            } else {
                OpResult { tree: Self::copy(this), action: Action::Copied }
            }
        }
    }

    // --- Append / prepend ---------------------------------------------------

    /// Adds `rep` as a new edge (not merged into existing data), at the back
    /// or front of `tree`.
    ///
    /// # Safety
    ///
    /// `tree` must be a non-null pointer to a live, well-formed btree node;
    /// the caller donates its reference on `tree`, consumed by this call.
    /// `rep` must be a non-null pointer to a live rep; the caller donates
    /// its reference, incorporated into the returned tree.
    unsafe fn add_cord_rep<const IS_BACK: bool>(
        tree: *mut CordRepBtree,
        rep: *mut CordRep,
    ) -> *mut CordRepBtree {
        unsafe {
            let depth = tree.height();
            let length = rep.length();
            let mut ops = StackOperations::<IS_BACK>::new();
            let leaf = ops.build_stack(tree, depth);
            let result = Self::add_edge::<IS_BACK>(leaf, ops.owned(depth), rep, length);
            ops.unwind::<false>(tree, depth, length, result)
        }
    }

    /// Allocates one flat sized for `data` (plus `extra` header bytes),
    /// copies up to its capacity from `data`'s consumed end into it (per
    /// `IS_BACK`, see [`consume_copy`]), and installs it as `this`'s edge
    /// `idx`. Returns the copied length and the remainder of `data`.
    ///
    /// The shared body of the four (per `new_leaf`/`add_data_to_leaf` ×
    /// `IS_BACK`) flat-fill loops; the cursor bookkeeping and loop-exit
    /// conditions, which differ between the four, stay in each caller.
    ///
    /// # Safety
    ///
    /// `this` must be a non-null pointer to a live, well-formed, uniquely
    /// owned btree node with `idx < this.capacity()`. `data` must be
    /// non-empty.
    #[inline]
    unsafe fn fill_one_flat<const IS_BACK: bool>(
        this: *mut CordRepBtree,
        idx: usize,
        data: &[u8],
        extra: usize,
    ) -> (usize, &[u8]) {
        unsafe {
            // Cap `extra` like `flat::create` does: `flat::new` clamps to
            // `MAX_FLAT_LENGTH` anyway, and a huge `extra` must not overflow.
            let f = flat::new(data.len() + extra.min(flat::MAX_FLAT_LENGTH));
            let n = data.len().min(flat::capacity(f));
            f.set_length(n);
            this.set_edge_ptr(idx, f);
            (n, consume_copy::<IS_BACK>(flat::data(f), data, n))
        }
    }

    /// Creates a new leaf containing as much of `data` as possible.
    ///
    /// # Safety
    ///
    /// None beyond `height <= MAX_HEIGHT` for the `new_node(0)` call this
    /// makes internally (always satisfied: a fresh leaf has height 0).
    unsafe fn new_leaf<const IS_BACK: bool>(mut data: &[u8], extra: usize) -> *mut CordRepBtree {
        unsafe {
            let leaf = Self::new_node(0);
            let mut length = 0;
            let cap = leaf.capacity();
            if IS_BACK {
                let mut end = 0;
                while !data.is_empty() && end != cap {
                    let n;
                    (n, data) = Self::fill_one_flat::<IS_BACK>(leaf, end, data, extra);
                    length += n;
                    end += 1;
                }
                leaf.set_length(length);
                leaf.set_end(end);
            } else {
                let mut begin = cap;
                leaf.set_end(cap);
                while !data.is_empty() && begin != 0 {
                    begin -= 1;
                    let n;
                    (n, data) = Self::fill_one_flat::<IS_BACK>(leaf, begin, data, extra);
                    length += n;
                }
                leaf.set_length(length);
                leaf.set_begin(begin);
            }
            leaf
        }
    }

    /// Adds data to this leaf until all data is consumed or the node is full.
    /// Returns the remaining data. Requires a non-full leaf and non-empty data.
    ///
    /// # Safety
    ///
    /// `this` must be a non-null pointer to a live, well-formed, uniquely
    /// owned leaf (height 0) btree node with `this.size() < this.capacity()`
    /// and `!data.is_empty()`.
    unsafe fn add_data_to_leaf<const IS_BACK: bool>(
        this: *mut CordRepBtree,
        mut data: &[u8],
        extra: usize,
    ) -> &[u8] {
        unsafe {
            debug_assert_ne!(data, []);
            debug_assert!(this.size() < this.capacity());
            if IS_BACK {
                Self::align_begin(this);
                let cap = this.capacity();
                loop {
                    let idx = this.fetch_add_end(1);
                    (_, data) = Self::fill_one_flat::<IS_BACK>(this, idx, data, extra);
                    if data.is_empty() || this.end() == cap {
                        break;
                    }
                }
            } else {
                Self::align_end(this);
                loop {
                    let idx = this.sub_fetch_begin(1);
                    (_, data) = Self::fill_one_flat::<IS_BACK>(this, idx, data, extra);
                    if data.is_empty() || this.begin() == 0 {
                        break;
                    }
                }
            }
            data
        }
    }

    /// Appends `data` (one flat's worth) to a tree whose last leaf `leaf` is full
    /// and shared, or ends in a shared flat, by merging the last flats of `leaf`
    /// into one first. Returns `None`, having done nothing, if they are not
    /// small enough or the sharing pattern suggests repeated branching.
    ///
    /// Appends that find a clone alive start a new flat each time, with a growth
    /// hint `extra` that [`add_data`](Self::add_data) reduced from `full_extra`;
    /// this is what keeps such flats from piling up. Clones may be kept and hold
    /// on to the old flats, so the merged flat may be additional memory. It must
    /// therefore fit in what the reduced hint saves on the flat for `data`: then
    /// this append allocates no more for flats than it would with `full_extra`.
    /// This does not count on earlier savings, which several clones of one tree
    /// could each spend again.
    ///
    /// This bounds only the append that merges. If the tree is appended to again,
    /// it may need the room after all that paid for the merge. The old flats may
    /// still be alive then, in another clone. So of several clones that each
    /// merge and go on, each may take up to one merged flat more.
    ///
    /// # Safety
    ///
    /// `ops` must hold the stack built for `tree` down to its last leaf `leaf`
    /// at `depth`; `tree` is consumed as by [`add_data`](Self::add_data) if the
    /// result is `Some`. The last edge of `leaf` must be a flat.
    #[inline(never)]
    unsafe fn merge_tail<const IS_BACK: bool>(
        ops: &mut StackOperations<IS_BACK>,
        tree: *mut CordRepBtree,
        depth: usize,
        leaf: *mut CordRepBtree,
        data: &[u8],
        extra: usize,
        full_extra: usize,
    ) -> Option<*mut CordRepBtree> {
        debug_assert!(extra <= full_extra);
        unsafe {
            if data.len() > flat::MAX_FLAT_LENGTH {
                return None;
            }
            // What `flat::new` allocates.
            let size_for = |length: usize| {
                let size = length.min(flat::MAX_FLAT_LENGTH) + flat::FLAT_OVERHEAD;
                flat::round_up_for_tag(size.max(flat::MIN_FLAT_SIZE))
            };
            let saved = size_for(data.len().saturating_add(full_extra)) - size_for(data.len() + extra);
            let end = leaf.end();
            let mut first = end;
            let mut length = 0;
            let mut sum = 0; // bytes in the edges from `index`
            for index in (leaf.begin()..end).rev() {
                let edge = leaf.edge(index);
                if edge.tag() < FLAT {
                    break;
                }
                sum += edge.length();
                if sum > flat::MAX_FLAT_LENGTH || size_for(sum) > saved {
                    break;
                }
                if end - index >= MIN_MERGED_FLATS {
                    first = index;
                    length = sum;
                }
            }
            if first == end {
                return None;
            }
            // A sibling that merged this suffix can still share everything
            // before it. Check both the preceding edge in this leaf and the
            // leaf's left sibling when available. A reused block or an old
            // shared prefix alone can otherwise look like another branch.
            let has_prefix = first > leaf.begin();
            let mut shared_prefix = has_prefix && !leaf.edge(first - 1).ref_is_one();
            if depth > 0 && (!has_prefix || shared_prefix) {
                // The append path follows the last child of this parent.
                let parent = ops.stack[depth - 1].as_ptr();
                if parent.size() > 1 {
                    shared_prefix = !parent.edge(parent.end() - 2).ref_is_one();
                }
            }
            // Successive snapshots often share the first flat too. These
            // counts only guide the decision to skip a merge.
            if shared_prefix && leaf.edge(first).ref_is_one() {
                return None;
            }
            let new = flat::new(length);
            let mut dst = flat::data(new);
            for index in first..end {
                let edge = leaf.edge(index);
                core::ptr::copy_nonoverlapping(flat::data(edge), dst, edge.length());
                dst = dst.add(edge.length());
            }
            new.set_length(length);
            // The length of the leaf does not change.
            let result = if ops.owned(depth) {
                let old = (*leaf).edges;
                leaf.set_edge_ptr(first, new);
                leaf.set_end(first + 1);
                for &edge in &old[first..end] {
                    unref(edge);
                }
                OpResult { tree: leaf, action: Action::InPlace }
            } else {
                let copy = Self::copy_raw(leaf, leaf.length());
                copy.set_edge_ptr(first, new);
                copy.set_end(first + 1);
                for index in copy.begin()..first {
                    ref_rep(copy.edge(index));
                }
                OpResult { tree: copy, action: Action::Copied }
            };
            // There is room after `first` now for the one flat that `data` needs.
            Self::fill_one_flat::<BACK>(result.tree, first + 1, data, extra);
            result.tree.set_end(first + 2);
            result.tree.add_length(data.len());
            Some(ops.unwind::<false>(tree, depth, data.len(), result))
        }
    }

    /// Appends `data` to a tree whose last flat is private, but shorter than a
    /// tenth of what precedes it: an append that found a clone alive created it
    /// without spare capacity. Returns `None`, having done nothing, if the flat
    /// is not that short after all.
    ///
    /// Replaces it with a flat of twice the length, but no longer than the tenth
    /// that it would have had from the start without the clone, and fills that.
    /// So it leaves no more room unused than that flat would.
    ///
    /// # Safety
    ///
    /// `ops` must hold the stack built for `tree` down to its last leaf `leaf`
    /// at `depth`, all of it privately owned, as is the last edge of `leaf`;
    /// `tree` is consumed as by [`add_data`](Self::add_data) if the result is
    /// `Some`.
    #[inline(never)]
    unsafe fn grow_tail<const IS_BACK: bool>(
        ops: &mut StackOperations<IS_BACK>,
        tree: *mut CordRepBtree,
        depth: usize,
        leaf: *mut CordRepBtree,
        data: &[u8],
        extra: usize,
    ) -> Option<*mut CordRepBtree> {
        unsafe {
            let last = leaf.edge_at::<BACK>();
            if last.tag() < FLAT {
                return None;
            }
            let length = last.length();
            let limit = ((tree.length() - length) / 10).min(flat::MAX_FLAT_LENGTH);
            if flat::capacity(last) >= limit {
                return None;
            }
            let total = (length + data.len()).min(limit);
            let new = flat::new((2 * length).clamp(total, limit));
            let added = data.len().min(flat::capacity(new) - length);
            let dst = flat::data(new);
            core::ptr::copy_nonoverlapping(flat::data(last), dst, length);
            core::ptr::copy_nonoverlapping(data.as_ptr(), dst.add(length), added);
            new.set_length(length + added);
            let result = Self::set_edge::<BACK>(leaf, true, new, added);
            let tree = ops.unwind::<false>(tree, depth, added, result);
            // What does not fit goes into new flats as usual.
            Some(if added == data.len() {
                tree
            } else {
                Self::add_data::<IS_BACK>(tree, &data[added..], extra)
            })
        }
    }

    /// Adds `data` to `tree`, appending/prepending into spare leaf capacity
    /// where possible and creating new leaves for the rest.
    ///
    /// # Safety
    ///
    /// `tree` must be a non-null pointer to a live, well-formed btree node;
    /// the caller donates its reference, consumed by this call and
    /// transferred to the returned tree.
    unsafe fn add_data<const IS_BACK: bool>(
        mut tree: *mut CordRepBtree,
        mut data: &[u8],
        extra: usize,
    ) -> *mut CordRepBtree {
        unsafe {
            if data.is_empty() {
                return tree;
            }
            let original_data_size = data.len();
            let mut depth = tree.height();
            let mut ops = StackOperations::<IS_BACK>::new();
            let leaf = ops.build_stack(tree, depth);

            let mut extra = extra;
            if IS_BACK {
                let last = leaf.edge_at::<BACK>();
                if !ops.owned(depth) || !last.ref_is_one() {
                    if last.tag() >= FLAT {
                        // While a clone shares the last flat, nobody can fill it up,
                        // and nobody will fill the new one either if the next append
                        // finds a clone again (GitHub issue #80). So give the new
                        // flat only as much room as the last one used; `grow_tail`
                        // makes up for it if more is needed.
                        let full_extra = extra;
                        extra = extra.min(last.length().saturating_sub(data.len()));
                        if leaf.size() == leaf.capacity()
                            && let Some(tree) =
                                Self::merge_tail(&mut ops, tree, depth, leaf, data, extra, full_extra)
                        {
                            return tree;
                        }
                    }
                } else if last.length() < tree.length().div_ceil(11)
                    && let Some(tree) = Self::grow_tail(&mut ops, tree, depth, leaf, data, extra)
                {
                    return tree;
                }
            }

            // If there is capacity in the last leaf, append as much as possible
            // into it.
            if leaf.size() < leaf.capacity() {
                let result = Self::to_op_result(leaf, ops.owned(depth));
                data = Self::add_data_to_leaf::<IS_BACK>(result.tree, data, extra);
                if data.is_empty() {
                    result.tree.add_length(original_data_size);
                    return ops.unwind::<false>(tree, depth, original_data_size, result);
                }
                // We added some data but not all. Propagate the added length to
                // the root and rebuild the stack with any copied nodes. From here
                // on the leg towards the leaf is privately owned.
                let delta = original_data_size - data.len();
                debug_assert!(delta > 0);
                result.tree.add_length(delta);
                tree = ops.propagate(tree, depth, delta, result);
                ops.share_depth = depth + 1;
            }

            // Put the remaining data into new leaf node(s) and merge each into the
            // first level towards the root that has capacity.
            loop {
                let result =
                    OpResult { tree: Self::new_leaf::<IS_BACK>(data, extra), action: Action::Popped };
                let added = result.tree.length();
                if added == data.len() {
                    return ops.unwind::<false>(tree, depth, added, result);
                }
                data = consume::<IS_BACK>(data, added);
                tree = ops.unwind::<false>(tree, depth, added, result);
                depth = tree.height();
                ops.build_owned_stack(tree, depth);
            }
        }
    }

    /// Merges `src` into `dst` before (`FRONT`) or after (`BACK`) it.
    /// Requires `dst.height >= src.height`.
    ///
    /// # Safety
    ///
    /// `dst` and `src` must be non-null pointers to live, well-formed btree
    /// nodes with `dst.height() >= src.height()`; the caller donates its
    /// references on both, consumed by this call and transferred to the
    /// returned tree.
    unsafe fn merge<const IS_BACK: bool>(
        dst: *mut CordRepBtree,
        src: *mut CordRepBtree,
    ) -> *mut CordRepBtree {
        unsafe {
            debug_assert!(dst.height() >= src.height());
            // Capture the source length as we may consume / destroy `src`.
            let length = src.length();
            // Merge `src` at its corresponding height in `dst`.
            let depth = dst.height() - src.height();
            let mut ops = StackOperations::<IS_BACK>::new();
            let merge_node = ops.build_stack(dst, depth);

            // If there is enough space in `merge_node` for all edges from `src`,
            // add them (copying the node if shared). Otherwise `unwind` /
            // `finalize` merge `src` into the first level with capacity, or create
            // a new top level node.
            let result = if merge_node.size() + src.size() <= MAX_CAPACITY {
                let result = Self::to_op_result(merge_node, ops.owned(depth));
                Self::add_edges_from::<IS_BACK>(result.tree, src);
                result.tree.add_length(src.length());
                if src.as_rep().ref_is_one() {
                    Self::delete(src);
                } else {
                    for edge in src.edges() {
                        ref_rep(edge);
                    }
                    unref(src.as_rep());
                }
                result
            } else {
                OpResult { tree: src, action: Action::Popped }
            };

            if depth != 0 {
                return ops.unwind::<false>(dst, depth, length, result);
            }
            StackOperations::<IS_BACK>::finalize(dst, result)
        }
    }

    /// Returns a tree containing `left` followed by `right`.
    ///
    /// # Safety
    ///
    /// `left` and `right` must be non-null pointers to live, well-formed
    /// btree nodes; the caller donates its references on both, consumed by
    /// this call.
    pub(crate) unsafe fn merge_trees(left: *mut CordRepBtree, right: *mut CordRepBtree) -> *mut CordRepBtree {
        unsafe {
            if left.height() >= right.height() {
                Self::merge::<BACK>(left, right)
            } else {
                Self::merge::<FRONT>(right, left)
            }
        }
    }

    /// Appends `rep` (a data edge or a btree) to `tree`.
    ///
    /// # Safety
    ///
    /// `tree` must be a non-null pointer to a live, well-formed btree node.
    /// `rep` must be a non-null pointer to a live rep that is either a data
    /// edge or a btree node. The caller donates its references on both,
    /// consumed by this call and transferred to the returned tree.
    #[inline]
    pub(crate) unsafe fn append(tree: *mut CordRepBtree, rep: *mut CordRep) -> *mut CordRepBtree {
        unsafe {
            if is_data_edge(rep) {
                return Self::add_cord_rep::<BACK>(tree, rep);
            }
            // Entry boundary: neither `tree` nor `rep` has been touched or
            // spliced into anything yet (that only starts inside
            // `merge_trees`), so unwinding here only leaks both donated
            // references — safe to leave unwinding.
            assert!(rep.is_btree(), "cord-rs: unexpected node type {} in CordRepBtree::append", rep.tag());
            Self::merge_trees(tree, rep.cast())
        }
    }

    /// Prepends `rep` (a data edge or a btree) to `tree`.
    ///
    /// # Safety
    ///
    /// Same contract as [`append`](Self::append).
    #[inline]
    pub(crate) unsafe fn prepend(tree: *mut CordRepBtree, rep: *mut CordRep) -> *mut CordRepBtree {
        unsafe {
            if is_data_edge(rep) {
                return Self::add_cord_rep::<FRONT>(tree, rep);
            }
            // Entry boundary: same as `append` above — safe to leave
            // unwinding.
            assert!(rep.is_btree(), "cord-rs: unexpected node type {} in CordRepBtree::prepend", rep.tag());
            Self::merge_trees(rep.cast(), tree)
        }
    }

    /// Appends `data` to `tree`. `extra` is a hint for additional capacity to
    /// allocate in any newly created flat. Data of any size is supported.
    ///
    /// # Safety
    ///
    /// `tree` must be a non-null pointer to a live, well-formed btree node;
    /// the caller donates its reference, consumed by this call and
    /// transferred to the returned tree.
    #[inline]
    pub(crate) unsafe fn append_data(
        tree: *mut CordRepBtree,
        data: &[u8],
        extra: usize,
    ) -> *mut CordRepBtree {
        unsafe { Self::add_data::<BACK>(tree, data, extra) }
    }

    /// Prepends `data` to `tree`. See [`append_data`](Self::append_data).
    ///
    /// # Safety
    ///
    /// Same contract as [`append_data`](Self::append_data).
    #[inline]
    pub(crate) unsafe fn prepend_data(
        tree: *mut CordRepBtree,
        data: &[u8],
        extra: usize,
    ) -> *mut CordRepBtree {
        unsafe { Self::add_data::<FRONT>(tree, data, extra) }
    }

    // --- Sub trees ----------------------------------------------------------

    /// Partial copy of the tree containing all data starting at `offset`.
    /// Requires `offset < length`. Does not consume `this`.
    ///
    /// # Safety
    ///
    /// `this` must be a non-null pointer to a live, well-formed btree node
    /// with `offset < this.length()`; it is borrowed, not consumed. The
    /// result's `edge` carries a fresh, independent reference (built from
    /// `ref_rep`/`copy_to_end_from`/`make_substring_from` along the path).
    unsafe fn copy_suffix(this: *mut CordRepBtree, mut offset: usize) -> CopyResult {
        unsafe {
            debug_assert!(offset < this.length());

            // As long as `offset` starts inside the last edge we can drop the
            // current depth: if it references the last data edge there is only a
            // single path from the root to that edge.
            let mut height = height_to_isize(this.height());
            let mut node = this;
            let mut len = node.length() - offset;
            let mut back = node.edge_at::<BACK>();
            while back.length() >= len {
                offset = back.length() - len;
                height -= 1;
                if height < 0 {
                    return CopyResult { edge: make_substring_from(ref_rep(back), offset), height };
                }
                node = as_btree(back);
                back = node.edge_at::<BACK>();
            }
            if offset == 0 {
                return CopyResult { edge: ref_rep(node.as_rep()), height };
            }

            // Offset does not point into the last edge, so we span at least two
            // edges. `index_beyond` gives the edge beyond the offset if the offset
            // is not a clean start of an edge.
            let mut pos = node.index_beyond(offset);
            let mut sub = Self::copy_to_end_from(node, pos.index, len);
            let result = CopyResult { edge: sub.as_rep(), height };

            // `pos.n` is non-zero if the offset is not an exact start of an edge:
            // it holds the trailing bytes of the preceding edge. Iteratively adjust
            // that edge until we have a perfect start.
            while pos.n != 0 {
                debug_assert!(pos.index >= 1);
                let begin = pos.index - 1;
                sub.set_begin(begin);
                let edge = node.edge(begin);

                len = pos.n;
                offset = edge.length() - len;

                height -= 1;
                if height < 0 {
                    sub.set_edge_ptr(begin, make_substring(ref_rep(edge), offset, len));
                    return result;
                }

                node = as_btree(edge);
                pos = node.index_beyond(offset);

                let nsub = Self::copy_to_end_from(node, pos.index, len);
                sub.set_edge_ptr(begin, nsub.as_rep());
                sub = nsub;
            }
            sub.set_begin(pos.index);
            result
        }
    }

    /// Partial copy of the tree containing the first `n` bytes. The result
    /// may be less high than the tree, or a single data edge (height -1) if
    /// `allow_folding`. Requires `0 < n <= length`. Does not consume `this`.
    ///
    /// # Safety
    ///
    /// `this` must be a non-null pointer to a live, well-formed btree node
    /// with `0 < n <= this.length()`; it is borrowed, not consumed. The
    /// result's `edge` carries a fresh, independent reference.
    unsafe fn copy_prefix(this: *mut CordRepBtree, mut n: usize, allow_folding: bool) -> CopyResult {
        unsafe {
            debug_assert!(n > 0);
            debug_assert!(n <= this.length());

            // As long as `n` does not exceed the length of the first edge we can
            // drop the current depth.
            let mut height = height_to_isize(this.height());
            let mut node = this;
            let mut front = node.edge_at::<FRONT>();
            if allow_folding {
                while front.length() >= n {
                    height -= 1;
                    if height < 0 {
                        return CopyResult { edge: make_substring(ref_rep(front), 0, n), height: -1 };
                    }
                    node = as_btree(front);
                    front = node.edge_at::<FRONT>();
                }
            }
            if node.length() == n {
                return CopyResult { edge: ref_rep(node.as_rep()), height };
            }

            // `n` spans at least two nodes: find the end point of the span.
            let mut pos = node.index_of(n);

            // Partial copy up to `pos.index` with a defined length of `n`; any
            // partial last edge is added below.
            let mut sub = Self::copy_begin_to(node, pos.index, n);
            let result = CopyResult { edge: sub.as_rep(), height };

            // `pos.n` is the offset inside the edge at `index_of(n)`. While it is
            // not zero we don't have a clean cut and need a partial copy of that
            // last edge.
            while pos.n != 0 {
                let mut end = pos.index;
                n = pos.n;

                let edge = node.edge(pos.index);
                height -= 1;
                if height < 0 {
                    sub.set_edge_ptr(end, make_substring(ref_rep(edge), 0, n));
                    end += 1;
                    sub.set_end(end);
                    Self::assert_valid(as_btree(result.edge), true);
                    return result;
                }

                node = as_btree(edge);
                pos = node.index_of(n);
                let nsub = Self::copy_begin_to(node, pos.index, n);
                sub.set_edge_ptr(end, nsub.as_rep());
                end += 1;
                sub.set_end(end);
                sub = nsub;
            }
            sub.set_end(pos.index);
            Self::assert_valid(as_btree(result.edge), true);
            result
        }
    }

    /// Returns a new tree containing `n` bytes starting at `offset`, sharing
    /// nodes and edges with this tree where possible. Requires
    /// `offset + n <= length`. Returns null if `n == 0`. Does not consume
    /// `this`.
    ///
    /// # Safety
    ///
    /// `this` must be a non-null pointer to a live, well-formed btree node
    /// with `n <= this.length()` and `offset <= this.length() - n`; it is
    /// borrowed, not consumed. The result carries a fresh, independent
    /// reference.
    pub(crate) unsafe fn sub_tree(this: *mut CordRepBtree, offset: usize, n: usize) -> *mut CordRep {
        unsafe {
            debug_assert!(n <= this.length());
            debug_assert!(offset <= this.length() - n);
            if n == 0 {
                core::hint::cold_path();
                return core::ptr::null_mut();
            }

            let mut node = this;
            let mut height = height_to_isize(node.height());
            let mut front = node.index_of(offset);
            let mut left = node.edge(front.index);
            while front.n + n <= left.length() {
                height -= 1;
                if height < 0 {
                    return make_substring(ref_rep(left), front.n, n);
                }
                node = as_btree(left);
                front = node.index_of(front.n);
                left = node.edge(front.index);
            }

            let back = node.index_before_from(front, n);
            let right = node.edge(back.index);
            debug_assert!(back.index > front.index);

            // Get partial suffix and prefix entries.
            let (mut prefix, mut suffix);
            if height > 0 {
                // Copy prefix and suffix of the boundary nodes.
                prefix = Self::copy_suffix(as_btree(left), front.n);
                suffix = Self::copy_prefix(as_btree(right), back.n, true);

                // If there is an edge between the prefix and suffix edges the tree
                // must remain at its previous (full) height. Otherwise the tree
                // must be as high as the highest of the (collapsed) prefix /
                // suffix edges.
                if front.index + 1 == back.index {
                    height = prefix.height.max(suffix.height) + 1;
                }

                // Raise prefix and suffix to the new tree height.
                for _ in (prefix.height + 1)..height {
                    prefix.edge = Self::new_with(prefix.edge).as_rep();
                }
                for _ in (suffix.height + 1)..height {
                    suffix.edge = Self::new_with(suffix.edge).as_rep();
                }
            } else {
                // Leaf node: simply take substrings for prefix and suffix.
                prefix = CopyResult { edge: make_substring_from(ref_rep(left), front.n), height: -1 };
                suffix = CopyResult { edge: make_substring(ref_rep(right), 0, back.n), height: -1 };
            }

            // Compose the resulting tree.
            let sub = Self::new_node(height_from_isize(height));
            let mut end = 0;
            sub.set_edge_ptr(end, prefix.edge);
            end += 1;
            for r in node.edges_range(front.index + 1, back.index) {
                sub.set_edge_ptr(end, ref_rep(r));
                end += 1;
            }
            sub.set_edge_ptr(end, suffix.edge);
            end += 1;
            sub.set_end(end);
            sub.set_length(n);
            Self::assert_valid(sub, true).as_rep()
        }
    }

    /// Removes `n` trailing bytes from `tree`, consuming it, and returns the
    /// resulting tree or data edge (in place where possible). Returns `tree`
    /// if `n == 0` and null if `n == length`.
    ///
    /// # Safety
    ///
    /// `tree` must be a non-null pointer to a live, well-formed btree node
    /// with `n <= tree.length()`; the caller donates its reference, consumed
    /// by this call and transferred to the returned rep (reused in place
    /// where possible).
    ///
    /// Runs no destructor: every reference the result no longer needs is
    /// handed to `released`, to be released once the caller has stored the
    /// result (dropping `released` earlier is sound, merely less useful).
    /// Until then, the result must not be mutated or released.
    pub(crate) unsafe fn remove_suffix(
        mut tree: *mut CordRepBtree,
        n: usize,
        released: &mut DeferredRelease,
    ) -> *mut CordRep {
        unsafe {
            debug_assert!(n <= tree.length());
            let len = tree.length();
            if n == 0 {
                core::hint::cold_path();
                return tree.as_rep();
            }
            if n >= len {
                core::hint::cold_path();
                released.push(Deferred::Rep(tree.as_rep()));
                return core::ptr::null_mut();
            }

            let mut length = len - n;
            let mut height = height_to_isize(tree.height());
            let mut is_mutable = tree.as_rep().ref_is_one();

            // Extract all top nodes which are reduced to size = 1.
            let mut pos = tree.index_of_length(length);
            while pos.index == tree.begin() {
                let edge = Self::extract_front(tree, released);
                is_mutable &= edge.ref_is_one();
                if height == 0 {
                    return resize_edge(edge, length, is_mutable);
                }
                height -= 1;
                tree = as_btree(edge);
                pos = tree.index_of_length(length);
            }

            // Traverse down the tree:
            // - Crop the top node to the last remaining edge, adjusting length.
            // - Set the length of down edges to the partial length in that edge.
            // - Repeat until the last edge is included in full.
            // - At the data edge level, resize and return the last data edge.
            tree = Self::consume_begin_to(tree, pos.index + 1, length, released);
            let top = tree;
            let mut edge = tree.edge(pos.index);
            length = pos.n;
            while length != edge.length() {
                // `consume_begin_to` guarantees `tree` is a privately owned copy.
                debug_assert!(tree.as_rep().ref_is_one());
                let edge_is_mutable = edge.ref_is_one();

                if height == 0 {
                    tree.set_edge_ptr(pos.index, resize_edge(edge, length, edge_is_mutable));
                    return Self::assert_valid(top, true).as_rep();
                }
                height -= 1;

                if !edge_is_mutable {
                    // We can't remove suffixes in place down this edge: replace it
                    // with a prefix copy instead.
                    tree.set_edge_ptr(pos.index, Self::copy_prefix(as_btree(edge), length, false).edge);
                    released.push(Deferred::Rep(edge));
                    return Self::assert_valid(top, true).as_rep();
                }

                // Move down one level, rinse, repeat.
                tree = as_btree(edge);
                pos = tree.index_of_length(length);
                tree = Self::consume_begin_to(as_btree(edge), pos.index + 1, length, released);
                edge = tree.edge(pos.index);
                length = pos.n;
            }

            Self::assert_valid(top, true).as_rep()
        }
    }

    // --- Queries ------------------------------------------------------------

    /// Returns the data if this tree holds a single data edge.
    ///
    /// # Safety
    ///
    /// `this` must be a non-null pointer to a live, well-formed btree node,
    /// borrowed for the returned slice's lifetime `'a` (the caller is
    /// responsible for `this` actually outliving `'a`, and for not mutating
    /// it in place while the slice is alive).
    #[inline]
    pub(crate) unsafe fn as_flat<'a>(this: *mut CordRepBtree) -> Option<&'a [u8]> {
        unsafe { if this.height() == 0 && this.size() == 1 { Some(this.data(this.begin())) } else { None } }
    }

    /// Returns the `n` bytes starting at `offset` if they are contained in a
    /// single data edge. Requires `offset + n <= length`.
    ///
    /// # Safety
    ///
    /// `this` must be a non-null pointer to a live, well-formed btree node
    /// with `n <= this.length()` and `offset <= this.length() - n`,
    /// borrowed for the returned slice's lifetime `'a` exactly as
    /// [`as_flat`](Self::as_flat).
    #[cfg_attr(not(test), expect(dead_code, reason = "internal test support"))]
    pub(crate) unsafe fn as_flat_range<'a>(
        this: *mut CordRepBtree,
        mut offset: usize,
        n: usize,
    ) -> Option<&'a [u8]> {
        unsafe {
            debug_assert!(n <= this.length());
            debug_assert!(offset <= this.length() - n);
            if n == 0 {
                return None;
            }
            let mut height = this.height();
            let mut node = this;
            loop {
                let front = node.index_of(offset);
                let edge = node.edge(front.index);
                if edge.length() < front.n + n {
                    return None;
                }
                if height == 0 {
                    return Some(&edge_data(edge)[front.n..front.n + n]);
                }
                height -= 1;
                offset = front.n;
                node = as_btree(edge);
            }
        }
    }

    /// Returns the byte at `offset`. Requires `offset < length`.
    ///
    /// # Safety
    ///
    /// `this` must be a non-null pointer to a live, well-formed btree node
    /// with `offset < this.length()`; it is borrowed.
    #[cfg_attr(not(test), expect(dead_code, reason = "internal test support"))]
    pub(crate) unsafe fn get_byte(this: *mut CordRepBtree, mut offset: usize) -> u8 {
        unsafe {
            debug_assert!(offset < this.length());
            let mut node = this;
            let mut height = node.height();
            loop {
                let front = node.index_of(offset);
                if height == 0 {
                    return node.data(front.index)[front.n];
                }
                height -= 1;
                offset = front.n;
                node = as_btree(node.edge(front.index));
            }
        }
    }

    /// Returns a pointer to and length of up to `size` bytes of spare capacity
    /// in the last flat of this tree, increasing the lengths of the flat and
    /// all nodes on the path by that amount, iff:
    /// - none of the nodes down to the flat are shared,
    /// - the last data edge is a non-shared flat with available capacity.
    ///
    /// The caller must immediately initialize the returned bytes. Requires
    /// `this.as_rep().ref_is_one()`.
    ///
    /// # Safety
    ///
    /// `this` must be a non-null pointer to a live, well-formed btree node
    /// with `this.as_rep().ref_is_one()`; it is borrowed, not consumed (any
    /// node whose length is grown remains owned by `this`'s tree). On
    /// success the caller must fill the returned region (already accounted
    /// for in the tree's length) before any other access to `this`.
    #[inline]
    pub(crate) unsafe fn get_append_buffer(this: *mut CordRepBtree, size: usize) -> Option<(*mut u8, usize)> {
        unsafe {
            debug_assert!(this.as_rep().ref_is_one());
            match this.height() {
                0 => Self::extend_tail::<0>(this, size),
                1 => Self::extend_tail::<1>(this, size),
                2 => Self::extend_tail::<2>(this, size),
                3 => Self::extend_tail::<3>(this, size),
                _ => Self::extend_tail::<MAX_DEPTH>(this, size),
            }
        }
    }

    /// [`get_append_buffer`](Self::get_append_buffer) for a tree of at most
    /// height `N`. Where the caller has compared the height with a small `N`,
    /// the compiler unrolls the walk and keeps the path in registers.
    ///
    /// # Safety
    ///
    /// Same as for `get_append_buffer`. Nothing depends on `N` for safety: for
    /// a higher tree the walk ends at an inner node, which is not a flat.
    #[inline]
    unsafe fn extend_tail<const N: usize>(this: *mut CordRepBtree, size: usize) -> Option<(*mut u8, usize)> {
        unsafe {
            let depth = this.height();
            debug_assert!(depth <= N);
            let mut node = this;
            let mut stack = [core::ptr::null_mut::<CordRepBtree>(); N];
            for slot in stack.iter_mut().take(depth) {
                node = as_btree(node.edge_at::<BACK>());
                if !node.as_rep().ref_is_one() {
                    return None;
                }
                *slot = node;
            }
            // Must be a privately owned, mutable flat with capacity.
            let edge = node.edge_at::<BACK>();
            if !edge.ref_is_one() || edge.tag() < FLAT {
                return None;
            }
            let avail = flat::capacity(edge) - edge.length();
            if avail == 0 {
                return None;
            }
            let delta = size.min(avail);
            let span = (flat::data(edge).add(edge.length()), delta);
            edge.set_length(edge.length() + delta);
            this.add_length(delta);
            for &n in stack.iter().take(depth) {
                n.add_length(delta);
            }
            Some(span)
        }
    }

    /// Extracts the right-most flat from `tree` iff the tree and all nodes
    /// down to it are unshared, it is an unshared flat, and it has at least
    /// `extra_capacity` bytes available. Returns `{tree: Some(tree),
    /// extracted: None}` otherwise. On success the flat is removed from the
    /// tree, which may collapse to a single data edge or to `None`.
    ///
    /// # Safety
    ///
    /// `tree` must be a non-null pointer to a live, well-formed btree node;
    /// the caller donates its reference, consumed by this call. On failure
    /// the result's `tree` field carries that same reference back unchanged
    /// (`extracted` is `None`); on success `extracted` carries a reference to
    /// the removed flat and `tree` carries a reference to whatever remains
    /// (`None`, if the whole tree was consumed).
    pub(crate) unsafe fn extract_append_buffer(
        mut tree: *mut CordRepBtree,
        extra_capacity: usize,
    ) -> ExtractResult {
        unsafe {
            let mut depth = 0;
            let mut stack = [core::ptr::null_mut::<CordRepBtree>(); MAX_DEPTH];
            let mut result = ExtractResult { tree: NonNull::new(tree.as_rep()), extracted: None };

            // Dive down the right side of the tree, making sure no edges are shared.
            while tree.height() > 0 {
                if !tree.as_rep().ref_is_one() {
                    return result;
                }
                stack[depth] = tree;
                depth += 1;
                tree = as_btree(tree.edge_at::<BACK>());
            }
            if !tree.as_rep().ref_is_one() {
                return result;
            }

            // Validate we ended on a non shared flat with enough capacity.
            let mut rep = tree.edge_at::<BACK>();
            if !(rep.is_flat() && rep.ref_is_one()) {
                return result;
            }
            let length = rep.length();
            let avail = flat::capacity(rep) - length;
            if extra_capacity > avail {
                return result;
            }
            result.extracted = NonNull::new(rep);

            // Cascading delete all nodes that become empty.
            while tree.size() == 1 {
                Self::delete(tree);
                if depth == 0 {
                    // We consumed the entire tree.
                    result.tree = None;
                    return result;
                }
                depth -= 1;
                tree = stack[depth];
            }

            // Remove the edge or cascaded up parent node and adjust lengths.
            tree.set_end(tree.end() - 1);
            tree.sub_length(length);
            while depth > 0 {
                depth -= 1;
                tree = stack[depth];
                tree.sub_length(length);
            }

            // Remove unnecessary top nodes with size = 1, possibly all the way
            // down to the leaf, in which case the remaining last edge is returned.
            // Only the right spine was checked for sharing above: after the
            // first iteration `tree` is the root's remaining *left* edge, which
            // may be shared with other cords. A shared node can't be deleted;
            // instead take our own reference on its sole edge and release ours
            // on the node (the edge reference first, so the node's last owner
            // can't free the edge in between).
            while tree.size() == 1 {
                let height = tree.height();
                rep = tree.edge_at::<BACK>();
                if tree.as_rep().ref_is_one() {
                    Self::delete(tree);
                } else {
                    ref_rep(rep);
                    unref(tree.as_rep());
                }
                if height == 0 {
                    result.tree = NonNull::new(rep);
                    return result;
                }
                tree = as_btree(rep);
            }

            result.tree = NonNull::new(tree.as_rep());
            result
        }
    }

    // --- Rebuild ------------------------------------------------------------

    /// Recursively re-inserts every data edge of `tree` into the (already
    /// partially built) rebalanced tree(s) in `stack`. `consume` requests
    /// that `tree`'s own reference be released once its edges are dealt
    /// with (`unref`d, or `delete`d in place if uniquely owned).
    ///
    /// # Safety
    ///
    /// `tree` must be a non-null pointer to a live, well-formed btree node;
    /// if `consume` the caller donates its reference, which is released by
    /// this call, otherwise `tree` is only borrowed. `stack` must be an
    /// in-progress rebuild stack as constructed by `rebuild`, indexed by
    /// height, with each populated entry a live, uniquely owned btree node
    /// (`None` means "level not yet created").
    unsafe fn rebuild_into(
        stack: &mut [Option<NonNull<CordRepBtree>>; MAX_DEPTH + 1],
        tree: *mut CordRepBtree,
        consume: bool,
    ) {
        unsafe {
            let owned = consume && tree.as_rep().ref_is_one();
            if tree.height() == 0 {
                for mut edge in tree.edges() {
                    if !owned {
                        edge = ref_rep(edge);
                    }
                    let mut height = 0;
                    let length = edge.length();
                    // `stack[0]` is populated by `rebuild` before the first
                    // call into `rebuild_into` and never cleared, so it is
                    // always `Some` here; this is not a hot path (rebuild only
                    // runs when a tree exceeds `MAX_HEIGHT`), so a checked
                    // `expect` is preferred over an unchecked unwrap.
                    let mut node = stack[0].expect("cord-rs: rebuild stack root missing").as_ptr();
                    let mut result = Self::add_edge::<BACK>(node, true, edge, length);
                    while result.action == Action::Popped {
                        // SAFETY: `result.tree` (an `OpResult::tree`) is always
                        // a freshly created, non-null node.
                        stack[height] = Some(NonNull::new_unchecked(result.tree));
                        height += 1;
                        debug_assert!(
                            height < MAX_DEPTH,
                            "cord-rs: CordRepBtree::rebuild exceeded max depth"
                        );
                        if height >= MAX_DEPTH {
                            // Never unwind out of tree surgery: `result.tree`
                            // was just spliced into `stack[height - 1]` and
                            // `tree`'s own edges are only partially drained
                            // into `stack` at this point, so an escaping
                            // panic (if caught) would expose a torn rebuild;
                            // needing more than `MAX_DEPTH` levels here is
                            // unrecoverable.
                            abort();
                        }
                        match stack[height] {
                            None => {
                                result.action = Action::InPlace;
                                // SAFETY: `new_pair` always returns a fresh,
                                // non-null node.
                                stack[height] =
                                    Some(NonNull::new_unchecked(Self::new_pair(node, result.tree)));
                            }
                            Some(next) => {
                                node = next.as_ptr();
                                result = Self::add_edge::<BACK>(node, true, result.tree.as_rep(), length);
                            }
                        }
                    }
                    height += 1;
                    while height < MAX_DEPTH {
                        let Some(n) = stack[height] else { break };
                        n.as_ptr().add_length(length);
                        height += 1;
                    }
                }
            } else {
                for rep in tree.edges() {
                    Self::rebuild_into(stack, as_btree(rep), owned);
                }
            }
            if consume {
                if owned {
                    Self::delete(tree);
                } else {
                    unref(tree.as_rep());
                }
            }
        }
    }

    /// Creates a fully balanced tree from all data edges of `tree`, consuming
    /// it. Invoked automatically when a tree exceeds the maximum height.
    ///
    /// # Safety
    ///
    /// `tree` must be a non-null pointer to a live, well-formed btree node;
    /// the caller donates its reference, consumed by this call and
    /// transferred to the returned tree.
    pub(crate) unsafe fn rebuild(tree: *mut CordRepBtree) -> *mut CordRepBtree {
        unsafe {
            let mut node = Self::new_node(0);
            let mut stack = [None::<NonNull<CordRepBtree>>; MAX_DEPTH + 1];
            // SAFETY: `node` is a fresh, non-null node from `new_node`.
            stack[0] = Some(NonNull::new_unchecked(node));
            Self::rebuild_into(&mut stack, tree, true);
            for parent in stack {
                match parent {
                    None => return node,
                    Some(p) => node = p.as_ptr(),
                }
            }
            unreachable!("cord-rs: rebuild stack not null terminated")
        }
    }

    // --- Diagnostics --------------------------------------------------------

    /// Checks that `tree` is valid and internally consistent. If `shallow`,
    /// only the node and the cumulative length / types / heights of its
    /// direct children are checked (unless exhaustive validation is enabled).
    ///
    /// # Safety
    ///
    /// This validates *structure* (lengths, heights, tags, edge ranges), not
    /// memory safety, so the memory it reads must already be sound:
    ///
    /// - `tree` must be non-null and point to a live `CordRepBtree` whose
    ///   header is dereferenceable.
    /// - If `begin() < end() <= capacity()` holds (the checks that guard the
    ///   edge loop), every edge slot in `begin()..end()` must be initialized,
    ///   and each non-null edge must point to a live rep whose layout
    ///   matches its tag (a `CordRepBtree` for the `BTREE` tag, and so on),
    ///   because the loop reads each edge's tag, length and, for btree
    ///   children, height.
    /// - When the check recurses (`!shallow`, or exhaustive validation
    ///   enabled), the same contract applies to every btree child in turn,
    ///   down to the leaves.
    pub(crate) unsafe fn check_valid(tree: *const CordRepBtree, shallow: bool) -> Result<(), String> {
        unsafe {
            macro_rules! check {
                ($cond:expr) => {
                    if !$cond {
                        return Err(format!("CordRepBtree::check_valid() FAILED: {}", stringify!($cond)));
                    }
                };
            }
            let tree = tree.cast_mut();
            check!(!tree.is_null());
            check!(tree.as_rep().is_btree());
            check!(tree.height() <= MAX_HEIGHT);
            check!(tree.begin() < tree.capacity());
            check!(tree.end() <= tree.capacity());
            // Non-empty: `back()`, `edge_at()` and `Navigator::init` rely on it.
            check!(tree.begin() < tree.end());
            let mut child_length = 0usize;
            for edge in tree.edges() {
                check!(!edge.is_null());
                if tree.height() > 0 {
                    check!(edge.is_btree());
                    check!(as_btree(edge).height() == tree.height() - 1);
                } else {
                    check!(is_data_edge(edge));
                }
                child_length += edge.length();
            }
            if child_length != tree.length() {
                return Err(format!(
                    "CordRepBtree::check_valid() FAILED: child_length != tree.length ({} vs {})",
                    child_length,
                    tree.length()
                ));
            }
            if (!shallow || is_exhaustive_validation_enabled()) && tree.height() > 0 {
                for edge in tree.edges() {
                    Self::check_valid(as_btree(edge), shallow)?;
                }
            }
            Ok(())
        }
    }

    /// Returns `true` if `tree` is valid. See [`check_valid`](Self::check_valid).
    ///
    /// # Safety
    ///
    /// Same contract as [`check_valid`](Self::check_valid).
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "bool-returning convenience wrapper around check_valid, exercised only by tests"
        )
    )]
    pub(crate) unsafe fn is_valid(tree: *const CordRepBtree, shallow: bool) -> bool {
        unsafe { Self::check_valid(tree, shallow).is_ok() }
    }

    /// Asserts (in debug builds) that `tree` is valid and returns it.
    ///
    /// # Safety
    ///
    /// Same contract as [`check_valid`](Self::check_valid); `tree` is
    /// borrowed and returned unchanged.
    #[inline]
    pub(crate) unsafe fn assert_valid(tree: *mut CordRepBtree, shallow: bool) -> *mut CordRepBtree {
        unsafe {
            if cfg!(debug_assertions)
                && let Err(msg) = Self::check_valid(tree, shallow)
            {
                let mut dump = String::new();
                let _ = Self::dump(
                    NonNull::new(tree.as_rep()),
                    "CordRepBtree validation failed:",
                    false,
                    &mut dump,
                );
                panic!("{msg}\n{dump}");
            }
            tree
        }
    }

    /// Dumps the structure of `rep` (a btree, substring, flat or external) to
    /// `out`, or "NULL" if `rep` is `None`. Intended for debugging and
    /// testing only.
    ///
    /// # Safety
    ///
    /// `rep`, if `Some`, must point to a live, well-formed rep tree; it is
    /// borrowed, not consumed.
    pub(crate) unsafe fn dump(
        rep: Option<NonNull<CordRep>>,
        label: &str,
        include_contents: bool,
        out: &mut dyn fmt::Write,
    ) -> fmt::Result {
        unsafe {
            writeln!(out, "===================================")?;
            if !label.is_empty() {
                writeln!(out, "{label}")?;
                writeln!(out, "-----------------------------------")?;
            }
            match rep {
                None => writeln!(out, "NULL"),
                Some(rep) => Self::dump_all(rep.as_ptr(), include_contents, out, 0),
            }
        }
    }

    /// `dump`'s recursive worker: `rep` here is always non-null (the null
    /// case is handled by `dump` itself before recursing).
    ///
    /// # Safety
    ///
    /// `rep` must be a non-null pointer to a live, well-formed rep tree; it
    /// is borrowed, not consumed.
    unsafe fn dump_all(
        rep: *const CordRep,
        include_contents: bool,
        out: &mut dyn fmt::Write,
        depth: usize,
    ) -> fmt::Result {
        unsafe {
            debug_assert!(depth <= MAX_DEPTH + 2);
            let rep = rep.cast_mut();
            let sharing =
                if rep.ref_is_one() { "Private".to_string() } else { format!("Shared({})", rep.ref_get()) };
            let maybe_dump_data = |out: &mut dyn fmt::Write, r: *mut CordRep| -> fmt::Result {
                if include_contents {
                    const MAX_DATA_LENGTH: usize = 60;
                    let data = edge_data(r);
                    let shown = &data[..data.len().min(MAX_DATA_LENGTH)];
                    write!(
                        out,
                        ", data = \"{}\"{}",
                        shown.escape_ascii(),
                        if data.len() > MAX_DATA_LENGTH { "..." } else { "" }
                    )?;
                }
                writeln!(out)
            };
            write!(out, "{:indent$}{sharing} ({rep:p}) ", "", indent = depth * 2)?;
            if rep.is_btree() {
                let node = as_btree(rep);
                let label =
                    if node.height() != 0 { format!("Node({})", node.height()) } else { "Leaf".to_string() };
                writeln!(
                    out,
                    "{label}, len = {}, begin = {}, end = {}",
                    node.length(),
                    node.begin(),
                    node.end()
                )?;
                for edge in node.edges() {
                    Self::dump_all(edge, include_contents, out, depth + 1)?;
                }
            } else if rep.tag() == SUBSTRING {
                let substring: *mut CordRepSubstring = rep.cast();
                write!(out, "Substring, len = {}, start = {}", rep.length(), (*substring).start)?;
                maybe_dump_data(out, rep)?;
                Self::dump_all((*substring).child, include_contents, out, depth + 1)?;
            } else if rep.tag() >= FLAT {
                write!(out, "Flat, len = {}, cap = {}", rep.length(), flat::capacity(rep))?;
                maybe_dump_data(out, rep)?;
            } else if rep.tag() == EXTERNAL {
                write!(out, "Extn, len = {}", rep.length())?;
                maybe_dump_data(out, rep)?;
            }
            Ok(())
        }
    }
}
