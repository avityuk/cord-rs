//! A single-writer page with immutable snapshot bounds. Opt-in experiment.
use crate::{Cord, CordBuffer};
use alloc::sync::Arc;
use core::{
    cell::UnsafeCell,
    mem::{ManuallyDrop, MaybeUninit},
};

// Fit the Arc counters, base handle and bytes in one 4 KiB allocation on 64-bit.
const CAP: usize = 4032;
// An empty page should accommodate at least four writes of this size.
const MAX_WRITE: usize = CAP / 4;
// A freshly cloned tree gets ordinary Cord growth on its first edit.
// Hints 2..=6 encode one through five consecutive shared appends.
const FORK: u8 = 1;
const OPEN_ON: u8 = 6;
const _: () = assert!(CAP <= u16::MAX as usize);

struct Page {
    base: Cord,
    // Cache one fork point. Its Cord owns a copy of the suffix, so there
    // is no back reference to this page. Other end positions seal normally.
    #[cfg(feature = "std")]
    fork: std::sync::OnceLock<Cord>,
    bytes: UnsafeCell<[MaybeUninit<u8>; CAP]>,
}

// SAFETY: a page is private to this module. Only the original Active handle
// may write, strictly above all published bounds. Every other handle carries
// a frozen bound. Neither slicing nor cloning can manufacture a writer.
unsafe impl Sync for Page {}

#[repr(C)]
struct View {
    tag: u8,
    end: u16,
    page: Arc<Page>,
}

impl View {
    fn bytes(&self) -> &[u8] {
        // SAFETY: this bound was published only after initialization. The
        // writer can only touch the disjoint suffix, never this slice.
        unsafe { core::slice::from_raw_parts(self.page.bytes.get().cast::<u8>(), usize::from(self.end)) }
    }

    fn fork(&self) -> Cord {
        #[cfg(feature = "std")]
        {
            let sealed = self.page.fork.get_or_init(|| self.seal());
            if sealed.len() == self.page.base.len() + usize::from(self.end) {
                return sealed.clone();
            }
        }
        self.seal()
    }

    fn seal(&self) -> Cord {
        let mut cord = self.page.base.clone();
        // Copy this bounded page once. Keeping a reference to Page in the
        // tree would also pin its entire historical prefix.
        let mut buffer = CordBuffer::with_capacity(usize::from(self.end));
        buffer.put_slice(self.bytes());
        cord.append(buffer);
        cord
    }
}

// Cord is transparent over InlineData. Byte zero is always initialized
// and lies in 0..=30. Both page tags must stay outside that range.
const ACTIVE: u8 = 32;
const FROZEN: u8 = 33;

#[repr(C)]
union Root {
    tag: u8,
    plain: ManuallyDrop<Cord>,
    view: ManuallyDrop<View>,
}

/// A Cord with one extensible page. Only the original producer may extend it.
pub struct PageCord(Root);

const _: () = assert!(size_of::<PageCord>() == size_of::<Cord>());
const _: () = assert!(crate::rep::MAX_INLINE * 2 < ACTIVE as usize);

impl Root {
    #[inline]
    fn tag(&self) -> u8 {
        // SAFETY: both representations initialize the first byte.
        unsafe { self.tag }
    }

    #[inline]
    fn view(&self) -> Option<&View> {
        if self.tag() < ACTIVE {
            return None;
        }
        // SAFETY: only a View has a page tag.
        Some(unsafe { &self.view })
    }

    #[inline]
    fn plain_mut(&mut self) -> &mut Cord {
        assert!(self.tag() < ACTIVE);
        // SAFETY: the tag identifies a live plain Cord.
        unsafe { &mut self.plain }
    }
}

impl Drop for PageCord {
    #[inline]
    fn drop(&mut self) {
        // SAFETY: drop just the active field, once. into_cord suppresses
        // this drop when moving out the plain handle.
        unsafe {
            if self.0.tag() < ACTIVE {
                ManuallyDrop::drop(&mut self.0.plain);
            } else {
                ManuallyDrop::drop(&mut self.0.view);
            }
        }
    }
}

impl Clone for PageCord {
    #[inline]
    fn clone(&self) -> Self {
        if let Some(v) = self.0.view() {
            #[cfg(feature = "std")]
            if let Some(c) = v.page.fork.get()
                && c.len() == v.page.base.len() + usize::from(v.end)
            {
                let mut fork = c.clone();
                fork.data.set_page_hint(FORK);
                return Self::from(fork);
            }
            Self::with_view(View { tag: FROZEN, end: v.end, page: v.page.clone() })
        } else {
            // SAFETY: view() ruled out either page tag.
            let c: &Cord = unsafe { &self.0.plain };
            let mut fork = c.clone();
            fork.data.set_page_hint(FORK);
            Self::from(fork)
        }
    }
}

impl From<Cord> for PageCord {
    #[inline]
    fn from(cord: Cord) -> Self {
        Self(Root { plain: ManuallyDrop::new(cord) })
    }
}

impl PageCord {
    fn with_view(v: View) -> Self {
        assert!(matches!(v.tag, ACTIVE | FROZEN));
        Self(Root { view: ManuallyDrop::new(v) })
    }

    fn parts(&self) -> (&Cord, &[u8]) {
        if let Some(v) = self.0.view() {
            (&v.page.base, v.bytes())
        } else {
            // SAFETY: view() ruled out both page tags.
            (unsafe { &self.0.plain }, &[])
        }
    }

    /// Iterate the prefix and the initialized part of this version's page.
    #[must_use = "chunks are only visited when the iterator is consumed"]
    pub fn chunks(&self) -> impl DoubleEndedIterator<Item = &[u8]> {
        let (base, tail) = self.parts();
        base.chunks().chain((!tail.is_empty()).then_some(tail))
    }

    /// Number of visible bytes.
    #[must_use]
    pub fn len(&self) -> usize {
        let (base, tail) = self.parts();
        base.len() + tail.len()
    }

    /// Whether there are no visible bytes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Return a regular Cord. The open page is copied if present.
    #[must_use]
    pub fn into_cord(self) -> Cord {
        if let Some(v) = self.0.view() {
            return v.seal();
        }
        let mut this = ManuallyDrop::new(self);
        // SAFETY: the tag identifies the plain arm and this is never used again.
        let mut cord = unsafe { ManuallyDrop::take(&mut this.0.plain) };
        cord.data.take_page_hint();
        cord
    }

    #[inline]
    fn plain(&mut self) -> &mut Cord {
        if let Some(v) = self.0.view() {
            *self = Self::from(if v.tag == FROZEN { v.fork() } else { v.seal() });
        }
        let cord = self.0.plain_mut();
        cord.data.take_page_hint();
        cord
    }

    /// Add a header, sealing a pending page first.
    #[inline]
    pub fn prepend(&mut self, bytes: &[u8]) {
        if !bytes.is_empty() {
            self.plain().prepend(bytes);
        }
    }

    /// Attach a shared block, sealing any current page first.
    pub fn append_block(&mut self, block: Cord) {
        if !block.is_empty() {
            self.plain().append(block);
        }
    }

    /// Append a slice. A clone's first edit uses ordinary Cord growth.
    ///
    /// # Panics
    /// Panics if the resulting length exceeds `usize::MAX`.
    #[inline]
    pub fn append(&mut self, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        match self.0.tag() {
            ACTIVE => {
                // SAFETY: only the original writer carries ACTIVE.
                let v = unsafe { &mut self.0.view };
                if data.len() <= CAP - usize::from(v.end) {
                    Self::extend(v, data);
                } else if data.len() <= MAX_WRITE {
                    self.open(data);
                } else {
                    self.plain().append_slice(data);
                }
            }
            FROZEN => self.plain().append_slice(data),
            _ => {
                let cord = self.0.plain_mut();
                let hint = cord.data.take_page_hint();
                if hint == FORK {
                    cord.append_slice(data);
                } else if !cord.append_or_defer::<MAX_WRITE>(data) {
                    // Leave brief bursts on ordinary growth unless the tenth-
                    // of-length hint would reserve at least 8x the write.
                    // After a leaf's worth of shared writes, use a page even
                    // for modest growth. Hints never establish ownership.
                    if hint < OPEN_ON && data.len() > cord.len() / 10 / 8 {
                        cord.append_slice(data);
                        cord.data.set_page_hint((hint + 1).max(2));
                    } else {
                        self.open(data);
                    }
                }
            }
        }
    }

    #[inline(never)]
    fn open(&mut self, data: &[u8]) {
        assert!(self.len().checked_add(data.len()).is_some(), "Cord length overflow");
        let base = core::mem::take(self.plain());
        let page = Arc::new(Page {
            base,
            #[cfg(feature = "std")]
            fork: std::sync::OnceLock::new(),
            bytes: UnsafeCell::new([MaybeUninit::uninit(); CAP]),
        });
        let mut v = View { tag: ACTIVE, page, end: 0 };
        Self::extend(&mut v, data);
        *self = Self::with_view(v);
    }

    // The two callers pass either a fresh page or the original producer.
    // Never wrap or reset the bound while any other view may exist.
    #[inline]
    fn extend(v: &mut View, data: &[u8]) {
        assert_eq!(v.tag, ACTIVE);
        assert!(data.len() <= CAP - usize::from(v.end));
        assert!(v.page.base.len().checked_add(usize::from(v.end) + data.len()).is_some());
        // SAFETY: the Active handle owns the unused suffix exclusively. All
        // previously returned slices end at or before v.end. Using a raw
        // pointer avoids forming a mutable reference to any published byte.
        unsafe {
            core::ptr::copy_nonoverlapping(
                data.as_ptr(),
                v.page.bytes.get().cast::<u8>().add(usize::from(v.end)),
                data.len(),
            );
        }
        v.end += u16::try_from(data.len()).unwrap();
    }
}
