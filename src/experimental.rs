//! A single-writer page with immutable snapshot bounds. Opt-in experiment.
use crate::{Cord, CordBuffer};
use alloc::sync::Arc;
use core::{cell::UnsafeCell, mem::MaybeUninit};

// Fit the Arc counters, base handle and bytes in one 4 KiB allocation on 64-bit.
const CAP: usize = 4032;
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

struct View {
    page: Arc<Page>,
    end: usize,
}

impl View {
    fn bytes(&self) -> &[u8] {
        // SAFETY: this bound was published only after initialization. The
        // writer can only touch the disjoint suffix, never this slice.
        unsafe { core::slice::from_raw_parts(self.page.bytes.get().cast::<u8>(), self.end) }
    }

    fn fork(&self) -> Cord {
        #[cfg(feature = "std")]
        {
            let sealed = self.page.fork.get_or_init(|| self.seal());
            if sealed.len() == self.page.base.len() + self.end {
                return sealed.clone();
            }
        }
        self.seal()
    }

    fn seal(&self) -> Cord {
        let mut cord = self.page.base.clone();
        // Copy this bounded page once. Keeping a reference to Page in the
        // tree would also pin its entire historical prefix.
        let mut buffer = CordBuffer::with_capacity(self.end);
        buffer.put_slice(self.bytes());
        cord.append(buffer);
        cord
    }
}

enum Root {
    Plain { cord: Cord, fork: bool },
    Active(View),
    Frozen(View),
}

/// A Cord with one extensible page. Only the original producer may extend it.
pub struct PageCord(Root);

impl Clone for PageCord {
    #[inline]
    fn clone(&self) -> Self {
        Self(match &self.0 {
            Root::Plain { cord, .. } => Root::Plain { cord: cord.clone(), fork: true },
            Root::Active(v) | Root::Frozen(v) => Root::Frozen(View { page: v.page.clone(), end: v.end }),
        })
    }
}

impl From<Cord> for PageCord {
    fn from(cord: Cord) -> Self {
        Self(Root::Plain { cord, fork: false })
    }
}

impl PageCord {
    fn parts(&self) -> (&Cord, &[u8]) {
        match &self.0 {
            Root::Plain { cord, .. } => (cord, &[]),
            Root::Active(v) | Root::Frozen(v) => (&v.page.base, v.bytes()),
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
        match self.0 {
            Root::Plain { cord, .. } => cord,
            Root::Active(v) | Root::Frozen(v) => v.seal(),
        }
    }

    #[inline]
    fn plain(&mut self) -> &mut Cord {
        if let Root::Frozen(v) = &self.0 {
            *self = Self::from(v.fork());
        } else if let Root::Active(v) = &self.0 {
            *self = Self::from(v.seal());
        }
        let Root::Plain { cord, fork } = &mut self.0 else { unreachable!() };
        *fork = false;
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
        if let Root::Plain { cord, fork } = &mut self.0 {
            if *fork
                || data.len() > crate::rep::MAX_BYTES_TO_COPY
                || cord.tree_ref().is_none_or(crate::rep::RepRef::ref_is_one)
            {
                *fork = false;
                cord.append(data);
                return;
            }
        } else if let Root::Active(v) = &mut self.0 {
            if data.len() <= CAP - v.end {
                Self::extend(v, data);
                return;
            }
        } else {
            self.plain().append(data);
            return;
        }
        if data.len() > crate::rep::MAX_BYTES_TO_COPY {
            self.plain().append(data);
            return;
        }
        assert!(self.len().checked_add(data.len()).is_some(), "Cord length overflow");
        let base = core::mem::take(self.plain());
        let page = Arc::new(Page {
            base,
            #[cfg(feature = "std")]
            fork: std::sync::OnceLock::new(),
            bytes: UnsafeCell::new([MaybeUninit::uninit(); CAP]),
        });
        let mut v = View { page, end: 0 };
        Self::extend(&mut v, data);
        self.0 = Root::Active(v);
    }

    // Called only for a fresh page or the unique Active handle.
    #[inline]
    fn extend(v: &mut View, data: &[u8]) {
        assert!(data.len() <= CAP - v.end);
        assert!(v.page.base.len().checked_add(v.end + data.len()).is_some());
        // SAFETY: the Active handle owns the unused suffix exclusively. All
        // previously returned slices end at or before v.end. Using a raw
        // pointer avoids forming a mutable reference to any published byte.
        unsafe {
            core::ptr::copy_nonoverlapping(
                data.as_ptr(),
                v.page.bytes.get().cast::<u8>().add(v.end),
                data.len(),
            );
        }
        v.end += data.len();
    }
}
