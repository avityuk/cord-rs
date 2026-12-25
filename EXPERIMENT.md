# Exclusive append page

Build with `--features experimental` and import `cord_rs::experimental::PageCord`. This branch adds an opt-in wrapper. The public Cord API and default growth policy are unchanged. With this feature enabled, ordinary Cord and PageCord both specialize the rightmost tree walk for heights 0 through 3. Larger trees still use the general traversal.

```rust
use cord_rs::{Cord, experimental::PageCord};
let mut producer = PageCord::from(Cord::copy_from_slice(&[1; 8192]));
let base = producer.clone();
producer.append(b"hello");
let version = producer.clone();
producer.append(b" world");
assert_eq!(base.len(), 8192);
assert_eq!(version.chunks().next_back(), Some(b"hello".as_slice()));
assert_eq!(producer.len(), 8192 + 11);
```

Only the producer may initialize fresh bytes in a page. Readers get a fixed end offset, and a reader that starts writing creates an independent branch.
The first edit to a plain clone uses ordinary Cord growth. An append to a shared root can open a 4,032-byte page when the base exceeds 511 bytes and the write fits four times in a page. The producer waits for the sixth consecutive qualifying shared append unless the nominal growth hint (one tenth of the current length) is already at least eight times the write. The size rule helps infrequent snapshots. Waiting avoids opening a page for several short edits before a fan-out. Both are heuristics. A single small write to a large shared base can still allocate a whole page.

An open page takes any write that fits. On overflow the writer starts a new page for writes up to 1,008 bytes and otherwise resumes ordinary Cord growth. Closing the page copies its visible bytes into a CordBuffer. Sharing a reference to the entire page inside the resulting tree would retain the previous prefix after slicing.

With std enabled, a page caches one sealed fork point for siblings with the same visible length. Other offsets seal independently. A page can therefore retain an extra flat until the last handle goes away. In no_std every fork seals independently.

The wrapper occupies the same 16 bytes as Cord. A private union distinguishes plain Cord tags from active and frozen page views using the first byte. Odd tree tags can record a first edit or a short run of shared appends. A hint never grants permission to extend a page. Conversion clears the hint.

It supports both iteration directions, slice appends and prepends, attaching an existing Cord, and conversion to Cord. Operations such as slicing currently require conversion. Passing the snapshot directly to a chunk consumer avoids that copy. Prepending closes the page. There is no symmetric writable front page.

Use `cargo test --features experimental --test cord experimental_` for the isolation, rollover, mixed-operation and concurrent-reader tests. The concurrency argument rests on one append capability and a monotone initialized prefix, independent of the Arc count. Any new operation that can duplicate the writer, lower its end or expose capacity to readers would invalidate it.
