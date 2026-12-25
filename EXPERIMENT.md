# Exclusive append page

Build with `--features experimental` and import `cord_rs::experimental::PageCord`. This branch adds an opt-in wrapper. Existing Cord operations and the default build stay unchanged.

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

Only the producer may initialize fresh bytes in a page. Readers get a fixed end offset, and a reader that starts writing creates an independent branch. A shared root plus a small append on the producer opens a 4,032-byte page. The first write on a plain clone uses Cord's normal growth policy. Closing the page copies its visible bytes into a CordBuffer. Sharing a reference to the entire page inside the resulting tree would retain the previous prefix after slicing.

With std enabled, a page caches one sealed fork point for siblings with the same visible length. Other offsets seal independently. A page can therefore retain an extra flat until the last handle goes away. In no_std every fork seals independently.

On x86-64 the wrapper occupies 24 bytes, including the enum tag. It supports both iteration directions, slice appends and prepends, attaching an existing Cord, and conversion to Cord. Operations such as slicing currently require conversion. Passing the snapshot directly to a chunk consumer avoids that copy. Prepending closes the page. There is no symmetric writable front page.

Use `cargo test --features experimental --test cord experimental_` for the isolation, rollover, mixed-operation and concurrent-reader tests. The concurrency argument rests on one append capability and a monotone initialized prefix, independent of the Arc count. Any new operation that can duplicate the writer, lower its end or expose capacity to readers would invalidate it.
