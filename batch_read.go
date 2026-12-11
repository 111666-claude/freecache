package freecache

import (
	"context"
	"errors"
	"fmt"
	"io"
	"sync/atomic"
)

// ErrBatchDone is returned by BatchReader.Next once every position of the
// key sequence has been consumed.
var ErrBatchDone = errors.New("freecache: batch reader sequence is exhausted")

// ErrBatchBufferTooSmall is returned by a strict BatchReader when the
// reusable buffer has insufficient remaining capacity for the value at the
// current position. No bytes are copied and the position is not consumed, so
// the call is safe to retry after replacing or enlarging the buffer.
var ErrBatchBufferTooSmall = errors.New("freecache: batch reader buffer capacity is too small")

// BatchReader reads a fixed key sequence in request order, one position per
// Next call. Every position goes through the same lookup path as
// Cache.GetWithExpiration: an expiry-checked lookup, access-time refresh and
// the same hit/miss/expired accounting, and the returned ExpireAt is the
// entry header's expiration timestamp (0 means the key never expires).
//
// # Buffer reuse and result lifetime
//
// NewBatchReader receives a caller-owned byte buffer used as a packed arena.
// Each value is copied into a fresh, non-overlapping region of that arena and
// the returned slice names exactly that region. Later Next calls advance the
// arena offset instead of rewriting offset zero, so every result already
// returned stays byte-for-byte valid while the sequence is drained, across a
// context cancellation and across resumption on the same reader. This is the
// safety property that the per-key GetWithExpirationAndBuf loop lacks: there
// every returned slice aliases the same buffer and is overwritten by the next
// read.
//
// When the arena has no room for a value, the default reader allocates a
// private slice for that value, applying the same capacity rule as
// GetWithExpirationAndBuf (capacity sufficient -> copy into the buffer,
// otherwise allocate). NewBatchReaderStrict instead reports
// ErrBatchBufferTooSmall without copying or advancing; use
// ReplaceBuffer with a larger buffer and call Next again to retry the same
// position.
//
// A BatchReader is not safe for concurrent use by multiple goroutines. The
// underlying Cache remains safe for concurrent use; independent readers may
// be used concurrently.
type BatchReader struct {
	cache  *Cache
	keys   [][]byte
	arena  []byte // caller-owned buffer resliced to its full capacity; packed from offset 0
	used   int    // number of arena bytes committed by successful reads
	pos    int    // index of the next key to read
	strict bool   // reject values that do not fit instead of allocating
}

// NewBatchReader returns a reader over keys starting at position zero. buf
// is the reusable arena; its length is ignored and its full capacity is
// used. A nil or zero-capacity buf makes every successful result a freshly
// allocated slice.
func (cache *Cache) NewBatchReader(keys [][]byte, buf []byte) *BatchReader {
	return newBatchReader(cache, keys, buf, 0, false)
}

// NewBatchReaderStrict returns a reader that fails with
// ErrBatchBufferTooSmall instead of allocating when a value does not fit in
// the remaining arena capacity. The failed position is retained for retry.
func (cache *Cache) NewBatchReaderStrict(keys [][]byte, buf []byte) *BatchReader {
	return newBatchReader(cache, keys, buf, 0, true)
}

// NewBatchReaderFrom returns a reader that resumes the sequence at keys[from].
// from is clamped to [0, len(keys)], so from >= len(keys) yields an exhausted
// reader. A checkpoint obtained from BatchReader.Position after a cancellation
// or a failed step is a valid resume point. The arena starts empty; results
// previously returned by another reader keep their own backing arrays.
func (cache *Cache) NewBatchReaderFrom(keys [][]byte, buf []byte, from int) *BatchReader {
	if from < 0 {
		from = 0
	}
	if from > len(keys) {
		from = len(keys)
	}
	return newBatchReader(cache, keys, buf, from, false)
}

func newBatchReader(cache *Cache, keys [][]byte, buf []byte, from int, strict bool) *BatchReader {
	r := &BatchReader{
		cache:  cache,
		keys:   keys,
		pos:    from,
		strict: strict,
	}
	r.setArena(buf)
	return r
}

func (r *BatchReader) setArena(buf []byte) {
	if cap(buf) > 0 {
		// Use the whole capacity even when the caller passed a length-zero
		// buffer (the common make([]byte, 0, n) idiom).
		r.arena = buf[:cap(buf)]
	} else {
		r.arena = nil
	}
	r.used = 0
}

// Len returns the total number of positions in the key sequence.
func (r *BatchReader) Len() int {
	return len(r.keys)
}

// Position returns the index of the next key to be read, i.e. the number of
// positions already consumed. A missing or expired position is consumed like
// a single-key Get; a canceled call or a strict buffer-capacity failure does
// not advance it, so Position is the deterministic retry/resume token.
func (r *BatchReader) Position() int {
	return r.pos
}

// Committed returns the packed prefix of the arena containing every value
// successfully copied so far, in read order. Its length is the deterministic
// sum of committed value lengths and does not change after a miss, an expired
// read, a cancellation or a rejected capacity step.
func (r *BatchReader) Committed() []byte {
	if r.used == 0 {
		return nil
	}
	return r.arena[:r.used]
}

// ReplaceBuffer swaps in a new arena for retries and resets the arena offset
// while keeping the current Position. Slices already returned by Next keep
// referencing their original backing arrays and remain valid.
func (r *BatchReader) ReplaceBuffer(buf []byte) {
	r.setArena(buf)
}

// Next reads the key at Position and advances Position by one on every
// completed cache lookup, including misses and expired entries, matching
// Cache.Get semantics.
//
// On success it returns the value (an arena region when it fit, otherwise a
// private allocation) and the entry's ExpireAt with a nil error. A missing or
// expired key returns nil, 0 and ErrNotFound exactly like GetWithExpiration.
// If ctx is already canceled, or becomes canceled before the step starts,
// Next returns the context error without touching the cache, the arena or the
// position. In strict mode a value that does not fit the remaining arena
// returns ErrBatchBufferTooSmall with the position unchanged. Once the
// sequence is exhausted Next returns ErrBatchDone.
func (r *BatchReader) Next(ctx context.Context) (value []byte, expireAt uint32, err error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err = ctx.Err(); err != nil {
		return nil, 0, err
	}
	if r.pos >= len(r.keys) {
		return nil, 0, ErrBatchDone
	}

	idx := r.pos
	key := r.keys[idx]
	hashVal := hashFunc(key)
	segID := hashVal & segmentAndOpVal
	seg := &r.cache.segments[segID]

	r.cache.locks[segID].Lock()
	// locate applies the identical lookup, expiry deletion and access-time
	// bookkeeping as segment.get; the segment lock is held for the whole step.
	hdr, ptrOffset, locErr := seg.locate(key, hashVal, false)
	if locErr != nil {
		r.cache.locks[segID].Unlock()
		// A miss or an expired entry consumes the position, as one Get would.
		r.pos = idx + 1
		return nil, 0, locErr
	}

	valLen := int(hdr.valLen)
	arenaFits := r.used+valLen <= cap(r.arena)
	if r.strict && !arenaFits {
		r.cache.locks[segID].Unlock()
		// Local, retryable capacity failure: no copy and no hit accounting.
		// Position and arena offset are left untouched.
		return nil, hdr.expireAt, ErrBatchBufferTooSmall
	}

	if arenaFits {
		value = r.arena[r.used : r.used+valLen]
	} else {
		// Same fallback as segment.get when the supplied buffer is shorter
		// than the value: hand the caller a private, stable slice.
		value = make([]byte, valLen)
	}

	valOffset := ptrOffset + ENTRY_HDR_SIZE + int64(hdr.keyLen)
	n, readErr := seg.rb.ReadAt(value, valOffset)
	if readErr != nil || n != valLen {
		r.cache.locks[segID].Unlock()
		if readErr == nil {
			readErr = io.ErrUnexpectedEOF
		}
		// Do not commit the partial region or advance the position; a retry
		// overwrites the same arena slot.
		return nil, hdr.expireAt, fmt.Errorf("freecache: batch read position %d key %q: %w", idx, key, readErr)
	}

	// Count a hit exactly as segment.get does after a successful copy.
	atomic.AddInt64(&seg.hitCount, 1)
	r.cache.locks[segID].Unlock()

	if arenaFits {
		r.used += valLen
	}
	r.pos = idx + 1
	return value, hdr.expireAt, nil
}
