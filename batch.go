package freecache

import (
	"context"
	"errors"
	"sync/atomic"
)

// ErrBatchAborted is returned when a batch did not publish its generation.
// Nothing from the batch is visible afterwards: every segment touched by the
// commit was restored to the exact state it had before the commit started, so
// the cache still presents the complete previous generation. The caller may
// retry the same batch input; a new attempt starts from the restored state.
var ErrBatchAborted = errors.New("freecache: batch commit aborted")

const (
	batchPhasePrepared uint32 = iota + 1
	batchPhaseCommitting
	batchPhaseDone
	batchPhaseAborted
)

// BatchEntry is one key/value/TTL item of a batch write.
//
// ExpireSeconds follows Set semantics: a positive value sets the deadline to
// the commit clock plus ExpireSeconds, and <= 0 means the entry never expires
// (until evicted because the cache is full).
type BatchEntry struct {
	Key           []byte
	Value         []byte
	ExpireSeconds int
}

// BatchResult reports the outcome of a successful Batch.Commit or
// Cache.SetBatch call.
type BatchResult struct {
	// Total is the number of entries the batch carried.
	Total int
	// Inserted is the number of entries whose key had no index entry when the
	// commit started. Entries sharing a key within the batch are counted
	// against the pre-batch generation.
	Inserted int
	// Overwritten is the number of entries whose key already had an index entry
	// when the commit started (an expired but still indexed key counts as an
	// overwrite, exactly as Set does).
	Overwritten int
}

// segmentSnapshot is a point-in-time copy of every mutable part of a segment
// that a batch commit can touch. Restoring it is an exact rollback, including
// ring-buffer movement caused by evacuation, slot expansion, deleted headers
// and every counter. The caller holds the segment lock while taking and
// restoring the snapshot.
type segmentSnapshot struct {
	data          []byte
	begin         int64
	end           int64
	index         int
	slotLens      [256]int32
	slotCap       int32
	slotsData     []entryPtr
	vacuumLen     int64
	entryCount    int64
	totalCount    int64
	totalTime     int64
	totalEvacuate int64
	totalExpired  int64
	overwrites    int64
	touched       int64
	hitCount      int64
	missCount     int64
}

func snapshotSegment(seg *segment) segmentSnapshot {
	return segmentSnapshot{
		data:          append([]byte(nil), seg.rb.data...),
		begin:         seg.rb.begin,
		end:           seg.rb.end,
		index:         seg.rb.index,
		slotLens:      seg.slotLens,
		slotCap:       seg.slotCap,
		slotsData:     append([]entryPtr(nil), seg.slotsData...),
		vacuumLen:     seg.vacuumLen,
		entryCount:    atomic.LoadInt64(&seg.entryCount),
		totalCount:    atomic.LoadInt64(&seg.totalCount),
		totalTime:     atomic.LoadInt64(&seg.totalTime),
		totalEvacuate: atomic.LoadInt64(&seg.totalEvacuate),
		totalExpired:  atomic.LoadInt64(&seg.totalExpired),
		overwrites:    atomic.LoadInt64(&seg.overwrites),
		touched:       atomic.LoadInt64(&seg.touched),
		hitCount:      atomic.LoadInt64(&seg.hitCount),
		missCount:     atomic.LoadInt64(&seg.missCount),
	}
}

func (s segmentSnapshot) restore(seg *segment) {
	copy(seg.rb.data, s.data)
	seg.rb.begin = s.begin
	seg.rb.end = s.end
	seg.rb.index = s.index
	seg.slotLens = s.slotLens
	seg.slotCap = s.slotCap
	seg.slotsData = s.slotsData
	seg.vacuumLen = s.vacuumLen
	atomic.StoreInt64(&seg.entryCount, s.entryCount)
	atomic.StoreInt64(&seg.totalCount, s.totalCount)
	atomic.StoreInt64(&seg.totalTime, s.totalTime)
	atomic.StoreInt64(&seg.totalEvacuate, s.totalEvacuate)
	atomic.StoreInt64(&seg.totalExpired, s.totalExpired)
	atomic.StoreInt64(&seg.overwrites, s.overwrites)
	atomic.StoreInt64(&seg.touched, s.touched)
	atomic.StoreInt64(&seg.hitCount, s.hitCount)
	atomic.StoreInt64(&seg.missCount, s.missCount)
}

// Batch is a prepared, generation-committed set of entries.
//
// A Batch separates validation from commit:
//
//   - PrepareBatch validates every entry against the same key and entry-size
//     limits as Set and hashes the keys to their segments. It is read-only:
//     it writes nothing to the ring buffer, slot index or statistics.
//   - Commit acquires the locks of every affected segment in ascending segment
//     order, snapshots those segments, and then applies the entries in input
//     order through the same segment.set path used by Set. All locks stay held
//     until every entry is applied or the commit is rolled back. A single-key
//     lookup takes its segment lock, so it blocks for the whole commit and
//     afterwards observes either the complete previous generation or the
//     complete new one; it can never observe a prefix of the batch.
//   - If the context is canceled, the commit reaches a cancellation point
//     between entries, or an apply fails, Commit restores every snapshot
//     before releasing the locks and returns ErrBatchAborted. The cache is then
//     byte-for-byte the previous generation: no half-written values, no
//     half-removed or half-inserted index pointers, no leftover deleted
//     headers and no duplicated counters.
//   - Cancel aborts a prepared Batch without touching the cache. It is a no-op
//     after Commit has started or finished.
//
// A Batch is single-use and must not be committed from several goroutines.
// Retrying a failed write means calling Cache.SetBatch (or PrepareBatch and
// Commit again) with the same original entries slice; each attempt is an
// independent all-or-nothing generation.
type Batch struct {
	cache   *Cache
	entries []BatchEntry
	hashes  []uint64
	segIDs  []uint8 // sorted, unique segment ids touched by the batch

	phase uint32

	// failAfter, when positive, makes Commit abort after that many entries have
	// been applied in input order. It exists so the package's deterministic
	// lifecycle tests can exercise rollback at a fixed position; normal callers
	// leave it zero and use context cancellation instead.
	failAfter int
	// afterApply, when non-nil, runs after each applied entry with the
	// 1-based applied count. Tests use it to cancel the commit context at a
	// fixed position without timing dependence.
	afterApply func(applied int)

	snapshots []segmentSnapshot
	applied   int
}

// PrepareBatch validates entries and builds a Batch without modifying the
// cache. It returns ErrLargeKey or ErrLargeEntry using the same limits as Set
// when any entry is unacceptable; in that case no Batch is returned and the
// cache is untouched.
func (cache *Cache) PrepareBatch(entries []BatchEntry) (*Batch, error) {
	b := &Batch{
		cache:   cache,
		entries: entries,
		hashes:  make([]uint64, len(entries)),
		phase:   batchPhasePrepared,
	}
	if len(entries) == 0 {
		return b, nil
	}

	var touched [segmentCount]bool
	for i, entry := range entries {
		if len(entry.Key) > 65535 {
			return nil, ErrLargeKey
		}
		hashVal := hashFunc(entry.Key)
		b.hashes[i] = hashVal
		segID := int(hashVal & segmentAndOpVal)
		// segment.set applies this same guard against the target segment's
		// ring size, so validation rejects exactly the entries Set would.
		maxKeyValLen := len(cache.segments[segID].rb.data)/4 - ENTRY_HDR_SIZE
		if len(entry.Key)+len(entry.Value) > maxKeyValLen {
			return nil, ErrLargeEntry
		}
		touched[segID] = true
	}
	for segID := 0; segID < segmentCount; segID++ {
		if touched[segID] {
			b.segIDs = append(b.segIDs, uint8(segID))
		}
	}
	return b, nil
}

// Commit publishes the prepared entries as one generation.
//
// On success it returns the batch summary and nil. On cancellation or failure
// it rolls the entire commit back and returns ErrBatchAborted; the Batch is
// then terminal and cannot be committed again. The caller should retry with
// the original entries (see Cache.SetBatch).
func (b *Batch) Commit(ctx context.Context) (res BatchResult, err error) {
	res.Total = len(b.entries)
	if !atomic.CompareAndSwapUint32(&b.phase, batchPhasePrepared, batchPhaseCommitting) {
		return res, ErrBatchAborted
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if len(b.entries) == 0 {
		atomic.StoreUint32(&b.phase, batchPhaseDone)
		return res, nil
	}
	if ctx.Err() != nil {
		atomic.StoreUint32(&b.phase, batchPhaseAborted)
		return res, ErrBatchAborted
	}

	cache := b.cache

	// Lock every affected segment in ascending id order. Cache.Clear and every
	// other batch commit use the same global order, so the lock wait graph is
	// acyclic and two batches cannot deadlock while serializing generations.
	for _, segID := range b.segIDs {
		cache.locks[segID].Lock()
	}
	committed := false
	defer func() {
		if !committed {
			// Rollback while still holding all locks so no reader or writer can
			// observe the restored state mid-restore.
			for i := range b.snapshots {
				b.snapshots[i].restore(&cache.segments[b.segIDs[i]])
			}
			atomic.StoreUint32(&b.phase, batchPhaseAborted)
			if err == nil {
				err = ErrBatchAborted
			}
		} else {
			atomic.StoreUint32(&b.phase, batchPhaseDone)
		}
		for i := len(b.segIDs) - 1; i >= 0; i-- {
			cache.locks[b.segIDs[i]].Unlock()
		}
	}()

	// Capture the pre-commit generation of every affected segment before any
	// mutation. A failed commit restores these snapshots exactly.
	b.snapshots = make([]segmentSnapshot, len(b.segIDs))
	for i, segID := range b.segIDs {
		b.snapshots[i] = snapshotSegment(&cache.segments[segID])
	}

	// Classify entries against the pre-commit index using the same lookup
	// predicate segment.set uses (hash and key length/bytes; expiration is not
	// considered, matching Set's overwrite path). This is read-only.
	for i, entry := range b.entries {
		hashVal := b.hashes[i]
		seg := &cache.segments[hashVal&segmentAndOpVal]
		slotID := uint8(hashVal >> 8)
		hash16 := uint16(hashVal >> 16)
		slot := seg.getSlot(slotID)
		if _, match := seg.lookup(slot, hash16, entry.Key); match {
			res.Overwritten++
		} else {
			res.Inserted++
		}
	}

	// Apply in the original input order through the standard Set path. All
	// segment locks are already held, so no concurrent writer can interleave
	// between entries of this generation.
	for i := range b.entries {
		if ctx.Err() != nil {
			return res, ErrBatchAborted
		}
		entry := b.entries[i]
		hashVal := b.hashes[i]
		seg := &cache.segments[hashVal&segmentAndOpVal]
		if err = seg.set(entry.Key, entry.Value, hashVal, entry.ExpireSeconds); err != nil {
			// Validation already rejected every invalid entry, so this is a
			// safety net; the deferred rollback restores the old generation.
			return res, err
		}
		b.applied++
		if b.afterApply != nil {
			b.afterApply(b.applied)
		}
		if b.failAfter > 0 && b.applied == b.failAfter {
			return res, ErrBatchAborted
		}
	}

	committed = true
	return res, nil
}

// Cancel aborts a prepared Batch without touching the cache. It reports
// whether this call transitioned the Batch from prepared to aborted.
func (b *Batch) Cancel() bool {
	return atomic.CompareAndSwapUint32(&b.phase, batchPhasePrepared, batchPhaseAborted)
}

// SetBatch writes all entries as one atomic, generation-committed batch.
//
// It is the retryable convenience form of PrepareBatch followed by
// Batch.Commit. A successful call makes every entry visible together with the
// exact values, overwrite behavior and expiration that individual Set calls
// would produce for the same input. If the call fails (invalid input, canceled
// context or an internal abort), the cache retains the complete previous
// generation; calling SetBatch again with the same entries slice is safe and
// never accumulates partial writes, tombstones or statistics.
func (cache *Cache) SetBatch(ctx context.Context, entries []BatchEntry) (BatchResult, error) {
	batch, err := cache.PrepareBatch(entries)
	if err != nil {
		return BatchResult{Total: len(entries)}, err
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if ctx.Err() != nil {
		batch.Cancel()
		return BatchResult{Total: len(entries)}, ErrBatchAborted
	}
	return batch.Commit(ctx)
}
