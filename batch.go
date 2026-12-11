package freecache

import (
	"context"
	"errors"
	"sync/atomic"
)

// ErrBatchAborted is returned when a batch TTL publish did not commit. Nothing
// in the batch was applied, so the cache still holds the complete old
// generation and callers may retry from the checkpoint.
var ErrBatchAborted = errors.New("batch aborted")

const (
	batchPhasePrepared uint32 = iota + 1
	batchPhaseCommitting
	batchPhaseDone
	batchPhaseAborted
)

// BatchTTLResult reports the outcome of a batch TTL publish.
//
// Checkpoint is a deterministic resume position in the input key slice: it is
// Total after a successful publish and Start after an aborted one. Retrying
// with Start=Checkpoint therefore never re-applies keys that were already
// published and works the same after a process restart.
//
// Keys with no live entry when the batch was prepared are not errors; they
// are counted in Missing and left untouched. A key that cannot be published
// at all (longer than 65535 bytes) aborts the batch.
type BatchTTLResult struct {
	// Total is the number of keys considered by this call.
	Total int
	// Start is the first key index this call considered.
	Start int
	// Touched is the number of entries whose expiration was extended.
	Touched int
	// Missing is the number of keys with no live entry.
	Missing int
	// Checkpoint is the confirmed input position for a resumed call.
	Checkpoint int
}

// PublishBatchTTL atomically extends the expiration of keys[start:] to
// expireSeconds (<= 0 means no expiry, matching Touch).
//
// Every key of the call is published as one generation: all affected segment
// locks are held while the batch is applied, and the writes plus any rollback
// happen inside that single critical section. A single-key lookup (Get, TTL,
// Peek, ...) on an affected segment therefore waits for the whole batch and
// then sees its key either at the old expiration or at the new one. Once
// PublishBatchTTL returns, the cache presents exactly one generation: the
// complete new one on success, or the complete old one after an abort or a
// canceled context. Multi-segment readers (Iterator, MultiGet) lock one
// segment at a time and so are not a snapshot across segments, just as they
// are not during ordinary concurrent Sets.
//
// If the batch cannot be published (a key is invalid, a prepared key was
// deleted, overwritten or expired concurrently, or ctx was canceled before
// the commit point) it returns ErrBatchAborted having written nothing. The
// Checkpoint then equals start; callers can retry from there, and the write
// itself only reaches the cache during the single commit critical section.
//
// Missing keys do not fail the batch. Callers processing very large key sets
// may slice them and pass Start=result.Checkpoint to resume.
func (cache *Cache) PublishBatchTTL(ctx context.Context, keys [][]byte, expireSeconds, start int) (BatchTTLResult, error) {
	if start < 0 {
		start = 0
	}
	if start > len(keys) {
		start = len(keys)
	}
	res := BatchTTLResult{Total: len(keys) - start, Start: start, Checkpoint: start}
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return res, ErrBatchAborted
	}
	batch, err := cache.PrepareBatch(keys[start:], expireSeconds)
	if err != nil {
		return res, err
	}
	if err := ctx.Err(); err != nil {
		batch.Cancel()
		return res, ErrBatchAborted
	}
	out, err := batch.Commit()
	if err != nil {
		return res, err
	}
	res.Touched = out.Touched
	res.Missing = out.Missing
	res.Checkpoint = len(keys)
	return res, nil
}

// Batch is a prepared, cancelable extension of many keys' TTLs.
//
// A Batch separates preparation from commit:
//
//   - PrepareBatch validates the keys and records each live entry's current
//     expiration. It is read-only: no TTL, counter or access time changes,
//     and it can run concurrently with readers.
//   - Commit re-validates every recorded entry and applies every extension
//     while holding the locks of all affected segments. All writes and any
//     rollback happen inside one critical section, so a single-key lookup
//     blocks for the whole batch and then observes its key at either the old
//     or the new expiration, never in between.
//   - If any prepared key was deleted, overwritten or expired by the time
//     Commit runs, Commit aborts with ErrBatchAborted and restores every
//     header it already changed before releasing the locks, leaving the
//     complete old generation in place.
//   - Cancel aborts a prepared batch without touching the cache. It is a
//     no-op after Commit.
//
// A Batch is single-use and must not be committed from several goroutines.
type Batch struct {
	cache         *Cache
	keys          [][]byte
	expireSeconds int
	phase         uint32

	// Key indices grouped by segment id (ascending), so Commit acquires each
	// segment lock once and applies its keys in input order.
	segIDs []uint8
	starts []int32
	order  []int32
	items  []batchItem

	// failAfter, when > 0, aborts the commit after that many entries have been
	// applied. Only tests set it, to exercise rollback of a partially applied
	// batch; normal callers leave it zero.
	failAfter int

	// appliedEnd is the number of grouped item positions processed by the
	// apply phase. Positions below it are either touched or were missing.
	appliedEnd int32
}

type batchItem struct {
	slotId   uint8
	hash16   uint16
	exists   bool
	touched  bool
	expireAt uint32 // expiration observed by prepare, restored on rollback
	access   uint32 // access time before the batch, restored on rollback
	offset   int64  // header offset, valid once touched
}

// PrepareBatch validates keys for a batch TTL publish. expireSeconds follows
// Touch semantics: <= 0 means no expiry.
//
// Preparation is read-only and safe to run concurrently with readers. It
// returns ErrLargeKey without producing a Batch.
func (cache *Cache) PrepareBatch(keys [][]byte, expireSeconds int) (*Batch, error) {
	b := &Batch{
		cache:         cache,
		keys:          keys,
		expireSeconds: expireSeconds,
		phase:         batchPhasePrepared,
	}
	if len(keys) == 0 {
		return b, nil
	}

	// Validate and bucket key indices by segment in one pass. Only four bytes
	// per key are allocated for the grouping; nothing is copied.
	var groupLens [segmentCount]int32
	hashes := make([]uint64, len(keys))
	for i, key := range keys {
		if len(key) > 65535 {
			return nil, ErrLargeKey
		}
		hashVal := hashFunc(key)
		hashes[i] = hashVal
		groupLens[hashVal&segmentAndOpVal]++
	}

	b.segIDs = make([]uint8, 0, segmentCount)
	b.starts = make([]int32, 1, segmentCount+1)
	var segGroup [segmentCount]int32
	for segID := 0; segID < segmentCount; segID++ {
		segGroup[segID] = -1
		if groupLens[segID] == 0 {
			continue
		}
		segGroup[segID] = int32(len(b.segIDs))
		b.segIDs = append(b.segIDs, uint8(segID))
		b.starts = append(b.starts, b.starts[len(b.starts)-1]+groupLens[segID])
	}
	b.order = make([]int32, len(keys))
	b.items = make([]batchItem, len(keys))
	pos := make([]int32, len(b.segIDs))
	copy(pos, b.starts[:len(b.segIDs)])
	for i, hashVal := range hashes {
		g := segGroup[hashVal&segmentAndOpVal]
		p := pos[g]
		pos[g]++
		b.order[p] = int32(i)
		b.items[p] = batchItem{
			slotId: uint8(hashVal >> 8),
			hash16: uint16(hashVal >> 16),
		}
	}

	// Record the state of every live entry. Each segment is locked
	// separately, so preparation cannot deadlock with a concurrent writer.
	now := cache.batchNow()
	for g := range b.segIDs {
		segID := int(b.segIDs[g])
		seg := &cache.segments[segID]
		cache.locks[segID].Lock()
		for i := int(b.starts[g]); i < int(b.starts[g+1]); i++ {
			item := &b.items[i]
			key := keys[b.order[i]]
			if expireAt, found := seg.peekHeader(key, item.slotId, item.hash16); found && !isExpired(expireAt, now) {
				item.exists = true
				item.expireAt = expireAt
			}
		}
		cache.locks[segID].Unlock()
	}
	return b, nil
}

// Commit applies the prepared batch. See Batch for the atomicity contract.
func (b *Batch) Commit() (BatchTTLResult, error) {
	res := BatchTTLResult{Total: len(b.keys)}
	if !atomic.CompareAndSwapUint32(&b.phase, batchPhasePrepared, batchPhaseCommitting) {
		return res, ErrBatchAborted
	}
	if len(b.keys) == 0 {
		atomic.StoreUint32(&b.phase, batchPhaseDone)
		return res, nil
	}
	cache := b.cache
	now := cache.batchNow()
	expireAt := expireAtFrom(now, b.expireSeconds)

	for _, segID := range b.segIDs {
		cache.locks[segID].Lock()
	}
	// A panic while applying must not leak the locks or leave a partially
	// applied generation behind, so rollback and unlock are deferred too.
	committed := false
	defer func() {
		if committed {
			return
		}
		b.rollback(b.appliedEnd)
		for i := len(b.segIDs) - 1; i >= 0; i-- {
			cache.locks[b.segIDs[i]].Unlock()
		}
		atomic.StoreUint32(&b.phase, batchPhaseAborted)
	}()
	abort := func() (BatchTTLResult, error) {
		return res, ErrBatchAborted
	}

	// Phase 1: re-validate the prepared generation while no writer can run.
	// Any change means the batch no longer describes a single generation.
	for g := range b.segIDs {
		seg := &cache.segments[b.segIDs[g]]
		for i := int(b.starts[g]); i < int(b.starts[g+1]); i++ {
			item := &b.items[i]
			key := b.keys[b.order[i]]
			cur, found := seg.peekHeader(key, item.slotId, item.hash16)
			if !item.exists {
				if found && !isExpired(cur, now) {
					return abort()
				}
				continue
			}
			if !found || isExpired(cur, now) || cur != item.expireAt {
				return abort()
			}
		}
	}

	// Phase 2: apply. Locks are still held, so this cannot fail for a key
	// that passed validation; the check is kept as a safety net.
	for g := range b.segIDs {
		seg := &cache.segments[b.segIDs[g]]
		for i := int(b.starts[g]); i < int(b.starts[g+1]); i++ {
			item := &b.items[i]
			if !item.exists {
				res.Missing++
				continue
			}
			undo, err := seg.touchBatch(b.keys[b.order[i]], item.slotId, item.hash16, expireAt, now)
			if err != nil {
				return abort()
			}
			item.touched = true
			item.offset = undo.offset
			item.access = undo.accessTime
			res.Touched++
			b.appliedEnd = int32(i) + 1
			if b.failAfter > 0 && res.Touched == b.failAfter {
				return abort()
			}
		}
	}

	for i := len(b.segIDs) - 1; i >= 0; i-- {
		cache.locks[b.segIDs[i]].Unlock()
	}
	atomic.StoreUint32(&b.phase, batchPhaseDone)
	committed = true
	res.Checkpoint = len(b.keys)
	return res, nil
}

// rollback restores every header changed by Commit. The caller holds all
// affected segment locks and has not run any other mutation since Commit
// started applying, so replaying in reverse order is exact.
func (b *Batch) rollback(appliedEnd int32) {
	// Items were applied in ascending position order, so replaying positions
	// in descending order restores each header exactly.
	for g := len(b.segIDs) - 1; g >= 0; g-- {
		seg := &b.cache.segments[b.segIDs[g]]
		hi := b.starts[g+1]
		if appliedEnd < hi {
			hi = appliedEnd
		}
		for i := hi - 1; i >= b.starts[g]; i-- {
			item := &b.items[i]
			if item.touched {
				seg.restoreTouch(item.offset, item.expireAt, item.access)
			}
		}
	}
}

// Cancel aborts a prepared batch without touching the cache. It reports
// whether this call canceled the batch.
func (b *Batch) Cancel() bool {
	return atomic.CompareAndSwapUint32(&b.phase, batchPhasePrepared, batchPhaseAborted)
}

// batchNow returns the clock shared by every key of a batch. All segments of
// a cache normally use the same Timer instance.
func (cache *Cache) batchNow() uint32 {
	return cache.segments[0].timer.Now()
}
