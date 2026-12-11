package freecache

import (
	"bytes"
	"context"
	"fmt"
	"math/rand"
	"reflect"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// batchSetTimer is a controllable clock so batch TTLs can be compared against
// an independent key table exactly, without crossing a second boundary.
type batchSetTimer struct {
	now uint32
}

func (t *batchSetTimer) Now() uint32 { return t.now }

func batchSetKey(i int) []byte {
	return []byte(fmt.Sprintf("bs-key-%08d", i))
}

// kvState is the observed (found, value, expireAt) tuple of one key.
type kvState struct {
	found    bool
	value    []byte
	expireAt uint32
}

// snapshotKeysErr reads every watched key while holding all 256 segment locks.
// That is the same lock set a batch commit holds for its whole apply, so the
// returned table is a linearizable generation snapshot: it can only equal a
// complete committed generation, never a prefix.
func snapshotKeysErr(c *Cache, keys [][]byte) (map[string]kvState, error) {
	for i := 0; i < segmentCount; i++ {
		c.locks[i].Lock()
	}
	defer func() {
		for i := segmentCount - 1; i >= 0; i-- {
			c.locks[i].Unlock()
		}
	}()
	out := make(map[string]kvState, len(keys))
	for _, key := range keys {
		hashVal := hashFunc(key)
		seg := &c.segments[hashVal&segmentAndOpVal]
		value, expireAt, err := seg.get(key, nil, hashVal, true) // peek: no stats/access update
		k := string(key)
		if err == nil {
			out[k] = kvState{found: true, value: append([]byte(nil), value...), expireAt: expireAt}
		} else if err == ErrNotFound {
			out[k] = kvState{}
		} else {
			return nil, fmt.Errorf("snapshot Get %q: %w", key, err)
		}
	}
	return out, nil
}

func snapshotKeys(t *testing.T, c *Cache, keys [][]byte) map[string]kvState {
	t.Helper()
	tab, err := snapshotKeysErr(c, keys)
	if err != nil {
		t.Fatal(err)
	}
	return tab
}

func newStateTable(keys [][]byte) map[string]kvState {
	tab := make(map[string]kvState, len(keys))
	for _, key := range keys {
		tab[string(key)] = kvState{}
	}
	return tab
}

func putState(tab map[string]kvState, key []byte, value string, expireAt uint32) {
	tab[string(key)] = kvState{found: true, value: []byte(value), expireAt: expireAt}
}

func tableDiff(got, want map[string]kvState) string {
	if len(got) != len(want) {
		return fmt.Sprintf("table size got %d want %d", len(got), len(want))
	}
	for key, w := range want {
		g, ok := got[key]
		if !ok {
			return fmt.Sprintf("key %q missing from snapshot", key)
		}
		if g.found != w.found || g.expireAt != w.expireAt || !bytes.Equal(g.value, w.value) {
			return fmt.Sprintf("key %q got {found=%v expireAt=%d value=%q} want {found=%v expireAt=%d value=%q}",
				key, g.found, g.expireAt, g.value, w.found, w.expireAt, w.value)
		}
	}
	return ""
}

func assertStateTable(t *testing.T, got, want map[string]kvState, label string) {
	t.Helper()
	if diff := tableDiff(got, want); diff != "" {
		t.Fatalf("%s: generation mismatch: %s", label, diff)
	}
}

// assertSegmentStateEqual compares the full physical and index state of every
// segment. It is used to prove that an aborted commit restored the cache
// byte-for-byte (ring bytes, ring stream offsets, slot index, capacity and
// every counter) relative to an untouched twin with identical history.
func assertSegmentStateEqual(t *testing.T, a, b *Cache, label string) {
	t.Helper()
	for i := range a.segments {
		sa, sb := &a.segments[i], &b.segments[i]
		if !bytes.Equal(sa.rb.data, sb.rb.data) {
			t.Fatalf("%s: segment %d ring data differs after rollback", label, i)
		}
		if sa.rb.begin != sb.rb.begin || sa.rb.end != sb.rb.end || sa.rb.index != sb.rb.index {
			t.Fatalf("%s: segment %d ring stream offsets differ: (%d,%d,%d) vs (%d,%d,%d)",
				label, i, sa.rb.begin, sa.rb.end, sa.rb.index, sb.rb.begin, sb.rb.end, sb.rb.index)
		}
		if sa.slotCap != sb.slotCap || sa.slotLens != sb.slotLens {
			t.Fatalf("%s: segment %d slot layout differs: cap %d/%d lens %v/%v",
				label, i, sa.slotCap, sb.slotCap, sa.slotLens, sb.slotLens)
		}
		if !reflect.DeepEqual(sa.slotsData, sb.slotsData) {
			t.Fatalf("%s: segment %d entry pointers differ", label, i)
		}
		if sa.vacuumLen != sb.vacuumLen {
			t.Fatalf("%s: segment %d vacuumLen %d vs %d", label, i, sa.vacuumLen, sb.vacuumLen)
		}
		if atomic.LoadInt64(&sa.entryCount) != atomic.LoadInt64(&sb.entryCount) ||
			atomic.LoadInt64(&sa.totalCount) != atomic.LoadInt64(&sb.totalCount) ||
			atomic.LoadInt64(&sa.totalTime) != atomic.LoadInt64(&sb.totalTime) ||
			atomic.LoadInt64(&sa.overwrites) != atomic.LoadInt64(&sb.overwrites) ||
			atomic.LoadInt64(&sa.totalEvacuate) != atomic.LoadInt64(&sb.totalEvacuate) ||
			atomic.LoadInt64(&sa.totalExpired) != atomic.LoadInt64(&sb.totalExpired) ||
			atomic.LoadInt64(&sa.touched) != atomic.LoadInt64(&sb.touched) {
			t.Fatalf("%s: segment %d counters differ: %+v vs %+v", label, i,
				segmentCounters(sa), segmentCounters(sb))
		}
	}
}

func segmentCounters(seg *segment) map[string]int64 {
	return map[string]int64{
		"entryCount":    atomic.LoadInt64(&seg.entryCount),
		"totalCount":    atomic.LoadInt64(&seg.totalCount),
		"totalTime":     atomic.LoadInt64(&seg.totalTime),
		"overwrites":    atomic.LoadInt64(&seg.overwrites),
		"totalEvacuate": atomic.LoadInt64(&seg.totalEvacuate),
		"totalExpired":  atomic.LoadInt64(&seg.totalExpired),
		"touched":       atomic.LoadInt64(&seg.touched),
	}
}

func wantExpireAt(now uint32, expireSeconds int) uint32 {
	if expireSeconds <= 0 {
		return 0
	}
	return now + uint32(expireSeconds)
}

// TestBatchSetMatchesIndependentKeyTable is acceptance gate 1: one successful
// mixed batch (overwrites that fit in place, overwrites that grow the entry,
// brand-new keys, varied TTLs and a duplicated key) must produce exactly the
// values, expiration, index and counters of applying the same entries to an
// independent cache one Set at a time.
func TestBatchSetMatchesIndependentKeyTable(t *testing.T) {
	const nExisting = 120
	const nNew = 80
	clock := &batchSetTimer{now: 2_000_000}
	cache := NewCacheCustomTimer(16*1024*1024, clock)
	ref := NewCacheCustomTimer(16*1024*1024, clock)

	oldKeys := make([][]byte, nExisting)
	for i := 0; i < nExisting; i++ {
		oldKeys[i] = batchSetKey(1000 + i)
		oldVal := make([]byte, 8+(i%5)*32) // 8..136 bytes, sets valCap
		for j := range oldVal {
			oldVal[j] = byte(i + j)
		}
		ttl := []int{0, 100, 1000}[i%3]
		if err := cache.Set(oldKeys[i], oldVal, ttl); err != nil {
			t.Fatalf("seed cache %d: %v", i, err)
		}
		if err := ref.Set(oldKeys[i], oldVal, ttl); err != nil {
			t.Fatalf("seed ref %d: %v", i, err)
		}
	}

	entries := make([]BatchEntry, 0, nExisting+nNew+1)
	// Overwrite every old key. Even i gets a shorter value (in-place path);
	// odd i gets a much longer value (capacity-grow append path).
	ttlPattern := []int{0, 1, 60, 3600, 100000}
	for i := 0; i < nExisting; i++ {
		var newVal []byte
		if i%2 == 0 {
			newVal = bytes.Repeat([]byte{byte('a' + i%26)}, 4+(i%17)) // shorter than old cap
		} else {
			newVal = bytes.Repeat([]byte{byte('A' + i%26)}, 200+(i%120)) // grows past old cap
		}
		entries = append(entries, BatchEntry{
			Key:           oldKeys[i],
			Value:         newVal,
			ExpireSeconds: ttlPattern[i%len(ttlPattern)],
		})
	}
	newKeys := make([][]byte, nNew)
	for i := 0; i < nNew; i++ {
		newKeys[i] = batchSetKey(5000 + i)
		entries = append(entries, BatchEntry{
			Key:           newKeys[i],
			Value:         []byte(fmt.Sprintf("new-value-%08d", i)),
			ExpireSeconds: ttlPattern[(i+2)%len(ttlPattern)],
		})
	}
	// Duplicate an existing key at the end of the input: last occurrence wins,
	// exactly like sequential Set calls.
	dupKey := oldKeys[3]
	dupTTL := 777
	dupValue := []byte("duplicate-final-value")
	entries = append(entries, BatchEntry{Key: dupKey, Value: dupValue, ExpireSeconds: dupTTL})

	// Independent key table: apply the identical input entry by entry.
	for i, e := range entries {
		if err := ref.Set(e.Key, e.Value, e.ExpireSeconds); err != nil {
			t.Fatalf("reference Set entry %d (%q): %v", i, e.Key, err)
		}
	}

	res, err := cache.SetBatch(context.Background(), entries)
	if err != nil {
		t.Fatalf("SetBatch: %v", err)
	}
	if want := (BatchResult{Total: len(entries), Inserted: nNew, Overwritten: nExisting + 1}); res != want {
		t.Fatalf("BatchResult = %+v, want %+v", res, want)
	}

	// Counters and physical storage must match the independent table exactly.
	if cache.EntryCount() != ref.EntryCount() {
		t.Fatalf("EntryCount batch=%d ref=%d", cache.EntryCount(), ref.EntryCount())
	}
	if cache.OverwriteCount() != ref.OverwriteCount() {
		t.Fatalf("OverwriteCount batch=%d ref=%d", cache.OverwriteCount(), ref.OverwriteCount())
	}
	if cache.EvacuateCount() != ref.EvacuateCount() || cache.ExpiredCount() != ref.ExpiredCount() {
		t.Fatalf("evict/expire counters differ: batch (%d,%d) ref (%d,%d)",
			cache.EvacuateCount(), cache.ExpiredCount(), ref.EvacuateCount(), ref.ExpiredCount())
	}
	if cache.TouchedCount() != 0 || cache.TouchedCount() != ref.TouchedCount() {
		t.Fatalf("TouchedCount batch=%d ref=%d (batch set must not touch TTL counters)",
			cache.TouchedCount(), ref.TouchedCount())
	}
	assertSegmentStateEqual(t, cache, ref, "successful batch vs per-key table")

	// Every final key must read back with the expected value and exact
	// expiration against the fixed clock; single-key APIs must agree.
	finalExpected := make(map[string]BatchEntry, len(entries))
	for _, e := range entries { // later occurrences overwrite earlier in map
		finalExpected[string(e.Key)] = e
	}
	for key, wantEntry := range finalExpected {
		k := []byte(key)
		value, expireAt, err := cache.GetWithExpiration(k)
		if err != nil {
			t.Fatalf("GetWithExpiration(%q): %v", key, err)
		}
		if !bytes.Equal(value, wantEntry.Value) {
			t.Fatalf("value(%q) = %q, want %q", key, value, wantEntry.Value)
		}
		wantExpire := wantExpireAt(clock.now, wantEntry.ExpireSeconds)
		if expireAt != wantExpire {
			t.Fatalf("expireAt(%q) = %d, want %d (ttl=%d)", key, expireAt, wantExpire, wantEntry.ExpireSeconds)
		}
		got, err := cache.Get(k)
		if err != nil || !bytes.Equal(got, wantEntry.Value) {
			t.Fatalf("Get(%q) = %q, %v; want %q", key, got, err, wantEntry.Value)
		}
		peeked, err := cache.Peek(k)
		if err != nil || !bytes.Equal(peeked, wantEntry.Value) {
			t.Fatalf("Peek(%q) = %q, %v; want %q", key, peeked, err, wantEntry.Value)
		}
		ttl, err := cache.TTL(k)
		wantTTL := uint32(0)
		if wantEntry.ExpireSeconds > 0 {
			wantTTL = uint32(wantEntry.ExpireSeconds)
		}
		if err != nil || ttl != wantTTL {
			t.Fatalf("TTL(%q) = %d, %v; want %d", key, ttl, err, wantTTL)
		}
	}

	// The iterator must enumerate exactly the distinct final keys.
	seen := make(map[string]uint32, len(finalExpected))
	it := cache.NewIterator()
	for e := it.Next(); e != nil; e = it.Next() {
		seen[string(e.Key)] = e.ExpireAt
		if wantEntry, ok := finalExpected[string(e.Key)]; !ok || !bytes.Equal(e.Value, wantEntry.Value) {
			t.Fatalf("iterator entry %q value %q unexpected", e.Key, e.Value)
		}
	}
	if len(seen) != len(finalExpected) {
		t.Fatalf("iterator saw %d keys, want %d", len(seen), len(finalExpected))
	}
	for key, wantEntry := range finalExpected {
		if seen[key] != wantExpireAt(clock.now, wantEntry.ExpireSeconds) {
			t.Fatalf("iterator ExpireAt(%q) = %d", key, seen[key])
		}
	}

	// Batch-written entries are ordinary entries: a delete works and the count
	// adjusts, with no special batch residue.
	if !cache.Del(oldKeys[0]) {
		t.Fatal("Del on a batch-overwritten key returned false")
	}
	if _, err := cache.Get(oldKeys[0]); err != ErrNotFound {
		t.Fatalf("Get after Del = %v, want ErrNotFound", err)
	}
	if cache.EntryCount() != ref.EntryCount()-1 {
		t.Fatalf("EntryCount after Del = %d, want %d", cache.EntryCount(), ref.EntryCount()-1)
	}
}

// TestBatchSetCancelAtFixedPositionRollsBack is the headline lifecycle gate:
// a mixed batch is canceled by a fixed-position failure halfway through apply.
// The cache must be byte-identical to the untouched old generation; retrying
// the same input must then commit exactly the reference result.
func TestBatchSetCancelAtFixedPositionRollsBack(t *testing.T) {
	const nOld = 240
	const nNew = 60
	const fixedPosition = 150
	clock := &batchSetTimer{now: 1_000}
	cache := NewCacheCustomTimer(8*1024*1024, clock)
	pristine := NewCacheCustomTimer(8*1024*1024, clock)

	oldKeys := make([][]byte, nOld)
	for i := 0; i < nOld; i++ {
		oldKeys[i] = batchSetKey(2000 + i)
		oldVal := []byte(fmt.Sprintf("old-generation-value-%04d", i))
		if err := cache.Set(oldKeys[i], oldVal, 500); err != nil {
			t.Fatal(err)
		}
		if err := pristine.Set(oldKeys[i], oldVal, 500); err != nil {
			t.Fatal(err)
		}
	}
	newKeys := make([][]byte, nNew)
	allWatched := make([][]byte, 0, nOld+nNew)
	allWatched = append(allWatched, oldKeys...)

	entries := make([]BatchEntry, 0, nOld+nNew)
	for i := 0; i < nOld; i++ {
		entries = append(entries, BatchEntry{
			Key:           oldKeys[i],
			Value:         []byte(fmt.Sprintf("new-generation-value-%04d-%s", i, strings.Repeat("x", i%40))),
			ExpireSeconds: []int{10, 100, 1000}[i%3],
		})
	}
	for i := 0; i < nNew; i++ {
		newKeys[i] = batchSetKey(6000 + i)
		allWatched = append(allWatched, newKeys[i])
		entries = append(entries, BatchEntry{
			Key:           newKeys[i],
			Value:         []byte(fmt.Sprintf("brand-new-%04d", i)),
			ExpireSeconds: 42,
		})
	}

	oldTable := snapshotKeys(t, cache, allWatched)
	if got := cache.EntryCount(); got != nOld {
		t.Fatalf("seed EntryCount = %d, want %d", got, nOld)
	}

	batch, err := cache.PrepareBatch(entries)
	if err != nil {
		t.Fatalf("PrepareBatch: %v", err)
	}
	batch.failAfter = fixedPosition
	if _, err := batch.Commit(context.Background()); err != ErrBatchAborted {
		t.Fatalf("Commit at fixed position %d: err = %v, want ErrBatchAborted", fixedPosition, err)
	}
	if batch.Cancel() {
		t.Fatal("Cancel after terminal Commit should return false")
	}

	// Gate 2: only the complete old generation remains, at every level.
	assertStateTable(t, snapshotKeys(t, cache, allWatched), oldTable, "after fixed-position abort")
	if got := cache.EntryCount(); got != nOld {
		t.Fatalf("EntryCount after abort = %d, want old %d (no half inserts)", got, nOld)
	}
	if got := cache.OverwriteCount(); got != 0 {
		t.Fatalf("OverwriteCount after abort = %d, want 0 (rolled-back overwrites)", got)
	}
	assertSegmentStateEqual(t, cache, pristine, "fixed-position abort")

	// Retry must reuse the original entries slice and commit the whole gen.
	res, err := cache.SetBatch(context.Background(), entries)
	if err != nil {
		t.Fatalf("retry SetBatch: %v", err)
	}
	if res.Total != len(entries) || res.Inserted != nNew || res.Overwritten != nOld {
		t.Fatalf("retry result = %+v", res)
	}

	// Independent table: apply the same original input to the pristine twin.
	for _, e := range entries {
		if err := pristine.Set(e.Key, e.Value, e.ExpireSeconds); err != nil {
			t.Fatalf("reference Set: %v", err)
		}
	}
	assertSegmentStateEqual(t, cache, pristine, "retry vs independent table")
	wantTable := snapshotKeys(t, pristine, allWatched)
	assertStateTable(t, snapshotKeys(t, cache, allWatched), wantTable, "retry generation")
}

// TestBatchSetRepeatedFailuresDoNotAccumulate hammers the same original input
// through several fixed-position failures and a context-canceled attempt. Every
// failure must leave the pristine old generation (and counters) untouched; the
// single successful retry must match the one-shot independent table exactly.
func TestBatchSetRepeatedFailuresDoNotAccumulate(t *testing.T) {
	const nOld = 100
	const nNew = 40
	clock := &batchSetTimer{now: 777}
	cache := NewCacheCustomTimer(8*1024*1024, clock)
	pristine := NewCacheCustomTimer(8*1024*1024, clock)

	oldKeys := make([][]byte, nOld)
	for i := 0; i < nOld; i++ {
		oldKeys[i] = batchSetKey(7000 + i)
		val := []byte(fmt.Sprintf("old-%06d", i))
		if err := cache.Set(oldKeys[i], val, 300); err != nil {
			t.Fatal(err)
		}
		if err := pristine.Set(oldKeys[i], val, 300); err != nil {
			t.Fatal(err)
		}
	}
	allKeys := make([][]byte, 0, nOld+nNew)
	allKeys = append(allKeys, oldKeys...)
	entries := make([]BatchEntry, 0, nOld+nNew)
	for i := 0; i < nOld; i++ {
		entries = append(entries, BatchEntry{
			Key: oldKeys[i],
			// Alternate grow/in-place to exercise both overwrite paths.
			Value:         bytes.Repeat([]byte{byte('m' + i%13)}, 10+(i%2)*120),
			ExpireSeconds: 120 + i%50,
		})
	}
	for i := 0; i < nNew; i++ {
		k := batchSetKey(9000 + i)
		allKeys = append(allKeys, k)
		entries = append(entries, BatchEntry{Key: k, Value: []byte(fmt.Sprintf("new-%06d", i)), ExpireSeconds: 0})
	}

	oldTable := snapshotKeys(t, cache, allKeys)
	const failPosition = 37
	for attempt := 0; attempt < 5; attempt++ {
		b, err := cache.PrepareBatch(entries) // same backing input every time
		if err != nil {
			t.Fatalf("attempt %d Prepare: %v", attempt, err)
		}
		b.failAfter = failPosition
		if _, err := b.Commit(context.Background()); err != ErrBatchAborted {
			t.Fatalf("attempt %d Commit err = %v, want ErrBatchAborted", attempt, err)
		}
		assertStateTable(t, snapshotKeys(t, cache, allKeys), oldTable,
			fmt.Sprintf("after failure attempt %d", attempt))
		if got := cache.EntryCount(); got != nOld {
			t.Fatalf("attempt %d EntryCount = %d, want %d", attempt, got, nOld)
		}
		if got := cache.OverwriteCount(); got != 0 {
			t.Fatalf("attempt %d OverwriteCount = %d, want 0", attempt, got)
		}
		assertSegmentStateEqual(t, cache, pristine, fmt.Sprintf("attempt %d residue", attempt))
	}

	// A context cancellation triggered at a fixed applied position must roll
	// back the same way.
	ctx, cancel := context.WithCancel(context.Background())
	b, err := cache.PrepareBatch(entries)
	if err != nil {
		t.Fatal(err)
	}
	b.afterApply = func(applied int) {
		if applied == 25 {
			cancel()
		}
	}
	if _, err := b.Commit(ctx); err != ErrBatchAborted {
		t.Fatalf("context-canceled Commit err = %v, want ErrBatchAborted", err)
	}
	assertStateTable(t, snapshotKeys(t, cache, allKeys), oldTable, "after context cancellation")
	assertSegmentStateEqual(t, cache, pristine, "context-cancel residue")

	// Also a pre-canceled context fails before applying anything.
	preCtx, preCancel := context.WithCancel(context.Background())
	preCancel()
	if _, err := cache.SetBatch(preCtx, entries); err != ErrBatchAborted {
		t.Fatalf("pre-canceled SetBatch err = %v, want ErrBatchAborted", err)
	}
	assertSegmentStateEqual(t, cache, pristine, "pre-cancel residue")

	// The successful retry must count exactly one batch generation.
	res, err := cache.SetBatch(context.Background(), entries)
	if err != nil {
		t.Fatalf("successful retry: %v", err)
	}
	if res.Inserted != nNew || res.Overwritten != nOld {
		t.Fatalf("result = %+v, want Inserted=%d Overwritten=%d", res, nNew, nOld)
	}
	for _, e := range entries {
		if err := pristine.Set(e.Key, e.Value, e.ExpireSeconds); err != nil {
			t.Fatalf("reference Set: %v", err)
		}
	}
	assertSegmentStateEqual(t, cache, pristine, "final retry vs independent table")
	assertStateTable(t, snapshotKeys(t, cache, allKeys), snapshotKeys(t, pristine, allKeys), "final retry")
	if cache.OverwriteCount() != pristine.OverwriteCount() || cache.EntryCount() != pristine.EntryCount() {
		t.Fatalf("final counters batch (entries=%d overwrites=%d) ref (entries=%d overwrites=%d)",
			cache.EntryCount(), cache.OverwriteCount(), pristine.EntryCount(), pristine.OverwriteCount())
	}
}

// TestBatchSetCancelThenDifferentBatch matches the exact ordering in the task:
// batch A (mixed overwrite+insert) is canceled at a fixed position, then a
// different batch B commits. Readers at every point must see the complete old
// generation or the complete B generation, never A's prefix.
func TestBatchSetCancelThenDifferentBatch(t *testing.T) {
	clock := &batchSetTimer{now: 42}
	cache := NewCacheCustomTimer(4*1024*1024, clock)
	const n = 20
	shared := make([][]byte, n)
	for i := 0; i < n; i++ {
		shared[i] = batchSetKey(100 + i)
		if err := cache.Set(shared[i], []byte(fmt.Sprintf("old-%d", i)), 1000); err != nil {
			t.Fatal(err)
		}
	}
	aNew := batchSetKey(800)
	bNew := batchSetKey(900)
	watched := append(append([][]byte{}, shared...), aNew, bNew)
	oldTable := snapshotKeys(t, cache, watched)

	batchA := make([]BatchEntry, 0, n+1)
	for i, k := range shared {
		batchA = append(batchA, BatchEntry{Key: k, Value: []byte(fmt.Sprintf("A-%d", i)), ExpireSeconds: 500})
	}
	batchA = append(batchA, BatchEntry{Key: aNew, Value: []byte("A-new"), ExpireSeconds: 500})

	prep, err := cache.PrepareBatch(batchA)
	if err != nil {
		t.Fatal(err)
	}
	prep.failAfter = 6 // fixed position inside the overwrite prefix
	if _, err := prep.Commit(context.Background()); err != ErrBatchAborted {
		t.Fatalf("batch A abort err = %v", err)
	}
	assertStateTable(t, snapshotKeys(t, cache, watched), oldTable, "A canceled")

	// Batch B is a different generation: different values and its own new key.
	batchB := make([]BatchEntry, 0, n+1)
	wantB := newStateTable(watched)
	for i, k := range shared {
		v := []byte(fmt.Sprintf("B-%d", i))
		batchB = append(batchB, BatchEntry{Key: k, Value: v, ExpireSeconds: 900})
		putState(wantB, k, string(v), wantExpireAt(clock.now, 900))
	}
	batchB = append(batchB, BatchEntry{Key: bNew, Value: []byte("B-new"), ExpireSeconds: 900})
	putState(wantB, bNew, "B-new", wantExpireAt(clock.now, 900))
	// A's new key must never become visible.
	wantB[string(aNew)] = kvState{}

	if _, err := cache.SetBatch(context.Background(), batchB); err != nil {
		t.Fatalf("batch B: %v", err)
	}
	assertStateTable(t, snapshotKeys(t, cache, watched), wantB, "after B commit")
	if _, err := cache.Get(aNew); err != ErrNotFound {
		t.Fatalf("A's new key leaked after A rollback and B commit: err=%v", err)
	}
}

// TestBatchSetRollbackUnderEviction forces ring evacuation and entry moves
// while the batch is partially applied. Snapshot restore must undo all of it
// and match an untouched twin with the same seed history.
func TestBatchSetRollbackUnderEviction(t *testing.T) {
	clock := &batchSetTimer{now: 5_000}
	cache := NewCacheCustomTimer(1024*1024, clock) // 4 KiB per segment
	pristine := NewCacheCustomTimer(1024*1024, clock)

	const nSeed = 4000
	seedKeys := make([][]byte, nSeed)
	for i := 0; i < nSeed; i++ {
		seedKeys[i] = []byte(fmt.Sprintf("ev-seed-%06d", i))
		val := bytes.Repeat([]byte("s"), 260)
		if err := cache.Set(seedKeys[i], val, 0); err != nil {
			t.Fatalf("seed cache %d: %v", i, err)
		}
		if err := pristine.Set(seedKeys[i], val, 0); err != nil {
			t.Fatalf("seed ref %d: %v", i, err)
		}
	}

	entries := make([]BatchEntry, 0, 300)
	for i := 0; i < 200; i++ {
		// Larger values force the grow/append path and evacuation.
		entries = append(entries, BatchEntry{
			Key:           seedKeys[i*17%nSeed],
			Value:         bytes.Repeat([]byte("B"), 620+(i%80)),
			ExpireSeconds: 0,
		})
	}
	for i := 0; i < 100; i++ {
		entries = append(entries, BatchEntry{
			Key:           []byte(fmt.Sprintf("ev-new-%06d", i)),
			Value:         bytes.Repeat([]byte("n"), 400),
			ExpireSeconds: 0,
		})
	}

	b, err := cache.PrepareBatch(entries)
	if err != nil {
		t.Fatalf("PrepareBatch under eviction: %v", err)
	}
	b.failAfter = 45
	if _, err := b.Commit(context.Background()); err != ErrBatchAborted {
		t.Fatalf("eviction batch abort err = %v, want ErrBatchAborted", err)
	}
	assertSegmentStateEqual(t, cache, pristine, "eviction rollback")

	// The same input now commits and matches sequential application on twin.
	if _, err := cache.SetBatch(context.Background(), entries); err != nil {
		t.Fatalf("eviction batch retry: %v", err)
	}
	for _, e := range entries {
		if err := pristine.Set(e.Key, e.Value, e.ExpireSeconds); err != nil {
			t.Fatalf("reference Set under eviction: %v", err)
		}
	}
	assertSegmentStateEqual(t, cache, pristine, "eviction successful batch")
}

// concurrentErrors collects failures from test goroutines without calling
// t.Fatal from a non-test goroutine.
type concurrentErrors struct {
	mu   sync.Mutex
	msgs []string
}

func (e *concurrentErrors) add(format string, args ...interface{}) {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.msgs = append(e.msgs, fmt.Sprintf(format, args...))
}

func (e *concurrentErrors) fail(t *testing.T) {
	t.Helper()
	e.mu.Lock()
	defer e.mu.Unlock()
	if len(e.msgs) > 0 {
		t.Fatalf("concurrent lifecycle violations:\n%s", strings.Join(e.msgs[:minInt(len(e.msgs), 20)], "\n"))
	}
}

func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}

// TestBatchSetConcurrentGenerations runs two batch writers committing
// different generations (one of them also repeatedly faulting at a fixed
// position) together with global generation sweeps and plain Get readers.
// Every global sweep must equal exactly one complete candidate generation:
// the old generation, A or B. This is the concurrency half of gate 2.
func TestBatchSetConcurrentGenerations(t *testing.T) {
	clock := &batchSetTimer{now: 9_000}
	cache := NewCacheCustomTimer(16*1024*1024, clock)
	const u = 240
	shared := make([][]byte, u)
	for i := range shared {
		shared[i] = []byte(fmt.Sprintf("conc-shared-%04d", i))
		if err := cache.Set(shared[i], []byte(fmt.Sprintf("OLD-%04d", i)), 100000); err != nil {
			t.Fatal(err)
		}
	}
	// Both batches rewrite the SAME watched universe: the u seeded keys (the
	// overwrite part) plus v keys that are new relative to the seed but are
	// carried by both batches with generation-specific values (the insert
	// part). Every successful commit therefore replaces the whole table, so a
	// sweep taken while holding all segment locks can only equal Old, A or B.
	const v = 40
	extra := make([][]byte, v)
	allKeys := make([][]byte, 0, u+v)
	allKeys = append(allKeys, shared...)
	for i := range extra {
		extra[i] = []byte(fmt.Sprintf("conc-extra-%04d", i))
		allKeys = append(allKeys, extra[i])
	}

	const ttl = 100000
	exp := wantExpireAt(clock.now, ttl)
	candOld := newStateTable(allKeys) // the extra keys do not exist in Old
	candA := newStateTable(allKeys)
	candB := newStateTable(allKeys)
	allowedValues := make(map[string][]string, len(allKeys))
	for i, k := range shared {
		oldV := fmt.Sprintf("OLD-%04d", i)
		aV := fmt.Sprintf("GENA-%04d", i)
		bV := fmt.Sprintf("GENB-%04d", i)
		putState(candOld, k, oldV, exp)
		putState(candA, k, aV, exp)
		putState(candB, k, bV, exp)
		allowedValues[string(k)] = []string{oldV, aV, bV}
	}
	for i, k := range extra {
		aV := fmt.Sprintf("EXA-%04d", i)
		bV := fmt.Sprintf("EXB-%04d", i)
		putState(candA, k, aV, exp)
		putState(candB, k, bV, exp)
		allowedValues[string(k)] = []string{aV, bV}
	}
	candidates := []map[string]kvState{candOld, candA, candB}

	entriesA := make([]BatchEntry, 0, u+v)
	entriesB := make([]BatchEntry, 0, u+v)
	for i, k := range shared {
		entriesA = append(entriesA, BatchEntry{Key: k, Value: []byte(fmt.Sprintf("GENA-%04d", i)), ExpireSeconds: ttl})
		entriesB = append(entriesB, BatchEntry{Key: k, Value: []byte(fmt.Sprintf("GENB-%04d", i)), ExpireSeconds: ttl})
	}
	for i, k := range extra {
		entriesA = append(entriesA, BatchEntry{Key: k, Value: []byte(fmt.Sprintf("EXA-%04d", i)), ExpireSeconds: ttl})
		entriesB = append(entriesB, BatchEntry{Key: k, Value: []byte(fmt.Sprintf("EXB-%04d", i)), ExpireSeconds: ttl})
	}

	var errs concurrentErrors
	var sweeps int64
	stopSweeps := make(chan struct{})
	var sweepWg sync.WaitGroup
	sweepWg.Add(1)
	go func() {
		defer sweepWg.Done()
		for atomic.LoadInt64(&sweeps) < 2000 {
			select {
			case <-stopSweeps:
				return
			default:
			}
			tab, err := snapshotKeysErr(cache, allKeys)
			if err != nil {
				errs.add("sweep: %v", err)
				return
			}
			matched := false
			for _, cand := range candidates {
				if tableDiff(tab, cand) == "" {
					matched = true
					break
				}
			}
			if !matched {
				var diffs []string
				for _, cand := range candidates {
					if d := tableDiff(tab, cand); d != "" {
						diffs = append(diffs, d)
					}
				}
				errs.add("sweep saw a partial/interleaved generation; candidate diffs: %s", strings.Join(diffs, " | "))
				return
			}
			atomic.AddInt64(&sweeps, 1)
			time.Sleep(time.Millisecond)
		}
	}()

	// Plain public Get readers exercise the per-segment lock path concurrently.
	var readerWg sync.WaitGroup
	for r := 0; r < 4; r++ {
		readerWg.Add(1)
		go func(seed int64) {
			defer readerWg.Done()
			rng := rand.New(rand.NewSource(seed))
			for j := 0; j < 3000; j++ {
				key := allKeys[rng.Intn(len(allKeys))]
				value, err := cache.Get(key)
				if err == ErrNotFound {
					continue
				}
				if err != nil {
					errs.add("Get %q: %v", key, err)
					return
				}
				gotValue := string(value)
				ok := false
				for _, allowed := range allowedValues[string(key)] {
					if gotValue == allowed {
						ok = true
						break
					}
				}
				if !ok {
					errs.add("reader saw impossible value %q for key %q", value, key)
					return
				}
			}
		}(int64(r + 1))
	}

	var writerWg sync.WaitGroup
	writerWg.Add(2)
	go func() {
		defer writerWg.Done()
		for attempt := 0; attempt < 60; attempt++ {
			if attempt%2 == 0 {
				prep, err := cache.PrepareBatch(entriesA)
				if err != nil {
					errs.add("A prepare: %v", err)
					return
				}
				prep.failAfter = 20 // fixed-position abort, restores current complete gen
				if _, err := prep.Commit(context.Background()); err != ErrBatchAborted {
					errs.add("A faulted commit err = %v, want ErrBatchAborted", err)
					return
				}
			} else if _, err := cache.SetBatch(context.Background(), entriesA); err != nil {
				errs.add("A commit: %v", err)
				return
			}
		}
	}()
	go func() {
		defer writerWg.Done()
		for attempt := 0; attempt < 60; attempt++ {
			if _, err := cache.SetBatch(context.Background(), entriesB); err != nil {
				errs.add("B commit: %v", err)
				return
			}
		}
	}()
	writerWg.Wait()
	close(stopSweeps)
	sweepWg.Wait()
	readerWg.Wait()
	errs.fail(t)

	// The last writer action is made deterministic: B commits again, then the
	// global snapshot must be exactly the complete B generation.
	if _, err := cache.SetBatch(context.Background(), entriesB); err != nil {
		t.Fatalf("final B commit: %v", err)
	}
	finalTab := snapshotKeys(t, cache, allKeys)
	assertStateTable(t, finalTab, candB, "final concurrent state")
	if atomic.LoadInt64(&sweeps) == 0 {
		t.Fatal("sweeper never ran")
	}
	t.Logf("concurrent sweeps validated: %d", atomic.LoadInt64(&sweeps))
}

// TestBatchSetValidationAndCancel covers input validation parity with Set and
// the prepared-batch Cancel/Commit lifecycle.
func TestBatchSetValidationAndCancel(t *testing.T) {
	cache := NewCache(minBufSize) // 2 KiB per segment: entry guard is ~488 bytes
	if err := cache.Set([]byte("keep"), []byte("old"), 10); err != nil {
		t.Fatal(err)
	}

	// Oversized value is rejected with the existing sentinel, atomically.
	bigValue := make([]byte, 1000)
	if _, err := cache.SetBatch(context.Background(), []BatchEntry{
		{Key: []byte("k"), Value: bigValue},
	}); err != ErrLargeEntry {
		t.Fatalf("oversized batch err = %v, want ErrLargeEntry", err)
	}

	// Key longer than 65535 is rejected with the existing sentinel.
	bigKey := make([]byte, 65536)
	if _, err := cache.PrepareBatch([]BatchEntry{{Key: bigKey, Value: []byte("v")}}); err != ErrLargeKey {
		t.Fatalf("large key prepare err = %v, want ErrLargeKey", err)
	}
	if _, err := cache.SetBatch(context.Background(), []BatchEntry{
		{Key: []byte("keep"), Value: []byte("new")},
		{Key: bigKey, Value: []byte("v")},
	}); err != ErrLargeKey {
		t.Fatalf("mixed invalid batch err = %v, want ErrLargeKey", err)
	}
	if got, err := cache.Peek([]byte("keep")); err != nil || !bytes.Equal(got, []byte("old")) {
		t.Fatalf("existing key changed by invalid batch: %q %v", got, err)
	}

	// Empty batches are successful no-ops.
	empty, err := cache.PrepareBatch(nil)
	if err != nil {
		t.Fatal(err)
	}
	if res, err := empty.Commit(context.Background()); err != nil || res.Total != 0 {
		t.Fatalf("empty commit = %+v, %v", res, err)
	}
	if res, err := cache.SetBatch(context.Background(), nil); err != nil || res != (BatchResult{}) {
		t.Fatalf("empty SetBatch = %+v, %v", res, err)
	}

	// Cancel of a prepared batch never touches the cache and makes Commit fail.
	keys := [][]byte{[]byte("c1"), []byte("c2"), []byte("c3")}
	for _, k := range keys {
		if err := cache.Set(k, []byte("v"), 100); err != nil {
			t.Fatal(err)
		}
	}
	before := snapshotKeys(t, cache, keys)
	b, err := cache.PrepareBatch([]BatchEntry{
		{Key: keys[0], Value: []byte("changed"), ExpireSeconds: 1},
		{Key: keys[1], Value: []byte("changed"), ExpireSeconds: 1},
	})
	if err != nil {
		t.Fatal(err)
	}
	if !b.Cancel() {
		t.Fatal("first Cancel returned false")
	}
	if b.Cancel() {
		t.Fatal("second Cancel should be a no-op")
	}
	if _, err := b.Commit(context.Background()); err != ErrBatchAborted {
		t.Fatalf("Commit after Cancel = %v, want ErrBatchAborted", err)
	}
	assertStateTable(t, snapshotKeys(t, cache, keys), before, "after Cancel")
}
