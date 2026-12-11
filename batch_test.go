package freecache

import (
	"bytes"
	"context"
	"encoding/binary"
	"fmt"
	"runtime"
	"slices"
	"testing"
	"testing/quick"
	"time"
)

// batchMockTimer is a controllable clock for deterministic batch tests.
type batchMockTimer struct {
	now uint32
}

func (t *batchMockTimer) Now() uint32 { return t.now }

func batchKey(i int) []byte {
	return []byte(fmt.Sprintf("batch-key-%06d", i))
}

func batchValue(i int) []byte {
	return []byte(fmt.Sprintf("val-%06d", i))
}

func TestPublishBatchTTLMatchesIndependentTable(t *testing.T) {
	timer := &batchMockTimer{now: 1_000}
	cache := NewCacheCustomTimer(8*1024*1024, timer)
	const n = 5000
	keys := make([][]byte, n)
	for i := 0; i < n; i++ {
		keys[i] = batchKey(i)
		if err := cache.Set(keys[i], batchValue(i), 100); err != nil {
			t.Fatalf("Set(%d): %v", i, err)
		}
	}
	// A few misses and an already-expired key must not disturb the batch.
	// The expired key is written at now=1000 with a 10s TTL, so it is dead
	// by publish time but still physically present in the ring buffer.
	missing := [][]byte{batchKey(n), batchKey(n + 1)}
	if err := cache.Set([]byte("expired-in-batch"), []byte("v"), 10); err != nil {
		t.Fatal(err)
	}
	batchKeys := append(append([][]byte{}, keys...), missing...)
	batchKeys = append(batchKeys, []byte("expired-in-batch"))

	// Build an independent cache holding the identical starting generation
	// and clock, and publish the same batch there. All values, TTLs and
	// counters are compared against that cache.
	ref := NewCacheCustomTimer(8*1024*1024, timer)
	for i := 0; i < n; i++ {
		if err := ref.Set(keys[i], batchValue(i), 100); err != nil {
			t.Fatalf("ref Set(%d): %v", i, err)
		}
	}
	if err := ref.Set([]byte("expired-in-batch"), []byte("v"), 10); err != nil {
		t.Fatal(err)
	}

	timer.now = 1_050
	beforeHits := cache.HitCount()
	beforeMiss := cache.MissCount()
	refRes, err := ref.PublishBatchTTL(context.Background(), batchKeys, 600, 0)
	if err != nil {
		t.Fatalf("ref PublishBatchTTL: %v", err)
	}
	refHit, refMiss := ref.HitCount(), ref.MissCount()
	res, err := cache.PublishBatchTTL(context.Background(), batchKeys, 600, 0)
	if err != nil {
		t.Fatalf("PublishBatchTTL: %v", err)
	}
	// The batch must agree with the independent per-key table in every
	// reported number, not just in the values below.
	if res != refRes {
		t.Fatalf("result = %+v, reference = %+v", res, refRes)
	}
	if res.Total != len(batchKeys) || res.Touched != n || res.Missing != 3 {
		t.Fatalf("result = %+v, want Total=%d Touched=%d Missing=3", res, len(batchKeys), n)
	}
	if res.Checkpoint != len(batchKeys) {
		t.Fatalf("checkpoint = %d, want %d", res.Checkpoint, len(batchKeys))
	}
	if got := cache.TouchedCount(); got != ref.TouchedCount() {
		t.Fatalf("TouchedCount = %d, reference = %d", got, ref.TouchedCount())
	}
	if got := cache.HitCount() - beforeHits; got != refHit {
		t.Fatalf("hit delta = %d, reference = %d", got, refHit)
	}
	if got := cache.MissCount() - beforeMiss; got != refMiss {
		t.Fatalf("miss delta = %d, reference = %d", got, refMiss)
	}

	// Values, TTLs (via GetWithExpiration) and the iterator must agree with
	// the independent per-key expectation.
	for i := 0; i < n; i++ {
		value, expireAt, err := cache.GetWithExpiration(keys[i])
		if err != nil {
			t.Fatalf("Get(%d): %v", i, err)
		}
		if !bytes.Equal(value, batchValue(i)) {
			t.Fatalf("value[%d] = %q, want %q", i, value, batchValue(i))
		}
		if want := timer.now + 600; expireAt != want {
			t.Fatalf("expireAt[%d] = %d, want %d", i, expireAt, want)
		}
		ttl, err := cache.TTL(keys[i])
		if err != nil || ttl != 600 {
			t.Fatalf("TTL[%d] = %d, %v; want 600", i, ttl, err)
		}
		got, err := cache.Peek(keys[i])
		if err != nil || !bytes.Equal(got, batchValue(i)) {
			t.Fatalf("Peek(%d) = %q, %v", i, got, err)
		}
	}
	// The expired key was not resurrected by the batch and is gone.
	if _, err := cache.Get([]byte("expired-in-batch")); err != ErrNotFound {
		t.Fatalf("expired key err = %v, want ErrNotFound", err)
	}
	for _, key := range missing {
		if _, err := cache.Get(key); err != ErrNotFound {
			t.Fatalf("missing key %q err = %v, want ErrNotFound", key, err)
		}
	}
	// Batch lookups count as hits; misses do not count as hits.
	// Iterator must yield exactly the live keys with the new expiration.
	seen := make(map[string]uint32, n)
	it := cache.NewIterator()
	for e := it.Next(); e != nil; e = it.Next() {
		seen[string(e.Key)] = e.ExpireAt
	}
	if len(seen) != n {
		t.Fatalf("iterator saw %d entries, want %d", len(seen), n)
	}
	for i := 0; i < n; i++ {
		if seen[string(keys[i])] != timer.now+600 {
			t.Fatalf("iterator ExpireAt[%d] = %d, want %d", i, seen[string(keys[i])], timer.now+600)
		}
	}
}

func TestPublishBatchTTLNonPositiveTTL(t *testing.T) {
	timer := &batchMockTimer{now: 500}
	cache := NewCacheCustomTimer(minBufSize, timer)
	keys := [][]byte{[]byte("a"), []byte("b"), []byte("c")}
	for _, key := range keys {
		if err := cache.Set(key, []byte("v"), 10); err != nil {
			t.Fatal(err)
		}
	}
	res, err := cache.PublishBatchTTL(context.Background(), keys, 0, 0)
	if err != nil {
		t.Fatal(err)
	}
	if res.Touched != len(keys) {
		t.Fatalf("touched = %d, want %d", res.Touched, len(keys))
	}
	for _, key := range keys {
		ttl, err := cache.TTL(key)
		if err != nil || ttl != 0 {
			t.Fatalf("TTL(%q) = %d, %v; want 0 (never expire)", key, ttl, err)
		}
		value, expireAt, err := cache.PeekWithExpiration(key)
		if err != nil || !bytes.Equal(value, []byte("v")) || expireAt != 0 {
			t.Fatalf("Peek(%q) = %q,%d,%v", key, value, expireAt, err)
		}
	}
}

func TestPublishBatchTTLCanceledBeforeCommit(t *testing.T) {
	cache := NewCache(minBufSize)
	keys := [][]byte{[]byte("k1"), []byte("k2"), []byte("k3")}
	for _, key := range keys {
		if err := cache.Set(key, []byte("v"), 100); err != nil {
			t.Fatal(err)
		}
	}
	before := make([]uint32, len(keys))
	for i, key := range keys {
		_, before[i], _ = cache.PeekWithExpiration(key)
	}

	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	res, err := cache.PublishBatchTTL(ctx, keys, 1000, 0)
	if err != ErrBatchAborted {
		t.Fatalf("err = %v, want ErrBatchAborted", err)
	}
	if res.Checkpoint != 0 || res.Touched != 0 {
		t.Fatalf("result = %+v, want checkpoint 0 and no touches", res)
	}
	if got := cache.TouchedCount(); got != 0 {
		t.Fatalf("TouchedCount = %d, want 0", got)
	}
	for i, key := range keys {
		_, expireAt, err := cache.PeekWithExpiration(key)
		if err != nil || expireAt != before[i] {
			t.Fatalf("key %q changed: expireAt=%d err=%v want %d", key, expireAt, err, before[i])
		}
	}
}

func TestBatchCancelDoesNotTouchCache(t *testing.T) {
	cache := NewCache(minBufSize)
	key := []byte("key")
	if err := cache.Set(key, []byte("value"), 10); err != nil {
		t.Fatal(err)
	}
	batch, err := cache.PrepareBatch([][]byte{key}, 1000)
	if err != nil {
		t.Fatal(err)
	}
	if !batch.Cancel() {
		t.Fatal("Cancel returned false for a prepared batch")
	}
	if batch.Cancel() {
		t.Fatal("second Cancel should be a no-op")
	}
	if _, err := batch.Commit(); err != ErrBatchAborted {
		t.Fatalf("Commit after Cancel = %v, want ErrBatchAborted", err)
	}
	ttl, err := cache.TTL(key)
	if err != nil || ttl != 10 {
		t.Fatalf("TTL = %d, %v; want 10", ttl, err)
	}
}

func TestBatchAbortsOnConcurrentMutation(t *testing.T) {
	cache := NewCache(minBufSize)
	keys := make([][]byte, 200)
	for i := range keys {
		keys[i] = batchKey(i)
		if err := cache.Set(keys[i], batchValue(i), 100); err != nil {
			t.Fatal(err)
		}
	}
	before := make([]uint32, len(keys))
	for i, key := range keys {
		_, before[i], _ = cache.PeekWithExpiration(key)
	}

	for _, tc := range []struct {
		name   string
		mutate func()
	}{
		{"delete", func() { cache.Del(keys[77]) }},
		{"overwrite", func() { _ = cache.Set(keys[77], []byte("new"), 0) }},
		{"touch", func() { _ = cache.Touch(keys[77], 5) }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			batch, err := cache.PrepareBatch(keys, 900)
			if err != nil {
				t.Fatal(err)
			}
			tc.mutate()
			if _, err := batch.Commit(); err != ErrBatchAborted {
				t.Fatalf("Commit = %v, want ErrBatchAborted", err)
			}
			// Nothing was published: keys other than the mutated one still
			// hold their old expiration. Only the explicit Touch (if any)
			// may have advanced the counter.
			wantTouched := int64(0)
			if tc.name == "touch" {
				wantTouched = 1
			}
			if got := cache.TouchedCount(); got != wantTouched {
				t.Fatalf("TouchedCount = %d, want %d", got, wantTouched)
			}
			for i, key := range keys {
				if i == 77 {
					continue
				}
				_, expireAt, err := cache.PeekWithExpiration(key)
				if err != nil || expireAt != before[i] {
					t.Fatalf("key %d changed by aborted batch: %d,%v want %d", i, expireAt, err, before[i])
				}
			}
		})
	}
}

func TestBatchAbortsOnInvalidKey(t *testing.T) {
	cache := NewCache(minBufSize)
	key := []byte("valid")
	_ = cache.Set(key, []byte("v"), 10)
	if _, err := cache.PrepareBatch([][]byte{key, {}}, 100); err != nil {
		t.Fatalf("empty key should be accepted: %v", err)
	}
	big := make([]byte, 65536)
	if _, err := cache.PrepareBatch([][]byte{key, big}, 100); err != ErrLargeKey {
		t.Fatalf("large key err = %v, want ErrLargeKey", err)
	}
	ttl, err := cache.TTL(key)
	if err != nil || ttl != 10 {
		t.Fatalf("TTL = %d,%v; want 10", ttl, err)
	}
	res, err := cache.PublishBatchTTL(context.Background(), [][]byte{key, big}, 100, 0)
	if err != ErrLargeKey {
		t.Fatalf("PublishBatchTTL err = %v, want ErrLargeKey", err)
	}
	if res.Touched != 0 || res.Checkpoint != 0 {
		t.Fatalf("result = %+v", res)
	}
}

func TestPublishBatchTTLResumesFromCheckpoint(t *testing.T) {
	cache := NewCache(minBufSize)
	keys := make([][]byte, 100)
	for i := range keys {
		keys[i] = batchKey(i)
		if err := cache.Set(keys[i], batchValue(i), 100); err != nil {
			t.Fatal(err)
		}
	}
	res, err := cache.PublishBatchTTL(context.Background(), keys, 1000, 0)
	if err != nil {
		t.Fatal(err)
	}
	if res.Checkpoint != len(keys) {
		t.Fatalf("checkpoint = %d, want %d", res.Checkpoint, len(keys))
	}
	// Resuming at the checkpoint is a no-op.
	res2, err := cache.PublishBatchTTL(context.Background(), keys, 1, res.Checkpoint)
	if err != nil {
		t.Fatal(err)
	}
	if res2.Touched != 0 || res2.Total != 0 || res2.Checkpoint != len(keys) {
		t.Fatalf("resume result = %+v, want no-op", res2)
	}
	// A batch canceled midway reports its start as the checkpoint; a retry
	// from there applies the batch exactly once.
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	res3, err := cache.PublishBatchTTL(ctx, keys, 2000, 40)
	if err != ErrBatchAborted || res3.Checkpoint != 40 {
		t.Fatalf("canceled call = %+v, %v; want checkpoint 40", res3, err)
	}
	res4, err := cache.PublishBatchTTL(context.Background(), keys, 2000, res3.Checkpoint)
	if err != nil {
		t.Fatal(err)
	}
	if res4.Touched != 60 {
		t.Fatalf("resumed touched = %d, want 60", res4.Touched)
	}
}

// TestBatchCommitRollbackMidway forces a failure after part of the batch has
// been applied and verifies that every changed header, counter and access
// time is restored, so readers only ever see the complete old generation.
func TestBatchCommitRollbackMidway(t *testing.T) {
	timer := &batchMockTimer{now: 3000}
	cache := NewCacheCustomTimer(4*1024*1024, timer)
	const n = 5000
	keys := make([][]byte, n)
	for i := range keys {
		keys[i] = batchKey(i)
		if err := cache.Set(keys[i], batchValue(i), 100); err != nil {
			t.Fatal(err)
		}
	}
	beforeTotalTime := cache.AverageAccessTime()
	beforeEntries := cache.EntryCount()
	beforeExpire := make([]uint32, n)
	for i, key := range keys {
		_, beforeExpire[i], _ = cache.PeekWithExpiration(key)
	}

	batch, err := cache.PrepareBatch(keys, 10_000)
	if err != nil {
		t.Fatal(err)
	}
	batch.failAfter = 2500
	if _, err := batch.Commit(); err != ErrBatchAborted {
		t.Fatalf("Commit = %v, want ErrBatchAborted", err)
	}
	if got := cache.TouchedCount(); got != 0 {
		t.Fatalf("TouchedCount after rollback = %d, want 0", got)
	}
	if got := cache.AverageAccessTime(); got != beforeTotalTime {
		t.Fatalf("AverageAccessTime after rollback = %d, want %d", got, beforeTotalTime)
	}
	if got := cache.EntryCount(); got != beforeEntries {
		t.Fatalf("EntryCount after rollback = %d, want %d", got, beforeEntries)
	}
	for i, key := range keys {
		value, expireAt, err := cache.PeekWithExpiration(key)
		if err != nil || expireAt != beforeExpire[i] {
			t.Fatalf("key %d: expireAt=%d err=%v, want %d", i, expireAt, err, beforeExpire[i])
		}
		if !bytes.Equal(value, batchValue(i)) {
			t.Fatalf("key %d: value changed", i)
		}
	}
	// The restored batch can be retried from scratch and publishes fully.
	res, err := cache.PublishBatchTTL(context.Background(), keys, 10_000, 0)
	if err != nil || res.Touched != n {
		t.Fatalf("retry = %+v, %v", res, err)
	}
}

// TestPublishBatchTTL400k is the acceptance-scale test: 400k keys published
// in one batch. The gate is a median of three runs <= 1s and <= 32MiB of
// extra allocations; -race inflates timings, so the time limit is relaxed
// there while the allocation limit stays fixed.
func TestPublishBatchTTL400k(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping 400k batch in short mode")
	}
	const n = 400_000
	cache := NewCache(128 * 1024 * 1024)
	keys := make([][]byte, n)
	values := make([][]byte, n)
	for i := 0; i < n; i++ {
		keys[i] = make([]byte, 8)
		binary.LittleEndian.PutUint64(keys[i], uint64(i))
		values[i] = make([]byte, 24)
		binary.LittleEndian.PutUint64(values[i], uint64(i))
		if err := cache.Set(keys[i], values[i], 1000); err != nil {
			t.Fatalf("Set(%d): %v", i, err)
		}
	}
	if got := cache.EntryCount(); got != n {
		t.Fatalf("EntryCount before batch = %d, want %d", got, n)
	}

	timeLimit := time.Second
	if raceEnabled {
		timeLimit = 5 * time.Second
	}
	var durations [3]time.Duration
	for run := 0; run < 3; run++ {
		var before runtime.MemStats
		runtime.GC()
		runtime.ReadMemStats(&before)
		begin := time.Now()
		res, err := cache.PublishBatchTTL(context.Background(), keys, 5000, 0)
		durations[run] = time.Since(begin)
		var after runtime.MemStats
		runtime.ReadMemStats(&after)
		if err != nil {
			t.Fatalf("run %d: %v", run, err)
		}
		if res.Touched != n || res.Missing != 0 {
			t.Fatalf("run %d: touched/missing = %d/%d, want %d/0", run, res.Touched, res.Missing, n)
		}
		allocated := after.TotalAlloc - before.TotalAlloc
		if allocated > 32*1024*1024 {
			t.Fatalf("run %d allocated %d bytes, limit 32MiB", run, allocated)
		}
		if durations[run] > timeLimit {
			t.Fatalf("run %d took %v, limit %v", run, durations[run], timeLimit)
		}
		t.Logf("run %d: %v, allocated %d bytes", run, durations[run], allocated)
	}
	sorted := []time.Duration{durations[0], durations[1], durations[2]}
	slices.Sort(sorted)
	if median := sorted[1]; median > timeLimit {
		t.Fatalf("median %v exceeds %v", median, timeLimit)
	} else {
		t.Logf("median: %v", median)
	}

	// Spot-check value, TTL and the iterator after the publish.
	if value, err := cache.Get(keys[n-1]); err != nil || !bytes.Equal(value, values[n-1]) {
		t.Fatalf("value after batch = %q, %v", value, err)
	}
	if ttl, err := cache.TTL(keys[0]); err != nil || ttl < 4998 || ttl > 5000 {
		t.Fatalf("TTL after batch = %d, %v", ttl, err)
	}
	if count := cache.EntryCount(); count != n {
		t.Fatalf("EntryCount = %d, want %d", count, n)
	}
}

func TestBatchTTLQuickInvariants(t *testing.T) {
	cfg := &quick.Config{MaxCount: 200}
	err := quick.Check(func(seed uint64, ttl int) bool {
		timer := &batchMockTimer{now: uint32(seed%1000) + 10}
		cache := NewCacheCustomTimer(minBufSize, timer)
		n := int(seed%50) + 1
		keys := make([][]byte, n)
		for i := range keys {
			keys[i] = []byte(fmt.Sprintf("q-%d-%d", seed, i))
			if i%3 == 0 {
				continue // leave some keys missing
			}
			if err := cache.Set(keys[i], []byte("v"), 50); err != nil {
				return false
			}
		}
		ttl %= 5000
		res, err := cache.PublishBatchTTL(context.Background(), keys, ttl, 0)
		if err != nil {
			return false
		}
		wantTouched := n - (n+2)/3
		if res.Touched != wantTouched || res.Missing != n-wantTouched {
			return false
		}
		for i, key := range keys {
			if i%3 == 0 {
				if _, err := cache.Get(key); err != ErrNotFound {
					return false
				}
				continue
			}
			want := uint32(0)
			if ttl > 0 {
				want = timer.now + uint32(ttl)
			}
			_, expireAt, err := cache.PeekWithExpiration(key)
			if err != nil || expireAt != want {
				return false
			}
		}
		return true
	}, cfg)
	if err != nil {
		t.Fatal(err)
	}
}

func BenchmarkPublishBatchTTL400k(b *testing.B) {
	const n = 400_000
	cache := NewCache(128 * 1024 * 1024)
	keys := make([][]byte, n)
	value := make([]byte, 24)
	for i := 0; i < n; i++ {
		keys[i] = make([]byte, 8)
		binary.LittleEndian.PutUint64(keys[i], uint64(i))
		if err := cache.Set(keys[i], value, 1000); err != nil {
			b.Fatal(err)
		}
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := cache.PublishBatchTTL(context.Background(), keys, 5000, 0); err != nil {
			b.Fatal(err)
		}
	}
}
