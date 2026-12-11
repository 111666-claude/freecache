package freecache

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"reflect"
	"sync"
	"testing"
)

// batchReadClock is a deterministic seconds clock for batch reader tests.
type batchReadClock struct {
	now uint32
}

func (c *batchReadClock) Now() uint32 { return c.now }

const (
	brT0        uint32 = 2_000_000_000
	brReadNow   uint32 = brT0 + 100
	brDupCount         = 32
	brPrefixLen        = 12
	brDupStart         = brPrefixLen
	brDupEnd           = brPrefixLen + brDupCount // 44, first tail position
)

func brDupValue() []byte { return bytes.Repeat([]byte("D"), 16) }

type brEntry struct {
	key string
	val []byte
	ttl int
	at  uint32
}

// brEntries seeds the independent fixture. Entries stamped at brT0 are
// created first; the short-TTL keys meant to be live at brReadNow are stamped
// at brReadNow so their expiration windows are deterministic.
func brEntries() []brEntry {
	return []brEntry{
		{key: "dup", val: brDupValue(), ttl: 3600, at: brT0},
		{key: "n0", val: []byte("v-n0-never"), ttl: 0, at: brT0},
		{key: "n1", val: []byte("v-n1-long!!"), ttl: 3600, at: brT0},
		{key: "old", val: []byte("old-value-xx"), ttl: 1, at: brT0},
		{key: "n3", val: []byte("v-n3-long!!"), ttl: 3600, at: brT0},
		{key: "old2", val: []byte("old2-value!"), ttl: 1, at: brT0},

		{key: "n2", val: []byte("v-n2-short"), ttl: 7, at: brReadNow},
		{key: "big", val: bytes.Repeat([]byte("B"), 200), ttl: 60, at: brReadNow},
		{key: "tail0", val: []byte("tail-zero!!"), ttl: 0, at: brReadNow},
		{key: "tail1", val: []byte("tail-one!!!"), ttl: 3600, at: brReadNow},
		{key: "tail2", val: []byte("tail-two!!!"), ttl: 5, at: brReadNow},
	}
}

// brPrefixNames interleaves normal, missing, expired and repeated reads
// before the 32 duplicate keys.
var brPrefixNames = []string{
	"n0",     // 0  normal, no expiry
	"miss-1", // 1  missing
	"n1",     // 2  normal, long TTL
	"old",    // 3  expired on first sight (deleted, ExpiredCount++)
	"n2",     // 4  normal, short TTL seeded at brReadNow
	"miss-2", // 5  missing
	"n3",     // 6  normal
	"big",    // 7  normal, 200-byte value (capacity boundary)
	"n0",     // 8  normal duplicate of an earlier key
	"old",    // 9  the expired entry was already removed -> plain miss
	"miss-1", // 10 missing repeat
	"n2",     // 11 normal repeat
}

var brTailNames = []string{
	"tail0",  // 44 normal (also the key targeted by the canceled probe)
	"miss-3", // 45 missing
	"old2",   // 46 expired on first sight
	"tail1",  // 47 normal
	"tail2",  // 48 normal, short TTL
	"dup",    // 49 normal duplicate after the cancel boundary
	"old",    // 50 removed long ago -> plain miss
	"big",    // 51 large normal repeat
	"tail2",  // 52 normal repeat
	"miss-2", // 53 missing repeat
}

func brNames() []string {
	names := make([]string, 0, brPrefixLen+brDupCount+len(brTailNames))
	names = append(names, brPrefixNames...)
	for i := 0; i < brDupCount; i++ {
		names = append(names, "dup")
	}
	names = append(names, brTailNames...)
	return names
}

// brLiveTable is the independent key table for every position that must
// succeed at read time.
func brLiveTable() map[string]struct {
	val []byte
	exp uint32
} {
	return map[string]struct {
		val []byte
		exp uint32
	}{
		"dup":   {brDupValue(), brT0 + 3600},
		"n0":    {[]byte("v-n0-never"), 0},
		"n1":    {[]byte("v-n1-long!!"), brT0 + 3600},
		"n2":    {[]byte("v-n2-short"), brReadNow + 7},
		"n3":    {[]byte("v-n3-long!!"), brT0 + 3600},
		"big":   {bytes.Repeat([]byte("B"), 200), brReadNow + 60},
		"tail0": {[]byte("tail-zero!!"), 0},
		"tail1": {[]byte("tail-one!!!"), brReadNow + 3600},
		"tail2": {[]byte("tail-two!!!"), brReadNow + 5},
	}
}

func brSeed(t *testing.T, cache *Cache, clock *batchReadClock) {
	t.Helper()
	for _, e := range brEntries() {
		clock.now = e.at
		if err := cache.Set([]byte(e.key), e.val, e.ttl); err != nil {
			t.Fatalf("seed %q: %v", e.key, err)
		}
	}
	clock.now = brReadNow
}

type brCounters struct {
	Hits    int64
	Misses  int64
	Expired int64
	Entries int64
	Touched int64
}

func brSnapshot(c *Cache) brCounters {
	return brCounters{
		Hits:    c.HitCount(),
		Misses:  c.MissCount(),
		Expired: c.ExpiredCount(),
		Entries: c.EntryCount(),
		Touched: c.TouchedCount(),
	}
}

type brPosTrace struct {
	Name      string
	Value     []byte // stable copy taken while driving
	ExpireAt  uint32
	NotFound  bool
	Committed int
	Counters  brCounters
}

type brTrace struct {
	Positions        []brPosTrace
	CancelIsCanceled bool
	CancelPosition   int
	CancelCommitted  int
	CancelCounters   brCounters
	Final            brCounters
	DupPointers      []uintptr
}

// driveBrLifecycle runs the fixed sequence: interleaved prefix, 32 contiguous
// duplicate keys, one cancellation probe at the boundary, then a resumed tail
// on the same reader and arena. It returns the cache/reader so the caller can
// perform post-run writes and inspect retained arena slices.
func driveBrLifecycle(t *testing.T) (*Cache, *BatchReader, brTrace, [][]byte) {
	t.Helper()
	clock := &batchReadClock{now: brT0}
	cache := NewCacheCustomTimer(1024*1024, clock)
	brSeed(t, cache, clock)

	names := brNames()
	keys := make([][]byte, len(names))
	for i, name := range names {
		keys[i] = []byte(name)
	}
	arena := make([]byte, 0, 1<<16)
	reader := cache.NewBatchReader(keys, arena)

	ctx, cancel := context.WithCancel(context.Background())
	trace := brTrace{Positions: make([]brPosTrace, 0, len(names))}
	valuesByPos := make([][]byte, len(names))

	step := func(i int, callCtx context.Context) {
		v, expireAt, err := reader.Next(callCtx)
		pt := brPosTrace{
			Name:      names[i],
			ExpireAt:  expireAt,
			Committed: len(reader.Committed()),
			Counters:  brSnapshot(cache),
		}
		if err != nil {
			if !errors.Is(err, ErrNotFound) {
				t.Fatalf("position %d (%q): unexpected error %v", i, names[i], err)
			}
			pt.NotFound = true
		} else {
			pt.Value = append([]byte(nil), v...)
			valuesByPos[i] = v // retain the arena-backed slice itself
		}
		trace.Positions = append(trace.Positions, pt)
	}

	for i := 0; i < brDupEnd; i++ {
		step(i, ctx)
	}

	// The mandated single cancellation immediately after the 32 duplicates.
	cancel()
	_, _, cancelErr := reader.Next(ctx)
	trace.CancelIsCanceled = errors.Is(cancelErr, context.Canceled)
	trace.CancelPosition = reader.Position()
	trace.CancelCommitted = len(reader.Committed())
	trace.CancelCounters = brSnapshot(cache)

	// Continue on the same reader with a live context: the pending tail0
	// position is read exactly once, no position is repeated or skipped.
	bg := context.Background()
	for i := brDupEnd; i < len(names); i++ {
		step(i, bg)
	}

	trace.Final = brSnapshot(cache)
	for i := brDupStart; i < brDupEnd; i++ {
		trace.DupPointers = append(trace.DupPointers, reflect.ValueOf(valuesByPos[i]).Pointer())
	}
	return cache, reader, trace, valuesByPos
}

// driveBrReference runs the identical fixed sequence through the public
// single-key GetWithExpiration entry on an independently seeded cache.
func driveBrReference(t *testing.T) ([][]byte, []uint32, []error, brCounters, []brCounters) {
	t.Helper()
	clock := &batchReadClock{now: brT0}
	ref := NewCacheCustomTimer(1024*1024, clock)
	brSeed(t, ref, clock)

	names := brNames()
	values := make([][]byte, len(names))
	expires := make([]uint32, len(names))
	errs := make([]error, len(names))
	var phases []brCounters
	for i, name := range names {
		v, exp, err := ref.GetWithExpiration([]byte(name))
		values[i] = append([]byte(nil), v...)
		expires[i] = exp
		errs[i] = err
		if i == brPrefixLen-1 || i == brDupEnd-1 || i == len(names)-1 {
			phases = append(phases, brSnapshot(ref))
		}
	}
	return values, expires, errs, brSnapshot(ref), phases
}

// TestBatchReaderLifecycle is the core acceptance scenario: the fixed
// interleaved sequence (normal, missing, expired, capacity-sized value and
// cancellation), 32 contiguous duplicate keys followed by one cancel, stable
// completed results under later writes, and exact resume coverage.
func TestBatchReaderLifecycle(t *testing.T) {
	cache, reader, trace, valuesByPos := driveBrLifecycle(t)
	names := brNames()
	live := brLiveTable()

	// --- cancellation boundary -------------------------------------------
	if !trace.CancelIsCanceled {
		t.Fatalf("cancel probe error is not context.Canceled")
	}
	if trace.CancelPosition != brDupEnd {
		t.Fatalf("Position after canceled call = %d, want %d (position must not advance)",
			trace.CancelPosition, brDupEnd)
	}
	lastDup := trace.Positions[brDupEnd-1].Counters
	if trace.CancelCounters != lastDup {
		t.Fatalf("cancellation polluted statistics:\nafter 32 dups: %+v\nafter cancel:  %+v",
			lastDup, trace.CancelCounters)
	}
	if trace.CancelCommitted != trace.Positions[brDupEnd-1].Committed {
		t.Fatalf("arena length changed on cancellation: cancel probe %d vs after 32 dups %d",
			trace.CancelCommitted, trace.Positions[brDupEnd-1].Committed)
	}

	// --- coverage and exhaustion -----------------------------------------
	if reader.Position() != len(names) {
		t.Fatalf("final Position = %d, want %d", reader.Position(), len(names))
	}
	if len(trace.Positions) != len(names) {
		t.Fatalf("consumed %d positions, want one result per sequence position %d",
			len(trace.Positions), len(names))
	}
	if _, _, err := reader.Next(context.Background()); !errors.Is(err, ErrBatchDone) {
		t.Fatalf("Next after drain err = %v, want ErrBatchDone", err)
	}

	// --- per-position parity with the independent single-key reference ---
	refValues, refExpires, refErrs, refFinal, refPhases := driveBrReference(t)
	for i, name := range names {
		got := trace.Positions[i]
		if errors.Is(refErrs[i], ErrNotFound) {
			if !got.NotFound {
				t.Errorf("position %d (%q): batch succeeded, single-key reference got %v",
					i, name, refErrs[i])
			}
			if got.ExpireAt != 0 {
				t.Errorf("position %d (%q): error result ExpireAt = %d, want 0", i, name, got.ExpireAt)
			}
			continue
		}
		if got.NotFound {
			t.Fatalf("position %d (%q): batch reported NotFound but reference succeeded", i, name)
		}
		if !bytes.Equal(got.Value, refValues[i]) {
			t.Errorf("position %d (%q): value = %q, single-key = %q", i, name, got.Value, refValues[i])
		}
		if got.ExpireAt != refExpires[i] {
			t.Errorf("position %d (%q): ExpireAt = %d, single-key = %d", i, name, got.ExpireAt, refExpires[i])
		}
		if want, ok := live[name]; ok {
			if !bytes.Equal(got.Value, want.val) {
				t.Errorf("position %d (%q): value = %q, independent table = %q", i, name, got.Value, want.val)
			}
			if got.ExpireAt != want.exp {
				t.Errorf("position %d (%q): ExpireAt = %d, independent table = %d", i, name, got.ExpireAt, want.exp)
			}
		}
	}

	// --- exact, deterministic statistics --------------------------------
	// 45 successful lookups; 9 miss-path increments (5 never-present keys,
	// 2 reads of old after its expiry deletion, 2 first-sight expirations);
	// 2 expired entries removed; 11 seeded entries minus 2 removed = 9 live;
	// reads never touch TouchedCount.
	wantFinal := brCounters{Hits: 45, Misses: 9, Expired: 2, Entries: 9, Touched: 0}
	if trace.Final != wantFinal {
		t.Errorf("batch final counters = %+v, want %+v", trace.Final, wantFinal)
	}
	if trace.Final != refFinal {
		t.Errorf("batch counters %+v diverge from single-key reference %+v", trace.Final, refFinal)
	}
	batchPhases := []brCounters{
		trace.Positions[brPrefixLen-1].Counters,
		trace.Positions[brDupEnd-1].Counters,
		trace.Final,
	}
	if !reflect.DeepEqual(batchPhases, refPhases) {
		t.Errorf("phase counter trajectory mismatch:\nbatch=%+v\nref= %+v", batchPhases, refPhases)
	}
	if got := cache.TouchedCount(); got != 0 {
		t.Errorf("TouchedCount = %d, want 0 from read-only batch", got)
	}

	// --- buffer length trajectory is deterministic and tightly packed -----
	var committedSum int
	for i, p := range trace.Positions {
		if !p.NotFound {
			committedSum += len(p.Value)
		}
		if p.Committed != committedSum {
			t.Errorf("position %d (%q): Committed length = %d, want running sum %d",
				i, names[i], p.Committed, committedSum)
		}
	}
	if got := len(reader.Committed()); got != committedSum {
		t.Errorf("Committed() len = %d, want packed total %d", got, committedSum)
	}
	var packed bytes.Buffer
	for _, p := range trace.Positions {
		if !p.NotFound {
			_, _ = packed.Write(p.Value)
		}
	}
	if !bytes.Equal(reader.Committed(), packed.Bytes()) {
		t.Error("Committed() is not the concatenation of successful values in order")
	}

	// --- the 32 duplicate results are independent, distinct regions --------
	dupVal := brDupValue()
	if len(trace.DupPointers) != brDupCount {
		t.Fatalf("dup pointer count = %d, want %d", len(trace.DupPointers), brDupCount)
	}
	for i := brDupStart; i < brDupEnd; i++ {
		if v := valuesByPos[i]; !bytes.Equal(v, dupVal) {
			t.Fatalf("dup position %d result changed before later writes: %q", i, v)
		}
	}
	for i := 1; i < len(trace.DupPointers); i++ {
		if trace.DupPointers[i] == trace.DupPointers[i-1] {
			t.Fatalf("dup results %d and %d alias the same arena region", i-1, i)
		}
	}

	// --- later writes (tail reads already advanced the arena; now mutate
	// the cache itself) must not rewrite any completed result ---------------
	if err := cache.Set([]byte("dup"), []byte("mutated-dup-value"), 0); err != nil {
		t.Fatalf("overwrite dup: %v", err)
	}
	if err := cache.Set([]byte("n0"), []byte("mutated-n0-value"), 0); err != nil {
		t.Fatalf("overwrite n0: %v", err)
	}
	if err := cache.Set([]byte("new-after-cancel"), []byte("later-write"), 0); err != nil {
		t.Fatalf("set new key: %v", err)
	}
	for i := range names {
		if trace.Positions[i].NotFound {
			continue
		}
		if !bytes.Equal(valuesByPos[i], trace.Positions[i].Value) {
			t.Fatalf("completed result at position %d (%q) was rewritten by later activity", i, names[i])
		}
	}
	for i := brDupStart; i < brDupEnd; i++ {
		if !bytes.Equal(valuesByPos[i], dupVal) {
			t.Fatalf("the 32 duplicate results were rewritten by the post-cancel Set")
		}
	}
	// The cache genuinely serves the new value, proving retained slices are
	// stable copies/regions rather than live views into the entry.
	if got, _, err := cache.GetWithExpiration([]byte("dup")); err != nil || string(got) != "mutated-dup-value" {
		t.Fatalf("post-write dup = %q, %v; want mutated-dup-value", got, err)
	}
}

// TestBatchReaderDeterministicReplay runs the fixed lifecycle twice on fresh
// fixtures and requires identical per-position outcomes, buffer lengths and
// counter trajectories.
func TestBatchReaderDeterministicReplay(t *testing.T) {
	_, _, first, _ := driveBrLifecycle(t)
	_, _, second, _ := driveBrLifecycle(t)
	// Heap addresses of arena regions are intentionally run-specific; the
	// distinctness property is asserted in TestBatchReaderLifecycle.
	first.DupPointers = nil
	second.DupPointers = nil
	if !reflect.DeepEqual(first, second) {
		t.Fatalf("two replays of the fixed sequence diverged")
	}
}

// TestBatchReaderBufferAliasingFix contrasts the reused-buffer behavior of
// GetWithExpirationAndBuf with the BatchReader arena contract.
func TestBatchReaderBufferAliasingFix(t *testing.T) {
	cache := NewCache(1024 * 1024)
	k1, k2 := []byte("alias-k1"), []byte("alias-k2")
	v1 := bytes.Repeat([]byte("1"), 32)
	v2 := bytes.Repeat([]byte("2"), 32)
	if err := cache.Set(k1, v1, 0); err != nil {
		t.Fatal(err)
	}
	if err := cache.Set(k2, v2, 0); err != nil {
		t.Fatal(err)
	}

	// The legacy entry point returns slices aliasing the single reused buf:
	// the second read overwrites the first result.
	buf := make([]byte, 0, 64)
	old1, _, err := cache.GetWithExpirationAndBuf(k1, buf)
	if err != nil {
		t.Fatal(err)
	}
	old2, _, err := cache.GetWithExpirationAndBuf(k2, buf)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(old2, v2) {
		t.Fatalf("legacy second result = %q, want %q", old2, v2)
	}
	if bytes.Equal(old1, v1) {
		t.Fatal("precondition failed: legacy aliased first result should have been overwritten")
	}
	if !bytes.Equal(old1, v2) {
		t.Fatalf("legacy aliased first result = %q, want overwritten %q", old1, v2)
	}

	// The batch reader places each result in its own arena region.
	reader := cache.NewBatchReader([][]byte{k1, k2}, make([]byte, 0, 128))
	n1, _, err := reader.Next(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	n2, _, err := reader.Next(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(n1, v1) || !bytes.Equal(n2, v2) {
		t.Fatalf("batch results = %q, %q; want %q, %q", n1, n2, v1, v2)
	}
	if !bytes.Equal(n1, v1) {
		t.Fatal("first batch result was overwritten by the second read")
	}
	if !bytes.Equal(n1, v1) || !bytes.Equal(n2, v2) {
		t.Fatal("batch results changed after draining")
	}
}

// TestBatchReaderCapacityBoundary checks the exact capacity boundary against
// GetWithExpirationAndBuf: cap == len fits; cap == len-1 falls back to a
// private allocation in both entry points.
func TestBatchReaderCapacityBoundary(t *testing.T) {
	for _, n := range []int{1, 7, 64, 256} {
		caps := []int{n - 1, n, n + 1}
		if n > 1 {
			caps = append([]int{0}, caps...)
		}
		for _, c := range caps {
			t.Run(fmt.Sprintf("len%d-cap%d", n, c), func(t *testing.T) {
				clock := &batchReadClock{now: 1000}
				cache := NewCacheCustomTimer(1024*1024, clock)
				key := []byte("cap-key")
				val := bytes.Repeat([]byte("x"), n)
				if err := cache.Set(key, val, 30); err != nil {
					t.Fatal(err)
				}
				const wantExp uint32 = 1030

				refBuf := make([]byte, 0, c)
				refVal, refExp, refErr := cache.GetWithExpirationAndBuf(key, refBuf)
				if refErr != nil || refExp != wantExp || !bytes.Equal(refVal, val) {
					t.Fatalf("single-key buf read = (%q,%d,%v)", refVal, refExp, refErr)
				}

				brBuf := make([]byte, 0, c)
				reader := cache.NewBatchReader([][]byte{key}, brBuf)
				got, exp, err := reader.Next(context.Background())
				if err != nil {
					t.Fatalf("batch read err = %v", err)
				}
				if exp != wantExp {
					t.Errorf("ExpireAt = %d, want %d", exp, wantExp)
				}
				if !bytes.Equal(got, val) {
					t.Errorf("value len %d content mismatch", len(got))
				}
				if reader.Position() != 1 {
					t.Errorf("Position = %d, want 1", reader.Position())
				}
				if _, _, err := reader.Next(context.Background()); !errors.Is(err, ErrBatchDone) {
					t.Errorf("exhausted Next err = %v, want ErrBatchDone", err)
				}
			})
		}
	}
}

// TestBatchReaderStrictCapacityRetry exercises the explicit capacity failure:
// typed error, no position/stat/buffer pollution, then retry with a larger
// buffer succeeds at the same position.
func TestBatchReaderStrictCapacityRetry(t *testing.T) {
	clock := &batchReadClock{now: 1000}
	cache := NewCacheCustomTimer(1024*1024, clock)
	key := []byte("big-cap-key")
	val := bytes.Repeat([]byte("Y"), 128)
	if err := cache.Set(key, val, 10); err != nil {
		t.Fatal(err)
	}

	reader := cache.NewBatchReaderStrict([][]byte{key}, make([]byte, 0, 32))
	v, exp, err := reader.Next(context.Background())
	if !errors.Is(err, ErrBatchBufferTooSmall) {
		t.Fatalf("strict Next err = %v, want ErrBatchBufferTooSmall", err)
	}
	if v != nil {
		t.Errorf("value on capacity failure = %q, want nil", v)
	}
	if exp != 1010 {
		t.Errorf("ExpireAt on capacity failure = %d, want 1010", exp)
	}
	if reader.Position() != 0 {
		t.Errorf("Position after capacity failure = %d, want 0", reader.Position())
	}
	if got := len(reader.Committed()); got != 0 {
		t.Errorf("Committed len after capacity failure = %d, want 0", got)
	}
	if got := cache.HitCount(); got != 0 {
		t.Errorf("HitCount after rejected capacity step = %d, want 0", got)
	}
	if got := cache.MissCount(); got != 0 {
		t.Errorf("MissCount after rejected capacity step = %d, want 0", got)
	}

	// Retry with an adequate arena on the same cursor.
	reader.ReplaceBuffer(make([]byte, 0, 4096))
	v, exp, err = reader.Next(context.Background())
	if err != nil {
		t.Fatalf("retry Next err = %v", err)
	}
	if !bytes.Equal(v, val) || exp != 1010 {
		t.Fatalf("retry result = (%q,%d), want (%q,1010)", v, exp, val)
	}
	if reader.Position() != 1 {
		t.Errorf("Position after retry = %d, want 1", reader.Position())
	}
	if got := cache.HitCount(); got != 1 {
		t.Errorf("HitCount after successful retry = %d, want 1", got)
	}
}

// TestBatchReaderCancelAndResume is the small focused cancellation flow:
// cancel mid-sequence, observe context.Canceled with no advance, then drain
// the same reader to completion without duplication or omission.
func TestBatchReaderCancelAndResume(t *testing.T) {
	cache := NewCache(1024 * 1024)
	keys := [][]byte{[]byte("a"), []byte("b"), []byte("c"), []byte("d")}
	want := map[string][]byte{
		"a": []byte("A-value"),
		"b": []byte("B-value"),
		"c": []byte("C-value"),
		"d": []byte("D-value"),
	}
	for k, v := range want {
		if err := cache.Set([]byte(k), v, 0); err != nil {
			t.Fatal(err)
		}
	}

	reader := cache.NewBatchReader(keys, make([]byte, 0, 512))
	ctx, cancel := context.WithCancel(context.Background())

	a, _, err := reader.Next(ctx)
	if err != nil || !bytes.Equal(a, want["a"]) {
		t.Fatalf("a = %q, %v", a, err)
	}
	b, _, err := reader.Next(ctx)
	if err != nil || !bytes.Equal(b, want["b"]) {
		t.Fatalf("b = %q, %v", b, err)
	}
	if reader.Position() != 2 {
		t.Fatalf("Position = %d, want 2", reader.Position())
	}

	cancel()
	if _, _, err := reader.Next(ctx); !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled Next err = %v, want context.Canceled", err)
	}
	if reader.Position() != 2 {
		t.Fatalf("Position after cancel = %d, want 2", reader.Position())
	}

	// Resume on the same reader with a live context.
	got := map[string][]byte{}
	for reader.Position() < reader.Len() {
		v, _, err := reader.Next(context.Background())
		if err != nil {
			t.Fatalf("resume Next: %v", err)
		}
		idx := reader.Position() - 1
		got[string(keys[idx])] = v
	}
	if len(got) != 2 {
		t.Fatalf("resume produced %d tail results, want 2", len(got))
	}
	if !bytes.Equal(got["c"], want["c"]) || !bytes.Equal(got["d"], want["d"]) {
		t.Fatalf("tail = %q,%q want C,D", got["c"], got["d"])
	}
	// Earlier arena regions survive the tail writes.
	if !bytes.Equal(a, want["a"]) || !bytes.Equal(b, want["b"]) {
		t.Fatal("completed prefix results were rewritten by the resumed reads")
	}
}

// TestBatchReaderResumeFromPosition verifies checkpoint reconstruction and
// boundary clamping for NewBatchReaderFrom.
func TestBatchReaderResumeFromPosition(t *testing.T) {
	cache := NewCache(1024 * 1024)
	names := []string{"k0", "k1", "k2", "k3", "k4", "missing"}
	keys := make([][]byte, len(names))
	for i, name := range names {
		keys[i] = []byte(name)
		if name != "missing" {
			if err := cache.Set(keys[i], []byte("v-"+name), 0); err != nil {
				t.Fatal(err)
			}
		}
	}

	drainFrom := func(from int) []string {
		r := cache.NewBatchReaderFrom(keys, make([]byte, 0, 4096), from)
		var got []string
		for r.Position() < r.Len() {
			v, _, err := r.Next(context.Background())
			idx := r.Position() - 1
			if errors.Is(err, ErrNotFound) {
				got = append(got, names[idx]+":missing")
				continue
			}
			if err != nil {
				t.Fatalf("from=%d pos=%d: %v", from, idx, err)
			}
			got = append(got, names[idx]+"="+string(v))
		}
		return got
	}

	full := drainFrom(0)
	if len(full) != len(names) {
		t.Fatalf("full drain produced %d results, want %d", len(full), len(names))
	}
	tail := drainFrom(3)
	if len(tail) != len(names)-3 {
		t.Fatalf("resume from 3 produced %d results, want %d", len(tail), len(names)-3)
	}
	for i := range tail {
		if tail[i] != full[i+3] {
			t.Fatalf("resume tail[%d] = %q, full[%d] = %q", i, tail[i], i+3, full[i+3])
		}
	}

	if r := cache.NewBatchReaderFrom(keys, nil, -1); r.Position() != 0 {
		t.Errorf("from=-1 Position = %d, want 0", r.Position())
	}
	if r := cache.NewBatchReaderFrom(keys, nil, len(keys)+10); r.Position() != len(keys) {
		t.Errorf("from=len+10 Position = %d, want %d", r.Position(), len(keys))
	}
	if _, _, err := cache.NewBatchReaderFrom(keys, nil, len(keys)+10).Next(context.Background()); !errors.Is(err, ErrBatchDone) {
		t.Errorf("clamped reader Next err = %v, want ErrBatchDone", err)
	}
	if _, _, err := cache.NewBatchReader(nil, nil).Next(context.Background()); !errors.Is(err, ErrBatchDone) {
		t.Errorf("nil sequence Next err = %v, want ErrBatchDone", err)
	}
}

// TestBatchReaderConcurrent exercises independent cursors against a cache
// that is simultaneously mutated, under the race detector in CI.
func TestBatchReaderConcurrent(t *testing.T) {
	cache := NewCache(minBufSize)
	const n = 200
	keys := make([][]byte, n)
	for i := 0; i < n; i++ {
		keys[i] = []byte(fmt.Sprintf("ck-%04d", i))
		if err := cache.Set(keys[i], []byte(fmt.Sprintf("v-%04d", i)), 0); err != nil {
			t.Fatal(err)
		}
	}

	var wg sync.WaitGroup
	for g := 0; g < 4; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			buf := make([]byte, 0, 512)
			for round := 0; round < 10; round++ {
				r := cache.NewBatchReader(keys, buf)
				for r.Position() < r.Len() {
					v, _, err := r.Next(context.Background())
					if err != nil && !errors.Is(err, ErrNotFound) {
						t.Errorf("reader round %d: %v", round, err)
						return
					}
					_ = v
				}
			}
		}()
	}
	for g := 0; g < 4; g++ {
		wg.Add(1)
		go func(g int) {
			defer wg.Done()
			for i := 0; i < 1000; i++ {
				key := []byte(fmt.Sprintf("ck-%04d", i%n))
				if i%2 == 0 {
					_ = cache.Set(key, []byte("writer"), 0)
				} else {
					_ = cache.Del(key)
				}
			}
		}(g)
	}
	wg.Wait()
}

// TestBatchReaderNextAllocs asserts that a single Next step on an
// adequately-sized arena performs no heap allocation, preserving the
// zero-allocation buffer-reuse property of GetWithBuf.
func TestBatchReaderNextAllocs(t *testing.T) {
	cache := NewCache(64 * 1024 * 1024)
	const n = 10000
	keys := make([][]byte, n)
	for i := 0; i < n; i++ {
		keys[i] = []byte(fmt.Sprintf("ak-%04d", i))
		if err := cache.Set(keys[i], make([]byte, 16), 0); err != nil {
			t.Fatal(err)
		}
	}
	r := cache.NewBatchReader(keys, make([]byte, 0, n*16))
	allocs := testing.AllocsPerRun(100, func() {
		v, _, err := r.Next(context.Background())
		if err != nil || len(v) != 16 {
			t.Fatalf("Next = (%v, %v), want 16-byte value", v, err)
		}
	})
	if allocs != 0 {
		t.Errorf("BatchReader.Next allocations per step = %.2f, want 0", allocs)
	}
}

func BenchmarkBatchReaderArenaDrain(b *testing.B) {
	cache := NewCache(256 * 1024 * 1024)
	const n = 4096
	keys := make([][]byte, n)
	for i := 0; i < n; i++ {
		var k [8]byte
		binary.LittleEndian.PutUint64(k[:], uint64(i))
		keys[i] = append([]byte(nil), k[:]...)
		if err := cache.Set(keys[i], make([]byte, 64), 0); err != nil {
			b.Fatal(err)
		}
	}
	arena := make([]byte, 0, n*64)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		r := cache.NewBatchReader(keys, arena)
		for r.Position() < r.Len() {
			v, _, err := r.Next(context.Background())
			if err != nil {
				b.Fatal(err)
			}
			_ = v
		}
	}
}
