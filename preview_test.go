package freecache

import (
	"bytes"
	"strconv"
	"sync/atomic"
	"testing"
)

// lifecycleTimer is a manually controlled Timer for deterministic lifecycle
// tests. Its time is stored atomically so the concurrent test can advance it
// while readers observe it.
type lifecycleTimer struct {
	now uint32
}

func (t *lifecycleTimer) Now() uint32 { return atomic.LoadUint32(&t.now) }

func (t *lifecycleTimer) set(now uint32) { atomic.StoreUint32(&t.now, now) }

func (t *lifecycleTimer) add(delta uint32) { atomic.AddUint32(&t.now, delta) }

func newLifecycleCache(size int, now uint32) (*Cache, *lifecycleTimer) {
	timer := &lifecycleTimer{now: now}
	return NewCacheCustomTimer(size, timer), timer
}

type previewStage struct {
	name     string
	value    []byte
	err      error
	expireAt uint32
	expired  bool
	gen      Generation
}

func previewSnapshot(cache *Cache, key []byte) previewStage {
	p, err := cache.Preview(key)
	return previewStage{value: p.Value, err: err, expireAt: p.ExpireAt, expired: p.Expired, gen: p.Generation}
}

// TestPreviewLifecycle walks one fixed short-TTL key through alive, expired,
// background cleanup and rewrite, recording the value, expiration time and
// the outcome of the following lookup at every stage.
func TestPreviewLifecycle(t *testing.T) {
	const (
		ttl = 5
		now = uint32(1_700_000_000)
	)
	cache, timer := newLifecycleCache(512*1024, now)
	key := []byte("audit-key")

	// Stage 1: alive. Ordinary Get and the diagnostic preview agree.
	if err := cache.Set(key, []byte("v1"), ttl); err != nil {
		t.Fatalf("Set alive: %v", err)
	}
	alive := previewSnapshot(cache, key)
	if string(alive.value) != "v1" {
		t.Fatalf("alive value = %q, want v1", alive.value)
	}
	if alive.expireAt != now+ttl {
		t.Fatalf("alive expireAt = %d, want %d", alive.expireAt, now+ttl)
	}
	if alive.expired {
		t.Fatal("alive entry reported expired")
	}
	if v, err := cache.Get(key); err != nil || string(v) != "v1" {
		t.Fatalf("Get alive = %q, %v", v, err)
	}

	// Stage 2: at ExpireAt but before any cleanup. Ordinary Get rejects the
	// value, while the diagnostic preview still exposes the last value and its
	// expiry for the same generation, so the audit record does not lose them.
	timer.set(now + ttl)
	pending := previewSnapshot(cache, key)
	if pending.err != nil || string(pending.value) != "v1" || pending.expireAt != now+ttl || !pending.expired {
		t.Fatalf("expired resident preview = %+v; want v1, expireAt=%d, expired", pending, now+ttl)
	}
	if pending.gen != alive.gen {
		t.Fatalf("expiry changed generation from %d to %d without a write", alive.gen, pending.gen)
	}
	if again := previewSnapshot(cache, key); again.err != nil || !bytes.Equal(again.value, pending.value) || again.expireAt != pending.expireAt || again.gen != pending.gen {
		t.Fatalf("repeat observation of expired entry changed: first %+v, second %+v", pending, again)
	}
	if got, err := cache.PreviewAt(key, pending.gen); err != nil || !got.Expired {
		t.Fatalf("PreviewAt expired generation = %+v, %v", got, err)
	}
	if v, err := cache.Get(key); err != ErrNotFound || v != nil {
		t.Fatalf("Get expired = %q, %v; want nil, ErrNotFound", v, err)
	}
	// The ordinary read cleaned the entry up; the diagnostic view is now a
	// stable miss, never a revived old preview.
	expired := previewSnapshot(cache, key)
	if expired.err != ErrNotFound || expired.value != nil || expired.expireAt != 0 {
		t.Fatalf("Preview after Get cleanup = %+v; want empty, ErrNotFound", expired)
	}
	if _, err := cache.Get(key); err != ErrNotFound {
		t.Fatalf("second Get expired: %v, want ErrNotFound", err)
	}
	if again := previewSnapshot(cache, key); again.err != ErrNotFound {
		t.Fatalf("repeat preview = %+v; want ErrNotFound", again)
	}
	if _, err := cache.PreviewAt(key, pending.gen); err != ErrNotFound {
		t.Fatalf("PreviewAt cleaned generation: %v, want ErrNotFound", err)
	}

	// Stage 3: expired and still resident, then cleaned up by background
	// evacuation without any ordinary read.
	timer.set(now + 10)
	if err := cache.Set(key, []byte("v-old"), 1); err != nil {
		t.Fatalf("next write over cleaned entry: %v", err)
	}
	timer.set(now + 11)
	before := previewSnapshot(cache, key)
	if before.err != nil || string(before.value) != "v-old" || !before.expired || before.expireAt != now+11 {
		t.Fatalf("resident expired preview = %+v", before)
	}
	big := bytes.Repeat([]byte("x"), 200)
	cleaned := false
	for i := 0; i < 8192; i++ {
		k := []byte("filler-" + strconv.Itoa(i))
		if err := cache.Set(k, big, 0); err != nil {
			t.Fatalf("filler Set: %v", err)
		}
		if p := previewSnapshot(cache, key); p.err == ErrNotFound {
			cleaned = true
			break
		}
	}
	if !cleaned {
		t.Fatal("expired entry was never cleaned up by evacuation")
	}
	after := previewSnapshot(cache, key)
	if after.err != ErrNotFound || after.value != nil || after.expireAt != 0 {
		t.Fatalf("Preview after cleanup = %+v; want empty, ErrNotFound", after)
	}
	if v, err := cache.Get(key); err != ErrNotFound || v != nil {
		t.Fatalf("Get after cleanup = %q, %v; want nil, ErrNotFound", v, err)
	}

	// Stage 4: rewrite. The preview comes from the new value and new expiry,
	// never the cleaned-up one.
	timer.set(now + 100)
	if err := cache.Set(key, []byte("v2"), ttl); err != nil {
		t.Fatalf("rewrite Set: %v", err)
	}
	rewritten := previewSnapshot(cache, key)
	if rewritten.err != nil || string(rewritten.value) != "v2" {
		t.Fatalf("rewritten = %+v; want v2", rewritten)
	}
	wantExpire := timer.Now() + ttl
	if rewritten.expireAt != wantExpire {
		t.Fatalf("rewritten expireAt = %d, want %d", rewritten.expireAt, wantExpire)
	}
	if rewritten.expired {
		t.Fatal("rewritten entry reported expired")
	}
	if rewritten.gen == alive.gen {
		t.Fatalf("rewrite reused generation %d", rewritten.gen)
	}
	if v, err := cache.Get(key); err != nil || string(v) != "v2" {
		t.Fatalf("Get rewritten = %q, %v", v, err)
	}

	// Next write over the rewritten entry succeeds and is auditable.
	timer.set(now + 200)
	if err := cache.Set(key, []byte("v3"), ttl); err != nil {
		t.Fatalf("next write over rewritten entry: %v", err)
	}
	final := previewSnapshot(cache, key)
	if final.err != nil || string(final.value) != "v3" || final.gen == rewritten.gen || final.expireAt != timer.Now()+ttl {
		t.Fatalf("preview after next write = %+v", final)
	}

	t.Logf("alive:      value=%q expireAt=%d expired=%v", alive.value, alive.expireAt, alive.expired)
	t.Logf("expired:    value=%q expireAt=%d expired=%v", pending.value, pending.expireAt, pending.expired)
	t.Logf("after get:  value=%q expireAt=%d expired=%v err=%v", expired.value, expired.expireAt, expired.expired, expired.err)
	t.Logf("after evac: value=%q expireAt=%d expired=%v err=%v", after.value, after.expireAt, after.expired, after.err)
	t.Logf("rewritten:  value=%q expireAt=%d expired=%v", rewritten.value, rewritten.expireAt, rewritten.expired)
	t.Logf("next write: value=%q expireAt=%d expired=%v", final.value, final.expireAt, final.expired)
}

// TestPreviewExpiredResident checks that a resident expired entry is still
// observable by Preview (last value and non-zero expiry) and that ordinary
// reads keep rejecting it.
func TestPreviewExpiredResident(t *testing.T) {
	cache, timer := newLifecycleCache(512*1024, 5000)
	key := []byte("resident")
	if err := cache.Set(key, []byte("old"), 3); err != nil {
		t.Fatal(err)
	}
	p, err := cache.Preview(key)
	if err != nil || p.Expired || p.ExpireAt != 5003 || string(p.Value) != "old" {
		t.Fatalf("alive preview = %+v, %v", p, err)
	}

	timer.set(5003)
	// Repeated diagnostics before any ordinary read are stable and keep the
	// last value and expiry visible.
	for i := 0; i < 50; i++ {
		p, err := cache.Preview(key)
		if err != nil {
			t.Fatalf("observation %d: %v", i, err)
		}
		if !p.Expired || string(p.Value) != "old" || p.ExpireAt != 5003 {
			t.Fatalf("observation %d changed: %+v", i, p)
		}
	}
	// A preview must not extend the lifetime: the ordinary read still
	// rejects, and its cleanup makes the diagnostic view a stable miss.
	if v, err := cache.Get(key); err != ErrNotFound || v != nil {
		t.Fatalf("Get = %q, %v; want nil, ErrNotFound", v, err)
	}
	for i := 0; i < 10; i++ {
		if p, err := cache.Preview(key); err != ErrNotFound || p.Value != nil || p.ExpireAt != 0 {
			t.Fatalf("Preview after cleanup %d = %+v, %v; want empty, ErrNotFound", i, p, err)
		}
	}
}

// TestPreviewGeneration checks that a preview token is only valid for the
// write it was observed from.
func TestPreviewGeneration(t *testing.T) {
	cache, _ := newLifecycleCache(512*1024, 1000)
	key := []byte("gen-key")
	if err := cache.Set(key, []byte("v1"), 0); err != nil {
		t.Fatal(err)
	}
	p1, err := cache.Preview(key)
	if err != nil {
		t.Fatal(err)
	}
	if p1.Generation == 0 {
		t.Fatal("generation is zero")
	}
	if got, err := cache.PreviewAt(key, p1.Generation); err != nil || !bytes.Equal(got.Value, []byte("v1")) {
		t.Fatalf("PreviewAt current gen = %q, %v", got.Value, err)
	}

	// In-place overwrite (same capacity) advances the generation.
	if err := cache.Set(key, []byte("v2"), 0); err != nil {
		t.Fatal(err)
	}
	p2, err := cache.Preview(key)
	if err != nil {
		t.Fatal(err)
	}
	if p2.Generation == p1.Generation {
		t.Fatalf("overwrite kept generation %d", p1.Generation)
	}
	if _, err := cache.PreviewAt(key, p1.Generation); err != ErrStaleGeneration {
		t.Fatalf("PreviewAt old gen: %v, want ErrStaleGeneration", err)
	}
	got, err := cache.PreviewAt(key, p2.Generation)
	if err != nil || string(got.Value) != "v2" {
		t.Fatalf("PreviewAt new gen = %q, %v; want v2", got.Value, err)
	}

	// Rewriting with a larger value moves the entry to a new offset; the
	// pointer must track the generation of the new write.
	if err := cache.Set(key, []byte("v2-larger-value"), 0); err != nil {
		t.Fatal(err)
	}
	p3, err := cache.Preview(key)
	if err != nil || string(p3.Value) != "v2-larger-value" {
		t.Fatalf("Preview after grow = %q, %v", p3.Value, err)
	}
	if p3.Generation == p2.Generation {
		t.Fatalf("grow kept generation %d", p2.Generation)
	}
	if _, err := cache.PreviewAt(key, p2.Generation); err != ErrStaleGeneration {
		t.Fatalf("PreviewAt pre-grow gen: %v, want ErrStaleGeneration", err)
	}

	// Delete then rewrite: the old token is stale, and the preview is the new
	// value, never the deleted one.
	if !cache.Del(key) {
		t.Fatal("Del should report affected")
	}
	if _, err := cache.Preview(key); err != ErrNotFound {
		t.Fatalf("Preview after Del: %v, want ErrNotFound", err)
	}
	if _, err := cache.PreviewAt(key, p3.Generation); err != ErrNotFound {
		t.Fatalf("PreviewAt deleted gen: %v, want ErrNotFound", err)
	}
	if err := cache.Set(key, []byte("v3"), 0); err != nil {
		t.Fatal(err)
	}
	p4, err := cache.PreviewAt(key, p3.Generation)
	if err != ErrStaleGeneration || p4.Value != nil {
		t.Fatalf("PreviewAt reinserted old gen = %+v, %v; want empty, ErrStaleGeneration", p4, err)
	}
	if got, err := cache.Preview(key); err != nil || string(got.Value) != "v3" {
		t.Fatalf("Preview after rewrite = %q, %v; want v3", got.Value, err)
	}
}

// TestPreviewTouchAdvancesGeneration checks that extending an entry's
// expiration, which changes what the audit record reports, invalidates an
// earlier preview token.
func TestPreviewTouchAdvancesGeneration(t *testing.T) {
	cache, timer := newLifecycleCache(512*1024, 3000)
	key := []byte("touch-key")
	if err := cache.Set(key, []byte("v"), 10); err != nil {
		t.Fatal(err)
	}
	p, err := cache.Preview(key)
	if err != nil {
		t.Fatal(err)
	}
	timer.add(5)
	if err := cache.Touch(key, 20); err != nil {
		t.Fatal(err)
	}
	q, err := cache.Preview(key)
	if err != nil {
		t.Fatal(err)
	}
	if q.Expired || q.ExpireAt != 3025 {
		t.Fatalf("preview after Touch = %+v; want expireAt=3025", q)
	}
	if q.Generation == p.Generation {
		t.Fatalf("Touch kept generation %d", p.Generation)
	}
	if _, err := cache.PreviewAt(key, p.Generation); err != ErrStaleGeneration {
		t.Fatalf("PreviewAt pre-Touch gen: %v, want ErrStaleGeneration", err)
	}
	// Touch on an expired entry removes it, so the old token is a miss.
	timer.set(3025)
	if err := cache.Touch(key, 20); err != ErrNotFound {
		t.Fatalf("Touch expired = %v, want ErrNotFound", err)
	}
	if _, err := cache.PreviewAt(key, q.Generation); err != ErrNotFound {
		t.Fatalf("PreviewAt after Touch cleanup: %v, want ErrNotFound", err)
	}
}

// TestPreviewOrdinaryReadsUnchanged pins the Get rules this change must not
// alter: counters and expiry handling stay identical.
func TestPreviewOrdinaryReadsUnchanged(t *testing.T) {
	cache, timer := newLifecycleCache(512*1024, 9000)
	key := []byte("counters")
	if err := cache.Set(key, []byte("v"), 2); err != nil {
		t.Fatal(err)
	}

	// Preview does not touch hit/miss counters.
	before := cache.LookupCount()
	if _, err := cache.Preview(key); err != nil {
		t.Fatal(err)
	}
	if cache.LookupCount() != before {
		t.Fatalf("Preview changed lookup counters: %d -> %d", before, cache.LookupCount())
	}

	if _, err := cache.Get(key); err != nil {
		t.Fatal(err)
	}
	if got := cache.HitCount(); got != 1 {
		t.Fatalf("hit count = %d, want 1", got)
	}
	// A preview alone must not keep an expired entry readable.
	timer.add(2)
	if _, err := cache.Preview(key); err != nil {
		t.Fatalf("Preview of expired resident: %v", err)
	}
	if _, err := cache.Get(key); err != ErrNotFound {
		t.Fatalf("Get = %v, want ErrNotFound", err)
	}
	if got := cache.ExpiredCount(); got != 1 {
		t.Fatalf("expired count = %d, want 1", got)
	}
	if _, err := cache.Preview(key); err != ErrNotFound {
		t.Fatalf("Preview after Get cleanup = %v, want ErrNotFound", err)
	}
}

// TestPreviewConcurrentLifecycle exercises the transitions under concurrent
// diagnostic observation and ordinary reads; run with -race to check that the
// new entry pointer field is never written in place.
func TestPreviewConcurrentLifecycle(t *testing.T) {
	cache, timer := newLifecycleCache(256*1024, 7000)
	key := []byte("hot-key")
	stop := make(chan struct{})
	done := make(chan struct{})

	go func() {
		defer close(done)
		for {
			select {
			case <-stop:
				return
			default:
			}
			if v, err := cache.Get(key); err == nil {
				switch string(v) {
				case "a", "b", "final":
				default:
					t.Errorf("Get returned unexpected value %q", v)
					return
				}
			}
		}
	}()

	for i := 0; i < 2000; i++ {
		v := []byte("a")
		if i%2 == 1 {
			v = []byte("b")
		}
		if err := cache.Set(key, v, 1); err != nil {
			t.Fatalf("Set: %v", err)
		}
		p, err := cache.Preview(key)
		if err != nil {
			t.Fatalf("Preview: %v", err)
		}
		q, err := cache.PreviewAt(key, p.Generation)
		if err == nil && string(q.Value) != string(p.Value) {
			t.Fatalf("PreviewAt value %q != Preview value %q", q.Value, p.Value)
		} else if err != nil && err != ErrStaleGeneration && err != ErrNotFound {
			t.Fatalf("PreviewAt: %v", err)
		}
		timer.add(1)
	}
	if err := cache.Set(key, []byte("final"), 0); err != nil {
		t.Fatal(err)
	}
	close(stop)
	<-done
	if v, err := cache.Get(key); err != nil || string(v) != "final" {
		t.Fatalf("final Get = %q, %v", v, err)
	}
}
