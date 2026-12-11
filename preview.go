package freecache

// Generation identifies a single write incarnation of a cache entry within
// one cache. Every Set (and every successful Touch, which rewrites the
// expiration) creates a new generation, even when the value is overwritten in
// place. A generation is not reused until the segment's 2^32-entry counter
// wraps, which is far beyond the lifetime of any practical cache process.
//
// A token is only meaningful together with the key it was observed for: pass
// it back to PreviewAt to check that the value you are about to use is still
// the value you observed.
type Generation uint64

// Preview is a non-destructive diagnostic snapshot of a cache entry.
//
// Unlike Get, a Preview does not update access time or any counter and does
// not reject an expired entry. It keeps the last written Value and its
// ExpireAt observable while the entry is still resident, marking Expired when
// the current time has reached ExpireAt. A normal Get still rejects an expired
// entry and cleans it up, after which Preview reports ErrNotFound and the
// expired value never reappears.
//
// ExpireAt is the absolute unix second at which the entry expires, or 0 for an
// entry without expiry.
type Preview struct {
	Value      []byte
	ExpireAt   uint32
	Generation Generation
	Expired    bool
}

// Preview returns a diagnostic snapshot of key or a not found error.
//
// It observes the entry without changing hit/miss counters, access time or
// expiry state: an entry that has expired but has not been cleaned up yet is
// returned with Expired set, so callers can still see the last value and its
// expiration time. Passing the same key through alive, expired and rewritten
// states therefore yields a single, coherent audit record.
//
// Once a normal read or the background evacuation removes the entry, Preview
// returns ErrNotFound: the old value is never served again.
func (cache *Cache) Preview(key []byte) (p Preview, err error) {
	hashVal := hashFunc(key)
	segID := hashVal & segmentAndOpVal
	cache.locks[segID].Lock()
	p, err = cache.segments[segID].preview(key, hashVal, 0, false)
	cache.locks[segID].Unlock()
	return
}

// PreviewAt returns a diagnostic snapshot of key only if the entry still
// belongs to gen, the generation returned by an earlier Preview.
//
// It returns ErrStaleGeneration if the entry was overwritten by a later write
// or the key was deleted and written again, and ErrNotFound if the entry was
// cleaned up (expired and removed, or evicted). A non-nil error therefore means
// that the earlier snapshot must not be used: it no longer describes what the
// cache holds for that key.
func (cache *Cache) PreviewAt(key []byte, gen Generation) (p Preview, err error) {
	hashVal := hashFunc(key)
	segID := hashVal & segmentAndOpVal
	cache.locks[segID].Lock()
	p, err = cache.segments[segID].preview(key, hashVal, gen, true)
	cache.locks[segID].Unlock()
	return
}
