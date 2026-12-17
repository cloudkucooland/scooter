// Package npu provides a shared mutex for NPU access across rkllm and rknn.
package npu

import (
	"context"
	"sync"
	"time"
)

var npuMu sync.Mutex

// Lock acquires the global NPU mutex.
func Lock() { npuMu.Lock() }

// LockContext waits for the NPU lock until it is acquired or ctx is canceled.
func LockContext(ctx context.Context) error {
	if ctx == nil {
		ctx = context.Background()
	}
	for {
		if err := ctx.Err(); err != nil {
			return err
		}
		if npuMu.TryLock() {
			return nil
		}
		timer := time.NewTimer(time.Millisecond)
		select {
		case <-ctx.Done():
			timer.Stop()
			return ctx.Err()
		case <-timer.C:
		}
	}
}

// Unlock releases the global NPU mutex.
func Unlock() { npuMu.Unlock() }
