package npu

import (
	"context"
	"errors"
	"testing"
)

func TestLockContextReturnsWhenCanceledWhileWaiting(t *testing.T) {
	Lock()
	defer Unlock()

	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if err := LockContext(ctx); !errors.Is(err, context.Canceled) {
		t.Fatalf("LockContext() error = %v, want context.Canceled", err)
	}
}
