package rknn

import (
	"context"
	"sync"
	"testing"
	"time"

	"codeberg.org/indievisible/scooter/pkg/npu"
)

func TestNPUMutexConcurrencyStress(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	const numWorkers = 10
	const iterations = 100

	var wg sync.WaitGroup
	wg.Add(numWorkers)

	errChan := make(chan error, numWorkers)

	for i := 0; i < numWorkers; i++ {
		go func(workerID int) {
			defer wg.Done()
			for j := 0; j < iterations; j++ {
				select {
				case <-ctx.Done():
					errChan <- ctx.Err()
					return
				default:
				}

				npu.Lock()
				// Simulate brief critical section work
				time.Sleep(1 * time.Millisecond)
				npu.Unlock()
			}
		}(i)
	}

	wg.Wait()
	close(errChan)

	for err := range errChan {
		if err != nil {
			t.Fatalf("concurrency stress test failed or timed out: %v", err)
		}
	}
}

func TestIOBufferCacheConcurrency(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	const numWorkers = 8
	const iterations = 50

	var wg sync.WaitGroup
	wg.Add(numWorkers)

	errChan := make(chan error, numWorkers)

	for i := 0; i < numWorkers; i++ {
		go func(workerID int) {
			defer wg.Done()
			dummyCtx := &RKNNContext{}
			attrs := []TensorAttr{
				{Index: 0, Type: RKNN_TENSOR_FLOAT32, NDims: 4, Dims: [16]uint32{1, 3, 64, 64}, Size: 49152},
			}
			outputs := []TensorAttr{
				{Index: 0, Type: RKNN_TENSOR_FLOAT32, NDims: 4, Dims: [16]uint32{1, 3, 64, 64}, Size: 49152},
			}

			for j := 0; j < iterations; j++ {
				select {
				case <-ctx.Done():
					errChan <- ctx.Err()
					return
				default:
				}

				// Test reuse checks without hardware call
				_ = canReuseIOBuffers(dummyCtx.cachedBuffers, attrs, outputs, nil)
			}
		}(i)
	}

	wg.Wait()
	close(errChan)

	for err := range errChan {
		if err != nil {
			t.Fatalf("buffer cache concurrency test failed: %v", err)
		}
	}
}
