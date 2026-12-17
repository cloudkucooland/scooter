package rknn

import (
	"context"
	"encoding/binary"
	"errors"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"testing"
	"time"
	"unsafe"
)

func testTensorMemory(size int) (*TensorMem, []byte) {
	buffer := make([]byte, size)
	return &TensorMem{VirtAddr: unsafe.Pointer(&buffer[0]), Size: uint32(size)}, buffer
}

func TestRebindCachedIOBuffersRestoresBindingsAfterFailure(t *testing.T) {
	oldInput := TensorAttr{Index: 0, Type: RKNN_TENSOR_FLOAT32, Size: 4, Scale: 1}
	oldOutput := TensorAttr{Index: 0, Type: RKNN_TENSOR_FLOAT32, Size: 4, Scale: 2}
	b := &ioBuffers{
		inputsAttr:  []TensorAttr{oldInput},
		outputsAttr: []TensorAttr{oldOutput},
		inMems:      []*TensorMem{{Size: 4}},
		outMems:     []*TensorMem{{Size: 4}},
	}
	newInput := oldInput
	newInput.Scale = 3
	newOutput := oldOutput
	newOutput.Scale = 4
	setErr := errors.New("injected bind failure")
	calls := 0
	rollbackOK, err := rebindCachedIOBuffers(b, []TensorAttr{newInput}, []TensorAttr{newOutput}, nil, func(_ *TensorMem, attr *TensorAttr) error {
		calls++
		if calls == 2 {
			return setErr
		}
		return nil
	})
	if rollbackOK != true {
		t.Fatal("rollbackOK = false, want true")
	}
	if !errors.Is(err, setErr) {
		t.Fatalf("error = %v, want wrapped injected error", err)
	}
	if calls != 4 {
		t.Fatalf("SetIOMem calls = %d, want 4 including both restores", calls)
	}
	if b.inputsAttr[0] != oldInput || b.outputsAttr[0] != oldOutput {
		t.Fatalf("cached attrs changed after failed rebind: inputs=%+v outputs=%+v", b.inputsAttr, b.outputsAttr)
	}
}

func TestRebindCachedIOBuffersReportsRollbackFailure(t *testing.T) {
	b := &ioBuffers{
		inputsAttr:  []TensorAttr{{Index: 0, Type: RKNN_TENSOR_FLOAT32, Size: 4}},
		outputsAttr: []TensorAttr{{Index: 0, Type: RKNN_TENSOR_FLOAT32, Size: 4}},
		inMems:      []*TensorMem{{Size: 4}},
		outMems:     []*TensorMem{{Size: 4}},
	}
	setErr := errors.New("bind failure")
	rollbackErr := errors.New("restore failure")
	calls := 0
	rollbackOK, err := rebindCachedIOBuffers(b, []TensorAttr{{Index: 0, Type: RKNN_TENSOR_FLOAT32, Size: 4, Scale: 1}}, []TensorAttr{{Index: 0, Type: RKNN_TENSOR_FLOAT32, Size: 4, Scale: 1}}, nil, func(_ *TensorMem, _ *TensorAttr) error {
		calls++
		switch calls {
		case 2:
			return setErr
		case 3:
			return rollbackErr
		default:
			return nil
		}
	})
	if rollbackOK {
		t.Fatal("rollbackOK = true, want false")
	}
	if !errors.Is(err, setErr) || !errors.Is(err, rollbackErr) {
		t.Fatalf("error = %v, want both bind and restore errors", err)
	}
}

func TestContextBufferLeaseSerializesCallers(t *testing.T) {
	ctx := &RKNNContext{}
	releaseFirst, err := acquireContextBufferLease(context.Background(), ctx)
	if err != nil {
		t.Fatal(err)
	}
	acquired := make(chan struct{})
	continueSecond := make(chan struct{})
	go func() {
		releaseSecond, err := acquireContextBufferLease(context.Background(), ctx)
		if err != nil {
			return
		}
		close(acquired)
		<-continueSecond
		releaseSecond()
	}()
	select {
	case <-acquired:
		t.Fatal("second caller acquired the context buffer lease before release")
	default:
	}
	releaseFirst()
	<-acquired
	close(continueSecond)
}

func TestContextBufferLeaseCanBeCanceledWhileWaiting(t *testing.T) {
	ctx := &RKNNContext{}
	releaseFirst, err := acquireContextBufferLease(context.Background(), ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer releaseFirst()

	waitCtx, cancel := context.WithCancel(context.Background())
	defer cancel()
	result := make(chan error, 1)
	go func() {
		_, err := acquireContextBufferLease(waitCtx, ctx)
		result <- err
	}()
	select {
	case err := <-result:
		t.Fatalf("lease acquisition returned before cancellation while lease was held: %v", err)
	case <-time.After(20 * time.Millisecond):
	}
	cancel()

	select {
	case err := <-result:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("lease acquisition error = %v, want context.Canceled", err)
		}
	case <-time.After(time.Second):
		t.Fatal("lease acquisition did not return after cancellation")
	}
	if ctx.bufferMu.TryLock() {
		ctx.bufferMu.Unlock()
		t.Fatal("canceled waiter released the buffer lease held by another caller")
	}
}

func TestSyncTensorMemsReturnsSyncErrors(t *testing.T) {
	wantErr := errors.New("cache sync failed")
	mems := []*TensorMem{{Size: 4}, nil, {Size: 8}}
	calls := 0
	err := syncTensorMems(mems, RKNN_MEM_SYNC_CPU_TO_NPU, func(mem *TensorMem, mode uint32) error {
		calls++
		if mode != RKNN_MEM_SYNC_CPU_TO_NPU {
			t.Errorf("sync mode = %d, want CPU to NPU", mode)
		}
		if mem.Size == 4 {
			return wantErr
		}
		return nil
	})
	if !errors.Is(err, wantErr) {
		t.Fatalf("syncTensorMems() error = %v, want wrapped sync error", err)
	}
	if calls != 1 {
		t.Fatalf("sync calls = %d, want stop at first failure", calls)
	}
}

func TestCopyTensorFloat32ToMemRequiresExactSize(t *testing.T) {
	mem, buffer := testTensorMemory(8)
	attr := TensorAttr{Index: 2, Type: RKNN_TENSOR_FLOAT32, Size: 8}
	values := []float32{1.25, -2.5}
	if err := copyTensorFloat32ToMem(mem, attr, values); err != nil {
		t.Fatalf("copyTensorFloat32ToMem() error = %v", err)
	}
	if got := math.Float32frombits(binary.LittleEndian.Uint32(buffer[:4])); got != values[0] {
		t.Errorf("first value = %v, want %v", got, values[0])
	}
	if got := math.Float32frombits(binary.LittleEndian.Uint32(buffer[4:])); got != values[1] {
		t.Errorf("second value = %v, want %v", got, values[1])
	}

	for _, test := range []struct {
		name   string
		values []float32
	}{
		{name: "short", values: []float32{1}},
		{name: "long", values: []float32{1, 2, 3}},
	} {
		t.Run(test.name, func(t *testing.T) {
			if err := copyTensorFloat32ToMem(mem, attr, test.values); err == nil {
				t.Fatal("copyTensorFloat32ToMem() succeeded with mismatched tensor size")
			}
		})
	}
}

func TestCopyTensorFloat32ToMemQuantizesAndSaturates(t *testing.T) {
	tests := []struct {
		name   string
		typ    uint32
		qnt    uint32
		zp     int32
		scale  float32
		fl     int8
		values []float32
		want   []int
	}{
		{name: "affine int8", typ: RKNN_TENSOR_INT8, qnt: RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC, zp: -3, scale: 0.5, values: []float32{-100, -1, 0, 1, 100}, want: []int{-128, -5, -3, -1, 127}},
		{name: "affine uint8", typ: RKNN_TENSOR_UINT8, qnt: RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC, zp: 128, scale: 0.5, values: []float32{-100, -1, 0, 1, 100}, want: []int{0, 126, 128, 130, 255}},
		{name: "dfp int8", typ: RKNN_TENSOR_INT8, qnt: RKNN_TENSOR_QNT_DFP, fl: 2, values: []float32{-100, -1, 0, 1, 100}, want: []int{-128, -4, 0, 4, 127}},
		{name: "none uint8", typ: RKNN_TENSOR_UINT8, qnt: RKNN_TENSOR_QNT_NONE, values: []float32{-100, 1.4, 1.6, 255, 300}, want: []int{0, 1, 2, 255, 255}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			mem, _ := testTensorMemory(len(tt.values))
			attr := TensorAttr{Type: tt.typ, QntType: tt.qnt, Zp: tt.zp, Scale: tt.scale, Fl: tt.fl, NElems: uint32(len(tt.values)), Size: uint32(len(tt.values))}
			if err := copyTensorFloat32ToMem(mem, attr, tt.values); err != nil {
				t.Fatalf("copyTensorFloat32ToMem() error = %v", err)
			}
			for i, want := range tt.want {
				var got int
				if tt.typ == RKNN_TENSOR_INT8 {
					got = int(unsafe.Slice((*int8)(mem.VirtAddr), len(tt.values))[i])
				} else {
					got = int(unsafe.Slice((*byte)(mem.VirtAddr), len(tt.values))[i])
				}
				if got != want {
					t.Errorf("quantized[%d] = %d, want %d", i, got, want)
				}
			}
		})
	}
}

func TestCopyTensorFloat32ToMemRejectsInvalidQuantization(t *testing.T) {
	mem, _ := testTensorMemory(1)
	attr := TensorAttr{Type: RKNN_TENSOR_INT8, QntType: RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC, Scale: 0, Size: 1, NElems: 1}
	if err := copyTensorFloat32ToMem(mem, attr, []float32{1}); err == nil {
		t.Fatal("expected invalid affine scale error")
	}
	attr.Scale = 1
	if err := copyTensorFloat32ToMem(mem, attr, []float32{float32(math.NaN())}); err == nil {
		t.Fatal("expected NaN input error")
	}
}

func TestCopyIntegerTensorToMemValidatesTypeAndSize(t *testing.T) {
	mem, buffer := testTensorMemory(8)
	attr := TensorAttr{Index: 1, Type: RKNN_TENSOR_INT32, Size: 8}
	if err := copyInt32ToMem(mem, attr, []int32{7, 11}); err != nil {
		t.Fatalf("copyInt32ToMem() error = %v", err)
	}
	if got := int32(binary.LittleEndian.Uint32(buffer[:4])); got != 7 {
		t.Errorf("first value = %d, want 7", got)
	}
	if got := int32(binary.LittleEndian.Uint32(buffer[4:])); got != 11 {
		t.Errorf("second value = %d, want 11", got)
	}

	if err := copyInt32ToMem(mem, attr, []int32{7}); err == nil {
		t.Error("copyInt32ToMem() succeeded with mismatched tensor size")
	}
	if err := copyInt64ToMem(mem, attr, []int64{7}); err == nil {
		t.Error("copyInt64ToMem() succeeded for an int32 tensor")
	}
}

func TestFormatLatentsRejectsMismatchedShape(t *testing.T) {
	pipeline := Pipeline{UNetInIsNHWC: true}
	if _, err := pipeline.formatLatentForInput([]float32{1, 2, 3}, TensorAttr{}, 1, 1); err == nil {
		t.Fatal("formatLatentForInput() succeeded with a short latent")
	}
	if _, err := pipeline.formatLatentFromOutput([]float32{1, 2, 3}, TensorAttr{Index: 4, Fmt: RKNN_TENSOR_NHWC}, 1, 1); err == nil {
		t.Fatal("formatLatentFromOutput() succeeded with a short latent")
	}
}

func TestTensorMemToFloat32RejectsOversizedAttribute(t *testing.T) {
	mem, _ := testTensorMemory(4)
	attr := TensorAttr{Index: 3, Type: RKNN_TENSOR_FLOAT32, Size: 8}
	if _, err := tensorMemToFloat32(mem, attr); err == nil {
		t.Fatal("tensorMemToFloat32() succeeded with an attribute larger than its buffer")
	}
}

func TestInputTensorByteSizeUsesElementType(t *testing.T) {
	tests := []struct {
		name       string
		tensorType uint32
		elements   uint64
		want       uint32
	}{
		{name: "float16", tensorType: RKNN_TENSOR_FLOAT16, elements: 16384, want: 32768},
		{name: "float32", tensorType: RKNN_TENSOR_FLOAT32, elements: 16384, want: 65536},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			got, err := inputTensorByteSize(TensorAttr{Type: test.tensorType}, test.elements)
			if err != nil {
				t.Fatalf("inputTensorByteSize() error = %v", err)
			}
			if got != test.want {
				t.Errorf("inputTensorByteSize() = %d, want %d", got, test.want)
			}
		})
	}
}

func TestGuidanceScaleEmbeddingMatchesReferenceLayout(t *testing.T) {
	const halfDim = 128
	atOne := getGuidanceScaleEmbedding(1)
	if len(atOne) != 2*halfDim {
		t.Fatalf("embedding length = %d, want %d", len(atOne), 2*halfDim)
	}
	for i := 0; i < halfDim; i++ {
		if atOne[i] != 0 || atOne[i+halfDim] != 1 {
			t.Fatalf("guidance 1 embedding[%d,%d] = (%v, %v), want (0, 1)", i, i+halfDim, atOne[i], atOne[i+halfDim])
		}
	}

	atTwo := getGuidanceScaleEmbedding(2)
	if got, want := atTwo[halfDim-1], float32(math.Sin(0.1)); math.Abs(float64(got-want)) > 1e-6 {
		t.Errorf("last sine frequency = %v, want %v", got, want)
	}
	if got, want := atTwo[2*halfDim-1], float32(math.Cos(0.1)); math.Abs(float64(got-want)) > 1e-6 {
		t.Errorf("last cosine frequency = %v, want %v", got, want)
	}
}

func makeTestTensorAttr(idx uint32, name string, tensorType uint32, dims ...uint32) TensorAttr {
	attr := TensorAttr{
		Index: idx,
		NDims: uint32(len(dims)),
		Type:  tensorType,
	}
	copy(attr.Name[:], name)
	var elems uint32 = 1
	for i, d := range dims {
		attr.Dims[i] = d
		elems *= d
	}
	if len(dims) > 0 {
		attr.NElems = elems
	}
	return attr
}

func TestResolveSDXLUNetInputs(t *testing.T) {
	const (
		latentElems       = 4 * 128 * 128
		promptElems       = 77 * 2048
		timestepCondElems = 256
		timeIDsElems      = 6
		pooledElems       = 1280
	)

	t.Run("6-input standard LCM layout", func(t *testing.T) {
		attrs := []TensorAttr{
			makeTestTensorAttr(0, "sample", RKNN_TENSOR_FLOAT16, 1, 4, 128, 128),
			makeTestTensorAttr(1, "timestep", RKNN_TENSOR_FLOAT16, 1),
			makeTestTensorAttr(2, "encoder_hidden_states", RKNN_TENSOR_FLOAT16, 1, 77, 2048),
			makeTestTensorAttr(3, "timestep_cond", RKNN_TENSOR_FLOAT16, 1, 256),
			makeTestTensorAttr(4, "time_ids", RKNN_TENSOR_FLOAT16, 1, 6),
			makeTestTensorAttr(5, "text_embeds", RKNN_TENSOR_FLOAT16, 1, 1280),
		}
		got, err := resolveSDXLUNetInputs(attrs, latentElems, promptElems, timestepCondElems, timeIDsElems, pooledElems)
		if err != nil {
			t.Fatalf("resolveSDXLUNetInputs() error = %v", err)
		}
		want := sdxlUNetInputBinding{
			sampleIdx: 0, timestepIdx: 1, encoderHiddenStatesIdx: 2,
			timestepCondIdx: 3, timeIDsIdx: 4, textEmbedsIdx: 5,
		}
		if got != want {
			t.Fatalf("binding = %+v, want %+v", got, want)
		}
	})

	t.Run("5-input export without timestep_cond", func(t *testing.T) {
		attrs := []TensorAttr{
			makeTestTensorAttr(0, "sample", RKNN_TENSOR_FLOAT32, 1, 4, 128, 128),
			makeTestTensorAttr(1, "timestep", RKNN_TENSOR_FLOAT32, 1),
			makeTestTensorAttr(2, "encoder_hidden_states", RKNN_TENSOR_FLOAT32, 1, 77, 2048),
			makeTestTensorAttr(3, "text_embeds", RKNN_TENSOR_FLOAT32, 1, 1280),
			makeTestTensorAttr(4, "time_ids", RKNN_TENSOR_FLOAT32, 1, 6),
		}
		got, err := resolveSDXLUNetInputs(attrs, latentElems, promptElems, timestepCondElems, timeIDsElems, pooledElems)
		if err != nil {
			t.Fatalf("resolveSDXLUNetInputs() error = %v", err)
		}
		want := sdxlUNetInputBinding{
			sampleIdx: 0, timestepIdx: 1, encoderHiddenStatesIdx: 2,
			timestepCondIdx: -1, textEmbedsIdx: 3, timeIDsIdx: 4,
		}
		if got != want {
			t.Fatalf("binding = %+v, want %+v", got, want)
		}
	})

	t.Run("reordered with nul-terminated garbage and suffixes", func(t *testing.T) {
		timeIDs := makeTestTensorAttr(0, "add_time_ids:0", RKNN_TENSOR_FLOAT16, 1, 6)
		copy(timeIDs.Name[len("add_time_ids:0")+1:], "trailing_garbage")
		attrs := []TensorAttr{
			timeIDs,
			makeTestTensorAttr(1, "text_embeds:0", RKNN_TENSOR_FLOAT16, 1, 1280),
			makeTestTensorAttr(2, "encoder_hidden_states", RKNN_TENSOR_FLOAT16, 1, 77, 2048),
			makeTestTensorAttr(3, "timestep", RKNN_TENSOR_INT64, 1),
			makeTestTensorAttr(4, "sample", RKNN_TENSOR_FLOAT16, 1, 128, 128, 4),
		}
		attrs[4].Fmt = RKNN_TENSOR_NHWC

		got, err := resolveSDXLUNetInputs(attrs, latentElems, promptElems, timestepCondElems, timeIDsElems, pooledElems)
		if err != nil {
			t.Fatalf("resolveSDXLUNetInputs() error = %v", err)
		}
		want := sdxlUNetInputBinding{
			sampleIdx: 4, timestepIdx: 3, encoderHiddenStatesIdx: 2,
			timestepCondIdx: -1, textEmbedsIdx: 1, timeIDsIdx: 0,
		}
		if got != want {
			t.Fatalf("binding = %+v, want %+v", got, want)
		}
		sampleAttr, ok := findUNetSampleInput(attrs)
		if !ok || sampleAttr.Index != 4 {
			t.Fatalf("findUNetSampleInput() = (%d, %v), want (4, true)", sampleAttr.Index, ok)
		}
	})

	t.Run("unnamed 5-input fallback by shape", func(t *testing.T) {
		attrs := []TensorAttr{
			makeTestTensorAttr(0, "input_0", RKNN_TENSOR_FLOAT16, 1, 77, 2048),
			makeTestTensorAttr(1, "input_1", RKNN_TENSOR_FLOAT16, 1, 6),
			makeTestTensorAttr(2, "input_2", RKNN_TENSOR_FLOAT16, 1, 4, 128, 128),
			makeTestTensorAttr(3, "input_3", RKNN_TENSOR_FLOAT16, 1),
			makeTestTensorAttr(4, "input_4", RKNN_TENSOR_FLOAT16, 1, 1280),
		}
		got, err := resolveSDXLUNetInputs(attrs, latentElems, promptElems, timestepCondElems, timeIDsElems, pooledElems)
		if err != nil {
			t.Fatalf("resolveSDXLUNetInputs() error = %v", err)
		}
		want := sdxlUNetInputBinding{
			sampleIdx: 2, timestepIdx: 3, encoderHiddenStatesIdx: 0,
			timestepCondIdx: -1, textEmbedsIdx: 4, timeIDsIdx: 1,
		}
		if got != want {
			t.Fatalf("binding = %+v, want %+v", got, want)
		}
	})

	t.Run("errors on missing, duplicate, or unknown inputs", func(t *testing.T) {
		missing := []TensorAttr{
			makeTestTensorAttr(0, "sample", RKNN_TENSOR_FLOAT16, 1, 4, 128, 128),
			makeTestTensorAttr(1, "timestep", RKNN_TENSOR_FLOAT16, 1),
			makeTestTensorAttr(2, "encoder_hidden_states", RKNN_TENSOR_FLOAT16, 1, 77, 2048),
			makeTestTensorAttr(3, "time_ids", RKNN_TENSOR_FLOAT16, 1, 6),
		}
		if _, err := resolveSDXLUNetInputs(missing, latentElems, promptElems, timestepCondElems, timeIDsElems, pooledElems); err == nil {
			t.Error("expected error when text_embeds is missing")
		}

		dup := []TensorAttr{
			makeTestTensorAttr(0, "sample", RKNN_TENSOR_FLOAT16, 1, 4, 128, 128),
			makeTestTensorAttr(1, "timestep", RKNN_TENSOR_FLOAT16, 1),
			makeTestTensorAttr(2, "encoder_hidden_states", RKNN_TENSOR_FLOAT16, 1, 77, 2048),
			makeTestTensorAttr(3, "text_embeds", RKNN_TENSOR_FLOAT16, 1, 1280),
			makeTestTensorAttr(4, "time_ids", RKNN_TENSOR_FLOAT16, 1, 6),
			makeTestTensorAttr(5, "add_time_ids", RKNN_TENSOR_FLOAT16, 1, 6),
		}
		if _, err := resolveSDXLUNetInputs(dup, latentElems, promptElems, timestepCondElems, timeIDsElems, pooledElems); err == nil {
			t.Error("expected error when time_ids is duplicated")
		}

		unknown := []TensorAttr{
			makeTestTensorAttr(0, "sample", RKNN_TENSOR_FLOAT16, 1, 4, 128, 128),
			makeTestTensorAttr(1, "timestep", RKNN_TENSOR_FLOAT16, 1),
			makeTestTensorAttr(2, "encoder_hidden_states", RKNN_TENSOR_FLOAT16, 1, 77, 2048),
			makeTestTensorAttr(3, "text_embeds", RKNN_TENSOR_FLOAT16, 1, 1280),
			makeTestTensorAttr(4, "time_ids", RKNN_TENSOR_FLOAT16, 1, 6),
			makeTestTensorAttr(5, "mystery", RKNN_TENSOR_FLOAT16, 1, 42),
		}
		if _, err := resolveSDXLUNetInputs(unknown, latentElems, promptElems, timestepCondElems, timeIDsElems, pooledElems); err == nil {
			t.Error("expected error for unrecognized extra input")
		}
	})
}

func TestEffectiveGuidance(t *testing.T) {
	tests := []struct {
		name   string
		useCFG bool
		in     float32
		want   float32
	}{
		{name: "cfg default", useCFG: true, in: 0, want: 7.5},
		{name: "cfg nan", useCFG: true, in: float32(math.NaN()), want: 7.5},
		{name: "cfg below min", useCFG: true, in: 0.5, want: 1.0},
		{name: "cfg negative inf", useCFG: true, in: float32(math.Inf(-1)), want: 1.0},
		{name: "cfg standard", useCFG: true, in: 7.5, want: 7.5},
		{name: "cfg upper bound", useCFG: true, in: 15.0, want: 15.0},
		{name: "cfg above max", useCFG: true, in: 20.0, want: 15.0},
		{name: "cfg positive inf", useCFG: true, in: float32(math.Inf(1)), want: 15.0},
		{name: "lcm default", useCFG: false, in: 0, want: 1.5},
		{name: "lcm nan", useCFG: false, in: float32(math.NaN()), want: 1.5},
		{name: "lcm below min", useCFG: false, in: 0.25, want: 1.0},
		{name: "lcm within range", useCFG: false, in: 1.8, want: 1.8},
		{name: "lcm above max", useCFG: false, in: 7.5, want: 2.0},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			p := &Pipeline{UseCFG: tc.useCFG}
			if got := p.EffectiveGuidance(tc.in); got != tc.want {
				t.Errorf("EffectiveGuidance(%v) = %v, want %v", tc.in, got, tc.want)
			}
		})
	}
}

func TestFloat16Conversions(t *testing.T) {
	tests := []struct {
		name string
		in   float32
		want uint16
	}{
		{name: "pos zero", in: 0, want: 0x0000},
		{name: "neg zero", in: float32(math.Copysign(0, -1)), want: 0x8000},
		{name: "one", in: 1.0, want: 0x3c00},
		{name: "odd exp carry to two", in: 1.9999999, want: 0x4000},
		{name: "neg odd exp carry to minus two", in: -1.9999999, want: 0xc000},
		{name: "odd exp carry 0.5", in: 0.49999997, want: 0x3800},
		{name: "max finite fp16", in: 65504.0, want: 0x7bff},
		{name: "round up max finite to inf", in: 65520.0, want: 0x7c00},
		{name: "large finite overflow to inf", in: 100000.0, want: 0x7c00},
		{name: "neg overflow to neg inf", in: -100000.0, want: 0xfc00},
		{name: "pos inf", in: float32(math.Inf(1)), want: 0x7c00},
		{name: "neg inf", in: float32(math.Inf(-1)), want: 0xfc00},
		{name: "smallest subnormal", in: float32(math.Exp2(-24)), want: 0x0001},
		{name: "largest subnormal", in: float32(1023.0 * math.Exp2(-24)), want: 0x03ff},
		{name: "subnormal carry to smallest normal", in: float32(math.Exp2(-14) - math.Exp2(-26)), want: 0x0400},
		{name: "underflow to zero", in: float32(math.Exp2(-25)), want: 0x0000},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := float32ToFloat16(tc.in); got != tc.want {
				t.Errorf("float32ToFloat16(%v) = 0x%04x, want 0x%04x", tc.in, got, tc.want)
			}
		})
	}

	// NaN with only low payload bits must remain NaN, not Infinity.
	lowPayloadNaN := math.Float32frombits(0x7f800001)
	hNaN := float32ToFloat16(lowPayloadNaN)
	if hNaN&0x7c00 != 0x7c00 || hNaN&0x03ff == 0 {
		t.Errorf("float32ToFloat16(NaN) = 0x%04x, want NaN bits", hNaN)
	}
	if !math.IsNaN(float64(float16ToFloat32(hNaN))) {
		t.Errorf("float16ToFloat32(0x%04x) did not round-trip to NaN", hNaN)
	}

	// Subnormal and normal float16 -> float32 decoding checks.
	if got, want := float16ToFloat32(0x0001), float32(math.Exp2(-24)); got != want {
		t.Errorf("float16ToFloat32(0x0001) = %v, want %v", got, want)
	}
	if got, want := float16ToFloat32(0x0200), float32(math.Exp2(-15)); got != want {
		t.Errorf("float16ToFloat32(0x0200) = %v, want %v", got, want)
	}
	if got, want := float16ToFloat32(0x03ff), float32(1023.0*math.Exp2(-24)); got != want {
		t.Errorf("float16ToFloat32(0x03ff) = %v, want %v", got, want)
	}
	if got := float16ToFloat32(0x7c00); !math.IsInf(float64(got), 1) {
		t.Errorf("float16ToFloat32(0x7c00) = %v, want +Inf", got)
	}
	if got := float16ToFloat32(0xfc00); !math.IsInf(float64(got), -1) {
		t.Errorf("float16ToFloat32(0xfc00) = %v, want -Inf", got)
	}
}

func TestValidateInputTensorBufferEdgeCases(t *testing.T) {
	t.Run("accepts aligned buffer larger than tensor size", func(t *testing.T) {
		mem, _ := testTensorMemory(4096)
		attr := TensorAttr{Index: 0, Type: RKNN_TENSOR_FLOAT32, Size: 8}
		if err := copyTensorFloat32ToMem(mem, attr, []float32{1, 2}); err != nil {
			t.Fatalf("copyTensorFloat32ToMem() error = %v", err)
		}
		if err := copyTensorFloat32ToMem(mem, attr, []float32{1}); err == nil {
			t.Error("expected error when input is smaller than reported tensor size")
		}
		if err := copyTensorFloat32ToMem(mem, attr, []float32{1, 2, 3}); err == nil {
			t.Error("expected error when input exceeds reported tensor size")
		}
	})

	t.Run("accepts stride-padded size when NElems matches", func(t *testing.T) {
		mem, _ := testTensorMemory(64)
		attr := TensorAttr{Index: 1, Type: RKNN_TENSOR_FLOAT16, NElems: 2, Size: 16}
		if err := copyTensorFloat32ToMem(mem, attr, []float32{1, 2}); err != nil {
			t.Fatalf("copyTensorFloat32ToMem() error = %v", err)
		}
		if err := copyTensorFloat32ToMem(mem, attr, []float32{1, 2, 3, 4}); err == nil {
			t.Error("expected error when element count mismatches NElems")
		}
	})

	t.Run("rejects empty input and oversized attr", func(t *testing.T) {
		mem, _ := testTensorMemory(8)
		attr := TensorAttr{Index: 2, Type: RKNN_TENSOR_FLOAT32, Size: 8}
		if err := copyTensorFloat32ToMem(mem, attr, nil); err == nil {
			t.Error("expected error for empty input slice")
		}
		oversizedAttr := TensorAttr{Index: 2, Type: RKNN_TENSOR_FLOAT32, Size: 16}
		if err := copyTensorFloat32ToMem(mem, oversizedAttr, []float32{1, 2}); err == nil {
			t.Error("expected error when attr.Size exceeds mem.Size")
		}
	})
}

func TestResolveIOBufferSizes(t *testing.T) {
	t.Run("infers zero attr size from dims and expands to SizeWithPad", func(t *testing.T) {
		attr := makeTestTensorAttr(0, "sample", RKNN_TENSOR_FLOAT16, 1, 4, 8, 8)
		attr.SizeWithPad = 1024
		tensorSize, allocSize, err := resolveIOBufferSizes(attr, 0, false, "input")
		if err != nil {
			t.Fatalf("resolveIOBufferSizes() error = %v", err)
		}
		if tensorSize != 512 || allocSize != 1024 {
			t.Fatalf("got (%d, %d), want (512, 1024)", tensorSize, allocSize)
		}
	})

	t.Run("applies minElements override", func(t *testing.T) {
		attr := TensorAttr{Index: 2, Type: RKNN_TENSOR_FLOAT32, Size: 16}
		tensorSize, allocSize, err := resolveIOBufferSizes(attr, 32, true, "input")
		if err != nil {
			t.Fatalf("resolveIOBufferSizes() error = %v", err)
		}
		if tensorSize != 128 || allocSize != 128 {
			t.Fatalf("got (%d, %d), want (128, 128)", tensorSize, allocSize)
		}
	})

	t.Run("rejects zero size with no dims or minElements", func(t *testing.T) {
		attr := TensorAttr{Index: 0, Type: RKNN_TENSOR_FLOAT32}
		if _, _, err := resolveIOBufferSizes(attr, 0, false, "output"); err == nil {
			t.Fatal("expected error when output size cannot be determined")
		}
	})
}

func TestLoadPipelineAndIOValidation(t *testing.T) {
	if _, err := LoadPipeline(".", nil, 4); err == nil {
		t.Fatal("LoadPipeline() succeeded with nil tokenizer")
	}

	sdxlUNet5 := []TensorAttr{
		func() TensorAttr {
			a := makeTestTensorAttr(0, "sample", RKNN_TENSOR_FLOAT16, 1, 128, 128, 4)
			a.Fmt = RKNN_TENSOR_NHWC
			return a
		}(),
		makeTestTensorAttr(1, "timestep", RKNN_TENSOR_FLOAT16, 1),
		makeTestTensorAttr(2, "encoder_hidden_states", RKNN_TENSOR_FLOAT16, 1, 77, 2048),
		makeTestTensorAttr(3, "text_embeds", RKNN_TENSOR_FLOAT16, 1, 1280),
		makeTestTensorAttr(4, "time_ids", RKNN_TENSOR_FLOAT16, 1, 6),
	}
	unetOut := []TensorAttr{makeTestTensorAttr(0, "out_sample", RKNN_TENSOR_FLOAT16, 1, 4, 128, 128)}

	p := &Pipeline{VAEScale: sdxlVAEScaleFactor}
	if err := configurePipelineFromUNetIO(p, sdxlUNet5, unetOut, 4); err != nil {
		t.Fatalf("configurePipelineFromUNetIO() error = %v", err)
	}
	if p.Width != 1024 || p.Height != 1024 || !p.UNetInIsNHWC || p.UseCFG || p.Sched.Mode != "lcm" {
		t.Fatalf("unexpected pipeline config: %+v", p)
	}

	vaeIn := []TensorAttr{makeTestTensorAttr(0, "latent_sample", RKNN_TENSOR_FLOAT16, 1, 4, 128, 128)}
	vaeOut := []TensorAttr{func() TensorAttr {
		a := makeTestTensorAttr(0, "sample", RKNN_TENSOR_FLOAT16, 1, 1024, 1024, 3)
		a.Fmt = RKNN_TENSOR_NHWC
		return a
	}()}
	if err := configurePipelineFromVAEIO(p, vaeIn, vaeOut); err != nil {
		t.Fatalf("configurePipelineFromVAEIO() error = %v", err)
	}
	if p.VAEInIsNHWC || !p.VAEIsNHWC {
		t.Fatalf("unexpected VAE layouts: inNHWC=%v outNHWC=%v", p.VAEInIsNHWC, p.VAEIsNHWC)
	}

	badVAEIn := []TensorAttr{makeTestTensorAttr(0, "latent_sample", RKNN_TENSOR_FLOAT16, 1, 4, 64, 64)}
	if err := configurePipelineFromVAEIO(p, badVAEIn, vaeOut); err == nil {
		t.Error("expected error when VAE latent dimensions mismatch UNet")
	}

	if err := configurePipelineFromUNetIO(&Pipeline{}, nil, unetOut, 4); err == nil {
		t.Error("expected error when UNet has no inputs")
	}
	if err := configurePipelineFromUNetIO(&Pipeline{}, sdxlUNet5, nil, 4); err == nil {
		t.Error("expected error when UNet has no outputs")
	}
	if err := configurePipelineFromUNetIO(&Pipeline{}, sdxlUNet5[:3], unetOut, 4); err == nil {
		t.Error("expected error when SDXL UNet is missing text_embeds/time_ids")
	}
}

func TestCLIPTextOutputSelectionAndConcat(t *testing.T) {
	t.Setenv("RKNN_CLIP1_MAX_ABS", "")
	t.Setenv("RKNN_CLIP1_SCALE", "")

	hidden1 := make([]float32, 77*768)
	for i := range hidden1 {
		hidden1[i] = 1
	}
	pooler1 := make([]float32, 768)

	gotH1, err := selectCLIP1HiddenOutput(
		[][]float32{pooler1, hidden1},
		[]TensorAttr{
			makeTestTensorAttr(0, "pooler_output", RKNN_TENSOR_FLOAT32, 1, 768),
			makeTestTensorAttr(1, "penultimate_hidden_state", RKNN_TENSOR_FLOAT32, 1, 77, 768),
		},
	)
	if err != nil {
		t.Fatalf("selectCLIP1HiddenOutput() error = %v", err)
	}
	if len(gotH1) != 77*768 {
		t.Fatalf("len(gotH1) = %d, want %d", len(gotH1), 77*768)
	}
	if _, err := selectCLIP1HiddenOutput([][]float32{{1, 2, 3}}, nil); err == nil {
		t.Error("expected error for invalid single CLIP1 output size")
	}

	pooled := make([]float32, 1280)
	for i := range pooled {
		pooled[i] = 3
	}
	hidden2 := make([]float32, 77*1280)
	for i := range hidden2 {
		hidden2[i] = 2
	}

	// Swapped order [hidden2, pooled] should resolve cleanly.
	gotH2, gotPooled, err := selectCLIP2Outputs(
		[][]float32{hidden2, pooled},
		[]TensorAttr{
			makeTestTensorAttr(0, "penultimate_hidden_state", RKNN_TENSOR_FLOAT32, 1, 77, 1280),
			makeTestTensorAttr(1, "text_embeds", RKNN_TENSOR_FLOAT32, 1, 1280),
		},
	)
	if err != nil {
		t.Fatalf("selectCLIP2Outputs() error = %v", err)
	}
	if len(gotH2) != 77*1280 || len(gotPooled) != 1280 {
		t.Fatalf("unexpected CLIP2 sizes: hidden=%d pooled=%d", len(gotH2), len(gotPooled))
	}

	// Wrong pooled size must fail.
	if _, _, err := selectCLIP2Outputs([][]float32{make([]float32, 512), hidden2}, nil); err == nil {
		t.Error("expected error when pooled embeddings size != 1280")
	}

	embeds, err := concatSDXLTextEmbeddings(gotH1, gotH2)
	if err != nil {
		t.Fatalf("concatSDXLTextEmbeddings() error = %v", err)
	}
	if len(embeds) != 77*2048 {
		t.Fatalf("len(embeds) = %d, want %d", len(embeds), 77*2048)
	}
	if embeds[0] != 1 || embeds[767] != 1 || embeds[768] != 2 || embeds[2047] != 2 {
		t.Fatalf("unexpected concat boundary values: [0]=%v [767]=%v [768]=%v [2047]=%v", embeds[0], embeds[767], embeds[768], embeds[2047])
	}
}

func TestSDXLCLIP1ConditioningOverrides(t *testing.T) {
	t.Setenv("RKNN_CLIP1_SCALE", "0.5")
	t.Setenv("RKNN_CLIP1_MAX_ABS", "50")

	hidden1 := make([]float32, clipMaxLength*768)
	hidden1[0] = 120
	hidden1[1] = -200
	hidden1[2] = 40
	hidden2 := make([]float32, clipMaxLength*1280)
	hidden2[0] = 137

	embeds, err := concatSDXLTextEmbeddings(hidden1, hidden2)
	if err != nil {
		t.Fatalf("concatSDXLTextEmbeddings() error = %v", err)
	}
	if embeds[0] != 50 || embeds[1] != -50 || embeds[2] != 20 {
		t.Fatalf("CLIP1 conditioning = %v, %v, %v; want 50, -50, 20",
			embeds[0], embeds[1], embeds[2])
	}
	if embeds[768] != 137 {
		t.Fatalf("CLIP2 conditioning value = %v, want 137", embeds[768])
	}
	conditioned1, conditioned2, err := splitSDXLTextEmbeddings(embeds)
	if err != nil {
		t.Fatalf("splitSDXLTextEmbeddings() error = %v", err)
	}
	if conditioned1[0] != 50 || conditioned1[1] != -50 || conditioned1[2] != 20 || conditioned2[0] != 137 {
		t.Fatalf("split conditioning values = %v, %v, %v, %v; want 50, -50, 20, 137",
			conditioned1[0], conditioned1[1], conditioned1[2], conditioned2[0])
	}
}

func TestSDXLCFGDetectionAndGuidanceMath(t *testing.T) {
	unet5 := []TensorAttr{
		makeTestTensorAttr(0, "sample", RKNN_TENSOR_FLOAT16, 1, 4, 128, 128),
		makeTestTensorAttr(1, "timestep", RKNN_TENSOR_FLOAT16, 1),
		makeTestTensorAttr(2, "encoder_hidden_states", RKNN_TENSOR_FLOAT16, 1, 77, 2048),
		makeTestTensorAttr(3, "text_embeds", RKNN_TENSOR_FLOAT16, 1, 1280),
		makeTestTensorAttr(4, "time_ids", RKNN_TENSOR_FLOAT16, 1, 6),
	}
	unet6 := append(append([]TensorAttr(nil), unet5...), makeTestTensorAttr(5, "timestep_cond", RKNN_TENSOR_FLOAT16, 1, 256))
	unetOut := []TensorAttr{makeTestTensorAttr(0, "out_sample", RKNN_TENSOR_FLOAT16, 1, 4, 128, 128)}

	writeFile := func(path, content string) {
		t.Helper()
		if err := os.MkdirAll(filepath.Dir(path), 0755); err != nil {
			t.Fatalf("mkdir %s: %v", path, err)
		}
		if err := os.WriteFile(path, []byte(content), 0644); err != nil {
			t.Fatalf("write %s: %v", path, err)
		}
	}

	t.Run("5-input standard SDXL with EulerDiscreteScheduler uses CFG", func(t *testing.T) {
		dir := filepath.Join(t.TempDir(), "segmind-ssd-1b")
		writeFile(filepath.Join(dir, "scheduler", "scheduler_config.json"), `{"_class_name":"EulerDiscreteScheduler"}`)
		p := &Pipeline{ModelDir: dir, VAEScale: sdxlVAEScaleFactor}
		if err := configurePipelineFromUNetIO(p, unet5, unetOut, 0); err != nil {
			t.Fatalf("configurePipelineFromUNetIO() error = %v", err)
		}
		if !p.UseCFG || p.Sched.Mode != "euler" || p.Sched.Steps != 15 {
			t.Fatalf("got UseCFG=%v mode=%s steps=%d, want true euler 15", p.UseCFG, p.Sched.Mode, p.Sched.Steps)
		}
	})

	t.Run("5-input lcm directory stays LCM even with Euler scheduler config", func(t *testing.T) {
		dir := filepath.Join(t.TempDir(), "scooter-lcm-ssd-1b-3588")
		writeFile(filepath.Join(dir, "scheduler", "scheduler_config.json"), `{"_class_name":"EulerDiscreteScheduler"}`)
		p := &Pipeline{ModelDir: dir, VAEScale: sdxlVAEScaleFactor}
		if err := configurePipelineFromUNetIO(p, unet5, unetOut, 0); err != nil {
			t.Fatalf("configurePipelineFromUNetIO() error = %v", err)
		}
		if p.UseCFG || p.Sched.Mode != "lcm" || p.Sched.Steps != 5 {
			t.Fatalf("got UseCFG=%v mode=%s steps=%d, want false lcm 5", p.UseCFG, p.Sched.Mode, p.Sched.Steps)
		}
	})

	t.Run("UNet _name_or_path identifies LCM when pipeline directory does not", func(t *testing.T) {
		dir := filepath.Join(t.TempDir(), "scooter-segmind-ssd-1b-3588")
		writeFile(filepath.Join(dir, "scheduler", "scheduler_config.json"), `{"_class_name":"EulerDiscreteScheduler"}`)
		writeFile(filepath.Join(dir, "unet", "config.json"), `{"_name_or_path":"lcm-ssd-1b/unet","time_cond_proj_dim":null}`)
		p := &Pipeline{ModelDir: dir, VAEScale: sdxlVAEScaleFactor}
		if err := configurePipelineFromUNetIO(p, unet5, unetOut, 4); err != nil {
			t.Fatalf("configurePipelineFromUNetIO() error = %v", err)
		}
		if p.UseCFG || p.Sched.Mode != "lcm" {
			t.Fatalf("got UseCFG=%v mode=%s, want false lcm from UNet metadata", p.UseCFG, p.Sched.Mode)
		}
	})

	t.Run("requires timestep_cond when time_cond_proj_dim is set", func(t *testing.T) {
		dir := filepath.Join(t.TempDir(), "custom-ssd-1b")
		writeFile(filepath.Join(dir, "scheduler", "scheduler_config.json"), `{"_class_name":"EulerDiscreteScheduler"}`)
		writeFile(filepath.Join(dir, "unet", "config.json"), `{"time_cond_proj_dim":256}`)
		p := &Pipeline{ModelDir: dir, VAEScale: sdxlVAEScaleFactor}
		if err := configurePipelineFromUNetIO(p, unet5, unetOut, 4); err == nil {
			t.Fatal("configurePipelineFromUNetIO() succeeded without required timestep_cond input")
		}
	})

	t.Run("uses the UNet override config instead of the pipeline sidecar", func(t *testing.T) {
		baseDir := filepath.Join(t.TempDir(), "custom-standard-sdxl")
		overrideDir := filepath.Join(t.TempDir(), "lcm-unet")
		writeFile(filepath.Join(baseDir, "scheduler", "scheduler_config.json"), `{"_class_name":"EulerDiscreteScheduler"}`)
		writeFile(filepath.Join(baseDir, "unet", "config.json"), `{"time_cond_proj_dim":256}`)
		writeFile(filepath.Join(overrideDir, "unet", "config.json"), `{"time_cond_proj_dim":null}`)

		overrideModel := filepath.Join(overrideDir, "unet", "model.rknn")
		configPath := resolveUNetConfigPath(baseDir, overrideModel)
		if want := filepath.Join(overrideDir, "unet", "config.json"); configPath != want {
			t.Fatalf("resolveUNetConfigPath() = %q, want %q", configPath, want)
		}

		p := &Pipeline{ModelDir: baseDir, unetConfigPath: configPath}
		if err := configurePipelineFromUNetIO(p, unet5, unetOut, 4); err != nil {
			t.Fatalf("configurePipelineFromUNetIO() error = %v", err)
		}
		if !p.UseCFG || p.Sched.Mode != "euler" {
			t.Fatalf("got UseCFG=%v mode=%s, want true euler from the selected UNet config", p.UseCFG, p.Sched.Mode)
		}
	})

	t.Run("6-input with time_cond_proj_dim uses LCM", func(t *testing.T) {
		dir := filepath.Join(t.TempDir(), "custom-ssd-1b")
		writeFile(filepath.Join(dir, "scheduler", "scheduler_config.json"), `{"_class_name":"EulerDiscreteScheduler"}`)
		writeFile(filepath.Join(dir, "unet", "config.json"), `{"time_cond_proj_dim":256}`)
		p := &Pipeline{ModelDir: dir, VAEScale: sdxlVAEScaleFactor}
		if err := configurePipelineFromUNetIO(p, unet6, unetOut, 4); err != nil {
			t.Fatalf("configurePipelineFromUNetIO() error = %v", err)
		}
		if p.UseCFG || p.Sched.Mode != "lcm" {
			t.Fatalf("got UseCFG=%v mode=%s, want false lcm", p.UseCFG, p.Sched.Mode)
		}
	})

	t.Run("6-input with timestep_cond uses LCM", func(t *testing.T) {
		dir := filepath.Join(t.TempDir(), "custom-sdxl")
		writeFile(filepath.Join(dir, "scheduler", "scheduler_config.json"), `{"_class_name":"EulerDiscreteScheduler"}`)
		p := &Pipeline{ModelDir: dir, VAEScale: sdxlVAEScaleFactor}
		if err := configurePipelineFromUNetIO(p, unet6, unetOut, 4); err != nil {
			t.Fatalf("configurePipelineFromUNetIO() error = %v", err)
		}
		if p.UseCFG || p.Sched.Mode != "lcm" {
			t.Fatalf("got UseCFG=%v mode=%s, want false lcm", p.UseCFG, p.Sched.Mode)
		}
	})

	t.Run("CFG math and length guard", func(t *testing.T) {
		got, err := applyClassifierFreeGuidance([]float32{1, -2}, []float32{3, 2}, 7.5)
		if err != nil {
			t.Fatalf("applyClassifierFreeGuidance() error = %v", err)
		}
		if got[0] != 16 || got[1] != 28 {
			t.Fatalf("CFG output = %v, want [16 28]", got)
		}
		if _, err := applyClassifierFreeGuidance([]float32{1}, []float32{1, 2}, 7.5); err == nil {
			t.Error("expected error on CFG output length mismatch")
		}
	})
}

func TestSchedulerConfigAndStepConsistency(t *testing.T) {
	t.Run("clamps LCM steps to original inference steps", func(t *testing.T) {
		s := NewScheduler(60, "lcm")
		if s.Steps != 50 || len(s.Timesteps) != 50 {
			t.Fatalf("got Steps=%d len(Timesteps)=%d, want 50 and 50", s.Steps, len(s.Timesteps))
		}
		one := NewScheduler(1, "lcm")
		if one.Steps != 1 || len(one.Timesteps) != 1 || one.Timesteps[0] != 999 {
			t.Fatalf("1-step LCM = (Steps=%d Timesteps=%v), want (1 [999])", one.Steps, one.Timesteps)
		}
	})

	t.Run("loads scheduler_config.json with safe fallback", func(t *testing.T) {
		missingCfg, err := LoadSchedulerConfig(filepath.Join(t.TempDir(), "missing.json"))
		if err != nil {
			t.Fatalf("LoadSchedulerConfig(missing) error = %v", err)
		}
		if missingCfg.NumTrainTimesteps != 1000 || missingCfg.BetaSchedule != "scaled_linear" || missingCfg.PredictionType != "epsilon" {
			t.Fatalf("unexpected default config: %+v", missingCfg)
		}

		cfgPath := filepath.Join(t.TempDir(), "scheduler_config.json")
		if err := os.WriteFile(cfgPath, []byte(`{
			"num_train_timesteps": 500,
			"beta_start": 0.0001,
			"beta_end": 0.02,
			"beta_schedule": "linear",
			"original_inference_steps": 25,
			"timestep_scaling": 8.0,
			"prediction_type": "v_prediction"
		}`), 0644); err != nil {
			t.Fatalf("write config: %v", err)
		}
		cfg, err := LoadSchedulerConfig(cfgPath)
		if err != nil {
			t.Fatalf("LoadSchedulerConfig() error = %v", err)
		}
		s := NewSchedulerWithConfig(5, "lcm", cfg)
		if len(s.AlphasCumprod) != 500 || len(s.Timesteps) != 5 || s.Timesteps[0] != 499 {
			t.Fatalf("unexpected custom scheduler state: alphas=%d timesteps=%v", len(s.AlphasCumprod), s.Timesteps)
		}

		badPath := filepath.Join(t.TempDir(), "bad.json")
		if err := os.WriteFile(badPath, []byte(`{bad`), 0644); err != nil {
			t.Fatalf("write bad config: %v", err)
		}
		if _, err := LoadSchedulerConfig(badPath); err == nil {
			t.Error("expected error on invalid JSON")
		}
	})

	t.Run("euler and v_prediction step bounds", func(t *testing.T) {
		cfg := defaultSchedulerConfig()
		cfg.PredictionType = "v_prediction"
		euler := NewSchedulerWithConfig(4, "euler", cfg)
		if euler.InitNoiseSigma() <= 1.0 {
			t.Fatalf("InitNoiseSigma() = %v, expected > 1.0 for Euler", euler.InitNoiseSigma())
		}
		sample := []float32{1.0, -0.5}
		for {
			ts, ok := euler.NextTimestep()
			if !ok {
				break
			}
			scaled := euler.ScaleModelInput(sample, ts)
			sample = euler.Step([]float32{0.1, -0.2}, ts, scaled)
			for _, v := range sample {
				if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
					t.Fatalf("Euler v_prediction produced non-finite value %v", v)
				}
			}
		}
		// Out-of-bounds calls after completion must not panic.
		_ = euler.ScaleModelInput(sample, 9999)
		_ = euler.Step([]float32{0, 0}, 9999, sample)

		lcm := NewSchedulerWithConfig(2, "lcm", cfg)
		_ = lcm.Step([]float32{0, 0}, 9999, sample)
	})

	t.Run("EffectiveSteps clamps high counts instead of dropping to default", func(t *testing.T) {
		cfgPipe := &Pipeline{UseCFG: true}
		lcmPipe := &Pipeline{UseCFG: false}
		if got := cfgPipe.EffectiveSteps(0); got != 15 {
			t.Errorf("cfg default steps = %d, want 15", got)
		}
		if got := lcmPipe.EffectiveSteps(0); got != 5 {
			t.Errorf("lcm default steps = %d, want 5", got)
		}
		if got := lcmPipe.EffectiveSteps(40); got != 30 {
			t.Errorf("clamped steps = %d, want 30", got)
		}
		if got := lcmPipe.EffectiveSteps(8); got != 8 {
			t.Errorf("explicit steps = %d, want 8", got)
		}
	})
}

func TestInitLatentsAndLCMNoiseShareRandomStream(t *testing.T) {
	const seed = int64(123)
	p := &Pipeline{
		Sched:  NewScheduler(2, "lcm"),
		Height: 16,
		Width:  16,
	}
	latents, _, _ := p.initLatents(seed)
	referenceRNG := rand.New(rand.NewSource(seed))
	for i, got := range latents {
		want := float32(referenceRNG.NormFloat64())
		if got != want {
			t.Fatalf("initial latent[%d] = %g, want %g", i, got, want)
		}
	}

	noise := p.Sched.nextLCMNoise(len(latents))
	if len(noise) != len(latents) {
		t.Fatalf("scheduler noise has %d values, want %d", len(noise), len(latents))
	}
	for i, got := range noise {
		want := float32(referenceRNG.NormFloat64())
		if got != want {
			t.Errorf("scheduler noise[%d] = %g, want next shared-stream value %g", i, got, want)
		}
		if got == latents[i] {
			t.Errorf("scheduler noise[%d] repeats the initial latent value %g", i, got)
		}
	}
}

func TestGenerateWithNegativeHonorsCanceledContext(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	p := &Pipeline{}
	if _, err := p.GenerateWithNegative(ctx, "a cat", "", 1, nil); err != context.Canceled {
		t.Fatalf("GenerateWithNegative() error = %v, want context.Canceled", err)
	}
}

func TestTensorMemToRGBAAndInPlaceStep(t *testing.T) {
	// 2x1 RGB image: pixel0 = (-2.0, 0.0, 2.0) -> (0, 128, 255, 255)
	//                 pixel1 = (NaN, -1.0, 1.0) -> (0, 0, 255, 255)
	nan32 := float32(math.NaN())
	nhwcPixels := []float32{-2.0, 0.0, 2.0, nan32, -1.0, 1.0}
	nchwPixels := []float32{-2.0, nan32, 0.0, -1.0, 2.0, 1.0}

	wantPix := []byte{
		0, 128, 255, 255,
		0, 0, 255, 255,
	}

	checkRGBA := func(t *testing.T, mem *TensorMem, attr TensorAttr, isNHWC bool) {
		t.Helper()
		img, err := tensorMemToRGBA(mem, attr, 2, 1, isNHWC)
		if err != nil {
			t.Fatalf("tensorMemToRGBA() error = %v", err)
		}
		for i, want := range wantPix {
			if img.Pix[i] != want {
				t.Errorf("pix[%d] = %d, want %d", i, img.Pix[i], want)
			}
		}
	}

	t.Run("float32 NHWC and NCHW", func(t *testing.T) {
		mem, _ := testTensorMemory(len(nhwcPixels) * 4)
		attr := TensorAttr{Index: 0, Type: RKNN_TENSOR_FLOAT32, Size: uint32(len(nhwcPixels) * 4)}
		copy(unsafe.Slice((*float32)(mem.VirtAddr), len(nhwcPixels)), nhwcPixels)
		checkRGBA(t, mem, attr, true)

		copy(unsafe.Slice((*float32)(mem.VirtAddr), len(nchwPixels)), nchwPixels)
		checkRGBA(t, mem, attr, false)
	})

	t.Run("float16 NHWC and NCHW", func(t *testing.T) {
		mem, _ := testTensorMemory(len(nhwcPixels) * 2)
		attr := TensorAttr{Index: 0, Type: RKNN_TENSOR_FLOAT16, Size: uint32(len(nhwcPixels) * 2)}
		dst := unsafe.Slice((*uint16)(mem.VirtAddr), len(nhwcPixels))
		for i, v := range nhwcPixels {
			dst[i] = float32ToFloat16(v)
		}
		checkRGBA(t, mem, attr, true)

		for i, v := range nchwPixels {
			dst[i] = float32ToFloat16(v)
		}
		checkRGBA(t, mem, attr, false)
	})

	t.Run("rejects mismatched element count", func(t *testing.T) {
		mem, _ := testTensorMemory(12)
		attr := TensorAttr{Index: 0, Type: RKNN_TENSOR_FLOAT32, Size: 12}
		if _, err := tensorMemToRGBA(mem, attr, 2, 1, true); err == nil {
			t.Error("expected error when output size mismatches 2x1x3")
		}
	})

	t.Run("in-place StepInto matches allocating Step", func(t *testing.T) {
		for _, mode := range []string{"lcm", "euler"} {
			ref := NewScheduler(4, mode)
			inplace := NewScheduler(4, mode)
			ref.Reset(123)
			inplace.Reset(123)

			sRef := []float32{1.0, -0.5, 0.25, 0.75}
			sIn := append([]float32(nil), sRef...)
			eps := []float32{0.1, -0.2, 0.3, -0.4}

			for {
				ts, ok := ref.NextTimestep()
				if !ok {
					break
				}
				tsIn, okIn := inplace.NextTimestep()
				if !okIn || tsIn != ts {
					t.Fatalf("mode %s timestep mismatch: (%d,%v) vs (%d,%v)", mode, tsIn, okIn, ts, ok)
				}
				sRef = ref.Step(eps, ts, sRef)
				sIn = inplace.StepInto(sIn, eps, ts, sIn)
				for i := range sRef {
					if sRef[i] != sIn[i] {
						t.Fatalf("mode %s index %d mismatch: got %v, want %v", mode, i, sIn[i], sRef[i])
					}
				}
			}
		}
	})
}

func TestCLIPSkipSelection(t *testing.T) {
	outs := [][]float32{
		make([]float32, 77*768),
		make([]float32, 77*768),
		make([]float32, 77*768),
	}
	for i := range outs[0] {
		outs[0][i] = 10.0
	}
	for i := range outs[1] {
		outs[1][i] = 11.0
	}
	for i := range outs[2] {
		outs[2][i] = 12.0
	}

	attrs := []TensorAttr{
		makeTestTensorAttr(0, "hidden_states.10", RKNN_TENSOR_FLOAT32, 1, 77, 768),
		makeTestTensorAttr(1, "hidden_states.11", RKNN_TENSOR_FLOAT32, 1, 77, 768),
		makeTestTensorAttr(2, "hidden_states.12", RKNN_TENSOR_FLOAT32, 1, 77, 768),
	}

	p2 := &Pipeline{ClipSkip: 2}
	got2, ok := p2.selectPenultimateHiddenState(outs, attrs, 77*768)
	if !ok || got2[0] != 10.0 {
		t.Errorf("ClipSkip=2: got value %v, want 10.0", got2[0])
	}

	p1 := &Pipeline{ClipSkip: 1}
	got1, ok := p1.selectPenultimateHiddenState(outs, attrs, 77*768)
	if !ok || got1[0] != 11.0 {
		t.Errorf("ClipSkip=1: got value %v, want 11.0", got1[0])
	}
}
