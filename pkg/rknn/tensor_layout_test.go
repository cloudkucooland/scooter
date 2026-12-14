package rknn

import (
	"testing"
	"unsafe"
)

func TestCopyTensorFloat32ToMemHandlesSpatialStride(t *testing.T) {
	tests := []struct {
		name       string
		format     uint32
		dims       [RKNN_MAX_DIMS]uint32
		values     []float32
		wantPacked []float32
	}{
		{
			name:   "NHWC",
			format: RKNN_TENSOR_NHWC,
			dims:   [RKNN_MAX_DIMS]uint32{1, 2, 2, 3},
			values: []float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12},
			wantPacked: []float32{
				1, 2, 3, 4, 5, 6, 0, 0, 0,
				7, 8, 9, 10, 11, 12, 0, 0, 0,
				0, 0, 0, 0, 0, 0, 0, 0, 0,
			},
		},
		{
			name:   "NCHW",
			format: RKNN_TENSOR_NCHW,
			dims:   [RKNN_MAX_DIMS]uint32{1, 3, 2, 2},
			values: []float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12},
			wantPacked: []float32{
				1, 2, 0, 3, 4, 0, 0, 0, 0,
				5, 6, 0, 7, 8, 0, 0, 0, 0,
				9, 10, 0, 11, 12, 0, 0, 0, 0,
			},
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			attr := TensorAttr{
				NDims:       4,
				Dims:        test.dims,
				NElems:      uint32(len(test.values)),
				Size:        uint32(len(test.values) * 4),
				SizeWithPad: uint32(len(test.wantPacked) * 4),
				Fmt:         test.format,
				Type:        RKNN_TENSOR_FLOAT32,
				WStride:     3,
				HStride:     3,
			}
			mem, buffer := testTensorMemory(len(test.wantPacked) * 4)
			for i := range buffer {
				buffer[i] = 0xff
			}

			if err := copyTensorFloat32ToMem(mem, attr, test.values); err != nil {
				t.Fatalf("copyTensorFloat32ToMem() error = %v", err)
			}
			got := unsafe.Slice((*float32)(mem.VirtAddr), len(test.wantPacked))
			for i, want := range test.wantPacked {
				if got[i] != want {
					t.Errorf("physical value[%d] = %v, want %v", i, got[i], want)
				}
			}
		})
	}
}

func TestTensorMemToRGBAHandlesSpatialStride(t *testing.T) {
	tests := []struct {
		name   string
		format uint32
		dims   [RKNN_MAX_DIMS]uint32
		nhwc   bool
		values []float32
		want   []byte
	}{
		{
			name:   "NHWC",
			format: RKNN_TENSOR_NHWC,
			dims:   [RKNN_MAX_DIMS]uint32{1, 2, 2, 3},
			nhwc:   true,
			values: []float32{-1, 0, 1, 1, 0, -1, -0.5, 0.5, 0, 0.5, -0.5, 1},
			want: []byte{
				0, 128, 255, 255,
				255, 128, 0, 255,
				64, 191, 128, 255,
				191, 64, 255, 255,
			},
		},
		{
			name:   "NCHW",
			format: RKNN_TENSOR_NCHW,
			dims:   [RKNN_MAX_DIMS]uint32{1, 3, 2, 2},
			values: []float32{-1, 1, -0.5, 0.5, 0, 0, 0.5, -0.5, 1, -1, 0, 1},
			want: []byte{
				0, 128, 255, 255,
				255, 128, 0, 255,
				64, 191, 128, 255,
				191, 64, 255, 255,
			},
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			const storageElements = 27
			attr := TensorAttr{
				NDims:       4,
				Dims:        test.dims,
				NElems:      uint32(len(test.values)),
				Size:        uint32(len(test.values) * 4),
				SizeWithPad: storageElements * 4,
				Fmt:         test.format,
				Type:        RKNN_TENSOR_FLOAT32,
				WStride:     3,
				HStride:     3,
			}
			mem, _ := testTensorMemory(storageElements * 4)
			storage := unsafe.Slice((*float32)(mem.VirtAddr), storageElements)
			for i := range storage {
				storage[i] = -2
			}

			layout, _, err := spatialLayoutFromAttr(attr)
			if err != nil {
				t.Fatal(err)
			}
			for channel := 0; channel < 3; channel++ {
				for y := 0; y < 2; y++ {
					for x := 0; x < 2; x++ {
						logicalIndex := layout.logicalIndex(0, channel, y, x)
						storageIndex := layout.storageIndex(0, channel, y, x)
						storage[storageIndex] = test.values[logicalIndex]
					}
				}
			}

			img, err := tensorMemToRGBA(mem, attr, 2, 2, test.nhwc)
			if err != nil {
				t.Fatalf("tensorMemToRGBA() error = %v", err)
			}
			for i, want := range test.want {
				if img.Pix[i] != want {
					t.Errorf("pixel byte[%d] = %d, want %d", i, img.Pix[i], want)
				}
			}
		})
	}
}

func TestTensorMemToRGBAUnpadsFloat16NCHW(t *testing.T) {
	attr := TensorAttr{
		NDims:       4,
		Dims:        [RKNN_MAX_DIMS]uint32{1, 3, 2, 2},
		NElems:      12,
		Size:        24,
		SizeWithPad: 54,
		Fmt:         RKNN_TENSOR_NCHW,
		Type:        RKNN_TENSOR_FLOAT16,
		WStride:     3,
		HStride:     3,
	}
	mem, _ := testTensorMemory(int(attr.SizeWithPad))
	storage := unsafe.Slice((*uint16)(mem.VirtAddr), int(mem.Size/2))
	for i := range storage {
		storage[i] = float32ToFloat16(-2)
	}
	planes := [][]float32{
		{-1, 1, -0.5, 0.5},
		{0, 0, 0.5, -0.5},
		{1, -1, 0, 1},
	}
	for channel, plane := range planes {
		for i, value := range plane {
			y, x := i/2, i%2
			storage[channel*9+y*3+x] = float32ToFloat16(value)
		}
	}

	img, err := tensorMemToRGBA(mem, attr, 2, 2, false)
	if err != nil {
		t.Fatalf("tensorMemToRGBA() error = %v", err)
	}
	want := []byte{
		0, 128, 255, 255,
		255, 128, 0, 255,
		64, 191, 128, 255,
		191, 64, 255, 255,
	}
	for i, value := range want {
		if img.Pix[i] != value {
			t.Errorf("pixel byte[%d] = %d, want %d", i, img.Pix[i], value)
		}
	}
}

func TestTensorMemToRGBAIgnoresAllocationPaddingWithoutSpatialStride(t *testing.T) {
	attr := TensorAttr{
		NDims:       4,
		Dims:        [RKNN_MAX_DIMS]uint32{1, 3, 1, 2},
		NElems:      6,
		Size:        24,
		SizeWithPad: 64,
		Fmt:         RKNN_TENSOR_NCHW,
		Type:        RKNN_TENSOR_FLOAT32,
	}
	mem, _ := testTensorMemory(int(attr.SizeWithPad))
	storage := unsafe.Slice((*float32)(mem.VirtAddr), int(mem.Size/4))
	copy(storage, []float32{-1, 1, 0, 0, 1, -1})
	for i := 6; i < len(storage); i++ {
		storage[i] = 100
	}

	img, err := tensorMemToRGBA(mem, attr, 2, 1, false)
	if err != nil {
		t.Fatalf("tensorMemToRGBA() error = %v", err)
	}
	want := []byte{0, 128, 255, 255, 255, 128, 0, 255}
	for i, value := range want {
		if img.Pix[i] != value {
			t.Errorf("pixel byte[%d] = %d, want %d", i, img.Pix[i], value)
		}
	}
}

func TestTensorMemToFloat32UnpadsSpatialStride(t *testing.T) {
	attr := TensorAttr{
		NDims:       4,
		Dims:        [RKNN_MAX_DIMS]uint32{1, 2, 2, 1},
		NElems:      4,
		Size:        16,
		SizeWithPad: 36,
		Fmt:         RKNN_TENSOR_NHWC,
		Type:        RKNN_TENSOR_FLOAT32,
		WStride:     3,
		HStride:     3,
	}
	mem, _ := testTensorMemory(int(attr.SizeWithPad))
	storage := unsafe.Slice((*float32)(mem.VirtAddr), int(mem.Size/4))
	storage[0], storage[1] = 1, 2
	storage[3], storage[4] = 3, 4

	got, err := tensorMemToFloat32(mem, attr)
	if err != nil {
		t.Fatalf("tensorMemToFloat32() error = %v", err)
	}
	want := []float32{1, 2, 3, 4}
	if len(got) != len(want) {
		t.Fatalf("tensorMemToFloat32() returned %d elements, want %d", len(got), len(want))
	}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("tensorMemToFloat32()[%d] = %v, want %v", i, got[i], want[i])
		}
	}
}

func TestStrideLayoutRejectsInsufficientBufferAndInvalidStride(t *testing.T) {
	attr := TensorAttr{
		Index:       1,
		NDims:       4,
		Dims:        [RKNN_MAX_DIMS]uint32{1, 2, 2, 3},
		NElems:      12,
		Size:        48,
		SizeWithPad: 108,
		Fmt:         RKNN_TENSOR_NHWC,
		Type:        RKNN_TENSOR_FLOAT32,
		WStride:     3,
		HStride:     3,
	}
	mem, _ := testTensorMemory(104)
	if err := copyTensorFloat32ToMem(mem, attr, make([]float32, 12)); err == nil {
		t.Fatal("copyTensorFloat32ToMem() accepted a buffer smaller than the stride layout")
	}

	attr.WStride = 1
	if _, _, err := spatialLayoutFromAttr(attr); err == nil {
		t.Fatal("spatialLayoutFromAttr() accepted a width stride smaller than the tensor width")
	}

	attr.WStride = 3
	attr.SizeWithPad = 100
	if err := validateSpatialTensorAttr(attr); err == nil {
		t.Fatal("validateSpatialTensorAttr() accepted a size_with_stride smaller than the layout")
	}
}

func TestResolveIOBufferSizesIncludesStrideFootprint(t *testing.T) {
	attr := TensorAttr{
		Index:   0,
		NDims:   4,
		Dims:    [RKNN_MAX_DIMS]uint32{1, 3, 2, 2},
		NElems:  12,
		Size:    24,
		Fmt:     RKNN_TENSOR_NCHW,
		Type:    RKNN_TENSOR_FLOAT16,
		WStride: 3,
		HStride: 3,
	}
	tensorSize, allocSize, err := resolveIOBufferSizes(attr, 0, false, "input")
	if err != nil {
		t.Fatalf("resolveIOBufferSizes() error = %v", err)
	}
	if tensorSize != 24 {
		t.Errorf("tensor size = %d, want logical size 24", tensorSize)
	}
	if allocSize != 54 {
		t.Errorf("allocation size = %d, want stride footprint 54", allocSize)
	}
}

func TestConfigurePipelineVAERejectsInvalidSpatialStride(t *testing.T) {
	p := &Pipeline{Width: 16, Height: 16}
	input := []TensorAttr{{
		NDims:   4,
		Dims:    [RKNN_MAX_DIMS]uint32{1, 4, 2, 2},
		Fmt:     RKNN_TENSOR_NCHW,
		Type:    RKNN_TENSOR_FLOAT16,
		WStride: 1,
	}}
	output := []TensorAttr{{
		NDims: 4,
		Dims:  [RKNN_MAX_DIMS]uint32{1, 3, 16, 16},
		Fmt:   RKNN_TENSOR_NCHW,
		Type:  RKNN_TENSOR_FLOAT16,
	}}
	if err := configurePipelineFromVAEIO(p, input, output); err == nil {
		t.Fatal("configurePipelineFromVAEIO() accepted a width stride smaller than the input width")
	}
}

func TestStrideInputClearsPaddingForFloat16(t *testing.T) {
	attr := TensorAttr{
		NDims:       4,
		Dims:        [RKNN_MAX_DIMS]uint32{1, 2, 2, 1},
		NElems:      4,
		Size:        8,
		SizeWithPad: 18,
		Fmt:         RKNN_TENSOR_NHWC,
		Type:        RKNN_TENSOR_FLOAT16,
		WStride:     3,
		HStride:     3,
	}
	mem, buffer := testTensorMemory(int(attr.SizeWithPad))
	for i := range buffer {
		buffer[i] = 0xff
	}
	if err := copyTensorFloat32ToMem(mem, attr, []float32{1, 2, 3, 4}); err != nil {
		t.Fatalf("copyTensorFloat32ToMem() error = %v", err)
	}
	got := unsafe.Slice((*uint16)(mem.VirtAddr), int(mem.Size/2))
	want := []uint16{float32ToFloat16(1), float32ToFloat16(2), 0, float32ToFloat16(3), float32ToFloat16(4), 0, 0, 0, 0}
	for i, value := range want {
		if got[i] != value {
			t.Errorf("physical float16 value[%d] = %#x, want %#x", i, got[i], value)
		}
	}
}
