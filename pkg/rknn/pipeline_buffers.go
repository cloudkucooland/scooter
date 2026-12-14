package rknn

import (
	"fmt"
	"image"
	"math"
	"runtime"
	"unsafe"

	"codeberg.org/indievisible/scooter/pkg/npu"
)

type ioBuffers struct {
	ctx         *RKNNContext
	inputsAttr  []TensorAttr
	outputsAttr []TensorAttr
	inMems      []*TensorMem
	outMems     []*TensorMem
}

func allocIOBuffers(ctx *RKNNContext, minInputElements map[int]uint64) (*ioBuffers, error) {
	inputsAttr, outputsAttr, err := ctx.QueryIO()
	if err != nil {
		return nil, err
	}
	return allocIOBuffersFromAttrs(ctx, inputsAttr, outputsAttr, minInputElements)
}

func resolveIOBufferSizes(attr TensorAttr, minElements uint64, hasMin bool, kind string) (tensorSize, allocSize uint32, err error) {
	tensorSize = attr.Size
	if tensorSize == 0 {
		if elems := tensorAttrElementCount(attr); elems > 0 {
			if inferred, inferErr := inputTensorByteSize(attr, elems); inferErr == nil {
				tensorSize = inferred
			}
		}
	}
	if hasMin {
		minSize, sizeErr := inputTensorByteSize(attr, minElements)
		if sizeErr != nil {
			return 0, 0, fmt.Errorf("size %s tensor %d: %w", kind, attr.Index, sizeErr)
		}
		if minSize > tensorSize {
			tensorSize = minSize
		}
	}
	if tensorSize == 0 {
		return 0, 0, fmt.Errorf("%s tensor %d has zero buffer size", kind, attr.Index)
	}
	allocSize = tensorSize
	if attr.SizeWithPad > allocSize {
		allocSize = attr.SizeWithPad
	}
	layout, hasLayout, err := spatialLayoutFromAttr(attr)
	if err != nil {
		return 0, 0, err
	}
	if hasLayout {
		storageElements, err := layout.storageElements()
		if err != nil {
			return 0, 0, fmt.Errorf("size %s tensor %d: %w", kind, attr.Index, err)
		}
		stridedSize, err := inputTensorByteSize(attr, storageElements)
		if err != nil {
			return 0, 0, fmt.Errorf("size %s tensor %d: %w", kind, attr.Index, err)
		}
		if attr.SizeWithPad > 0 && attr.SizeWithPad < stridedSize {
			return 0, 0, fmt.Errorf("%s tensor %d size_with_stride %d is smaller than its stride layout size %d",
				kind, attr.Index, attr.SizeWithPad, stridedSize)
		}
		if stridedSize > allocSize {
			allocSize = stridedSize
		}
	}
	return tensorSize, allocSize, nil
}

func allocIOBuffersFromAttrs(ctx *RKNNContext, inputsAttr, outputsAttr []TensorAttr, minInputElements map[int]uint64) (*ioBuffers, error) {
	b := &ioBuffers{
		ctx:         ctx,
		inputsAttr:  append([]TensorAttr(nil), inputsAttr...),
		outputsAttr: append([]TensorAttr(nil), outputsAttr...),
		inMems:      make([]*TensorMem, len(inputsAttr)),
		outMems:     make([]*TensorMem, len(outputsAttr)),
	}

	for i := range b.inputsAttr {
		attr := &b.inputsAttr[i]
		minElements, hasMin := minInputElements[i]
		tensorSize, allocSize, err := resolveIOBufferSizes(*attr, minElements, hasMin, "input")
		if err != nil {
			b.free()
			return nil, err
		}
		if attr.Size < tensorSize {
			attr.Size = tensorSize
		}
		mem, err := ctx.CreateMem(allocSize)
		if err != nil {
			b.free()
			return nil, fmt.Errorf("create input mem %d: %w", i, err)
		}
		b.inMems[i] = mem
		if err := ctx.SetIOMem(mem, attr); err != nil {
			b.free()
			return nil, fmt.Errorf("set input io mem %d: %w", i, err)
		}
	}

	for i := range b.outputsAttr {
		attr := &b.outputsAttr[i]
		tensorSize, allocSize, err := resolveIOBufferSizes(*attr, 0, false, "output")
		if err != nil {
			b.free()
			return nil, err
		}
		if attr.Size < tensorSize {
			attr.Size = tensorSize
		}
		mem, err := ctx.CreateMem(allocSize)
		if err != nil {
			b.free()
			return nil, fmt.Errorf("create output mem %d: %w", i, err)
		}
		b.outMems[i] = mem
		if err := ctx.SetIOMem(mem, attr); err != nil {
			b.free()
			return nil, fmt.Errorf("set output io mem %d: %w", i, err)
		}
	}

	return b, nil
}

func tensorElementByteSize(tensorType uint32) (uint64, error) {
	switch tensorType {
	case RKNN_TENSOR_INT64:
		return 8, nil
	case RKNN_TENSOR_INT32, RKNN_TENSOR_UINT32, RKNN_TENSOR_FLOAT32:
		return 4, nil
	case RKNN_TENSOR_INT16, RKNN_TENSOR_UINT16, RKNN_TENSOR_FLOAT16:
		return 2, nil
	case RKNN_TENSOR_INT8, RKNN_TENSOR_UINT8, RKNN_TENSOR_BOOL:
		return 1, nil
	default:
		return 0, fmt.Errorf("unsupported tensor type %d", tensorType)
	}
}

func inputTensorByteSize(attr TensorAttr, elements uint64) (uint32, error) {
	elementBytes, err := tensorElementByteSize(attr.Type)
	if err != nil {
		return 0, fmt.Errorf("unsupported input tensor type %d", attr.Type)
	}
	size := elements * elementBytes
	if elements != 0 && size/elements != elementBytes {
		return 0, fmt.Errorf("input tensor size overflows")
	}
	if size > uint64(^uint32(0)) {
		return 0, fmt.Errorf("input tensor size %d exceeds supported buffer size", size)
	}
	return uint32(size), nil
}

func (b *ioBuffers) free() {
	if b == nil {
		return
	}
	for i, mem := range b.inMems {
		if mem != nil {
			if b.ctx != nil {
				_ = b.ctx.DestroyMem(mem)
			}
			b.inMems[i] = nil
		}
	}
	for i, mem := range b.outMems {
		if mem != nil {
			if b.ctx != nil {
				_ = b.ctx.DestroyMem(mem)
			}
			b.outMems[i] = nil
		}
	}
}

func (b *ioBuffers) runOnly() error {
	if b.ctx != nil {
		for _, mem := range b.inMems {
			if mem != nil {
				_ = b.ctx.MemSync(mem, RKNN_MEM_SYNC_CPU_TO_NPU)
			}
		}
	}
	npu.Lock()
	ret := rknnRun(b.ctx.handle, nil)
	npu.Unlock()
	if ret != 0 {
		return fmt.Errorf("rknn_run failed: %d", ret)
	}
	if b.ctx != nil {
		for _, mem := range b.outMems {
			if mem != nil {
				_ = b.ctx.MemSync(mem, RKNN_MEM_SYNC_NPU_TO_CPU)
			}
		}
	}
	return nil
}

func (b *ioBuffers) runAndReadOutputs() ([][]float32, error) {
	if err := b.runOnly(); err != nil {
		return nil, err
	}

	results := make([][]float32, len(b.outputsAttr))
	for i, attr := range b.outputsAttr {
		out, err := tensorMemToFloat32(b.outMems[i], attr)
		if err != nil {
			return nil, err
		}
		results[i] = out
	}
	return results, nil
}

func (b *ioBuffers) runAndReadFirstOutputInto(dst []float32) ([]float32, error) {
	if err := b.runOnly(); err != nil {
		return nil, err
	}
	if len(b.outputsAttr) == 0 {
		return nil, fmt.Errorf("model returned no outputs")
	}
	return tensorMemToFloat32Into(dst, b.outMems[0], b.outputsAttr[0])
}

func runSubmodelZeroCopy(ctx *RKNNContext, writeInput func(mem *TensorMem, attr TensorAttr) error) ([][]float32, []TensorAttr, error) {
	bufs, err := allocIOBuffers(ctx, nil)
	if err != nil {
		return nil, nil, err
	}
	defer bufs.free()

	if len(bufs.inputsAttr) == 0 {
		return nil, nil, fmt.Errorf("submodel has no inputs")
	}

	if err := writeInput(bufs.inMems[0], bufs.inputsAttr[0]); err != nil {
		return nil, nil, err
	}
	runtime.KeepAlive(bufs)

	outs, err := bufs.runAndReadOutputs()
	if err != nil {
		return nil, nil, err
	}
	return outs, bufs.outputsAttr, nil
}

func writeTokenIDsToMem(mem *TensorMem, attr TensorAttr, ids []int32) error {
	switch attr.Type {
	case RKNN_TENSOR_INT64:
		ids64 := make([]int64, len(ids))
		for i, v := range ids {
			ids64[i] = int64(v)
		}
		if err := copyInt64ToMem(mem, attr, ids64); err != nil {
			return err
		}
		runtime.KeepAlive(ids64)
		return nil
	case RKNN_TENSOR_INT32:
		return copyInt32ToMem(mem, attr, ids)
	default:
		return fmt.Errorf("token tensor %d has unsupported type %d", attr.Index, attr.Type)
	}
}

func writeTimestepToMem(mem *TensorMem, attr TensorAttr, timestep int) error {
	switch attr.Type {
	case RKNN_TENSOR_INT64:
		ts := []int64{int64(timestep)}
		if err := copyInt64ToMem(mem, attr, ts); err != nil {
			return err
		}
		runtime.KeepAlive(ts)
		return nil
	case RKNN_TENSOR_INT32:
		ts := []int32{int32(timestep)}
		if err := copyInt32ToMem(mem, attr, ts); err != nil {
			return err
		}
		runtime.KeepAlive(ts)
		return nil
	case RKNN_TENSOR_FLOAT32, RKNN_TENSOR_FLOAT16:
		ts := []float32{float32(timestep)}
		if err := copyTensorFloat32ToMem(mem, attr, ts); err != nil {
			return err
		}
		runtime.KeepAlive(ts)
		return nil
	default:
		return fmt.Errorf("unsupported timestep tensor type %d", attr.Type)
	}
}

func validateInputTensorBuffer(mem *TensorMem, attr TensorAttr, elements, elementBytes uint64) error {
	if mem == nil || mem.VirtAddr == nil {
		return fmt.Errorf("tensor %d has no bound input memory", attr.Index)
	}
	if elementBytes == 0 {
		return fmt.Errorf("tensor %d has invalid element byte size 0", attr.Index)
	}
	if elements == 0 {
		return fmt.Errorf("tensor %d input must not be empty", attr.Index)
	}
	sourceBytes := elements * elementBytes
	if sourceBytes/elementBytes != elements {
		return fmt.Errorf("tensor %d input size overflows (%d elements)", attr.Index, elements)
	}
	if mem.Size == 0 || uint64(mem.Size)%elementBytes != 0 {
		return fmt.Errorf("tensor %d has invalid input buffer size %d bytes for %d-byte elements", attr.Index, mem.Size, elementBytes)
	}
	if attr.Size > 0 && uint64(attr.Size)%elementBytes != 0 {
		return fmt.Errorf("tensor %d reports invalid size %d bytes for %d-byte elements", attr.Index, attr.Size, elementBytes)
	}
	if attr.Size > mem.Size {
		return fmt.Errorf("tensor %d reports size %d bytes, larger than its %d-byte input buffer", attr.Index, attr.Size, mem.Size)
	}
	if sourceBytes > uint64(mem.Size) {
		return fmt.Errorf("tensor %d input has %d elements (%d bytes), exceeding its %d-byte buffer (reported tensor size %d)", attr.Index, elements, sourceBytes, mem.Size, attr.Size)
	}
	if attr.Size > 0 && sourceBytes > uint64(attr.Size) {
		return fmt.Errorf("tensor %d input has %d elements (%d bytes), exceeding reported tensor size %d bytes", attr.Index, elements, sourceBytes, attr.Size)
	}
	if attr.NElems > 0 {
		if elements != uint64(attr.NElems) {
			return fmt.Errorf("tensor %d input has %d elements, but tensor expects %d elements", attr.Index, elements, attr.NElems)
		}
	} else if attr.Size > 0 {
		if sourceBytes != uint64(attr.Size) {
			return fmt.Errorf("tensor %d input has %d elements (%d bytes), but tensor size is %d bytes (buffer %d bytes)", attr.Index, elements, sourceBytes, attr.Size, mem.Size)
		}
	} else if sourceBytes != uint64(mem.Size) {
		return fmt.Errorf("tensor %d input has %d elements (%d bytes), but its buffer is %d bytes", attr.Index, elements, sourceBytes, mem.Size)
	}
	return nil
}

func copyInt64ToMem(mem *TensorMem, attr TensorAttr, src []int64) error {
	if attr.Type != RKNN_TENSOR_INT64 {
		return fmt.Errorf("tensor %d has type %d; expected int64", attr.Index, attr.Type)
	}
	if err := validateInputTensorBuffer(mem, attr, uint64(len(src)), 8); err != nil {
		return err
	}
	dest := unsafe.Slice((*int64)(mem.VirtAddr), len(src))
	copy(dest, src)
	return nil
}

func copyInt32ToMem(mem *TensorMem, attr TensorAttr, src []int32) error {
	if attr.Type != RKNN_TENSOR_INT32 {
		return fmt.Errorf("tensor %d has type %d; expected int32", attr.Index, attr.Type)
	}
	if err := validateInputTensorBuffer(mem, attr, uint64(len(src)), 4); err != nil {
		return err
	}
	dest := unsafe.Slice((*int32)(mem.VirtAddr), len(src))
	copy(dest, src)
	return nil
}

func copyTensorFloat32ToMem(mem *TensorMem, attr TensorAttr, src []float32) error {
	var elementBytes uint64
	switch attr.Type {
	case RKNN_TENSOR_FLOAT16:
		elementBytes = 2
	case RKNN_TENSOR_FLOAT32:
		elementBytes = 4
	default:
		return fmt.Errorf("tensor %d has unsupported float input type %d", attr.Index, attr.Type)
	}
	if err := validateInputTensorBuffer(mem, attr, uint64(len(src)), elementBytes); err != nil {
		return err
	}
	layout, hasLayout, err := spatialLayoutFromAttr(attr)
	if err != nil {
		return err
	}
	if hasLayout {
		logicalElements, err := layout.logicalElements()
		if err != nil {
			return fmt.Errorf("tensor %d: %w", attr.Index, err)
		}
		storageElements, err := layout.storageElements()
		if err != nil {
			return fmt.Errorf("tensor %d: %w", attr.Index, err)
		}
		if logicalElements != uint64(len(src)) {
			return fmt.Errorf("tensor %d input has %d values, but its shape requires %d", attr.Index, len(src), logicalElements)
		}
		if storageElements != logicalElements {
			if err := validateTensorStorage(mem, attr, layout, elementBytes); err != nil {
				return err
			}
			clear(unsafe.Slice((*byte)(mem.VirtAddr), int(mem.Size)))
			var dst16 []uint16
			var dst32 []float32
			if attr.Type == RKNN_TENSOR_FLOAT16 {
				dst16 = unsafe.Slice((*uint16)(mem.VirtAddr), int(mem.Size/2))
			} else {
				dst32 = unsafe.Slice((*float32)(mem.VirtAddr), int(mem.Size/4))
			}
			for batch := 0; batch < layout.batch; batch++ {
				for channel := 0; channel < layout.channels; channel++ {
					for y := 0; y < layout.height; y++ {
						for x := 0; x < layout.width; x++ {
							srcIndex := layout.logicalIndex(batch, channel, y, x)
							dstIndex := layout.storageIndex(batch, channel, y, x)
							if attr.Type == RKNN_TENSOR_FLOAT16 {
								dst16[dstIndex] = float32ToFloat16(src[srcIndex])
							} else {
								dst32[dstIndex] = src[srcIndex]
							}
						}
					}
				}
			}
			return nil
		}
	}
	if attr.Type == RKNN_TENSOR_FLOAT16 {
		dest := unsafe.Slice((*uint16)(mem.VirtAddr), len(src))
		for i := range src {
			dest[i] = float32ToFloat16(src[i])
		}
		return nil
	}
	dest := unsafe.Slice((*float32)(mem.VirtAddr), len(src))
	copy(dest, src)
	return nil
}

func tensorMemToFloat32(mem *TensorMem, attr TensorAttr) ([]float32, error) {
	return tensorMemToFloat32Into(nil, mem, attr)
}

func tensorMemToFloat32Into(dst []float32, mem *TensorMem, attr TensorAttr) ([]float32, error) {
	if mem == nil || mem.VirtAddr == nil {
		return nil, fmt.Errorf("tensor %d has no bound memory", attr.Index)
	}
	if attr.Size == 0 || attr.Size > mem.Size {
		return nil, fmt.Errorf("tensor %d reports output size %d bytes, but its buffer is %d bytes", attr.Index, attr.Size, mem.Size)
	}
	layout, hasLayout, err := spatialLayoutFromAttr(attr)
	if err != nil {
		return nil, err
	}
	if hasLayout {
		logicalElements, err := layout.logicalElements()
		if err != nil {
			return nil, fmt.Errorf("tensor %d: %w", attr.Index, err)
		}
		storageElements, err := layout.storageElements()
		if err != nil {
			return nil, fmt.Errorf("tensor %d: %w", attr.Index, err)
		}
		if storageElements != logicalElements {
			return tensorMemToFloat32StridedInto(dst, mem, attr, layout)
		}
	}
	switch attr.Type {
	case RKNN_TENSOR_FLOAT16:
		if attr.Size%2 != 0 {
			return nil, fmt.Errorf("tensor %d has invalid float16 byte size %d", attr.Index, attr.Size)
		}
		n := int(attr.Size / 2)
		src := unsafe.Slice((*uint16)(mem.VirtAddr), n)
		if cap(dst) < n {
			dst = make([]float32, n)
		} else {
			dst = dst[:n]
		}
		for i, v := range src {
			dst[i] = float16ToFloat32(v)
		}
		return dst, nil
	case RKNN_TENSOR_FLOAT32:
		if attr.Size%4 != 0 {
			return nil, fmt.Errorf("tensor %d has invalid float32 byte size %d", attr.Index, attr.Size)
		}
		n := int(attr.Size / 4)
		src := unsafe.Slice((*float32)(mem.VirtAddr), n)
		if cap(dst) < n {
			dst = make([]float32, n)
		} else {
			dst = dst[:n]
		}
		copy(dst, src)
		return dst, nil
	default:
		return nil, fmt.Errorf("unsupported output tensor type %d for tensor %d", attr.Type, attr.Index)
	}
}

func tensorMemToFloat32StridedInto(dst []float32, mem *TensorMem, attr TensorAttr, layout spatialTensorLayout) ([]float32, error) {
	var elementBytes uint64
	switch attr.Type {
	case RKNN_TENSOR_FLOAT16:
		elementBytes = 2
	case RKNN_TENSOR_FLOAT32:
		elementBytes = 4
	default:
		return nil, fmt.Errorf("unsupported output tensor type %d for tensor %d", attr.Type, attr.Index)
	}
	if err := validateTensorStorage(mem, attr, layout, elementBytes); err != nil {
		return nil, err
	}
	logicalElements, _ := layout.logicalElements()
	dst = resizeFloat32(dst, int(logicalElements))
	var src16 []uint16
	var src32 []float32
	if attr.Type == RKNN_TENSOR_FLOAT16 {
		src16 = unsafe.Slice((*uint16)(mem.VirtAddr), int(mem.Size/2))
	} else {
		src32 = unsafe.Slice((*float32)(mem.VirtAddr), int(mem.Size/4))
	}
	for batch := 0; batch < layout.batch; batch++ {
		for channel := 0; channel < layout.channels; channel++ {
			for y := 0; y < layout.height; y++ {
				for x := 0; x < layout.width; x++ {
					logicalIndex := layout.logicalIndex(batch, channel, y, x)
					storageIndex := layout.storageIndex(batch, channel, y, x)
					if attr.Type == RKNN_TENSOR_FLOAT16 {
						dst[logicalIndex] = float16ToFloat32(src16[storageIndex])
					} else {
						dst[logicalIndex] = src32[storageIndex]
					}
				}
			}
		}
	}
	return dst, nil
}

func resizeFloat32(dst []float32, size int) []float32 {
	if cap(dst) < size {
		return make([]float32, size)
	}
	return dst[:size]
}

func floatToUint8(v float32) uint8 {
	x := float64(v)*127.5 + 127.5
	if !(x > 0) {
		return 0
	}
	if x >= 255 {
		return 255
	}
	return uint8(math.Round(x))
}

func tensorMemToRGBA(mem *TensorMem, attr TensorAttr, width, height int, isNHWC bool) (*image.RGBA, error) {
	if mem == nil || mem.VirtAddr == nil {
		return nil, fmt.Errorf("tensor %d has no bound memory", attr.Index)
	}
	if width <= 0 || height <= 0 {
		return nil, fmt.Errorf("invalid image dimensions %dx%d", width, height)
	}
	if attr.Size == 0 || attr.Size > mem.Size {
		return nil, fmt.Errorf("tensor %d reports output size %d bytes, but its buffer is %d bytes", attr.Index, attr.Size, mem.Size)
	}

	planeSize := width * height
	wantElems := planeSize * 3
	layout := denseSpatialLayout(width, height, isNHWC)
	hasLayout := attr.NDims == 4
	if hasLayout {
		expectedFormat := uint32(RKNN_TENSOR_NCHW)
		if isNHWC {
			expectedFormat = RKNN_TENSOR_NHWC
		}
		if attr.Fmt != expectedFormat {
			return nil, fmt.Errorf("tensor %d format %s disagrees with requested image layout %s",
				attr.Index, tensorFmtName(attr.Fmt), tensorFmtName(expectedFormat))
		}
		var err error
		layout, hasLayout, err = spatialLayoutFromAttr(attr)
		if err != nil {
			return nil, err
		}
		if !hasLayout {
			return nil, fmt.Errorf("tensor %d has incomplete 4D image layout metadata", attr.Index)
		}
		if layout.batch != 1 || layout.channels != 3 || layout.height != height || layout.width != width {
			return nil, fmt.Errorf("tensor %d dimensions do not match RGB image %dx%d", attr.Index, width, height)
		}
	}

	img := image.NewRGBA(image.Rect(0, 0, width, height))
	pix := img.Pix

	switch attr.Type {
	case RKNN_TENSOR_FLOAT16:
		if attr.Size%2 != 0 {
			return nil, fmt.Errorf("tensor %d has invalid float16 byte size %d", attr.Index, attr.Size)
		}
		if err := validateImageTensorStorage(mem, attr, layout, hasLayout, uint64(wantElems), 2); err != nil {
			return nil, err
		}
		src := unsafe.Slice((*uint16)(mem.VirtAddr), int(mem.Size/2))
		for y := 0; y < height; y++ {
			for x := 0; x < width; x++ {
				dstOff := (y*width + x) * 4
				for channel := 0; channel < 3; channel++ {
					srcOff := layout.storageIndex(0, channel, y, x)
					pix[dstOff+channel] = floatToUint8(float16ToFloat32(src[srcOff]))
				}
				pix[dstOff+3] = 255
			}
		}
		return img, nil
	case RKNN_TENSOR_FLOAT32:
		if attr.Size%4 != 0 {
			return nil, fmt.Errorf("tensor %d has invalid float32 byte size %d", attr.Index, attr.Size)
		}
		if err := validateImageTensorStorage(mem, attr, layout, hasLayout, uint64(wantElems), 4); err != nil {
			return nil, err
		}
		src := unsafe.Slice((*float32)(mem.VirtAddr), int(mem.Size/4))
		for y := 0; y < height; y++ {
			for x := 0; x < width; x++ {
				dstOff := (y*width + x) * 4
				for channel := 0; channel < 3; channel++ {
					srcOff := layout.storageIndex(0, channel, y, x)
					pix[dstOff+channel] = floatToUint8(src[srcOff])
				}
				pix[dstOff+3] = 255
			}
		}
		return img, nil
	default:
		return nil, fmt.Errorf("unsupported output tensor type %d for tensor %d", attr.Type, attr.Index)
	}
}

func validateImageTensorStorage(mem *TensorMem, attr TensorAttr, layout spatialTensorLayout, hasLayout bool, logicalElements, elementBytes uint64) error {
	if !hasLayout {
		logicalBytes := logicalElements * elementBytes
		if uint64(attr.Size) != logicalBytes {
			return fmt.Errorf("output tensor has %d bytes, expected %d for RGB image", attr.Size, logicalBytes)
		}
		if logicalBytes > uint64(mem.Size) {
			return fmt.Errorf("output tensor needs %d bytes, but its buffer is %d bytes", logicalBytes, mem.Size)
		}
		return nil
	}
	if err := validateTensorStorage(mem, attr, layout, elementBytes); err != nil {
		return err
	}
	got, err := layout.logicalElements()
	if err != nil {
		return err
	}
	if got != logicalElements {
		return fmt.Errorf("output tensor has %d logical values, expected %d for RGB image", got, logicalElements)
	}
	return nil
}

func float16ToFloat32(h uint16) float32 {
	sign := uint32(h>>15) & 0x01
	exp := uint32(h>>10) & 0x1f
	mant := uint32(h) & 0x3ff

	var fbits uint32
	if exp == 0 {
		if mant == 0 {
			fbits = sign << 31
		} else {
			exp = 127 - 15 + 1
			for (mant & 0x400) == 0 {
				mant <<= 1
				exp--
			}
			mant &= 0x3ff
			fbits = (sign << 31) | (exp << 23) | (mant << 13)
		}
	} else if exp == 31 {
		fbits = (sign << 31) | (255 << 23) | (mant << 13)
	} else {
		fbits = (sign << 31) | ((exp + (127 - 15)) << 23) | (mant << 13)
	}
	return *(*float32)(unsafe.Pointer(&fbits))
}

func float32ToFloat16(f float32) uint16 {
	bits := math.Float32bits(f)
	sign := uint16((bits >> 16) & 0x8000)
	rawExp := int((bits >> 23) & 0xff)
	mant := bits & 0x7fffff

	if rawExp == 0xff {
		if mant != 0 {
			return sign | 0x7e00 | uint16(mant>>13)
		}
		return sign | 0x7c00
	}

	exp := rawExp - 127 + 15
	if exp <= 0 {
		if exp < -10 {
			return sign
		}
		mant |= 0x800000
		shift := uint(14 - exp)
		rounded := (mant + ((uint32(1) << (shift - 1)) - 1) + ((mant >> shift) & 1)) >> shift
		return sign | uint16(rounded)
	}
	if exp >= 31 {
		return sign | 0x7c00
	}
	roundedMant := (mant + 0x0fff + ((mant >> 13) & 1)) >> 13
	return sign | uint16((exp<<10)+int(roundedMant))
}

func nchwToNHWC4(nchw []float32, h, w int) []float32 {
	return nchwToNHWC4Into(nil, nchw, h, w)
}

func nchwToNHWC4Into(nhwc, nchw []float32, h, w int) []float32 {
	if cap(nhwc) < len(nchw) {
		nhwc = make([]float32, len(nchw))
	} else {
		nhwc = nhwc[:len(nchw)]
	}
	plane := h * w
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			hw := y*w + x
			dst := hw * 4
			nhwc[dst+0] = nchw[0*plane+hw]
			nhwc[dst+1] = nchw[1*plane+hw]
			nhwc[dst+2] = nchw[2*plane+hw]
			nhwc[dst+3] = nchw[3*plane+hw]
		}
	}
	return nhwc
}

func nhwcToNCHW4(nhwc []float32, h, w int) []float32 {
	return nhwcToNCHW4Into(nil, nhwc, h, w)
}

func nhwcToNCHW4Into(nchw, nhwc []float32, h, w int) []float32 {
	if cap(nchw) < len(nhwc) {
		nchw = make([]float32, len(nhwc))
	} else {
		nchw = nchw[:len(nhwc)]
	}
	plane := h * w
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			hw := y*w + x
			src := hw * 4
			nchw[0*plane+hw] = nhwc[src+0]
			nchw[1*plane+hw] = nhwc[src+1]
			nchw[2*plane+hw] = nhwc[src+2]
			nchw[3*plane+hw] = nhwc[src+3]
		}
	}
	return nchw
}
