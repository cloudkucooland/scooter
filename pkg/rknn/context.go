package rknn

import (
	"path/filepath"
	"runtime"
	"sync"
	"unsafe"

	"codeberg.org/indievisible/scooter/pkg/npu"
	"github.com/ebitengine/purego"
)

type RKNNContext struct {
	handle        Context
	cachedBuffers *ioBuffers
	bufferMu      sync.Mutex
}

func (c *RKNNContext) Init(modelPath string) error {
	if err := LoadLibrary(); err != nil {
		return err
	}
	if !filepath.IsAbs(modelPath) {
		abs, err := filepath.Abs(modelPath)
		if err != nil {
			return err
		}
		modelPath = abs
	}
	modelPtr, modelSlice := stringToBytePtr(modelPath)
	defer runtime.KeepAlive(modelSlice)

	npu.Lock()
	defer npu.Unlock()

	var handle Context
	// Pass size=0, flag=0, extend=nil to load directly from file path
	if ret := rknnInit(&handle, unsafe.Pointer(modelPtr), 0, 0, nil); ret != 0 {
		return wrapRKNNErrorWithMsg("rknn_init", ret, "model path %s", modelPath)
	}
	c.handle = handle
	return nil
}

func (c *RKNNContext) SetCoreMask(mask uint32) error {
	npu.Lock()
	defer npu.Unlock()
	if c.handle == 0 {
		return ErrContextNotInitialized
	}
	if ret := rknnSetCoreMask(c.handle, mask); ret != 0 {
		return wrapRKNNError("rknn_set_core_mask", ret)
	}
	return nil
}

func (c *RKNNContext) QueryIO() (inputs []TensorAttr, outputs []TensorAttr, err error) {
	npu.Lock()
	defer npu.Unlock()
	if c.handle == 0 {
		return nil, nil, ErrContextNotInitialized
	}
	return c.queryIOUnlocked()
}

// SetInputShapes selects dynamic input dimensions for this context.
func (c *RKNNContext) SetInputShapes(attrs []TensorAttr) error {
	npu.Lock()
	defer npu.Unlock()
	if c.handle == 0 {
		return ErrContextNotInitialized
	}
	return setInputShapes(c.handle, attrs)
}

// RunFloat32 executes a forward pass and copies all outputs as []float32 slices
// before releasing the C runtime buffers.
func (c *RKNNContext) RunFloat32(inputs []Input, nOutputs int) ([][]float32, error) {
	indices := make([]int, nOutputs)
	for i := 0; i < nOutputs; i++ {
		indices[i] = i
	}
	return c.RunFloat32Indices(inputs, indices)
}

// RunFloat32Indices executes a forward pass and queries specific output tensor indices.
func (c *RKNNContext) RunFloat32Indices(inputs []Input, outputIndices []int) ([][]float32, error) {
	npu.Lock()
	defer npu.Unlock()
	if c.handle == 0 {
		return nil, ErrContextNotInitialized
	}

	if len(inputs) > 0 {
		if ret := rknnInputsSet(c.handle, uint32(len(inputs)), &inputs[0]); ret != 0 {
			return nil, wrapRKNNError("rknn_inputs_set", ret)
		}
	}

	if ret := rknnRun(c.handle, nil); ret != 0 {
		return nil, wrapRKNNError("rknn_run", ret)
	}

	_, outputAttrs, err := c.queryIOUnlocked()
	if err != nil {
		return nil, err
	}

	for _, idx := range outputIndices {
		if idx < 0 || idx >= len(outputAttrs) {
			return nil, wrapBufferError("output index %d out of range (0-%d)", idx, len(outputAttrs)-1)
		}
	}
	if len(outputIndices) == 0 {
		return [][]float32{}, nil
	}

	// RKNN runtimes expect one rknn_output entry per model output. Sparse
	// single-output requests can cause some versions to read beyond the array.
	allOutputs := make([]Output, len(outputAttrs))
	for i := range allOutputs {
		allOutputs[i] = Output{WantFloat: 1, Index: uint32(i)}
	}
	if ret := rknnOutputsGet(c.handle, uint32(len(allOutputs)), &allOutputs[0], nil); ret != 0 {
		return nil, wrapRKNNErrorWithMsg("rknn_outputs_get", ret, "outputs count %d", len(allOutputs))
	}
	defer rknnOutputsRelease(c.handle, uint32(len(allOutputs)), &allOutputs[0])

	results := make([][]float32, len(outputIndices))
	for i, idx := range outputIndices {
		out := &allOutputs[idx]
		if out.Buf == nil || out.Size == 0 {
			return nil, wrapBufferError("rknn_outputs_get returned empty buffer for index %d", idx)
		}
		if out.Size%4 != 0 {
			return nil, wrapBufferError("rknn_outputs_get returned %d bytes for index %d; float32 output size must be divisible by 4", out.Size, idx)
		}
		count := int(out.Size / 4)
		src := unsafe.Slice((*float32)(out.Buf), count)
		results[i] = append([]float32(nil), src...)
	}
	return results, nil
}

func (c *RKNNContext) queryIOUnlocked() (inputs []TensorAttr, outputs []TensorAttr, err error) {
	var ioNum InputOutputNum
	if ret := rknnQuery(c.handle, RKNN_QUERY_IN_OUT_NUM, unsafe.Pointer(&ioNum), uint32(unsafe.Sizeof(ioNum))); ret != 0 {
		return nil, nil, wrapRKNNError("rknn_query IN_OUT_NUM", ret)
	}

	inputs = make([]TensorAttr, ioNum.NInput)
	for i := uint32(0); i < ioNum.NInput; i++ {
		inputs[i].Index = i
		if ret := rknnQuery(c.handle, RKNN_QUERY_INPUT_ATTR, unsafe.Pointer(&inputs[i]), uint32(unsafe.Sizeof(inputs[i]))); ret != 0 {
			return nil, nil, wrapRKNNErrorWithMsg("rknn_query", ret, "INPUT_ATTR[%d]", i)
		}
		// RKNN may overwrite Index; restore positional index for inputs_set.
		inputs[i].Index = i
	}

	outputs = make([]TensorAttr, ioNum.NOutput)
	for i := uint32(0); i < ioNum.NOutput; i++ {
		outputs[i].Index = i
		if ret := rknnQuery(c.handle, RKNN_QUERY_OUTPUT_ATTR, unsafe.Pointer(&outputs[i]), uint32(unsafe.Sizeof(outputs[i]))); ret != 0 {
			return nil, nil, wrapRKNNErrorWithMsg("rknn_query", ret, "OUTPUT_ATTR[%d]", i)
		}
		// RKNN may overwrite Index (e.g., 127); outputs are addressed by position.
		outputs[i].Index = i
	}
	return inputs, outputs, nil
}

func (c *RKNNContext) CreateMem(size uint32) (*TensorMem, error) {
	npu.Lock()
	defer npu.Unlock()
	if c.handle == 0 {
		return nil, ErrContextNotInitialized
	}
	mem := rknnCreateMem(c.handle, size)
	if mem == nil {
		return nil, wrapBufferError("rknn_create_mem failed for size %d", size)
	}
	return mem, nil
}

func (c *RKNNContext) DestroyMem(mem *TensorMem) error {
	if mem == nil {
		return nil
	}
	npu.Lock()
	defer npu.Unlock()
	if c.handle == 0 {
		return ErrContextNotInitialized
	}
	return c.destroyMemUnlocked(mem)
}

func (c *RKNNContext) destroyMemUnlocked(mem *TensorMem) error {
	if mem == nil || c.handle == 0 {
		return nil
	}
	if ret := rknnDestroyMem(c.handle, mem); ret != 0 {
		return wrapRKNNError("rknn_destroy_mem", ret)
	}
	return nil
}

func (c *RKNNContext) SetIOMem(mem *TensorMem, attr *TensorAttr) error {
	npu.Lock()
	defer npu.Unlock()
	if c.handle == 0 {
		return ErrContextNotInitialized
	}
	if ret := rknnSetIOMem(c.handle, mem, attr); ret != 0 {
		return wrapRKNNErrorWithMsg("rknn_set_io_mem", ret, "tensor index %d", attr.Index)
	}
	return nil
}

func (c *RKNNContext) MemSync(mem *TensorMem, mode uint32) error {
	npu.Lock()
	defer npu.Unlock()
	if c.handle == 0 || rknnMemSyncSym == 0 || mem == nil {
		return nil
	}
	if rknnMemSyncFn == nil {
		purego.RegisterFunc(&rknnMemSyncFn, rknnMemSyncSym)
	}
	if ret := rknnMemSyncFn(c.handle, mem, mode); ret != 0 {
		return wrapRKNNErrorWithMsg("rknn_mem_sync", ret, "mode %d", mode)
	}
	return nil
}

func (c *RKNNContext) QuerySDKVersion() (apiVersion, driverVersion string, err error) {
	npu.Lock()
	defer npu.Unlock()
	if c.handle == 0 {
		return "", "", ErrContextNotInitialized
	}
	var ver struct {
		ApiVersion    [128]byte
		DriverVersion [128]byte
	}
	if ret := rknnQuery(c.handle, RKNN_QUERY_SDK_VERSION, unsafe.Pointer(&ver), uint32(unsafe.Sizeof(ver))); ret != 0 {
		return "", "", wrapRKNNError("rknn_query SDK_VERSION", ret)
	}
	apiVersion = unixString(ver.ApiVersion[:])
	driverVersion = unixString(ver.DriverVersion[:])
	return apiVersion, driverVersion, nil
}

func (c *RKNNContext) QueryCustomString() (string, error) {
	npu.Lock()
	defer npu.Unlock()
	if c.handle == 0 {
		return "", ErrContextNotInitialized
	}
	var buf [2048]byte
	if ret := rknnQuery(c.handle, RKNN_QUERY_CUSTOM_STRING, unsafe.Pointer(&buf[0]), uint32(len(buf))); ret != 0 {
		return "", wrapRKNNError("rknn_query CUSTOM_STRING", ret)
	}
	return unixString(buf[:]), nil
}

func unixString(b []byte) string {
	for i, v := range b {
		if v == 0 {
			return string(b[:i])
		}
	}
	return string(b)
}

func (c *RKNNContext) Close() error {
	c.bufferMu.Lock()
	defer c.bufferMu.Unlock()
	if c.cachedBuffers != nil {
		c.cachedBuffers.destroy()
		c.cachedBuffers = nil
	}
	npu.Lock()
	defer npu.Unlock()
	if c.handle == 0 {
		return nil
	}
	ret := rknnDestroy(c.handle)
	c.handle = 0
	if ret != 0 {
		return wrapRKNNError("rknn_destroy", ret)
	}
	return nil
}

func stringToBytePtr(s string) (*byte, []byte) {
	b := append([]byte(s), 0)
	return &b[0], b
}
