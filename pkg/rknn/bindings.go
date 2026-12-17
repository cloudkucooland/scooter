package rknn

import (
	"fmt"
	"path/filepath"
	"sync"
	"unsafe"

	"codeberg.org/indievisible/scooter/pkg/config"
	"codeberg.org/indievisible/scooter/pkg/npu"
	"github.com/ebitengine/purego"
)

func Lock()   { npu.Lock() }
func Unlock() { npu.Unlock() }

type Context uint64 // typedef uint64_t rknn_context

const (
	RKNN_MAX_DIMS     = 16
	RKNN_MAX_NAME_LEN = 256

	RKNN_NPU_CORE_AUTO  uint32 = 0
	RKNN_NPU_CORE_0     uint32 = 1
	RKNN_NPU_CORE_1     uint32 = 2
	RKNN_NPU_CORE_2     uint32 = 4
	RKNN_NPU_CORE_0_1   uint32 = 3
	RKNN_NPU_CORE_0_1_2 uint32 = 7

	RKNN_QUERY_IN_OUT_NUM    uint32 = 0
	RKNN_QUERY_INPUT_ATTR    uint32 = 1
	RKNN_QUERY_OUTPUT_ATTR   uint32 = 2
	RKNN_QUERY_SDK_VERSION   uint32 = 3
	RKNN_QUERY_MEM_SIZE      uint32 = 4
	RKNN_QUERY_CUSTOM_STRING uint32 = 5

	RKNN_TENSOR_FLOAT32 uint32 = 0
	RKNN_TENSOR_FLOAT16 uint32 = 1
	RKNN_TENSOR_INT8    uint32 = 2
	RKNN_TENSOR_UINT8   uint32 = 3
	RKNN_TENSOR_INT16   uint32 = 4
	RKNN_TENSOR_UINT16  uint32 = 5
	RKNN_TENSOR_INT32   uint32 = 6
	RKNN_TENSOR_UINT32  uint32 = 7
	RKNN_TENSOR_INT64   uint32 = 8
	RKNN_TENSOR_BOOL    uint32 = 9

	RKNN_TENSOR_NCHW      uint32 = 0
	RKNN_TENSOR_NHWC      uint32 = 1
	RKNN_TENSOR_NC1HWC2   uint32 = 2
	RKNN_TENSOR_UNDEFINED uint32 = 3
)

const (
	RKNN_TENSOR_QNT_NONE              uint32 = 0
	RKNN_TENSOR_QNT_DFP               uint32 = 1
	RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC uint32 = 2
)

type InputOutputNum struct {
	NInput  uint32
	NOutput uint32
}

type TensorAttr struct {
	Index       uint32
	NDims       uint32
	Dims        [RKNN_MAX_DIMS]uint32
	Name        [RKNN_MAX_NAME_LEN]byte
	NElems      uint32
	Size        uint32
	Fmt         uint32
	Type        uint32
	QntType     uint32
	Fl          int8
	_           [3]byte
	Zp          int32
	Scale       float32
	WStride     uint32
	SizeWithPad uint32
	PassThrough uint8
	HStride     uint32
}

type Input struct {
	Index       uint32
	_           [4]byte
	Buf         unsafe.Pointer
	Size        uint32
	PassThrough uint8
	Type        uint32
	Fmt         uint32
}

type Output struct {
	WantFloat  uint8
	IsPrealloc uint8
	_          [2]byte
	Index      uint32
	Buf        unsafe.Pointer
	Size       uint32
	_          [4]byte
}

type TensorMem struct {
	VirtAddr unsafe.Pointer
	PhysAddr uint64
	Fd       int32
	Offset   int32
	Size     uint32
	Flag     uint32
	PrivData unsafe.Pointer
}

var (
	libOnce sync.Once
	libErr  error
	lib     uintptr

	RKNN_MEM_SYNC_CPU_TO_NPU    uint32 = 0
	RKNN_MEM_SYNC_NPU_TO_CPU    uint32 = 1
	RKNN_MEM_SYNC_BIDIRECTIONAL uint32 = 2

	rknnInit           func(ctx *Context, model unsafe.Pointer, size uint32, flag uint32, extend unsafe.Pointer) int32
	rknnDestroy        func(ctx Context) int32
	rknnSetCoreMask    func(ctx Context, coreMask uint32) int32
	rknnQuery          func(ctx Context, cmd uint32, info unsafe.Pointer, size uint32) int32
	rknnInputsSet      func(ctx Context, nInputs uint32, inputs *Input) int32
	rknnRun            func(ctx Context, extend unsafe.Pointer) int32
	rknnOutputsGet     func(ctx Context, nOutputs uint32, outputs *Output, extend unsafe.Pointer) int32
	rknnOutputsRelease func(ctx Context, nOutputs uint32, outputs *Output) int32
	rknnCreateMem      func(ctx Context, size uint32) *TensorMem
	rknnDestroyMem     func(ctx Context, mem *TensorMem) int32
	rknnSetIOMem       func(ctx Context, mem *TensorMem, attr *TensorAttr) int32
)

func getRKNNLibPath() string {
	return config.GetRKNNLib()
}

func LoadLibrary() error {
	libOnce.Do(func() {
		libPath := getRKNNLibPath()
		if !filepath.IsAbs(libPath) {
			libPath = filepath.Join(".", libPath)
		}
		lib, libErr = purego.Dlopen(libPath, purego.RTLD_NOW)
		if libErr != nil {
			libErr = fmt.Errorf("failed to dlopen %s: %w", libPath, libErr)
			return
		}
		purego.RegisterLibFunc(&rknnInit, lib, "rknn_init")
		purego.RegisterLibFunc(&rknnDestroy, lib, "rknn_destroy")
		purego.RegisterLibFunc(&rknnSetCoreMask, lib, "rknn_set_core_mask")
		purego.RegisterLibFunc(&rknnQuery, lib, "rknn_query")
		purego.RegisterLibFunc(&rknnInputsSet, lib, "rknn_inputs_set")
		purego.RegisterLibFunc(&rknnRun, lib, "rknn_run")
		purego.RegisterLibFunc(&rknnOutputsGet, lib, "rknn_outputs_get")
		purego.RegisterLibFunc(&rknnOutputsRelease, lib, "rknn_outputs_release")
		purego.RegisterLibFunc(&rknnCreateMem, lib, "rknn_create_mem")
		purego.RegisterLibFunc(&rknnDestroyMem, lib, "rknn_destroy_mem")
		purego.RegisterLibFunc(&rknnSetIOMem, lib, "rknn_set_io_mem")
		// Optional symbols
		rknnMemSyncSym, _ = purego.Dlsym(lib, "rknn_mem_sync")
		rknnSetInputShapesSym, _ = purego.Dlsym(lib, "rknn_set_input_shapes")
	})
	return libErr
}

var (
	rknnMemSyncSym        uintptr
	rknnMemSyncFn         func(ctx Context, mem *TensorMem, mode uint32) int32
	rknnSetInputShapesSym uintptr
	rknnSetInputShapesFn  func(ctx Context, nInputs uint32, attrs *TensorAttr) int32
	rknnSetInputShapesMu  sync.Mutex
)

func setInputShapes(ctx Context, attrs []TensorAttr) error {
	if len(attrs) == 0 {
		return wrapBufferError("no input shapes provided")
	}
	rknnSetInputShapesMu.Lock()
	defer rknnSetInputShapesMu.Unlock()
	if rknnSetInputShapesSym == 0 {
		return wrapBufferError("RKNN runtime does not expose rknn_set_input_shapes")
	}
	if rknnSetInputShapesFn == nil {
		purego.RegisterFunc(&rknnSetInputShapesFn, rknnSetInputShapesSym)
	}
	npu.Lock()
	ret := rknnSetInputShapesFn(ctx, uint32(len(attrs)), &attrs[0])
	npu.Unlock()
	if ret != 0 {
		return wrapRKNNError("rknn_set_input_shapes", ret)
	}
	return nil
}
