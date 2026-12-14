package rknn

import "fmt"

type spatialTensorLayout struct {
	batch        int
	channels     int
	height       int
	width        int
	heightStride int
	widthStride  int
	format       uint32
}

func spatialLayoutFromAttr(attr TensorAttr) (spatialTensorLayout, bool, error) {
	if attr.NDims != 4 {
		if attr.WStride != 0 || attr.HStride != 0 {
			return spatialTensorLayout{}, false, fmt.Errorf(
				"tensor %d has spatial strides for unsupported rank %d", attr.Index, attr.NDims)
		}
		return spatialTensorLayout{}, false, nil
	}

	layout := spatialTensorLayout{format: attr.Fmt}
	switch attr.Fmt {
	case RKNN_TENSOR_NCHW:
		layout.batch = int(attr.Dims[0])
		layout.channels = int(attr.Dims[1])
		layout.height = int(attr.Dims[2])
		layout.width = int(attr.Dims[3])
	case RKNN_TENSOR_NHWC:
		layout.batch = int(attr.Dims[0])
		layout.height = int(attr.Dims[1])
		layout.width = int(attr.Dims[2])
		layout.channels = int(attr.Dims[3])
	default:
		if attr.WStride != 0 || attr.HStride != 0 {
			return spatialTensorLayout{}, false, fmt.Errorf(
				"tensor %d has strides with unsupported format %d", attr.Index, attr.Fmt)
		}
		return spatialTensorLayout{}, false, nil
	}

	if layout.batch == 0 || layout.channels == 0 || layout.height == 0 || layout.width == 0 {
		if attr.WStride == 0 && attr.HStride == 0 {
			return spatialTensorLayout{}, false, nil
		}
		return spatialTensorLayout{}, false, fmt.Errorf("tensor %d has invalid dimensions %v", attr.Index, attr.Dims[:attr.NDims])
	}
	// RKNN reports w_stride in spatial units; zero means the logical width.
	layout.widthStride = int(attr.WStride)
	if layout.widthStride == 0 {
		layout.widthStride = layout.width
	}
	// h_stride is an input-side layout field; zero means the logical height.
	layout.heightStride = int(attr.HStride)
	if layout.heightStride == 0 {
		layout.heightStride = layout.height
	}
	if layout.widthStride < layout.width || layout.heightStride < layout.height {
		return spatialTensorLayout{}, false, fmt.Errorf(
			"tensor %d strides %dx%d are smaller than dimensions %dx%d",
			attr.Index, layout.heightStride, layout.widthStride, layout.height, layout.width)
	}
	return layout, true, nil
}

func validateSpatialTensorAttr(attr TensorAttr) error {
	layout, hasLayout, err := spatialLayoutFromAttr(attr)
	if err != nil {
		return err
	}
	if !hasLayout {
		return fmt.Errorf("tensor %d needs a 4D NCHW or NHWC layout", attr.Index)
	}
	if attr.Type != RKNN_TENSOR_FLOAT16 && attr.Type != RKNN_TENSOR_FLOAT32 {
		return fmt.Errorf("tensor %d has unsupported VAE tensor type %d", attr.Index, attr.Type)
	}
	elementBytes, err := tensorElementByteSize(attr.Type)
	if err != nil {
		return fmt.Errorf("tensor %d: %w", attr.Index, err)
	}
	logicalElements, err := layout.logicalElements()
	if err != nil {
		return fmt.Errorf("tensor %d: %w", attr.Index, err)
	}
	if attr.NElems > 0 && uint64(attr.NElems) != logicalElements {
		return fmt.Errorf("tensor %d reports %d elements, but dimensions require %d", attr.Index, attr.NElems, logicalElements)
	}
	storageElements, err := layout.storageElements()
	if err != nil {
		return fmt.Errorf("tensor %d: %w", attr.Index, err)
	}
	logicalBytes := logicalElements * elementBytes
	storageBytes := storageElements * elementBytes
	if logicalBytes/elementBytes != logicalElements || storageBytes/elementBytes != storageElements {
		return fmt.Errorf("tensor %d byte size overflows", attr.Index)
	}
	if attr.Size > 0 && uint64(attr.Size) != logicalBytes {
		return fmt.Errorf("tensor %d size %d does not match logical data size %d", attr.Index, attr.Size, logicalBytes)
	}
	if attr.Size > 0 && uint64(attr.Size)%elementBytes != 0 {
		return fmt.Errorf("tensor %d size %d is not aligned to %d-byte elements", attr.Index, attr.Size, elementBytes)
	}
	if attr.SizeWithPad > 0 && uint64(attr.SizeWithPad) < storageBytes {
		return fmt.Errorf("tensor %d size_with_stride %d is smaller than stride layout size %d", attr.Index, attr.SizeWithPad, storageBytes)
	}
	if attr.SizeWithPad > 0 && uint64(attr.SizeWithPad)%elementBytes != 0 {
		return fmt.Errorf("tensor %d size_with_stride %d is not aligned to %d-byte elements", attr.Index, attr.SizeWithPad, elementBytes)
	}
	return nil
}

func denseSpatialLayout(width, height int, isNHWC bool) spatialTensorLayout {
	layout := spatialTensorLayout{
		batch:        1,
		channels:     3,
		height:       height,
		width:        width,
		heightStride: height,
		widthStride:  width,
	}
	if isNHWC {
		layout.format = RKNN_TENSOR_NHWC
	} else {
		layout.format = RKNN_TENSOR_NCHW
	}
	return layout
}

func (layout spatialTensorLayout) logicalElements() (uint64, error) {
	return checkedTensorProduct(layout.batch, layout.channels, layout.height, layout.width)
}

func (layout spatialTensorLayout) storageElements() (uint64, error) {
	return checkedTensorProduct(layout.batch, layout.channels, layout.heightStride, layout.widthStride)
}

func (layout spatialTensorLayout) logicalIndex(batch, channel, y, x int) int {
	if layout.format == RKNN_TENSOR_NHWC {
		return ((batch*layout.height+y)*layout.width+x)*layout.channels + channel
	}
	return ((batch*layout.channels+channel)*layout.height+y)*layout.width + x
}

func (layout spatialTensorLayout) storageIndex(batch, channel, y, x int) int {
	if layout.format == RKNN_TENSOR_NHWC {
		return ((batch*layout.heightStride+y)*layout.widthStride+x)*layout.channels + channel
	}
	return ((batch*layout.channels+channel)*layout.heightStride+y)*layout.widthStride + x
}

func checkedTensorProduct(values ...int) (uint64, error) {
	product := uint64(1)
	for _, value := range values {
		if value <= 0 || product > ^uint64(0)/uint64(value) {
			return 0, fmt.Errorf("invalid or overflowing tensor dimensions")
		}
		product *= uint64(value)
	}
	return product, nil
}

func validateTensorStorage(mem *TensorMem, attr TensorAttr, layout spatialTensorLayout, elementBytes uint64) error {
	if mem == nil || mem.VirtAddr == nil {
		return fmt.Errorf("tensor %d has no bound memory", attr.Index)
	}
	logicalElements, err := layout.logicalElements()
	if err != nil {
		return fmt.Errorf("tensor %d: %w", attr.Index, err)
	}
	if attr.NElems > 0 && uint64(attr.NElems) != logicalElements {
		return fmt.Errorf("tensor %d reports %d elements, but dimensions require %d", attr.Index, attr.NElems, logicalElements)
	}
	storageElements, err := layout.storageElements()
	if err != nil {
		return fmt.Errorf("tensor %d: %w", attr.Index, err)
	}
	logicalBytes := logicalElements * elementBytes
	storageBytes := storageElements * elementBytes
	if elementBytes == 0 || logicalBytes/elementBytes != logicalElements || storageBytes/elementBytes != storageElements {
		return fmt.Errorf("tensor %d byte size overflows", attr.Index)
	}
	if attr.Size == 0 || uint64(attr.Size) != logicalBytes {
		return fmt.Errorf("tensor %d reports size %d bytes, but its logical size is %d bytes", attr.Index, attr.Size, logicalBytes)
	}
	if uint64(attr.Size)%elementBytes != 0 || uint64(mem.Size)%elementBytes != 0 {
		return fmt.Errorf("tensor %d has a buffer size not aligned to %d-byte elements", attr.Index, elementBytes)
	}
	if attr.Size > mem.Size {
		return fmt.Errorf("tensor %d reports size %d bytes, larger than its %d-byte buffer", attr.Index, attr.Size, mem.Size)
	}
	if attr.SizeWithPad > mem.Size {
		return fmt.Errorf("tensor %d size_with_stride %d bytes, larger than its %d-byte buffer", attr.Index, attr.SizeWithPad, mem.Size)
	}
	if storageBytes > uint64(mem.Size) {
		return fmt.Errorf("tensor %d stride layout needs %d bytes, but its buffer is %d bytes", attr.Index, storageBytes, mem.Size)
	}
	if attr.SizeWithPad > 0 && storageBytes > uint64(attr.SizeWithPad) {
		return fmt.Errorf("tensor %d stride layout needs %d bytes, larger than size_with_stride %d", attr.Index, storageBytes, attr.SizeWithPad)
	}
	return nil
}
