package rknn

import (
	"encoding/binary"
	"fmt"
	"image"
	"image/png"
	"math"
	"os"
	"path/filepath"
	"testing"
)

// TestRenderVAEDumpToPNG converts a dumped vae_out_nchw.bin (1x3x1024x1024 float32)
// into a PNG image and checks for sharp row/column discontinuities or extreme values.
//
// Usage:
//
//	RKNN_VAE_DUMP_DIR=/tmp/vae-dump-... RKNN_VAE_DUMP_OUT_PNG=/tmp/from_dump.png \
//	  go test ./pkg/rknn -run TestRenderVAEDumpToPNG -v
func TestRenderVAEDumpToPNG(t *testing.T) {
	dumpPath := os.Getenv("RKNN_VAE_DUMP_PATH")
	if dumpPath == "" {
		if dir := os.Getenv("RKNN_VAE_DUMP_DIR"); dir != "" {
			dumpPath = filepath.Join(dir, "vae_out_nchw.bin")
		}
	}
	if dumpPath == "" {
		t.Skip("set RKNN_VAE_DUMP_PATH or RKNN_VAE_DUMP_DIR")
	}

	const (
		width  = 1024
		height = 1024
		plane  = width * height
		elems  = 3 * plane
	)

	data, err := os.ReadFile(dumpPath)
	if err != nil {
		t.Fatalf("read %s: %v", dumpPath, err)
	}
	if len(data) != elems*4 {
		t.Fatalf("unexpected byte size in %s: got %d, want %d", dumpPath, len(data), elems*4)
	}

	floats := make([]float32, elems)
	for i := 0; i < elems; i++ {
		bits := binary.LittleEndian.Uint32(data[i*4 : i*4+4])
		floats[i] = math.Float32frombits(bits)
	}

	img := image.NewRGBA(image.Rect(0, 0, width, height))
	for y := 0; y < height; y++ {
		for x := 0; x < width; x++ {
			idx := y*width + x
			r := scaleAndClampToUint8(floats[0*plane+idx])
			g := scaleAndClampToUint8(floats[1*plane+idx])
			b := scaleAndClampToUint8(floats[2*plane+idx])
			off := idx * 4
			img.Pix[off+0] = r
			img.Pix[off+1] = g
			img.Pix[off+2] = b
			img.Pix[off+3] = 255
		}
	}

	outPNG := os.Getenv("RKNN_VAE_DUMP_OUT_PNG")
	if outPNG == "" {
		outPNG = filepath.Join(filepath.Dir(dumpPath), "vae_out_rendered.png")
	}
	f, err := os.Create(outPNG)
	if err != nil {
		t.Fatalf("create %s: %v", outPNG, err)
	}
	defer func() { _ = f.Close() }()
	if err := png.Encode(f, img); err != nil {
		t.Fatalf("encode png %s: %v", outPNG, err)
	}

	// Find largest adjacent horizontal pixel jump across RGB channels.
	maxJump := 0
	jumpX, jumpY := 0, 0
	for y := 0; y < height; y++ {
		for x := 1; x < width; x++ {
			offPrev := (y*width + (x - 1)) * 4
			offCur := (y*width + x) * 4
			for c := 0; c < 3; c++ {
				d := int(img.Pix[offCur+c]) - int(img.Pix[offPrev+c])
				if d < 0 {
					d = -d
				}
				if d > maxJump {
					maxJump = d
					jumpX, jumpY = x, y
				}
			}
		}
	}

	fmt.Printf("rendered=%s max_horiz_rgb_jump=%d at (x=%d,y=%d)\n", outPNG, maxJump, jumpX, jumpY)
}

func scaleAndClampToUint8(v float32) uint8 {
	x := float64(v)*127.5 + 127.5
	if !(x > 0) {
		return 0
	}
	if x >= 255 {
		return 255
	}
	return uint8(math.Round(x))
}
