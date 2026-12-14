package rknn

import (
	"errors"
	"fmt"
)

var (
	// ErrContextNotInitialized is returned when an RKNN operation is attempted on an uninitialized context.
	ErrContextNotInitialized = errors.New("rknn context not initialized")

	// ErrRKNNFailed is the base sentinel error for any non-zero RKNN C API return code.
	ErrRKNNFailed = errors.New("rknn operation failed")

	// ErrBufferFailed is the base sentinel error for buffer allocation, mapping, or validation failures.
	ErrBufferFailed = errors.New("rknn buffer operation failed")
)

// RKNNError wraps a low-level RKNN C API return code with an operation name and base error.
type RKNNError struct {
	Op   string
	Code int32
	Err  error
}

func (e *RKNNError) Error() string {
	if e.Err != nil {
		return fmt.Sprintf("%s failed (code %d): %v", e.Op, e.Code, e.Err)
	}
	return fmt.Sprintf("%s failed (code %d)", e.Op, e.Code)
}

func (e *RKNNError) Unwrap() error {
	if e.Err != nil {
		return e.Err
	}
	return ErrRKNNFailed
}

func wrapRKNNError(op string, ret int32) error {
	return &RKNNError{
		Op:   op,
		Code: ret,
		Err:  ErrRKNNFailed,
	}
}

func wrapRKNNErrorWithMsg(op string, ret int32, format string, args ...interface{}) error {
	msg := fmt.Sprintf(format, args...)
	return &RKNNError{
		Op:   op,
		Code: ret,
		Err:  fmt.Errorf("%s: %w", msg, ErrRKNNFailed),
	}
}

func wrapBufferError(format string, args ...interface{}) error {
	return fmt.Errorf("%w: %s", ErrBufferFailed, fmt.Sprintf(format, args...))
}

func wrapBufferErrorWithCause(cause error, format string, args ...interface{}) error {
	msg := fmt.Sprintf(format, args...)
	if cause != nil {
		return fmt.Errorf("%w: %s: %w", ErrBufferFailed, msg, cause)
	}
	return fmt.Errorf("%w: %s", ErrBufferFailed, msg)
}
