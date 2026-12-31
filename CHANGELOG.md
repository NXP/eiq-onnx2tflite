# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- `[onnx2tflite]` `Expand` now translates its `shape` input to the channels last format when the data tensor is channels last

## [0.12.0] - 2026-10-06

### Added

- `[onnx2tflite|onnx2quant]` Support for QDQ variant of Elu operator (INT8 only)
- `[onnx2tflite]` Support for GatherElements operator (static and dynamic indices)
- `[onnx2tflite]` Support for Atan operator
- `[onnx2quant]` Add --op-types-to-quantize, --nodes-to-quantize, and --nodes-to-exclude CLI arguments to allow restricting quantization to specific operator types or nodes
- `[onnx2tflite]` Support for `Reduce*` operators with `noop_with_empty_axes=1`
- `[onnx2tflite]` Support for Equal operator with INT16 inputs

### Changed

- `[onnx2tflite|onnx2quant]` Migrated to ORT 1.31.1
- `[onnx2tflite|onnx2quant]` Migrated to ONNX 1.22.0
- `[onnx2tflite|onnx2quant]` Standardized logging and error handling. The custom `logger` facade (`logger.i/w/e/d`, the in-memory `conversion_log` store, and `loggingContext`) has been removed. Modules now use the standard library `logging` (`logging.getLogger(__name__)`).
- `[onnx2tflite]` Maximum verified opset raised from 25 to 26
- `[onnx2tflite]` Identity (no-op) operators are now represented using a lightweight `Reshape` instead of a `Transpose`/`FlexTranspose`.
- `[onnx2tflite]` Removed the custom `src/logger.py` module, the per-node error tracking / in-memory conversion log, and the `utils/print_intermediate_errors.py` script.

### Fixed

- `[onnx2tflite]` Align Clip min/max tensor quantization with data input
- `[onnx2tflite]` Range now uses static data when the TFLite output element count would differ from ONNX Runtime
- `[onnx2tflite]` `Reduce*` operators with a static empty `axes` tensor and `noop_with_empty_axes=0` now reduce over all dimensions
- `[onnx2quant]` Fixed quantization of Conv nodes with a dynamic (non-initializer) weight input.

## [0.11.0] - 2026-06-23

### Added
- 
- `[onnx2tflite]` Support for QDQ variant of DepthToSpace and SpaceToDepth operators
- `[onnx2tflite]` Support for TopK operator (quantized and float variant)
- `[onnx2tflite]` Support for DepthToSpace with mode="CRD"
- `[onnx2tflite]` Support for Pad operator with mode="edge" and padding size up to "1"

### Fixed

- `[onnx2tflite]` Fixed static tensor data propagation into intermediate tensors
- `[onnx2tflite]` Fixed shape inference for Einsum operator
- `[onnx2tflite]` Fixed incorrectly set quantized dimension for TransposeConv
- `[onnx2tflite]` Fixed incorrect axes tensor type of ReduceX operators

### Changed

- `[onnx2tflite|onnx2quant]` Change required Python version to 3.11+

## [0.10.0] - 2026-03-31

### Added

- `[onnx2tflite|onnx2quant]` Support for quantization and conversion of (quantized) Gelu operator
- `[onnx2tflite]` Add optimization that replaces Transpose with input invariant permutation by Reshape
- `[onnx2tflite]` Do not add unnecessary Transpose or Reshape ops for broadcasted tensors when possible
- `[onnx2tflite]` Conversion of 1D QLinearConv, quantized Gelu and IsNaN operators
- `[onnx2quant]` Support for Gelu QDQ quantization

### Changed

- `[onnx2tflite|onnx2quant]` Migrated to ONNX 1.20.0 & ORT 1.24.3

## [0.9.0] - 2026-02-06

### Added

- `[onnx2quant]` New flag `--use-random-calibration-dataset` for dry-run quantization with random dataset 

## [0.8.0] - 2025-12-23

### Added

- `[onnx2tflite|onnx2quant]` Mod op with static inputs is now pre-computed and removed from model
- `[onnx2tflite]` Conversion of Tan operator
- `[onnx2tflite]` Removed redundant Transposes around Reshape operator
- `[onnx2tflite]` Conversion of quantized Conv1D operator
- `[onnx2tflite]` Conversion and quantization of GRU operator

### Fixed

- `[onnx2tflite|onnx2quant]` Improved error propagation
- `[onnx2tflite]` Fixed flags keep-io-tensors-format, guarantee-non-negative-indices, skip-opset-version-check

## [0.7.0] - 2025-08-18

### Added

- Initial public release 🎉!

## [0.6.0] - 2025-05-21

### Added

- `[onnx2tflite]` Quantize op that is consumer of Conv2D op is now fused into the Conv2D. This can slightly decrease
  accuracy of improperly quantized models.

### Changed

- `[onnx2tflite|onnx2quant]` Migrated to TensorFlow 2.18.2
- `[onnx2tflite|onnx2quant]` Migrated to ORT 2.21.1
- `[onnx2tflite|onnx2quant]` Migrated to ONNX 1.17.0
- `[onnx2quant]` Updated many operator quantizers: QDQClip, QDQConcat, QDQLogSoftmax, QDQScatterND, QDQSoftmax,
  QDQPad, QDQSigmoid. It is expected that quantized Concat operators will contain more surrounding Quantize ops
  than before, because some functionality was removed from ORT's Quantizer API we're using.
- `[onnx2quant]` Already quantized model (contains De/Quantize ops) cannot be quantized for the second time

## [0.5.1] - 2025-01-23

### Fixed

- `[onnx2tflite]` Improve shape inference of Slice operator for multidimensional input
- `[onnx2tflite]` Pin numpy version to ~1.26 (ORT 1.17 requirement)

## [0.5.0] - 2024-10-04

### Added

- `[onnx2tflite]` Added conversion support for: Multinomial, ReverseSequence
- `[onnx2tflite|onnx2quant]` Added option to not generate a partially inferred ONNX model in case the shape inference
  fails
- `[onnx2tflite]` Added optimization to remove some unnecessary Quantize operators.

### Changed

- `[onnx2tflite|onnx2quant]` Disallowed conversion/quantization of models with dynamic shapes
- `[onnx2tflite]` Operator 'Expand' is skipped when no broadcasting is performed
- `[onnx2tflite]` 'QLinearMatmul' and QDQ quantized 'MatMul' will now be converted to LiteRT 'FullyConnected' when
  possible

### Fixed

- `[onnx2tflite]` Weight tensors are cloned before transposition during Conv/MatMul/QGemm conversion. This avoids TFLite
  runtime errors when weights are shared between multiple nodes.

## [0.4.1] - 2024-08-23

First release of onnx2tflite & onnx2quant 🎉!

### Added

- `[onnx2tflite]` Support for conversion of 108 ONNX operators
- `[onnx2quant]` QDQ quantization support for 50 ONNX operators
