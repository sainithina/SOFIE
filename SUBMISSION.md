# SOFIE Alpaka Softmax – Exercise 4 Submission

## Summary

Implementation of the **ONNX Softmax operator** for GPU inference using the **alpaka** heterogeneous library, as specified in the GSoC-style TMVA-SOFIE exercises.

## Files Changed/Added

| File | Description |
|------|--------------|
| `src/SOFIE_core/inc/SOFIE/ROperator_Softmax_Alpaka.hxx` | Alpaka GPU Softmax operator |
| `src/SOFIE_parsers/src/ParseSoftmax.cxx` | ONNX parser integration (when `SOFIE_ALPAKA` is defined) |
| `src/SOFIE_core/test/TestSoftmaxAlpaka.cxx` | Unit tests |
| `CMakeLists.txt` | Added `SOFIE_ALPAKA` option |
| `src/SOFIE_parsers/CMakeLists.txt` | Compile definition for `SOFIE_ALPAKA` |
| `src/SOFIE_core/test/CMakeLists.txt` | Test target for `TestSoftmaxAlpaka` |

## Build Instructions

### Standard build (CPU Softmax, no alpaka)

```bash
cd build
cmake -Dtesting=OFF -DCMAKE_INSTALL_PREFIX=../install -DCMAKE_BUILD_TYPE=RelWithDebInfo ..
cmake --build . -j
```

### Build with alpaka Softmax in ONNX parser

```bash
cmake -DSOFIE_ALPAKA=ON -Dtesting=OFF ..
cmake --build . -j
```

### Build with tests

```bash
cmake -Dtesting=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo ..
cmake --build . -j
ctest -R TestSoftmaxAlpaka -V
```

## Running the Unit Test

```bash
./bin/TestSoftmaxAlpaka
```

Or via CTest:

```bash
ctest -R TestSoftmaxAlpaka -V
```

## GPU vs CPU Fallback

The generated alpaka code uses:

- **GPU (CUDA)**: `AccGpuCudaRt` when compiling the generated inference code (default)
- **CPU fallback**: Define `SOFIE_ALPAKA_CPU_FALLBACK` when compiling the generated inference code for machines without a CUDA GPU

Example for CPU-only machines:

```cpp
#define SOFIE_ALPAKA_CPU_FALLBACK
#include "GeneratedModel.hxx"
```

## Supported Axis

- `axis=-1` (last dimension) – typical for classification heads
- `axis=0` on 1D tensors

Other axes throw at code-generation time.

## Dependencies

- **SOFIE build**: ROOT, Protobuf (no alpaka required)
- **Generated inference**: alpaka when using the alpaka Softmax operator
- **GPU**: CUDA toolkit for `AccGpuCudaRt` (or `SOFIE_ALPAKA_CPU_FALLBACK` for CPU)

## References

- [SOFIE-SYCL PR #13550](https://github.com/root-project/root/pull/13550)
- [alpaka documentation](https://alpaka.readthedocs.io/)
- [ONNX Softmax spec](https://onnx.ai/onnx/operators/onnx__Softmax.html)
