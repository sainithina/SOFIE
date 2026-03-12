#ifndef SOFIE_ROPERATOR_Softmax_Alpaka
#define SOFIE_ROPERATOR_Softmax_Alpaka

#include "SOFIE/SOFIE_common.hxx"
#include "SOFIE/ROperator.hxx"
#include "SOFIE/RModel.hxx"

#include <sstream>

namespace SOFIE {

/**
 * ROperator_Softmax_Alpaka - GPU Softmax via alpaka
 *
 * Generates alpaka kernel code for numerically stable softmax:
 *   y_i = exp(x_i - max(x)) / sum(exp(x - max(x)))
 *
 * Supports the same axis semantics as the CPU ROperator_Softmax.
 * Each alpaka thread handles one independent softmax group (one row when axis=-1).
 *
 * Requires: alpaka, tensor pointers must point to device memory when using GPU backend.
 */
template <typename T>
class ROperator_Softmax_Alpaka final : public ROperator {

private:
   int64_t fAttrAxis;
   std::string fNX;
   std::string fNY;
   std::vector<size_t> fShape;
   std::string fType;

public:
   ROperator_Softmax_Alpaka() {}
   ROperator_Softmax_Alpaka(int64_t attr_axis, std::string nameX, std::string nameY)
      : fAttrAxis(attr_axis), fNX(UTILITY::Clean_name(nameX)), fNY(UTILITY::Clean_name(nameY))
   {
      fInputTensorNames = {fNX};
      fOutputTensorNames = {fNY};
   }

   std::vector<ETensorType> TypeInference(std::vector<ETensorType> input) override { return input; }

   std::vector<std::vector<size_t>> ShapeInference(std::vector<std::vector<size_t>> input) override {
      auto ret = input;
      return ret;
   }

   void Initialize(RModel &model) override {
      if (model.CheckIfTensorAlreadyExist(fNX) == false) {
         throw std::runtime_error("TMVA SOFIE Softmax Alpaka Op Input Tensor is not found in model");
      }
      fShape = model.GetTensorShape(fNX);
      model.AddIntermediateTensor(fNY, model.GetTensorType(fNX), fShape);
      fType = ConvertTypeToString(model.GetTensorType(fNX));
      if (model.Verbose()) {
         std::cout << "Softmax (Alpaka) -> " << fNY << " " << ConvertShapeToString(fShape) << std::endl;
      }
   }

   std::string Header() override {
      return "#include <alpaka/alpaka.hpp>\n";
   }

   std::string Generate(std::string OpName) override {
      OpName = "op_" + OpName;
      if (fShape.empty()) {
         throw std::runtime_error("TMVA SOFIE Operator Softmax Alpaka called to Generate without being initialized first");
      }

      std::stringstream out;
      size_t size = fShape.size();
      size_t length = ConvertShapeToLength(fShape);
      size_t axis = fAttrAxis < 0 ? size + fAttrAxis : static_cast<size_t>(fAttrAxis);

      out << "\n" << SP << "//------ SOFTMAX (Alpaka GPU) - " << size << "  " << length << "  axis " << axis << "\n";

      // Compute N (axis dimension) and num_groups
      size_t N = 0;
      size_t width = (size > 2) ? fShape[size - 1] : 1;

      // Alpaka kernel supports axis=size-1 (last dim) and 1D axis=0.
      // Other axes require non-consecutive group layout - fall back to CPU or extend later.
      if (axis == size - 1) {
         N = width;
      } else if (size == 1 && axis == 0) {
         N = length;
      } else {
         throw std::runtime_error("TMVA::SOFIE - Softmax Alpaka supports axis=-1 (last) or 1D only. "
                                  "Axis " + std::to_string(fAttrAxis) + " with " + std::to_string(size) +
                                  "d tensor not supported. Use CPU ROperator_Softmax for other axes.");
      }

      if (N == 0) {
         throw std::runtime_error("TMVA::SOFIE - Softmax Alpaka operator axis has zero elements");
      }

      size_t num_groups = length / N;

      // For axis=size-1 and 1D: groups are consecutive, stride=1 within group.
      size_t groupStride = N;
      size_t elemStride = 1u;

      // Kernel struct - each thread handles one softmax group
      out << SP << "struct SoftmaxAlpakaKernel_" << OpName << " {\n";
      out << SP << SP << "template<typename TAcc>\n";
      out << SP << SP << "ALPAKA_FN_ACC void operator()(TAcc const& acc,\n";
      out << SP << SP << SP << "const " << fType << "* __restrict__ x, " << fType << "* __restrict__ y,\n";
      out << SP << SP << SP << "std::size_t numGroups, std::size_t groupSize,\n";
      out << SP << SP << SP << "std::size_t groupStride, std::size_t elemStride) const {\n";
      out << SP << SP << SP << "auto idx = alpaka::getIdx<alpaka::Grid, alpaka::Threads>(acc)[0];\n";
      out << SP << SP << SP << "if (idx >= numGroups) return;\n";
      out << SP << SP << SP << "std::size_t base = idx * groupStride;\n";
      out << SP << SP << SP << fType << " vmax = x[base];\n";
      out << SP << SP << SP << "for (std::size_t i = 1; i < groupSize; i++) {\n";
      out << SP << SP << SP << SP << fType << " v = x[base + i * elemStride];\n";
      out << SP << SP << SP << SP << "if (v > vmax) vmax = v;\n";
      out << SP << SP << SP << "}\n";
      out << SP << SP << SP << fType << " sum = 0;\n";
      out << SP << SP << SP << "for (std::size_t i = 0; i < groupSize; i++) {\n";
      out << SP << SP << SP << SP << "y[base + i * elemStride] = std::exp(x[base + i * elemStride] - vmax);\n";
      out << SP << SP << SP << SP << "sum += y[base + i * elemStride];\n";
      out << SP << SP << SP << "}\n";
      out << SP << SP << SP << "for (std::size_t i = 0; i < groupSize; i++) {\n";
      out << SP << SP << SP << SP << "y[base + i * elemStride] /= sum;\n";
      out << SP << SP << SP << "}\n";
      out << SP << "};\n\n";

      // Launch kernel - GPU (AccGpuCudaRt) when SOFIE_ALPAKA_CPU_FALLBACK is not defined.
      // Define SOFIE_ALPAKA_CPU_FALLBACK for machines without CUDA GPU.
      out << SP << "using Dim = alpaka::DimInt<1>;\n";
      out << SP << "using Idx = std::size_t;\n";
      out << SP << "#ifdef SOFIE_ALPAKA_CPU_FALLBACK\n";
      out << SP << "using Acc = alpaka::AccCpuSerial<Dim, Idx>;\n";
      out << SP << "using Dev = alpaka::DevCpu;\n";
      out << SP << "auto dev = alpaka::getDevByIdx<Dev>(0u);\n";
      out << SP << "auto queue = alpaka::QueueCpuSync{dev};\n";
      out << SP << "#else\n";
      out << SP << "using Acc = alpaka::AccGpuCudaRt<Dim, Idx>;\n";
      out << SP << "using Dev = alpaka::DevCudaRt;\n";
      out << SP << "auto dev = alpaka::getDevByIdx<Dev>(0u);\n";
      out << SP << "auto queue = alpaka::QueueCudaRtNonBlocking{dev};\n";
      out << SP << "#endif\n";
      out << SP << "auto workDiv = alpaka::getValidWorkDiv<Acc>(queue, " << num_groups << "u, 1u, false);\n";
      out << SP << "SoftmaxAlpakaKernel_" << OpName << " kernel;\n";
      out << SP << "alpaka::exec<Acc>(queue, workDiv, kernel,\n";
      out << SP << SP << "tensor_" << fNX << ", tensor_" << fNY << ",\n";
      out << SP << SP << num_groups << "u, " << N << "u, " << groupStride << "u, " << elemStride << "u);\n";
      out << SP << "#ifndef SOFIE_ALPAKA_CPU_FALLBACK\n";
      out << SP << "alpaka::wait(queue);\n";
      out << SP << "#endif\n";

      return out.str();
   }
};

} // namespace SOFIE

#endif // SOFIE_ROPERATOR_Softmax_Alpaka
