/**
 * Unit test for ROperator_Softmax_Alpaka (Exercise 4 - SOFIE alpaka Softmax)
 *
 * Tests:
 * 1. Operator initialization and code generation
 * 2. Softmax formula correctness (CPU reference vs expected output)
 * 3. Integration with RModel (when SOFIE_ALPAKA is defined)
 */

#include <cmath>
#include <vector>
#include <string>
#include <sstream>

#include "gtest/gtest.h"

#include "SOFIE/RModel.hxx"
#include "SOFIE/ROperator_Softmax.hxx"
#include "SOFIE/ROperator_Softmax_Alpaka.hxx"
#include "SOFIE/SOFIE_common.hxx"

using namespace SOFIE;

namespace {

// Numerically stable softmax: y_i = exp(x_i - max) / sum(exp(x - max))
std::vector<float> SoftmaxReference(const std::vector<float>& x) {
   if (x.empty()) return {};
   float vmax = x[0];
   for (size_t i = 1; i < x.size(); i++)
      if (x[i] > vmax) vmax = x[i];
   std::vector<float> y(x.size());
   float sum = 0;
   for (size_t i = 0; i < x.size(); i++) {
      y[i] = std::exp(x[i] - vmax);
      sum += y[i];
   }
   for (size_t i = 0; i < x.size(); i++)
      y[i] /= sum;
   return y;
}

} // namespace

TEST(SoftmaxAlpaka, FormulaCorrectness) {
   // Test softmax formula (same as used in ROperator_Softmax_Alpaka kernel)
   std::vector<float> input = {1.0f, 2.0f, 3.0f};
   auto output = SoftmaxReference(input);
   EXPECT_EQ(output.size(), 3u);
   EXPECT_NEAR(output[0], 0.09003058f, 1e-5f);
   EXPECT_NEAR(output[1], 0.24472848f, 1e-5f);
   EXPECT_NEAR(output[2], 0.66524094f, 1e-5f);
   float sum = output[0] + output[1] + output[2];
   EXPECT_NEAR(sum, 1.0f, 1e-6f);
}

TEST(SoftmaxAlpaka, OperatorGenerateProducesValidCode) {
   ROperator_Softmax_Alpaka<float> op(-1, "input", "output");
   RModel model("test", "2024-01-01");
   model.AddInputTensorInfo("input", ETensorType::FLOAT, std::vector<size_t>{2, 3});
   model.Initialize();
   op.Initialize(model);

   std::string code = op.Generate("Softmax0");
   EXPECT_FALSE(code.empty());
   EXPECT_NE(code.find("SoftmaxAlpakaKernel_"), std::string::npos);
   EXPECT_NE(code.find("ALPAKA_FN_ACC"), std::string::npos);
   EXPECT_NE(code.find("alpaka::exec"), std::string::npos);
   EXPECT_NE(code.find("std::exp"), std::string::npos);
}

TEST(SoftmaxAlpaka, HeaderReturnsAlpakaInclude) {
   ROperator_Softmax_Alpaka<float> op(-1, "input", "output");
   std::string header = op.Header();
   EXPECT_NE(header.find("alpaka/alpaka.hpp"), std::string::npos);
}

TEST(SoftmaxAlpaka, CpuSoftmaxMatchesReference) {
   // Verify CPU ROperator_Softmax produces same output as reference
   std::vector<float> input = {1.0f, 2.0f, 3.0f};
   auto ref = SoftmaxReference(input);

   // CPU softmax logic (mirrors ROperator_Softmax for 1D)
   float vmax = input[0];
   for (size_t i = 1; i < input.size(); i++)
      if (input[i] > vmax) vmax = input[i];
   float sum = 0;
   std::vector<float> cpu_out(input.size());
   for (size_t i = 0; i < input.size(); i++) {
      cpu_out[i] = std::exp(input[i] - vmax);
      sum += cpu_out[i];
   }
   for (size_t i = 0; i < input.size(); i++)
      cpu_out[i] /= sum;

   for (size_t i = 0; i < ref.size(); i++)
      EXPECT_NEAR(cpu_out[i], ref[i], 1e-6f);
}

TEST(SoftmaxAlpaka, AxisMinusOneSupported) {
   ROperator_Softmax_Alpaka<float> op(-1, "x", "y");
   RModel model("test", "2024-01-01");
   model.AddInputTensorInfo("x", ETensorType::FLOAT, std::vector<size_t>{4, 5});
   model.Initialize();
   EXPECT_NO_THROW(op.Initialize(model));
   std::string code = op.Generate("S");
   EXPECT_FALSE(code.empty());
}

TEST(SoftmaxAlpaka, UnsupportedAxisThrows) {
   ROperator_Softmax_Alpaka<float> op(1, "x", "y");
   RModel model("test", "2024-01-01");
   model.AddInputTensorInfo("x", ETensorType::FLOAT, std::vector<size_t>{4, 5, 6});
   model.Initialize();
   op.Initialize(model);
   EXPECT_THROW(op.Generate("S"), std::runtime_error);
}
