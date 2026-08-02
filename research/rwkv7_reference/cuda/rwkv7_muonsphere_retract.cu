#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAMacros.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {

constexpr int kThreads = 256;

__global__ void sphere_retract_kernel(
    const float* __restrict__ weight,
    const float* __restrict__ phi,
    const float* __restrict__ radii,
    const float* __restrict__ sigma,
    const float* __restrict__ learning_rate,
    float* __restrict__ output,
    int64_t element_count,
    int64_t matrix_size,
    int64_t cols,
    int64_t phi_stride_batch,
    int64_t phi_stride_row,
    int64_t phi_stride_col,
    bool scalar_learning_rate,
    float eps) {
    const int64_t offset = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (offset >= element_count) {
        return;
    }
    const int64_t matrix_index = offset / matrix_size;
    const int64_t matrix_offset = offset - matrix_index * matrix_size;
    const int64_t row = matrix_offset / cols;
    const int64_t col = matrix_offset - row * cols;
    const int64_t phi_offset =
        matrix_index * phi_stride_batch + row * phi_stride_row + col * phi_stride_col;
    const float radius = radii[matrix_index];
    const float sigma_value = sigma[matrix_index];
    // Match torch.clamp_min: clamp finite values but propagate NaNs.
    const float safe_sigma = sigma_value < eps ? eps : sigma_value;
    const float lr = learning_rate[scalar_learning_rate ? 0 : matrix_index];
    output[offset] =
        weight[offset] * (radius / safe_sigma) - lr * radius * phi[phi_offset];
}

} // namespace

torch::Tensor muonsphere_sphere_retract_cuda(
    torch::Tensor weight,
    torch::Tensor phi,
    torch::Tensor radii,
    torch::Tensor sigma,
    torch::Tensor learning_rate,
    double eps) {
    const c10::cuda::CUDAGuard device_guard(weight.device());
    auto output = torch::empty_like(weight, weight.options().dtype(torch::kFloat32));
    const int64_t element_count = weight.numel();
    const int64_t rows = weight.size(1);
    const int64_t cols = weight.size(2);
    const int64_t matrix_size = rows * cols;
    const int blocks = static_cast<int>((element_count + kThreads - 1) / kThreads);
    auto stream = at::cuda::getCurrentCUDAStream(weight.get_device());
    sphere_retract_kernel<<<blocks, kThreads, 0, stream>>>(
        weight.data_ptr<float>(),
        phi.data_ptr<float>(),
        radii.data_ptr<float>(),
        sigma.data_ptr<float>(),
        learning_rate.data_ptr<float>(),
        output.data_ptr<float>(),
        element_count,
        matrix_size,
        cols,
        phi.stride(0),
        phi.stride(1),
        phi.stride(2),
        learning_rate.numel() == 1,
        static_cast<float>(eps));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
