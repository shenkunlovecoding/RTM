#include <torch/extension.h>

torch::Tensor muonsphere_sphere_retract_cuda(
    torch::Tensor weight,
    torch::Tensor phi,
    torch::Tensor radii,
    torch::Tensor sigma,
    torch::Tensor learning_rate,
    double eps);

namespace {

void check_fp32_cuda(const torch::Tensor& tensor, const char* name) {
    TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(tensor.scalar_type() == torch::kFloat32, name, " must be float32");
}

torch::Tensor sphere_retract(
    torch::Tensor weight,
    torch::Tensor phi,
    torch::Tensor radii,
    torch::Tensor sigma,
    torch::Tensor learning_rate,
    double eps) {
    check_fp32_cuda(weight, "weight");
    check_fp32_cuda(phi, "phi");
    check_fp32_cuda(radii, "radii");
    check_fp32_cuda(sigma, "sigma");
    check_fp32_cuda(learning_rate, "learning_rate");
    TORCH_CHECK(weight.dim() == 3, "weight must have shape [B, M, N]");
    TORCH_CHECK(phi.dim() == 3, "phi must have shape [B, M, N]");
    TORCH_CHECK(phi.sizes() == weight.sizes(), "phi shape must match weight");
    TORCH_CHECK(weight.is_contiguous(), "weight must be contiguous");
    TORCH_CHECK(radii.is_contiguous(), "radii must be contiguous");
    TORCH_CHECK(sigma.is_contiguous(), "sigma must be contiguous");
    TORCH_CHECK(learning_rate.is_contiguous(), "learning_rate must be contiguous");
    TORCH_CHECK(weight.numel() > 0, "weight must be non-empty");
    TORCH_CHECK(radii.numel() == weight.size(0), "radii must have B elements");
    TORCH_CHECK(sigma.numel() == weight.size(0), "sigma must have B elements");
    TORCH_CHECK(
        learning_rate.numel() == 1 || learning_rate.numel() == weight.size(0),
        "learning_rate must be scalar or have B elements");
    TORCH_CHECK(eps > 0.0, "eps must be positive");
    const auto device = weight.device();
    TORCH_CHECK(phi.device() == device, "phi must be on the same device as weight");
    TORCH_CHECK(radii.device() == device, "radii must be on the same device as weight");
    TORCH_CHECK(sigma.device() == device, "sigma must be on the same device as weight");
    TORCH_CHECK(
        learning_rate.device() == device,
        "learning_rate must be on the same device as weight");
    TORCH_CHECK(phi.stride(0) >= 0 && phi.stride(1) >= 0 && phi.stride(2) >= 0,
                "phi strides must be non-negative");
    return muonsphere_sphere_retract_cuda(
        weight, phi, radii, sigma, learning_rate, eps);
}

} // namespace

TORCH_LIBRARY(rwkv7_muonsphere_retract, m) {
    m.def(
        "sphere_retract(Tensor weight, Tensor phi, Tensor radii, Tensor sigma, "
        "Tensor learning_rate, float eps) -> Tensor");
}

TORCH_LIBRARY_IMPL(rwkv7_muonsphere_retract, CUDA, m) {
    m.impl("sphere_retract", &sphere_retract);
}
