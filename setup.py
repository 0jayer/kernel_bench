from pathlib import Path
from setuptools import find_packages, setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension
import flashinfer

ROOT = Path(__file__).resolve().parent
FI_DATA = Path(flashinfer.__file__).resolve().parent / "data"

if not (FI_DATA / "include" / "flashinfer" / "attention" / "prefill.cuh").exists():
    raise RuntimeError(f"Could not find FlashInfer headers under {FI_DATA}")

setup(
    name="kv_sched",
    version="0.1.0",
    description="Load-balanced 2D Merge-Path GPU scheduler over FlashInfer paged KV decode",
    package_dir={"": "python"},
    packages=find_packages(where="python"),
    ext_modules=[
        CUDAExtension(
            name="kv_sched._C",
            sources=["csrc/kv_sched_torch.cu"],
            include_dirs=[
                str(ROOT / "include"),
                str(FI_DATA / "include"),
                str(FI_DATA / "cutlass" / "include"),
                str(FI_DATA / "spdlog" / "include"),
            ],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++20"],
                "nvcc": [
                    "-O3",
                    "-std=c++20",
                    "--expt-relaxed-constexpr",
                    "-U__CUDA_NO_HALF_OPERATORS__",
                    "-U__CUDA_NO_HALF2_OPERATORS__",
                    "-U__CUDA_NO_HALF_CONVERSIONS__",
                    "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                    "-U__CUDA_NO_BFLOAT162_OPERATORS__",
                ],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)