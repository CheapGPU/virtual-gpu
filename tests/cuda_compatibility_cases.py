"""Canonical CUDA compatibility cases used by the guest and host."""

import sys


CASE_SECONDS = 35
STANDALONE = "standalone"
CLUSTER_CASE = ("runtime", "thread_block_clusters")
CLUSTER_WIDTHS = (1, 2)

# CUdevice_attribute values from cuda.h. These are the same capabilities the
# pinned CUDA Python tests query through the runtime before deciding to skip.
FABRIC_ATTRIBUTES = {"managed_memory": 83, "memory_pools": 115}
FABRIC_CASE_REQUIREMENTS = {
    "driver/test_cuda_pointer_attr": "managed_memory",
    "driver/test_cuda_mem_range_attr": "managed_memory",
    "driver/test_cuda_graphMem_attr": "memory_pools",
    "runtime/test_cudart_MemPool_attr": "memory_pools",
}


def case_disposition(case, status, attributes):
    attribute = FABRIC_CASE_REQUIREMENTS.get(case)
    if status == "skip" and attributes.get(attribute) == 0:
        return f"{attribute}=0"
    return status


def case_qualified(device, case, disposition):
    attribute = FABRIC_CASE_REQUIREMENTS.get(case)
    return disposition == "pass" or (
        device != STANDALONE and attribute is not None and disposition == f"{attribute}=0"
    )

BINDINGS_CASES = {
    "driver": (
        "test_cuda_memcpy",
        "test_cuda_array",
        "test_cuda_cuModuleLoadDataEx",
        "test_cuda_pointer_attr",
        "test_cuda_mem_range_attr",
        "test_cuda_graphMem_attr",
    ),
    "runtime": (
        "test_cudart_memcpy",
        "test_cudart_hostRegister",
        "test_cudart_cudaStreamGetCaptureInfo",
        "test_cudart_MemPool_attr",
        "test_cudart_cudaMemcpy3DAsync",
        "test_cudart_cudaGraphAddMemcpyNode1D",
        "test_cudart_cudaGraphAddMemsetNode",
    ),
}
CUB_CASES = {
    "warp_scan_api": (
        "Warp array-based inclusive scan works with initial value",
        "Warp array-based inclusive scan aggregate works with initial value",
    ),
    "block_scan_api": (
        "Block array-based inclusive scan works with initial value",
        "Block array-based inclusive scan with block aggregate works with initial value",
    ),
}
PTX_CASES = (
    "addc_cc_u32",
    "subc_cc_u32",
    "bfe_rng_u32",
    "prmt",
    "shf_l_wrap_b32",
    "cvt_f32_f16",
    "cvt_rn_f16_f32",
    "fma_rn_f32",
    "div_rn_f32",
    "sqrt_approx",
)


def cases():
    for family, tests in BINDINGS_CASES.items():
        file = "test_cuda.py" if family == "driver" else "test_cudart.py"
        for name in tests:
            yield family, name, [sys.executable, "-m", "pytest", "-q", "-rs",
                                 "--junitxml=result.xml", f"bindings-tests/{file}::{name}"]
    yield (*CLUSTER_CASE, ["bin/cuda_clusters"])
    for binary, tests in CUB_CASES.items():
        for name in tests:
            yield "cub", name, [f"bin/{binary}", "--reporter", "xml::out=result.xml", f"*{name}*"]
    for name in PTX_CASES:
        yield "ptx", name, ["bin/ptx_tests", "--fail-fast", "--filter", f"^{name}$", "libcuda.so.1"]


def case_ids():
    return {f"{family}/{name}" for family, name, _ in cases()}
