"""Exercise the stock CUDA driver against a virtual NVIDIA GPU."""

import ctypes as c
import sys
from contextlib import ExitStack


CUDA_MODELS = {
    "gb100": ("B200", (10, 0)),
    "gb102": ("B300", (10, 3)),
    "gh100": ("H100", (9, 0)),
    "gb202": ("RTX5090", (12, 0)),
}


VECTOR_ADD = b"""
.version 8.8
.target sm_MODEL
.address_size 64
.visible .entry vec_add(.param .u64 src_a, .param .u64 src_b, .param .u64 dst) {
    .reg .b64 %r<6>;
    .reg .b32 %v<4>;
    mov.u32 %v0, %tid.x;
    mul.wide.u32 %r0, %v0, 4;
    ld.param.u64 %r1, [src_a];
    ld.param.u64 %r2, [src_b];
    ld.param.u64 %r3, [dst];
    add.u64 %r1, %r1, %r0;
    add.u64 %r2, %r2, %r0;
    add.u64 %r3, %r3, %r0;
    ld.global.u32 %v1, [%r1];
    ld.global.u32 %v2, [%r2];
    add.u32 %v3, %v1, %v2;
    st.global.u32 [%r3], %v3;
    ret;
}
"""


def allocate(call, resources, size):
    pointer = c.c_uint64()
    call("cuMemAlloc_v2", c.byref(pointer), size)
    resources.callback(call, "cuMemFree_v2", pointer)
    return pointer


def vector_add(call, ptx):
    threads = 64
    words = c.c_uint32 * threads
    size = c.c_size_t(c.sizeof(words))
    with ExitStack() as resources:
        module = c.c_void_p()
        call("cuModuleLoadData", c.byref(module), c.c_char_p(ptx))
        resources.callback(call, "cuModuleUnload", module)
        kernel = c.c_void_p()
        call("cuModuleGetFunction", c.byref(kernel), module, b"vec_add")
        pointers = [allocate(call, resources, size) for _ in range(3)]
        arguments = (c.c_void_p * 3)(*(c.addressof(pointer) for pointer in pointers))
        mask = (1 << 32) - 1
        for left, right in (
            (words(*(i * 3 for i in range(threads))), words(*(i * i + 5 for i in range(threads)))),
            (words(*(mask - i for i in range(threads))), words(*(2 * i + 1 for i in range(threads)))),
        ):
            call("cuMemcpyHtoD_v2", pointers[0], left, size)
            call("cuMemcpyHtoD_v2", pointers[1], right, size)
            call("cuLaunchKernel", kernel, 1, 1, 1, threads, 1, 1, 0, None, arguments, None)
            call("cuCtxSynchronize")
            output = words()
            call("cuMemcpyDtoH_v2", output, pointers[2], size)
            if list(output) != [(a + b) & mask for a, b in zip(left, right)]:
                raise RuntimeError("CUDA vector-add output differs from the expected sum")


def copy_device_memory(call):
    count = 16_384
    words = c.c_uint32 * count
    size = c.c_size_t(c.sizeof(words))
    source = words(*(i * i + 41 for i in range(count)))
    guard = words(*([0x972BEF17] * count))
    output = words()
    with ExitStack() as resources:
        src = allocate(call, resources, size)
        dst = allocate(call, resources, size)
        call("cuMemcpyHtoD_v2", src, source, size)
        for copied_bytes in (size.value, size.value - c.sizeof(c.c_uint32)):
            call("cuMemcpyHtoD_v2", dst, guard, size)
            call("cuMemcpyDtoD_v2", dst, src, c.c_size_t(copied_bytes))
            call("cuMemcpyDtoH_v2", output, dst, size)
            expected = bytes(source)[:copied_bytes] + bytes(guard)[copied_bytes:]
            if bytes(output) != expected:
                raise RuntimeError(f"CUDA device-to-device copy failed for {copied_bytes} bytes")
            print(f"CUDA_DTO_D_VERIFIED_BYTES={copied_bytes}")


def main(model):
    board, capability = CUDA_MODELS[model]
    arch = "%d%d" % capability
    ptx = VECTOR_ADD.replace(b"sm_MODEL", f"sm_{arch}".encode())
    driver = c.CDLL("libcuda.so.1")

    def call(name, *args):
        status = getattr(driver, name)(*args)
        if status:
            label = c.c_char_p()
            driver.cuGetErrorName(status, c.byref(label))
            raise RuntimeError(f"{name} returned {status} ({label.value!r})")

    call("cuInit", 0)
    count = c.c_int()
    call("cuDeviceGetCount", c.byref(count))
    if count.value != 1:
        raise RuntimeError(f"Expected one CUDA device, got {count.value}")
    device = c.c_int()
    call("cuDeviceGet", c.byref(device), 0)
    major, minor = c.c_int(), c.c_int()
    call("cuDeviceComputeCapability", c.byref(major), c.byref(minor), device)
    if (major.value, minor.value) != capability:
        expected = "%d.%d" % capability
        raise RuntimeError(
            f"Expected CUDA compute capability {expected}, got {major.value}.{minor.value}"
        )
    context = c.c_void_p()
    call("cuCtxCreate_v2", c.byref(context), 0, device)
    try:
        vector_add(call, ptx)
        print(f"CUDA_{board}_VECTOR_ADD_READY")
        copy_device_memory(call)
    finally:
        call("cuCtxDestroy_v2", context)


if __name__ == "__main__":
    main(sys.argv[1])
