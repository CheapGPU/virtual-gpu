"""Exercise the stock CUDA driver against a virtual NVIDIA GPU."""

import argparse
import ctypes as c
import json
from contextlib import ExitStack
from itertools import product
from math import prod
from uuid import UUID

from cuda_local_cases import CUDA_MODELS, FABRIC_CUDA_MODELS, LAUNCH_CASES, LOCAL_COPY_LENGTHS
from cuda_peer_cases import PEER_COPY_LENGTHS, gpu_pci_address, peer_pairs

VECTOR_ADD = b"""
.version 8.8
.target sm_MODEL
.address_size 64
.visible .entry vec_add(.param .u64 src_a, .param .u64 src_b, .param .u64 dst) {
    .reg .b64 %r<6>;
    .reg .b32 %v<4>;
SHARED_DECLARATIONS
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
RESULT_STORE
    ret;
}
"""


SHARED_DECLARATIONS = b"""
    .reg .b32 %s<4>;
    .shared .align 4 .b8 shared_words[512];
"""

SHARED_RESULT_STORE = b"""
    mov.u32 %s0, shared_words;
    shl.b32 %s1, %v0, 2;
    add.u32 %s2, %s0, %s1;
    st.shared.u32 [%s2], %v3;
    bar.sync 0;
    xor.b32 %s1, %s1, 256;
    add.u32 %s2, %s0, %s1;
    ld.shared.u32 %s3, [%s2];
    st.global.u32 [%r3], %s3;
"""


LAUNCH_COORDINATES = b"""
.version 8.8
.target sm_MODEL
.address_size 64
.visible .entry launch_coordinates(
    .param .u64 dst,
    .param .u32 grid_width,
    .param .u32 grid_height,
    .param .u32 block_width,
    .param .u32 block_height,
    .param .u32 block_threads
) {
    .reg .b32 %t<3>, %b<3>, %n<3>, %g<2>, %i<3>;
    .reg .b64 %p<3>;

    mov.u32 %t0, %tid.x;
    mov.u32 %t1, %tid.y;
    mov.u32 %t2, %tid.z;
    mov.u32 %b0, %ctaid.x;
    mov.u32 %b1, %ctaid.y;
    mov.u32 %b2, %ctaid.z;
    ld.param.u32 %n0, [block_width];
    ld.param.u32 %n1, [block_height];
    ld.param.u32 %n2, [block_threads];
    ld.param.u32 %g0, [grid_width];
    ld.param.u32 %g1, [grid_height];

    mad.lo.u32 %i0, %b2, %g1, %b1;
    mad.lo.u32 %i0, %i0, %g0, %b0;
    mad.lo.u32 %i1, %t2, %n1, %t1;
    mad.lo.u32 %i1, %i1, %n0, %t0;
    mad.lo.u32 %i2, %i0, %n2, %i1;

    ld.param.u64 %p0, [dst];
    mul.wide.u32 %p1, %i2, 32;
    add.u64 %p2, %p0, %p1;
    st.global.v4.u32 [%p2], {%t0, %t1, %t2, %b0};
    st.global.v2.u32 [%p2 + 16], {%b1, %b2};
    ret;
}
"""

PACKED_DOT = b"""
.version 8.8
.target sm_120
.address_size 64
.visible .entry packed_dot(.param .u64 dst) {
    .reg .b64 %out, %offset;
    .reg .b32 %lane, %a, %b, %sum, %signed, %unsigned, %lo, %hi;

    mov.u32 %lane, %tid.x;
    // The first halfword is -3 or -2. The second is 2. Select both pairs of %b.
    add.u32 %a, %lane, 0x0002fffd;
    mov.u32 %b, 0x04fe0301;
    mov.u32 %sum, 20;
    dp4a.s32.s32 %signed, %a, %b, %sum;
    dp4a.u32.u32 %unsigned, %a, %b, %sum;
    dp2a.lo.s32.s32 %lo, %a, %b, %sum;
    dp2a.hi.s32.s32 %hi, %a, %b, %sum;

    ld.param.u64 %out, [dst];
    mul.wide.u32 %offset, %lane, 16;
    add.u64 %out, %out, %offset;
    st.global.v4.b32 [%out], {%signed, %unsigned, %lo, %hi};
    ret;
}
"""


WARP_AND = b"""
.version 8.8
.target sm_120
.address_size 64
.visible .entry warp_and(.param .u64 dst) {
    .reg .b32 %lane, %bit, %value, %result;
    .reg .b64 %out, %offset;
    mov.u32 %lane, %tid.x;
    shl.b32 %bit, 1, %lane;
    not.b32 %value, %bit;
    redux.sync.and.b32 %result, %value, 0xffffffff;
    ld.param.u64 %out, [dst];
    mul.wide.u32 %offset, %lane, 4;
    add.u64 %out, %out, %offset;
    st.global.u32 [%out], %result;
    ret;
}
"""


WARP_SUM = b"""
.version 8.8
.target sm_120
.address_size 64
.visible .entry warp_sum(.param .u64 dst) {
    .reg .b32 %lane, %value, %result;
    .reg .b64 %out, %offset;
    mov.u32 %lane, %tid.x;
    add.u32 %value, %lane, 1;
    redux.sync.add.u32 %result, %value, 0xffffffff;
    ld.param.u64 %out, [dst];
    mul.wide.u32 %offset, %lane, 4;
    add.u64 %out, %out, %offset;
    st.global.u32 [%out], %result;
    ret;
}
"""


HIERARCHY_ROUNDING = b"""
.version 8.8
.target sm_120
.address_size 64
.visible .entry hierarchy_rounding(.param .u64 dst) {
    .reg .b64 %out, %offset;
    .reg .b32 %lane, %width, %n, %scale, %count;
    .reg .f32 %down, %near, %factor, %area, %product;

    mov.u32 %width, %ntid.x;
    mov.u32 %lane, %tid.x;
    // With two threads, 2^24 + 3 is halfway between adjacent floats.
    add.u32 %n, %width, 0x01000001;
    cvt.rz.f32.u32 %down, %n;
    cvt.rn.f32.u32 %near, %n;
    add.u32 %width, %width, 1;
    cvt.rn.f32.u32 %factor, %width;
    mul.rn.f32 %area, %down, %factor;
    cvt.rzi.u32.f32 %count, %area;

    // Multiply by 1.5 and the next float. The first product is another tie.
    add.u32 %scale, %lane, 0x3fc00000;
    mul.rz.f32 %product, %scale, %down;

    // Tag each uniform result with the lane before storing it.
    xor.b32 %down, %down, %lane;
    xor.b32 %near, %near, %lane;
    xor.b32 %count, %count, %lane;
    ld.param.u64 %out, [dst];
    mul.wide.u32 %offset, %lane, 16;
    add.u64 %out, %out, %offset;
    st.global.v4.b32 [%out], {%down, %near, %count, %product};
    ret;
}
"""


WARP_MIN = b"""
.version 8.8
.target sm_120
.address_size 64
.visible .entry warp_min(.param .u64 dst) {
    .reg .b32 %lane, %value, %result;
    .reg .b64 %out, %offset;
    mov.u32 %lane, %tid.x;
    add.u32 %value, %lane, 1;
    redux.sync.min.u32 %result, %value, 0xffffffff;
    ld.param.u64 %out, [dst];
    mul.wide.u32 %offset, %lane, 4;
    add.u64 %out, %out, %offset;
    st.global.u32 [%out], %result;
    ret;
}
"""


WARP_SHUFFLE = b"""
.version 8.8
.target sm_120
.address_size 64
.visible .entry warp_shuffle(.param .u64 dst) {
    .reg .b32 %lane, %partner, %result;
    .reg .b64 %out, %offset;
    mov.u32 %lane, %tid.x;
    xor.b32 %partner, %lane, 1;
    shfl.sync.idx.b32 %result, %lane, %partner, 0x1f, 0xffffffff;
    ld.param.u64 %out, [dst];
    mul.wide.u32 %offset, %lane, 4;
    add.u64 %out, %out, %offset;
    st.global.u32 [%out], %result;
    ret;
}
"""


SHARED_ATOMICS = b"""
.version 8.8
.target sm_120
.address_size 64
.visible .entry shared_atomics(.param .u64 dst) {
    .reg .b64 %out;
    .reg .b32 %value, %old<3>, %final;
    .shared .align 4 .b32 word;

    mov.s32 %value, -5;
    st.shared.b32 [word], %value;
    mov.s32 %value, -2;
    atom.shared.max.s32 %old0, [word], %value;
    mov.s32 %value, -10;
    atom.shared.min.s32 %old1, [word], %value;
    mov.u32 %value, 12;
    atom.shared.exch.b32 %old2, [word], %value;
    ld.shared.b32 %final, [word];

    ld.param.u64 %out, [dst];
    st.global.v4.b32 [%out], {%old0, %old1, %old2, %final};
    ret;
}
"""


ASYNC_COPY = b"""
.version 8.8
.target sm_120
.address_size 64
.visible .entry async_copy(.param .u64 dst) {
    .reg .b64 %out;
    .reg .b32 %value;
    .shared .align 4 .b32 stage;

    ld.param.u64 %out, [dst];
    mov.u32 %value, 0x12345678;
    st.global.u32 [%out + 4], %value;
    fence.sc.cta;
    cp.async.ca.shared.global [stage], [%out + 4], 4;
    cp.async.commit_group;
    cp.async.wait_group 0;
    ld.shared.u32 %value, [stage];
    st.global.u32 [%out], %value;
    ret;
}
"""


def target_ptx(ptx, arch):
    ptx = ptx.replace(b"sm_MODEL", f"sm_{arch}".encode())
    if arch == "107":
        ptx = ptx.replace(b".version 8.8", b".version 9.4")
    return ptx


def vector_add_ptx(arch, shared=False):
    ptx = target_ptx(VECTOR_ADD, arch)
    return ptx.replace(
        b"SHARED_DECLARATIONS",
        SHARED_DECLARATIONS if shared else b"",
    ).replace(
        b"RESULT_STORE",
        SHARED_RESULT_STORE if shared else b"    st.global.u32 [%r3], %v3;",
    )


def allocate(call, resources, size):
    pointer = c.c_uint64()
    call("cuMemAlloc_v2", c.byref(pointer), size)
    resources.callback(call, "cuMemFree_v2", pointer)
    return pointer


def vector_add(call, ptx, peer_context=None, local_context=None, *, shared=False):
    threads = 128 if shared else 64
    words = c.c_uint32 * threads
    size = c.c_size_t(c.sizeof(words))
    with ExitStack() as resources:
        if peer_context is not None:
            call("cuCtxSetCurrent", peer_context)
        left_ptrs = [allocate(call, resources, size)]
        if peer_context is not None:
            left_ptrs.append(allocate(call, resources, size))
            resources.callback(call, "cuCtxSetCurrent", peer_context)
            call("cuCtxSetCurrent", local_context)
            resources.callback(call, "cuCtxSetCurrent", local_context)
        module = c.c_void_p()
        call("cuModuleLoadData", c.byref(module), c.c_char_p(ptx))
        resources.callback(call, "cuModuleUnload", module)
        kernel = c.c_void_p()
        call("cuModuleGetFunction", c.byref(kernel), module, b"vec_add")
        right_ptr = allocate(call, resources, size)
        output_ptr = allocate(call, resources, size)
        mask = (1 << 32) - 1
        vectors = [
            (words(*(i * 3 for i in range(threads))), words(*(i * i + 5 for i in range(threads)))),
            (
                words(*(mask - i for i in range(threads))),
                words(*(2 * i + 1 for i in range(threads))),
            ),
        ]
        if peer_context is not None:
            # Return to the first peer allocation after reading a different
            # live allocation. Its replacement data must be visible.
            vectors.append((words(*(17 + i * 7 for i in range(threads))), vectors[0][1]))
        for index, (left, right) in enumerate(vectors):
            left_ptr = left_ptrs[index % len(left_ptrs)]
            arguments = (c.c_void_p * 3)(
                c.addressof(left_ptr), c.addressof(right_ptr), c.addressof(output_ptr)
            )
            if peer_context is not None:
                call("cuCtxSetCurrent", peer_context)
            try:
                call("cuMemcpyHtoD_v2", left_ptr, left, size)
                if peer_context is not None:
                    # A pageable upload can return before DMA completes.
                    # Wait on the source context before the peer kernel reads it.
                    call("cuCtxSynchronize")
            finally:
                if peer_context is not None:
                    call("cuCtxSetCurrent", local_context)
            call("cuMemcpyHtoD_v2", right_ptr, right, size)
            call("cuLaunchKernel", kernel, 1, 1, 1, threads, 1, 1, 0, None, arguments, None)
            call("cuCtxSynchronize")
            output = words()
            call("cuMemcpyDtoH_v2", output, output_ptr, size)
            expected = [(a + b) & mask for a, b in zip(left, right)]
            if shared:
                expected = expected[64:] + expected[:64]
            for offset, (observed, wanted) in enumerate(zip(output, expected)):
                if observed != wanted:
                    if peer_context is not None:
                        print(
                            "CUDA_PEER_VECTOR_MISMATCH="
                            + json.dumps(
                                {
                                    "case": index + 1,
                                    "index": offset,
                                    "written_peer_input": list(left),
                                    "written_local_input": list(right),
                                    "expected_output": expected,
                                    "observed_output": list(output),
                                }
                            ),
                            flush=True,
                        )
                        # Read back inputs after preserving the failed result.
                        sample = words()
                        try:
                            call("cuMemcpyDtoH_v2", sample, right_ptr, size)
                            print("CUDA_PEER_LOCAL_INPUT=" + json.dumps(list(sample)), flush=True)
                            with ExitStack() as restore:
                                restore.callback(call, "cuCtxSetCurrent", local_context)
                                call("cuCtxSetCurrent", peer_context)
                                call("cuMemcpyDtoH_v2", sample, left_ptr, size)
                                print(
                                    "CUDA_PEER_SOURCE_INPUT=" + json.dumps(list(sample)), flush=True
                                )
                        except RuntimeError as error:
                            print(f"CUDA_PEER_INPUT_READBACK_ERROR={error}", flush=True)
                    raise RuntimeError(
                        f"CUDA vector-add case {index + 1}, index {offset}: "
                        f"expected 0x{wanted:08x}, got 0x{observed:08x}"
                    )


def check_launch_coordinates(call, arch, board, report):
    def coordinates(dimensions):
        x, y, z = dimensions
        return product(range(z), range(y), range(x))

    ptx = target_ptx(LAUNCH_COORDINATES, arch)
    with ExitStack() as resources:
        module = c.c_void_p()
        call("cuModuleLoadData", c.byref(module), c.c_char_p(ptx))
        resources.callback(call, "cuModuleUnload", module)
        kernel = c.c_void_p()
        call("cuModuleGetFunction", c.byref(kernel), module, b"launch_coordinates")

        for name, grid, block in LAUNCH_CASES:
            guard = 0xFFFFFFFF
            expected = [
                (tx, ty, tz, bx, by, bz, guard, guard)
                for bz, by, bx in coordinates(grid)
                for tz, ty, tx in coordinates(block)
            ]
            # Two guard words keep each coordinate record aligned for a v4 store.
            record = c.c_uint32 * 8
            output = (record * len(expected))()
            size = c.c_size_t(c.sizeof(output))
            c.memset(output, 0xFF, size)
            strides = [c.c_uint32(value) for value in (*grid[:2], *block[:2], prod(block))]
            with ExitStack() as case_resources:
                pointer = allocate(call, case_resources, size)
                call("cuMemcpyHtoD_v2", pointer, output, size)
                arguments = (c.c_void_p * 6)(*(c.addressof(arg) for arg in (pointer, *strides)))
                call("cuLaunchKernel", kernel, *grid, *block, 0, None, arguments, None)
                call("cuCtxSynchronize")
                call("cuMemcpyDtoH_v2", output, pointer, size)
            for index, (observed, wanted) in enumerate(zip(output, expected)):
                if tuple(observed) != wanted:
                    raise RuntimeError(
                        f"CUDA {name} launch grid={grid}, block={block}, index={index}: "
                        f"expected {wanted}, got {tuple(observed)}"
                    )
            report(f"CUDA_{board}_LAUNCH_{name}_READY (verified {len(expected)} threads)")


def check_gb202_kernels(call, report):
    for name, ptx, threads, expected in (
        ("packed_dot", PACKED_DOT, 2, [10, 1546, 23, 34, 11, 1547, 24, 32]),
        ("warp_and", WARP_AND, 32, [0] * 32),
        ("warp_sum", WARP_SUM, 32, [528] * 32),
        (
            "hierarchy_rounding",
            HIERARCHY_ROUNDING,
            2,
            [
                0x4B800001,
                0x4B800002,
                50_331_656,
                0x4BC00001,
                0x4B800000,
                0x4B800003,
                50_331_657,
                0x4BC00002,
            ],
        ),
        ("warp_min", WARP_MIN, 32, [1] * 32),
        ("warp_shuffle", WARP_SHUFFLE, 32, [lane ^ 1 for lane in range(32)]),
        ("shared_atomics", SHARED_ATOMICS, 1, [0xFFFFFFFB, 0xFFFFFFFE, 0xFFFFFFF6, 12]),
        ("async_copy", ASYNC_COPY, 1, [0x12345678, 0x12345678]),
    ):
        words = c.c_uint32 * len(expected)
        size = c.c_size_t(c.sizeof(words))
        with ExitStack() as resources:
            module = c.c_void_p()
            call("cuModuleLoadData", c.byref(module), c.c_char_p(ptx))
            resources.callback(call, "cuModuleUnload", module)
            kernel = c.c_void_p()
            call("cuModuleGetFunction", c.byref(kernel), module, name.encode())
            output_ptr = allocate(call, resources, size)
            initial = words(*([0xA5A5A5A5] * len(expected)))
            call("cuMemcpyHtoD_v2", output_ptr, initial, size)
            arguments = (c.c_void_p * 1)(c.addressof(output_ptr))
            call("cuLaunchKernel", kernel, 1, 1, 1, threads, 1, 1, 0, None, arguments, None)
            call("cuCtxSynchronize")
            output = words()
            call("cuMemcpyDtoH_v2", output, output_ptr, size)
            if list(output) != expected:
                raise RuntimeError(f"CUDA {name} returned {list(output)} instead of {expected}")
            report(f"CUDA_RTX5090_{name.upper()}_READY")


def copy_device_memory(call, report):
    count = max(LOCAL_COPY_LENGTHS) // c.sizeof(c.c_uint32)
    words = c.c_uint32 * count
    size = c.c_size_t(c.sizeof(words))
    source = words(*(i * i + 41 for i in range(count)))
    guard = words(*([0x972BEF17] * count))
    output = words()
    with ExitStack() as resources:
        src = allocate(call, resources, size)
        dst = allocate(call, resources, size)
        call("cuMemcpyHtoD_v2", src, source, size)
        for copied_bytes in LOCAL_COPY_LENGTHS:
            call("cuMemcpyHtoD_v2", dst, guard, size)
            call("cuMemcpyDtoD_v2", dst, src, c.c_size_t(copied_bytes))
            call("cuMemcpyDtoH_v2", output, dst, size)
            expected = bytes(source)[:copied_bytes] + bytes(guard)[copied_bytes:]
            if bytes(output) != expected:
                raise RuntimeError(f"CUDA device-to-device copy failed for {copied_bytes} bytes")
            report(f"CUDA_DTO_D_VERIFIED_BYTES={copied_bytes}")


def copy_peer_memory(call, source_context, destination_context, source_gpu, destination_gpu):
    buffer_size = max(PEER_COPY_LENGTHS)
    size = c.c_size_t(buffer_size)
    data = c.c_ubyte * buffer_size
    source = data(*(i * 7 % 251 for i in range(buffer_size)))
    guard = data.from_buffer_copy(bytes([0xC6]) * buffer_size)
    output = data()
    with ExitStack() as resources:
        call("cuCtxSetCurrent", source_context)
        src = allocate(call, resources, size)
        resources.callback(call, "cuCtxSetCurrent", source_context)
        call("cuMemcpyHtoD_v2", src, source, size)
        # The destination stream does not order work in the source context.
        call("cuCtxSynchronize")

        call("cuCtxSetCurrent", destination_context)
        resources.callback(call, "cuCtxSetCurrent", destination_context)
        dst = allocate(call, resources, size)
        stream = c.c_void_p()
        call("cuStreamCreate", c.byref(stream), 0)
        resources.callback(call, "cuStreamDestroy_v2", stream)
        for length in PEER_COPY_LENGTHS:
            call("cuMemcpyHtoD_v2", dst, guard, size)
            call(
                "cuMemcpyPeerAsync",
                dst,
                destination_context,
                src,
                source_context,
                c.c_size_t(length),
                stream,
            )
            call("cuStreamSynchronize", stream)
            call("cuMemcpyDtoH_v2", output, dst, size)
            expected = bytes(source)[:length] + bytes(guard)[length:]
            if bytes(output) != expected:
                raise RuntimeError(f"CUDA peer copy readback failed for {length} bytes")
            print(
                f"CUDA_PEER_COPY_SRC_GPU={source_gpu} CUDA_PEER_COPY_DST_GPU={destination_gpu} "
                f"CUDA_PEER_COPY_VERIFIED_BYTES={length}"
            )


def check_local_cuda(call, device, board, capability, report=print):
    major, minor = c.c_int(), c.c_int()
    call("cuDeviceComputeCapability", c.byref(major), c.byref(minor), device)
    if (major.value, minor.value) != capability:
        expected = "%d.%d" % capability
        raise RuntimeError(
            f"Expected CUDA compute capability {expected}, got {major.value}.{minor.value}"
        )
    report(f"CUDA_{board}_COMPUTE_CAPABILITY={major.value}.{minor.value}")
    arch = "%d%d" % capability
    vector_add(call, vector_add_ptx(arch))
    report(f"CUDA_{board}_VECTOR_ADD_READY")
    vector_add(call, vector_add_ptx(arch, shared=True), shared=True)
    report(f"CUDA_{board}_SHARED_MEMORY_READY")
    check_launch_coordinates(call, arch, board, report)
    if board == "RTX5090":
        check_gb202_kernels(call, report)
    copy_device_memory(call, report)


def check_fabric_cuda(call, model, gpu_count):
    marker = model.replace("-", "_").upper()
    board, capability = CUDA_MODELS[FABRIC_CUDA_MODELS[model]]
    arch = "%d%d" % capability
    ptx = vector_add_ptx(arch)
    shared_ptx = vector_add_ptx(arch, shared=True)
    with ExitStack() as resources:
        devices = []
        contexts = []
        for module in range(gpu_count):
            pci_address = gpu_pci_address(module)
            device = c.c_int()
            call("cuDeviceGetByPCIBusId", c.byref(device), pci_address.encode("ascii"))
            pci_id = c.create_string_buffer(32)
            call("cuDeviceGetPCIBusId", pci_id, len(pci_id), device)
            if pci_id.value.decode("ascii").lower() != pci_address or device.value in devices:
                raise RuntimeError(f"Expected a distinct CUDA device at {pci_address}")
            devices.append(device.value)

            context = c.c_void_p()
            call("cuCtxCreate_v2", c.byref(context), 0, device)
            resources.callback(call, "cuCtxDestroy_v2", context)
            contexts.append(context)

            def report(message):
                print(f"CUDA_LOCAL_PCI={pci_address} {message}")

            try:
                check_local_cuda(call, device, board, capability, report)
            except RuntimeError as error:
                raise RuntimeError(f"CUDA local checks at {pci_address}: {error}") from error

        for source, destination in peer_pairs(gpu_count):
            source_context = contexts[source]
            destination_context = contexts[destination]
            print(
                f"Checking CUDA peer reads from {gpu_pci_address(source)} on {gpu_pci_address(destination)}"
            )
            can_access = c.c_int()
            call(
                "cuDeviceCanAccessPeer", c.byref(can_access), devices[destination], devices[source]
            )
            if can_access.value != 1:
                raise RuntimeError(
                    f"GPU {destination} cannot access GPU {source} through CUDA peer memory"
                )

            call("cuCtxSetCurrent", destination_context)
            call("cuCtxEnablePeerAccess", source_context, 0)
            try:
                vector_add(call, shared_ptx, shared=True)
                vector_add(call, ptx, source_context, destination_context)
                print(f"CUDA_PEER_READ_SRC_GPU={source} CUDA_PEER_READ_DST_GPU={destination}")
                copy_peer_memory(call, source_context, destination_context, source, destination)
            finally:
                call("cuCtxSetCurrent", destination_context)
                call("cuCtxDisablePeerAccess", source_context)
    print(f"{marker}_CUDA_SHARED_MEMORY_READY")
    print(f"{marker}_CUDA_PEER_VECTOR_ADD_READY")
    print(f"{marker}_CUDA_PEER_READY")


def main(model, mig_uuid=None, *, expected_count=1, report_mig_name=False):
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
    if count.value != expected_count:
        raise RuntimeError(f"Expected {expected_count} CUDA devices, got {count.value}")
    if model in FABRIC_CUDA_MODELS:
        check_fabric_cuda(call, model, expected_count)
        return
    board, capability = CUDA_MODELS[model]
    device = c.c_int()
    call("cuDeviceGet", c.byref(device), 0)
    if mig_uuid is not None:
        cuda_uuid = (c.c_ubyte * 16)()
        call("cuDeviceGetUuid_v2", c.byref(cuda_uuid), device)
        actual = f"MIG-{UUID(bytes=bytes(cuda_uuid))}"
        if actual != mig_uuid:
            raise RuntimeError(f"Expected CUDA device {mig_uuid}, got {actual}")
        if report_mig_name:
            name = c.create_string_buffer(256)
            call("cuDeviceGetName", name, len(name), device)
            print(f"MIG_CUDA_DEVICE_NAME={name.value.decode()}")
    context = c.c_void_p()
    call("cuCtxCreate_v2", c.byref(context), 0, device)
    try:
        check_local_cuda(call, device, board, capability)
    finally:
        call("cuCtxDestroy_v2", context)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("mig_uuid", nargs="?")
    parser.add_argument("--gpu-count", type=int, default=1)
    parser.add_argument("--report-mig-name", action="store_true")
    args = parser.parse_args()
    main(
        args.model,
        args.mig_uuid,
        expected_count=args.gpu_count,
        report_mig_name=args.report_mig_name,
    )
