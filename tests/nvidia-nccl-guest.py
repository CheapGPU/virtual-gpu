"""Verify the stock NCCL AllReduce results on two GPUs in one HGX guest."""

import ctypes as c
from contextlib import ExitStack


NCCL_INT32 = 2
NCCL_SUM = 0
RANKS = 2
ELEMENTS = 128


def checked_call(library, name, *args):
    status = getattr(library, name)(*args)
    if status:
        raise RuntimeError(f"{name} returned {status}")


def main():
    cuda = c.CDLL("libcuda.so.1")
    nccl = c.CDLL("libnccl.so.2")

    def driver(name, *args):
        checked_call(cuda, name, *args)

    def collective(name, *args):
        checked_call(nccl, name, *args)

    driver("cuInit", 0)
    version = c.c_int()
    collective("ncclGetVersion", c.byref(version))
    if version.value != 23207:
        raise RuntimeError(f"Expected NCCL 2.32.7, got {version.value}")

    def destroy_comm(context, comm):
        driver("cuCtxSetCurrent", context)
        collective("ncclCommDestroy", comm)

    count = c.c_int()
    driver("cuDeviceGetCount", c.byref(count))
    if count.value != 8:
        raise RuntimeError(f"Expected eight B200 devices, got {count.value}")
    devices = (c.c_int * RANKS)()
    for ordinal in range(RANKS):
        device = c.c_int()
        driver("cuDeviceGet", c.byref(device), ordinal)
        devices[ordinal] = device.value

    if devices[0] == devices[1]:
        raise RuntimeError("Expected distinct CUDA devices for the NCCL ranks")

    values = c.c_int32 * ELEMENTS
    size = c.c_size_t(c.sizeof(values))
    inputs = [
        values(*(i * (rank + 2) + rank + 7 for i in range(ELEMENTS)))
        for rank in range(RANKS)
    ]
    expected = [left + right for left, right in zip(*inputs)]
    comms = (c.c_void_p * RANKS)()
    contexts = []
    registrations = []

    with ExitStack() as resources:
        for device in devices:
            context = c.c_void_p()
            driver("cuDevicePrimaryCtxRetain", c.byref(context), device)
            resources.callback(driver, "cuDevicePrimaryCtxRelease_v2", device)
            contexts.append(context)
        collective("ncclCommInitAll", comms, RANKS, devices)

        # Register destruction with its owning context before allocating work
        # buffers. Destroy the comms even if a later allocation fails.
        for context, comm in zip(contexts, comms):
            resources.callback(destroy_comm, context, c.c_void_p(comm))

        for context, comm, source in zip(contexts, comms, inputs):
            driver("cuCtxSetCurrent", context)
            stream = c.c_void_p()
            driver("cuStreamCreate", c.byref(stream), 0)
            resources.callback(driver, "cuStreamDestroy_v2", stream)
            send, receive = c.c_uint64(), c.c_uint64()
            for pointer in (send, receive):
                driver("cuMemAlloc_v2", c.byref(pointer), size)
                resources.callback(driver, "cuMemFree_v2", pointer)
            resources.callback(driver, "cuCtxSetCurrent", context)
            driver("cuMemcpyHtoD_v2", send, source, size)
            driver("cuMemsetD32_v2", receive, 0x7fff_ffff, c.c_size_t(ELEMENTS))
            registrations.append((context, c.c_void_p(comm), send, receive, stream))

        print("HGX_B200_NCCL_ALLREDUCE_START")
        collective("ncclGroupStart")
        for context, comm, send, receive, stream in registrations:
            driver("cuCtxSetCurrent", context)
            collective(
                "ncclAllReduce", send, receive, c.c_size_t(ELEMENTS), NCCL_INT32,
                NCCL_SUM, comm, stream,
            )
        collective("ncclGroupEnd")

        for rank, (context, _, _, receive, stream) in enumerate(registrations):
            driver("cuCtxSetCurrent", context)
            driver("cuStreamSynchronize", stream)
            output = values()
            driver("cuMemcpyDtoH_v2", output, receive, size)
            if list(output) != expected:
                raise RuntimeError(f"NCCL rank {rank} AllReduce readback mismatch")
            print(f"NCCL_ALLREDUCE_RANK_{rank}_ELEMENTS={ELEMENTS}")

    print("HGX_B200_NCCL_ALLREDUCE_READY")


if __name__ == "__main__":
    main()
