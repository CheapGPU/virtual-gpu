"""Verify the stock NCCL AllReduce results in one HGX guest."""

import ctypes as c
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from time import monotonic


NCCL_INT32 = 2
NCCL_SUM = 0
ELEMENTS = 128


def checked_call(library, name, *args):
    status = getattr(library, name)(*args)
    if status:
        raise RuntimeError(f"{name} returned {status}")


def main(model, rank_count):
    marker = model.replace("-", "_").upper()
    phase_start = monotonic()

    def report_phase(phase):
        nonlocal phase_start
        now = monotonic()
        print(f"NCCL_PHASE_{phase}_SECONDS={now - phase_start:.3f}")
        phase_start = now

    print("NCCL_CUDA_DISCOVERY_START")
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

    def destroy_comm(rank, context, comm):
        print(f"NCCL_DESTROY_RANK_{rank}_START")
        driver("cuCtxSetCurrent", context)
        collective("ncclCommDestroy", comm)
        print(f"NCCL_DESTROY_RANK_{rank}_READY")

    count = c.c_int()
    driver("cuDeviceGetCount", c.byref(count))
    if count.value != 8:
        raise RuntimeError(f"Expected eight CUDA devices on {model}, got {count.value}")
    devices = (c.c_int * rank_count)()
    for rank in range(rank_count):
        device = c.c_int()
        # The runner puts GPU module n on PCI bus n + 1.
        pci_address = f"0000:{rank + 1:02x}:00.0".encode("ascii")
        driver("cuDeviceGetByPCIBusId", c.byref(device), pci_address)
        devices[rank] = device.value

    if len(set(devices)) != rank_count:
        raise RuntimeError("Expected distinct CUDA devices for the NCCL ranks")
    report_phase("CUDA_DISCOVERY")

    values = c.c_int32 * ELEMENTS
    size = c.c_size_t(c.sizeof(values))
    # Each rank contributes a distinct stripe, so drops and duplicates change
    # different output elements even when they leave the total rank count equal.
    inputs = [
        values(*(i + (256 if i % rank_count == rank else 0) for i in range(ELEMENTS)))
        for rank in range(rank_count)
    ]
    expected = [sum(elements) for elements in zip(*inputs)]
    comms = (c.c_void_p * rank_count)()
    contexts = []
    registrations = []

    with ExitStack() as resources:
        for rank, device in enumerate(devices):
            print(f"NCCL_RANK_{rank}_CUDA_CONTEXT_START")
            context = c.c_void_p()
            driver("cuDevicePrimaryCtxRetain", c.byref(context), device)
            resources.callback(driver, "cuDevicePrimaryCtxRelease_v2", device)
            contexts.append(context)
            print(f"NCCL_RANK_{rank}_CUDA_CONTEXT_READY")
        resources.callback(driver, "cuCtxSetCurrent", None)
        report_phase("CUDA_CONTEXTS")
        print("NCCL_COMM_INIT_START")
        collective("ncclCommInitAll", comms, rank_count, devices)
        report_phase("COMM_INIT")

        # Register destruction with its owning context before allocating work
        # buffers. Destroy the comms even if a later allocation fails.
        for rank, (context, comm) in enumerate(zip(contexts, comms)):
            resources.callback(destroy_comm, rank, context, c.c_void_p(comm))
            print(f"NCCL_RANK_{rank}_COMM_READY")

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

        report_phase("BUFFER_SETUP")
        print(f"{marker}_NCCL_ALLREDUCE_START")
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
        report_phase("ALLREDUCE_READBACK")

    report_phase("CLEANUP")

    # NCCL's CUDA runtime can keep the primary contexts active after the
    # driver API releases above. The communicators and application buffers
    # are gone, so release the remaining per-device resources before exiting.
    def reset_context(rank, device):
        print(f"NCCL_RESET_RANK_{rank}_START")
        driver("cuDevicePrimaryCtxReset_v2", device)
        print(f"NCCL_RESET_RANK_{rank}_READY")

    with ThreadPoolExecutor(max_workers=rank_count) as pool:
        resets = [pool.submit(reset_context, rank, device) for rank, device in enumerate(devices)]
        for reset in resets:
            reset.result()

    report_phase("PRIMARY_CONTEXT_RESET")
    print(f"{marker}_NCCL_ALLREDUCE_READY")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
