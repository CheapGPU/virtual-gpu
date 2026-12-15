"""GPU module pairing and copy sizes for fabric CUDA acceptance."""

HGX_GPU_COUNT = 8
PEER_COPY_LENGTHS = (64 * 1024, 64 * 1024 - 4)


def gpu_pci_address(module):
    # Each GPU is attached to its own root port. Bus numbering starts at one.
    return f"0000:{module + 1:02x}:00.0"


def peer_pairs(gpu_count):
    return [(source, (source + 1) % gpu_count) for source in range(gpu_count)]
