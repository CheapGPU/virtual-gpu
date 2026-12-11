/* SPDX-License-Identifier: MIT */
#define _GNU_SOURCE

#include <endian.h>
#include <errno.h>
#include <err.h>
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "gb202-fsp.h"
#include "model.h"

enum {
    GB202_BAR0_SIZE = 16 * 1024 * 1024,
    GB202_BAR1_SIZE = 256 * 1024 * 1024,
    GB202_BAR3_SIZE = 32 * 1024 * 1024,
};

struct gb202_state {
    int bar1;
    int bar3;
    struct gb202_fsp fsp;
};

const struct pci_identity gb202_identity = {
    .vendor = 0x10de,
    .device = 0x2b85,
    .class_code = 0x030000,
};

static ssize_t access_gb202_registers(vfu_ctx_t *ctx, char *buffer, size_t count,
                                      loff_t offset, bool write)
{
    if (offset < 0 || offset > GB202_BAR0_SIZE || count > GB202_BAR0_SIZE - (size_t)offset) {
        errno = EINVAL;
        return -1;
    }
    if (count == sizeof(uint32_t)) {
        struct gb202_state *state = vfu_get_private(ctx);
        uint32_t value = 0;
        if (write) {
            memcpy(&value, buffer, sizeof(value));
            value = le32toh(value);
        }
        if (gb202_fsp_access(&state->fsp, offset, &value, write)) {
            if (!write) {
                value = htole32(value);
                memcpy(buffer, &value, sizeof(value));
            }
            return count;
        }
    }
    if (write) {
        return count;
    }

    // NVIDIA's published nv_ref.h defines the PMC_BOOT_0 and PMC_BOOT_42
    // formats. These encode GB202 (architecture 0x1b, implementation 2), rev A1.
    static const struct {
        size_t offset;
        uint32_t value;
    } registers[] = {
        {0x0000, 0x1b2000a1},
        {0x0a00, 0x1b2a1000},
    };
    memset(buffer, 0, count);
    for (size_t i = 0; i < sizeof(registers) / sizeof(registers[0]); i++) {
        uint32_t value = htole32(registers[i].value);
        const char *bytes = (const char *)&value;
        for (size_t byte = 0; byte < sizeof(value); byte++) {
            size_t address = registers[i].offset + byte;
            if (address >= (size_t)offset && address - (size_t)offset < count) {
                buffer[address - (size_t)offset] = bytes[byte];
            }
        }
    }
    return count;
}

static void setup_gb202(vfu_ctx_t *ctx)
{
    struct gb202_state *state = vfu_get_private(ctx);

    if (vfu_setup_region(ctx, VFU_PCI_DEV_BAR0_REGION_IDX, GB202_BAR0_SIZE,
                         access_gb202_registers, VFU_REGION_FLAG_RW | VFU_REGION_FLAG_MEM,
                         NULL, 0, -1, 0) < 0) {
        err(EXIT_FAILURE, "Setting up the GB202 register window");
    }
    int flags = VFU_REGION_FLAG_64_BITS | VFU_REGION_FLAG_PREFETCH;
    state->bar1 = create_memory_bar(ctx, VFU_PCI_DEV_BAR1_REGION_IDX, GB202_BAR1_SIZE, flags);
    state->bar3 = create_memory_bar(ctx, VFU_PCI_DEV_BAR3_REGION_IDX, GB202_BAR3_SIZE, flags);
}

static int reset_gb202(vfu_ctx_t *ctx, vfu_reset_type_t type)
{
    (void)type;
    struct gb202_state *state = vfu_get_private(ctx);
    int clear_window = FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE;

    if (fallocate(state->bar1, clear_window, 0, GB202_BAR1_SIZE) < 0 ||
        fallocate(state->bar3, clear_window, 0, GB202_BAR3_SIZE) < 0) {
        return -1;
    }
    gb202_fsp_reset(&state->fsp);
    return 0;
}

static void destroy_gb202(void *opaque)
{
    struct gb202_state *state = opaque;
    close(state->bar3);
    close(state->bar1);
}

const struct gpu_model gb202_model = {
    .state_size = sizeof(struct gb202_state),
    .setup = setup_gb202,
    .reset = reset_gb202,
    .destroy = destroy_gb202,
};
