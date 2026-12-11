/* SPDX-License-Identifier: MIT */
#define _GNU_SOURCE

#include <err.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "model.h"

enum { TEST_BAR_SIZE = 4096 };

struct pci_fixture_state {
    int bar;
    void *memory;
};

static void setup_pci_fixture(vfu_ctx_t *ctx)
{
    struct pci_fixture_state *state = vfu_get_private(ctx);
    state->bar = create_memory_bar(ctx, VFU_PCI_DEV_BAR0_REGION_IDX, TEST_BAR_SIZE, 0);
    state->memory = mmap(NULL, TEST_BAR_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED,
                         state->bar, 0);
    if (state->memory == MAP_FAILED) {
        err(EXIT_FAILURE, "Mapping BAR0");
    }
}

static int reset_pci_fixture(vfu_ctx_t *ctx, vfu_reset_type_t type)
{
    (void)type;
    struct pci_fixture_state *state = vfu_get_private(ctx);
    memset(state->memory, 0, TEST_BAR_SIZE);
    memcpy(state->memory, "VFIO", 4);
    return 0;
}

static void destroy_pci_fixture(void *opaque)
{
    struct pci_fixture_state *state = opaque;
    munmap(state->memory, TEST_BAR_SIZE);
    close(state->bar);
}

const struct gpu_model pci_fixture_model = {
    .state_size = sizeof(struct pci_fixture_state),
    .setup = setup_pci_fixture,
    .reset = reset_pci_fixture,
    .destroy = destroy_pci_fixture,
};
