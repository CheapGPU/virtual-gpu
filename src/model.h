/* SPDX-License-Identifier: MIT */
#ifndef VFIO_GPU_MODEL_H
#define VFIO_GPU_MODEL_H

#include <stdint.h>
#include <libvfio-user.h>

struct pci_identity {
    uint16_t vendor;
    uint16_t device;
    uint32_t class_code;
};

struct gpu_model {
    size_t state_size;
    void (*setup)(vfu_ctx_t *ctx);
    vfu_reset_cb_t *reset;
    void (*destroy)(void *state);
};

extern const struct gpu_model gb202_model;
extern const struct pci_identity gb202_identity;
extern const struct gpu_model pci_fixture_model;

int create_memory_bar(vfu_ctx_t *ctx, int index, size_t size, int flags);

#endif
