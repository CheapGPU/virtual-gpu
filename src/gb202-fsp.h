/* SPDX-License-Identifier: MIT */
#ifndef VFIO_GPU_GB202_FSP_H
#define VFIO_GPU_GB202_FSP_H

#include <stdbool.h>
#include <stdint.h>

enum { GB202_FSP_EMEM_WORDS = 256 };

struct gb202_fsp {
    uint32_t emem[GB202_FSP_EMEM_WORDS];
    uint32_t emem_control;
    uint32_t command_head;
    uint32_t command_tail;
    uint32_t message_head;
    uint32_t message_tail;
    uint32_t boot_status;
};

void gb202_fsp_reset(struct gb202_fsp *fsp);
bool gb202_fsp_access(struct gb202_fsp *fsp, uint32_t offset, uint32_t *value, bool write);

#endif
