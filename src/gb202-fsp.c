/* SPDX-License-Identifier: MIT */
#include <stddef.h>
#include <string.h>

#include "gb202-fsp.h"

// See NVIDIA 580.196.07's dev_fsp_pri.h, GB202 dev_therm_addendum.h,
// fsp_mctp_format.h, fsp_nvdm_format.h and kern_fsp_retval.h.
enum {
    EMEM_CONTROL = 0x8f2ac0,
    EMEM_DATA = 0x8f2ac4,
    COMMAND_HEAD = 0x8f2c00,
    COMMAND_TAIL = 0x8f2c04,
    MESSAGE_HEAD = 0x8f2c80,
    MESSAGE_TAIL = 0x8f2c84,
    BOOT_STATUS = 0xad00bc,
    BOOT_COMPLETE = 0xff,
    EMEM_BYTE_OFFSET = 0xfffc,
    AUTO_INCREMENT_WRITE = 1 << 24,
    AUTO_INCREMENT_READ = 1 << 25,
    MCTP_SINGLE_PACKET = 0xc0000000U,
    MCTP_SEQUENCE_AND_TAG = 0x37000000,
    MCTP_NVIDIA_PCI_HEADER = 0x10de7e,
    NVDM_CHAIN_OF_TRUST = 0x14,
    NVDM_RESPONSE = 0x15,
    FSP_NOT_SUPPORTED = 0xa0,
    FSP_INVALID_STATE = 0x9e,
};

void gb202_fsp_reset(struct gb202_fsp *fsp)
{
    memset(fsp, 0, sizeof(*fsp));
    // The modeled FSP can receive management packets after reset. FMC
    // authentication and GSP startup are later states of the device.
    fsp->boot_status = BOOT_COMPLETE;
}

static void receive_command(struct gb202_fsp *fsp)
{
    if (fsp->command_head != 0 || fsp->command_tail < sizeof(uint32_t) ||
        fsp->command_tail >= sizeof(fsp->emem) ||
        fsp->command_tail % sizeof(uint32_t) != 0 ||
        fsp->message_head != fsp->message_tail) {
        return;
    }

    uint32_t transport = fsp->emem[0];
    uint32_t message = fsp->emem[1];
    if ((transport & MCTP_SINGLE_PACKET) != MCTP_SINGLE_PACKET ||
        (message & 0x00ffffff) != MCTP_NVIDIA_PCI_HEADER) {
        return;
    }

    uint32_t command = message >> 24;
    uint32_t response[] = {
        MCTP_SINGLE_PACKET | (transport & MCTP_SEQUENCE_AND_TAG),
        MCTP_NVIDIA_PCI_HEADER | (NVDM_RESPONSE << 24),
        0, // Task ID for the RM channel.
        command,
        command == NVDM_CHAIN_OF_TRUST ? FSP_INVALID_STATE : FSP_NOT_SUPPORTED,
    };
    memcpy(fsp->emem, response, sizeof(response));
    fsp->command_head = fsp->command_tail;
    fsp->message_head = 0;
    fsp->message_tail = sizeof(response) - sizeof(uint32_t);
}

static void access_emem(struct gb202_fsp *fsp, uint32_t *value, bool write)
{
    uint32_t offset = fsp->emem_control & EMEM_BYTE_OFFSET;
    if (offset >= sizeof(fsp->emem)) {
        if (!write) {
            *value = 0;
        }
        return;
    }

    uint32_t *word = &fsp->emem[offset / sizeof(*word)];
    if (write) {
        *word = *value;
    } else {
        *value = *word;
    }

    uint32_t increment = write ? AUTO_INCREMENT_WRITE : AUTO_INCREMENT_READ;
    if (fsp->emem_control & increment) {
        fsp->emem_control += sizeof(*word);
    }
}

bool gb202_fsp_access(struct gb202_fsp *fsp, uint32_t offset, uint32_t *value, bool write)
{
    uint32_t *reg;
    switch (offset) {
    case BOOT_STATUS:
        if (!write) {
            *value = fsp->boot_status;
        }
        return true;
    case EMEM_DATA:
        access_emem(fsp, value, write);
        return true;
    case EMEM_CONTROL:
        reg = &fsp->emem_control;
        if (write) {
            *value &= EMEM_BYTE_OFFSET | AUTO_INCREMENT_WRITE | AUTO_INCREMENT_READ;
        }
        break;
    case COMMAND_HEAD:
        reg = &fsp->command_head;
        break;
    case COMMAND_TAIL:
        reg = &fsp->command_tail;
        break;
    case MESSAGE_HEAD:
        reg = &fsp->message_head;
        break;
    case MESSAGE_TAIL:
        reg = &fsp->message_tail;
        break;
    default:
        return false;
    }

    if (write) {
        *reg = *value;
        if (offset == COMMAND_HEAD) {
            receive_command(fsp);
        }
    } else {
        *value = *reg;
    }
    return true;
}
