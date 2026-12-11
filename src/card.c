/* SPDX-License-Identifier: MIT */
#define _GNU_SOURCE

#include <errno.h>
#include <err.h>
#include <linux/pci_regs.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "model.h"

static unsigned long parse_hex(const char *value, unsigned long max)
{
    char *end;
    errno = 0;
    unsigned long result = strtoul(value, &end, 16);

    if (errno || end == value || *end || result > max) {
        errx(EXIT_FAILURE, "Invalid PCI value: %s", value);
    }
    return result;
}

int create_memory_bar(vfu_ctx_t *ctx, int index, size_t size, int flags)
{
    int fd = memfd_create("vfio-gpu-bar", MFD_CLOEXEC);
    if (fd < 0 || ftruncate(fd, size) < 0 ||
        vfu_setup_region(ctx, index, size, NULL, VFU_REGION_FLAG_RW |
                         VFU_REGION_FLAG_MEM | flags, NULL, 0, fd, 0) < 0) {
        err(EXIT_FAILURE, "Setting up BAR%d", index);
    }
    return fd;
}

static void serve_device(const char *socket, struct pci_identity identity,
                         const struct gpu_model *model)
{
    // Keep the device endpoint accessible to the process owner only.
    umask(0077);
    struct stat existing;
    if (lstat(socket, &existing) == 0) {
        errx(EXIT_FAILURE, "Socket path already exists: %s", socket);
    }
    if (errno != ENOENT) {
        err(EXIT_FAILURE, "Checking %s", socket);
    }

    void *state = calloc(1, model->state_size);
    if (state == NULL) {
        err(EXIT_FAILURE, "Allocating device state");
    }
    vfu_ctx_t *ctx = vfu_create_ctx(VFU_TRANS_SOCK, socket, 0, state, VFU_DEV_TYPE_PCI);
    if (ctx == NULL) {
        err(EXIT_FAILURE, "Creating vfio-user endpoint");
    }
    if (vfu_pci_init(ctx, VFU_PCI_TYPE_CONVENTIONAL, PCI_HEADER_TYPE_NORMAL, 0) < 0) {
        err(EXIT_FAILURE, "Initializing PCI config space");
    }
    vfu_pci_set_id(ctx, identity.vendor, identity.device, identity.vendor, identity.device);
    uint32_t class_code = identity.class_code;
    vfu_pci_set_class(ctx, class_code >> 16, class_code >> 8, class_code);
    model->setup(ctx);
    if (model->reset(ctx, VFU_RESET_DEVICE) < 0) {
        err(EXIT_FAILURE, "Resetting the device");
    }
    if (vfu_setup_device_nr_irqs(ctx, VFU_DEV_INTX_IRQ, 1) < 0) {
        err(EXIT_FAILURE, "Setting up the PCI interrupt line");
    }
    if (vfu_setup_device_reset_cb(ctx, model->reset) < 0 || vfu_realize_ctx(ctx) < 0) {
        err(EXIT_FAILURE, "Setting up device");
    }
    if (vfu_attach_ctx(ctx) < 0) {
        err(EXIT_FAILURE, "Accepting QEMU connection");
    }

    int status;
    do {
        status = vfu_run_ctx(ctx);
    } while (status == 0 || (status < 0 && errno == EINTR));
    if (errno != ENOTCONN) {
        err(EXIT_FAILURE, "Serving QEMU connection");
    }

    vfu_destroy_ctx(ctx);
    model->destroy(state);
    free(state);
}

int main(int argc, char **argv)
{
    if (argc == 3 && strcmp(argv[1], "--gb202") == 0) {
        serve_device(argv[2], gb202_identity, &gb202_model);
        return EXIT_SUCCESS;
    }
    if (argc != 5) {
        fprintf(stderr, "Usage: %s SOCKET VENDOR_ID DEVICE_ID CLASS_CODE\n"
                        "       %s --gb202 SOCKET\n", argv[0], argv[0]);
        return EXIT_FAILURE;
    }

    struct pci_identity identity = {
        .vendor = parse_hex(argv[2], UINT16_MAX - 1),
        .device = parse_hex(argv[3], UINT16_MAX),
        .class_code = parse_hex(argv[4], 0xffffff),
    };
    if (identity.vendor == 0) {
        errx(EXIT_FAILURE, "Vendor ID must be nonzero");
    }
    serve_device(argv[1], identity, &pci_fixture_model);
    return EXIT_SUCCESS;
}
