/* SPDX-License-Identifier: MIT */
#define _GNU_SOURCE

#include <errno.h>
#include <err.h>
#include <linux/pci_regs.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <libvfio-user.h>

enum { BAR_SIZE = 4096 };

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

static int reset_card(vfu_ctx_t *ctx, vfu_reset_type_t type)
{
    (void)type;
    void *bar = vfu_get_private(ctx);
    memset(bar, 0, BAR_SIZE);
    memcpy(bar, "VFIO", 4);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc != 5) {
        fprintf(stderr, "Usage: %s SOCKET VENDOR_ID DEVICE_ID CLASS_CODE\n", argv[0]);
        return EXIT_FAILURE;
    }

    uint16_t vendor = parse_hex(argv[2], UINT16_MAX - 1);
    uint16_t device = parse_hex(argv[3], UINT16_MAX);
    uint32_t class_code = parse_hex(argv[4], 0xffffff);
    if (vendor == 0) {
        errx(EXIT_FAILURE, "Vendor ID must be nonzero");
    }

    // Keep the device endpoint accessible to the process owner only.
    umask(0077);
    struct stat existing;
    if (lstat(argv[1], &existing) == 0) {
        errx(EXIT_FAILURE, "Socket path already exists: %s", argv[1]);
    }
    if (errno != ENOENT) {
        err(EXIT_FAILURE, "Checking %s", argv[1]);
    }

    int fd = memfd_create("vfio-test-card-bar0", MFD_CLOEXEC);
    if (fd == -1 || ftruncate(fd, BAR_SIZE) == -1) {
        err(EXIT_FAILURE, "Creating BAR0 backing");
    }
    void *bar = mmap(NULL, BAR_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (bar == MAP_FAILED) {
        err(EXIT_FAILURE, "Mapping BAR0");
    }

    vfu_ctx_t *ctx = vfu_create_ctx(VFU_TRANS_SOCK, argv[1], 0, bar, VFU_DEV_TYPE_PCI);
    if (ctx == NULL) {
        err(EXIT_FAILURE, "Creating vfio-user endpoint");
    }
    if (vfu_pci_init(ctx, VFU_PCI_TYPE_CONVENTIONAL, PCI_HEADER_TYPE_NORMAL, 0) < 0) {
        err(EXIT_FAILURE, "Initializing PCI config space");
    }
    vfu_pci_set_id(ctx, vendor, device, vendor, device);
    vfu_pci_set_class(ctx, class_code >> 16, class_code >> 8, class_code);
    reset_card(ctx, VFU_RESET_DEVICE);

    if (vfu_setup_region(ctx, VFU_PCI_DEV_BAR0_REGION_IDX, BAR_SIZE, NULL,
                         VFU_REGION_FLAG_RW | VFU_REGION_FLAG_MEM,
                         NULL, 0, fd, 0) < 0) {
        err(EXIT_FAILURE, "Setting up BAR0");
    }
    if (vfu_setup_device_nr_irqs(ctx, VFU_DEV_INTX_IRQ, 1) < 0) {
        err(EXIT_FAILURE, "Setting up the PCI interrupt line");
    }
    if (vfu_setup_device_reset_cb(ctx, reset_card) < 0 || vfu_realize_ctx(ctx) < 0) {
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
    munmap(bar, BAR_SIZE);
    close(fd);
    return EXIT_SUCCESS;
}
