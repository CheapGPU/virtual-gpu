/* SPDX-License-Identifier: MIT */
#define _GNU_SOURCE

#include <endian.h>
#include <errno.h>
#include <err.h>
#include <fcntl.h>
#include <linux/pci_regs.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <libvfio-user.h>

enum {
    TEST_BAR_SIZE = 4096,
    GB202_BAR0_SIZE = 16 * 1024 * 1024,
    GB202_BAR1_SIZE = 256 * 1024 * 1024,
    GB202_BAR3_SIZE = 32 * 1024 * 1024,
};

struct card {
    void *test_bar;
    int bar1;
    int bar3;
};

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
    struct card *card = vfu_get_private(ctx);
    if (card->test_bar) {
        memset(card->test_bar, 0, TEST_BAR_SIZE);
        memcpy(card->test_bar, "VFIO", 4);
        return 0;
    }

    int clear_window = FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE;
    if (fallocate(card->bar1, clear_window, 0, GB202_BAR1_SIZE) < 0) {
        return -1;
    }
    return fallocate(card->bar3, clear_window, 0, GB202_BAR3_SIZE);
}

static ssize_t access_gb202_registers(vfu_ctx_t *ctx, char *buffer, size_t count,
                                      loff_t offset, bool write)
{
    (void)ctx;
    if (offset < 0 || offset > GB202_BAR0_SIZE || count > GB202_BAR0_SIZE - (size_t)offset) {
        errno = EINVAL;
        return -1;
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

static int create_bar(vfu_ctx_t *ctx, int index, size_t size, int flags)
{
    int fd = memfd_create("vfio-test-card-bar", MFD_CLOEXEC);
    if (fd < 0 || ftruncate(fd, size) < 0 ||
        vfu_setup_region(ctx, index, size, NULL, VFU_REGION_FLAG_RW |
                         VFU_REGION_FLAG_MEM | flags, NULL, 0, fd, 0) < 0) {
        err(EXIT_FAILURE, "Setting up BAR%d", index);
    }
    return fd;
}

int main(int argc, char **argv)
{
    bool gb202 = argc == 3 && strcmp(argv[1], "--gb202") == 0;
    if (!gb202 && argc != 5) {
        fprintf(stderr, "Usage: %s SOCKET VENDOR_ID DEVICE_ID CLASS_CODE\n"
                        "       %s --gb202 SOCKET\n", argv[0], argv[0]);
        return EXIT_FAILURE;
    }

    const char *socket = gb202 ? argv[2] : argv[1];
    uint16_t vendor = gb202 ? 0x10de : parse_hex(argv[2], UINT16_MAX - 1);
    uint16_t device = gb202 ? 0x2b85 : parse_hex(argv[3], UINT16_MAX);
    uint32_t class_code = gb202 ? 0x030000 : parse_hex(argv[4], 0xffffff);
    if (vendor == 0) {
        errx(EXIT_FAILURE, "Vendor ID must be nonzero");
    }

    // Keep the device endpoint accessible to the process owner only.
    umask(0077);
    struct stat existing;
    if (lstat(socket, &existing) == 0) {
        errx(EXIT_FAILURE, "Socket path already exists: %s", argv[1]);
    }
    if (errno != ENOENT) {
        err(EXIT_FAILURE, "Checking %s", argv[1]);
    }

    struct card card = {0};
    vfu_ctx_t *ctx = vfu_create_ctx(VFU_TRANS_SOCK, socket, 0, &card, VFU_DEV_TYPE_PCI);
    if (ctx == NULL) {
        err(EXIT_FAILURE, "Creating vfio-user endpoint");
    }
    if (vfu_pci_init(ctx, VFU_PCI_TYPE_CONVENTIONAL, PCI_HEADER_TYPE_NORMAL, 0) < 0) {
        err(EXIT_FAILURE, "Initializing PCI config space");
    }
    vfu_pci_set_id(ctx, vendor, device, vendor, device);
    vfu_pci_set_class(ctx, class_code >> 16, class_code >> 8, class_code);
    int bar0 = -1;
    if (gb202) {
        if (vfu_setup_region(ctx, VFU_PCI_DEV_BAR0_REGION_IDX, GB202_BAR0_SIZE,
                             access_gb202_registers, VFU_REGION_FLAG_RW | VFU_REGION_FLAG_MEM,
                             NULL, 0, -1, 0) < 0) {
            err(EXIT_FAILURE, "Setting up the GB202 register window");
        }
        int flags = VFU_REGION_FLAG_64_BITS | VFU_REGION_FLAG_PREFETCH;
        card.bar1 = create_bar(ctx, VFU_PCI_DEV_BAR1_REGION_IDX, GB202_BAR1_SIZE, flags);
        card.bar3 = create_bar(ctx, VFU_PCI_DEV_BAR3_REGION_IDX, GB202_BAR3_SIZE, flags);
    } else {
        bar0 = create_bar(ctx, VFU_PCI_DEV_BAR0_REGION_IDX, TEST_BAR_SIZE, 0);
        card.test_bar = mmap(NULL, TEST_BAR_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, bar0, 0);
        if (card.test_bar == MAP_FAILED) {
            err(EXIT_FAILURE, "Mapping BAR0");
        }
    }
    if (reset_card(ctx, VFU_RESET_DEVICE) < 0) {
        err(EXIT_FAILURE, "Resetting the device");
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
    if (gb202) {
        close(card.bar3);
        close(card.bar1);
    } else {
        munmap(card.test_bar, TEST_BAR_SIZE);
        close(bar0);
    }
    return EXIT_SUCCESS;
}
