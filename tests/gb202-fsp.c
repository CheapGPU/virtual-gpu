/* SPDX-License-Identifier: MIT */
#undef NDEBUG
#include <assert.h>

#include "gb202-fsp.h"

enum {
    EMEMC = 0x8f2ac0,
    EMEMD = 0x8f2ac4,
    QUEUE_HEAD = 0x8f2c00,
    QUEUE_TAIL = 0x8f2c04,
    MSGQ_HEAD = 0x8f2c80,
    MSGQ_TAIL = 0x8f2c84,
};

static uint32_t read_register(struct gb202_fsp *fsp, uint32_t offset)
{
    uint32_t value = 0;
    assert(gb202_fsp_access(fsp, offset, &value, false));
    return value;
}

static void write_register(struct gb202_fsp *fsp, uint32_t offset, uint32_t value)
{
    assert(gb202_fsp_access(fsp, offset, &value, true));
}

static void send_command(struct gb202_fsp *fsp, uint32_t header, uint32_t command)
{
    write_register(fsp, EMEMC, 0x1000000);
    write_register(fsp, EMEMD, header);
    write_register(fsp, EMEMD, 0x0010de7e | (command << 24));
    write_register(fsp, EMEMD, 0);
    assert(read_register(fsp, EMEMC) == 0x100000c);
    write_register(fsp, QUEUE_TAIL, 8);
    write_register(fsp, QUEUE_HEAD, 0);
}

static void check_response(struct gb202_fsp *fsp, uint32_t command, uint32_t status)
{
    assert(read_register(fsp, QUEUE_HEAD) == read_register(fsp, QUEUE_TAIL));
    assert(read_register(fsp, MSGQ_HEAD) == 0);
    assert(read_register(fsp, MSGQ_TAIL) == 16);
    write_register(fsp, EMEMC, 0x2000000);
    assert(read_register(fsp, EMEMD) == 0xe2000000);
    assert(read_register(fsp, EMEMD) == 0x1510de7e);
    assert(read_register(fsp, EMEMD) == 0);
    assert(read_register(fsp, EMEMD) == command);
    assert(read_register(fsp, EMEMD) == status);
    assert(read_register(fsp, EMEMC) == 0x2000014);
    write_register(fsp, MSGQ_TAIL, 0);
}

int main(void)
{
    struct gb202_fsp fsp;
    gb202_fsp_reset(&fsp);
    assert(read_register(&fsp, 0xad00bc) == 0xff);
    write_register(&fsp, 0xad00bc, 0);
    assert(read_register(&fsp, 0xad00bc) == 0xff);
    send_command(&fsp, 0xe2000000, 0x16); // CAPS_QUERY.
    check_response(&fsp, 0x16, 0xa0);
    send_command(&fsp, 0xe2000000, 0x14); // Without an FMC backend.
    check_response(&fsp, 0x14, 0x9e);

    gb202_fsp_reset(&fsp);
    send_command(&fsp, 0x80000000, 0x16); // Missing the end-of-message marker.
    assert(read_register(&fsp, MSGQ_HEAD) == read_register(&fsp, MSGQ_TAIL));
    gb202_fsp_reset(&fsp);
    write_register(&fsp, EMEMC, 0x1000400);
    write_register(&fsp, EMEMD, 0xabcdef);
    assert(read_register(&fsp, EMEMD) == 0);
    write_register(&fsp, EMEMC, 0);
    assert(read_register(&fsp, EMEMD) == 0);
    return 0;
}
