VFIO_USER_SOURCE ?= .work/libvfio-user
VFIO_USER_BUILD ?= .work/libvfio-build

.PHONY: all
all: build/vfio-test-card

build/vfio-test-card: src/card.c Makefile $(VFIO_USER_BUILD)/lib/libvfio-user.so
	mkdir -p build
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=gnu11 -Wall -Wextra -Werror \
		-I$(VFIO_USER_SOURCE)/include -o $@ $< $(LDFLAGS) \
		-L$(VFIO_USER_BUILD)/lib -Wl,-rpath,"$(abspath $(VFIO_USER_BUILD)/lib)" -lvfio-user
