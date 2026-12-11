VFIO_USER_SOURCE ?= .work/libvfio-user
VFIO_USER_BUILD ?= .work/libvfio-build

SOURCES := src/card.c src/pci-fixture.c src/gb202.c src/gb202-fsp.c

.PHONY: all test
all: build/vfio-gpu

test: build/test-gb202-fsp
	./build/test-gb202-fsp

build/test-gb202-fsp: tests/gb202-fsp.c src/gb202-fsp.c src/gb202-fsp.h Makefile
	mkdir -p build
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=gnu11 -Wall -Wextra -Werror \
		-Isrc -o $@ tests/gb202-fsp.c src/gb202-fsp.c $(LDFLAGS)

build/vfio-gpu: $(SOURCES) src/model.h src/gb202-fsp.h Makefile $(VFIO_USER_BUILD)/lib/libvfio-user.so
	mkdir -p build
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=gnu11 -Wall -Wextra -Werror \
		-I$(VFIO_USER_SOURCE)/include -o $@ $(SOURCES) $(LDFLAGS) \
		-L$(VFIO_USER_BUILD)/lib -Wl,-rpath,"$(abspath $(VFIO_USER_BUILD)/lib)" -lvfio-user
