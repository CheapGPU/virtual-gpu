#!/bin/sh
set -eu

install_cccl_runtimes() {
    # The pinned CCCL build links optional CUDA libraries directly. Inspect
    # the selected binaries and their packaged libraries without running them.
    build_dir="$1/$(cat "$1/cccl-build")"
    dynamic="$1/cccl-dynamic.txt"
    LC_ALL=C find "$build_dir" -type f \
        \( -path "$build_dir/bin/*" -o -name '*.exe' -o -name '*.so*' -o -name generate_ctest_json \) \
        -exec readelf --wide --dynamic {} + > "$dynamic"

    set --
    if grep -q '(NEEDED).*\[libnvrtc\.so\.13\]' "$dynamic"; then
        set -- "$@" cuda-nvrtc-13-5=13.5.79-1
    fi
    if grep -q '(NEEDED).*\[libcurand\.so\.10\]' "$dynamic"; then
        set -- "$@" libcurand-13-5=10.4.5.76-1
    fi
    rm "$dynamic"
    if [ "$#" -gt 0 ]; then
        apt-get install -qy --no-install-recommends "$@"
    fi
}

export DEBIAN_FRONTEND=noninteractive
if [ ! -f /run/cccl-suite-root ]; then
    seed=$(mktemp -d)
    mount -o ro /dev/disk/by-label/cidata "$seed"
    trap 'umount "$seed"; rmdir "$seed"' EXIT
    archive="$seed/cccl-suite.tar.gz"
    root=$(tar -xOf "$archive" cccl-root)
    # CTest and lit generate absolute paths. Recreate the build path inside
    # this disposable guest instead of rewriting the upstream test files.
    case "$root" in
        /*/.work/cccl-*) ;;
        *) printf 'Unexpected CCCL build root: %s\n' "$root" >&2; exit 2 ;;
    esac
    test "$root" = "$(realpath -m "$root")"
    mkdir -p "$root"
    tar -xf "$archive" -C "$root" --no-same-owner --no-same-permissions
    apt-get install -qy --no-install-recommends cmake build-essential llvm-21-tools python3-psutil
    read -r debuggers < "$root/cccl-debuggers"
    for debugger in $debuggers; do
        case "$debugger" in
            gdb|lldb) apt-get install -qy --no-install-recommends "$debugger" ;;
            *) printf 'Unexpected CCCL debugger: %s\n' "$debugger" >&2; exit 2 ;;
        esac
    done
    sh "$seed/install-upstream-cuda-toolchain.sh"
    install_cccl_runtimes "$root"
    printf '%s\n' "$root" > /run/cccl-suite-root
    umount "$seed"
    rmdir "$seed"
    trap - EXIT
fi
root=$(cat /run/cccl-suite-root)
build="$root/$(cat "$root/cccl-build")"
architecture=$(cat "$root/cccl-architecture")
dialect=$(cat "$root/cccl-dialect")
guest_architecture=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | tr -d '.' | sort -u)
if [ "$architecture" != "$guest_architecture" ]; then
    printf 'CCCL archive targets SM%s but the guest reports SM%s\n' "$architecture" "$guest_architecture" >&2
    exit 2
fi
export PATH="/usr/local/cuda-13.5/bin:/usr/lib/llvm-21/bin:$PATH"
# NVRTC loads its builtins at runtime. The executable's RUNPATH only
# locates its direct dependencies in the minimal guest.
export LD_LIBRARY_PATH="/usr/local/cuda-13.5/targets/x86_64-linux/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LIBCUDACXX_SITE_CONFIG="$build/libcudacxx/test/libcudacxx/lit.site.cfg"

# Released nvmath transpose takes about 900 seconds on a valid GB202 virtual
# grid. Give that CTest a longer bound. The released CUB block run-length
# test passed in 294.5 seconds on both stock GB202 virtual drivers, too close
# to the ordinary five-minute bound. Keep other tests at five minutes.
if grep -Fxq 'libcudacxx.test.cuda.containers.views.mdspan.copy.copy_nvmath_transpose' \
    "$root/ctest-tests.txt"; then
    printf '%s\n' 'set_tests_properties([=[libcudacxx.test.cuda.containers.views.mdspan.copy.copy_nvmath_transpose]=] PROPERTIES TIMEOUT 1800)' \
        >> "$build/libcudacxx/test/libcudacxx/CTestTestfile.cmake"
fi
if grep -Fxq 'cub.test.block.run_length_decode' "$root/ctest-tests.txt"; then
    printf '%s\n' 'set_tests_properties([=[cub.test.block.run_length_decode]=] PROPERTIES TIMEOUT 600)' \
        >> "$build/cub/test/CTestTestfile.cmake"
fi

run_suite() {
    # Send the configuration through the same serial path as the result markers.
    printf 'CCCL_SUITE_START %s sm=%s cxx=%s\n' "$1" "$architecture" "$dialect" > /dev/ttyS0
    ctest_status=0
    lit_status=0
    verification_status=0
    report=$(mktemp -d)
    # #499: a failing CCCL buffer case emitted over 400 MB to the serial log.
    # Keep the Catch2 summary even for successful exits with skipped cases.
    # Bound both JUnit streams and let cccl-results.py print a short diagnostic.
    ctest --test-dir "$build" --no-tests=error \
        --tests-from-file "$root/ctest-tests.txt" --timeout 300 -j 1 \
        --test-output-size-passed 1048576 --test-output-size-failed 1048576 \
        --test-output-truncation middle \
        --output-junit "$report/ctest.xml" || ctest_status=$?
    sh /root/cccl-lit.sh 120 --filter "$(cat "$root/lit-filter")" \
        -j "$VIRTUAL_GPU_CCCL_LIT_WORKERS" --output "$report/lit.json" \
        "$root/source/libcudacxx/test/libcudacxx" || lit_status=$?

    # CTest ignores names missing from --tests-from-file. Reconcile its native
    # result with the requested list before accepting the run.
    # Cloud-init's journal-forwarded stdout can still be draining when the
    # guest powers off, allowing shutdown messages to split result lines.
    # Write the bounded report to the existing serial console directly so
    # every line is sent before this script returns.
    python3 /root/cccl-results.py "$root/ctest-tests.txt" "$report/ctest.xml" "$root/lit-tests.txt" "$report/lit.json" > /dev/ttyS0 || verification_status=$?
    printf 'CCCL_SUITE_RESULT %s ctest=%s lit=%s verification=%s\n' \
        "$1" "$ctest_status" "$lit_status" "$verification_status" > /dev/ttyS0
    rm -r "$report"
    test "$ctest_status" -eq 0 && test "$lit_status" -eq 0 && test "$verification_status" -eq 0
}

if [ "$1" != fabric ]; then
    run_suite "$1"
    exit
fi

status=0
gpu_ordinals=${VIRTUAL_GPU_FABRIC_CCCL_GPUS:?Expected CCCL GPU ordinals}
if [ "$gpu_ordinals" = all ]; then
    # The fabric acceptance step has already verified the full CUDA inventory.
    unset CUDA_VISIBLE_DEVICES
    export CUDA_DEVICE_ORDER=PCI_BUS_ID
    run_suite fabric-all
    exit
fi
for gpu in $gpu_ordinals; do
    (
        export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu"
        export PYTHONPATH=/root
        pci=$(python3 -c 'import sys; from cuda_peer_cases import gpu_pci_address; print(gpu_pci_address(int(sys.argv[1])))' "$gpu") || exit
        python3 /root/cuda-compatibility-guest.py --verify-pci "$pci" || exit
        run_suite "$pci"
    ) || status=$?
done
exit "$status"
