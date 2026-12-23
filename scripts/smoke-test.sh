#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."

if [ ! -r /dev/kvm ] || [ ! -w /dev/kvm ]; then
    stat -c '/dev/kvm permissions: %A %U:%G' /dev/kvm >&2
    printf '%s\n' 'The test user needs read and write access to /dev/kvm.' >&2
    exit 1
fi

# Pin the guest kernel and image used by the driver and VFIO tests.
release=20261206
sha=11e6cdb594cad62338f60439bca0d9d2814909597afda0bde36995239d6e0691
image=".work/ubuntu-26.04-minimal-$release-amd64.img"
mkdir -p .work
if [ ! -f "$image" ]; then
    download=$(mktemp .work/cloud-image.XXXXXX)
    trap 'rm -f "$download"' EXIT
    curl -fsSL --retry 3 -o "$download" \
        "https://cloud-images.ubuntu.com/minimal/releases/resolute/release-$release/ubuntu-26.04-minimal-cloudimg-amd64.img"
    printf '%s  %s\n' "$sha" "$download" | sha256sum --check --status
    mv "$download" "$image"
fi
printf '%s  %s\n' "$sha" "$image" | sha256sum --check

if [[ ${GITHUB_ACTIONS:-} != true ]]; then
    exec python3 tests/run-libvirt.py "$image" "$@"
fi

redactor="${VIRTUAL_GPU_DIAGNOSTIC_REDACTOR:-}"
if [[ ! -x "$redactor" ]]; then
    printf '%s\n' 'Set up the shared diagnostic redactor before running VM acceptance.' >&2
    exit 1
fi

# Treat the guest console as text, including any GitHub workflow command syntax.
command_token=$(cat /proc/sys/kernel/random/uuid)
printf '::stop-commands::%s\n' "$command_token"
set +e
python3 tests/run-libvirt.py "$image" "$@" 2>&1 | "$redactor" --text -
statuses=("${PIPESTATUS[@]}")
printf '\n::%s::\n' "$command_token"
if (( statuses[1] != 0 )); then
    printf '%s\n' 'VM acceptance diagnostic redaction failed.' >&2
    exit 1
fi
# Only the controller can request a fresh runner. A setup command returning
# the same exit code, or a failed redaction, must fail the job.
if (( statuses[0] == 75 )) && [[ -n ${VIRTUAL_GPU_FIRST_PCI_SECONDS:-} && -n ${GITHUB_OUTPUT:-} ]]; then
    echo 'result=first-pci-timeout' >> "$GITHUB_OUTPUT" || exit 1
fi
exit "${statuses[0]}"
