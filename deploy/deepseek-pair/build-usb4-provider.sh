#!/usr/bin/env bash
# Builds the USB4 RDMA libibverbs provider for Gufo's container, whose
# rdma-core (65.0) doesn't include it. Runs in a throwaway Fedora 43
# container: glibc 2.42, no newer than the image's. Needs donnerkeule's
# patches, which setup-host.sh leaves in /usr/local/src/donnerkeule.
# Output: ~/gufo-usb4/rdma-core/build/lib/libusb4_rdma-rdmav65.so
set -euo pipefail
OUT=${GUFO_USB4:-$HOME/gufo-usb4}
mkdir -p "$OUT"
cp /usr/local/src/donnerkeule/packaging/rdma-core-patches/000*.patch "$OUT/"
podman run --rm -v "$OUT:/w:Z" registry.fedoraproject.org/fedora:43 bash -euc '
dnf -y -q install git gcc cmake ninja-build pkgconf-pkg-config libnl3-devel systemd-devel python3 >/dev/null
cd /w; rm -rf rdma-core
git clone -q --depth 1 -b v65.0 https://github.com/linux-rdma/rdma-core.git
cd rdma-core; for p in /w/000*.patch; do git apply "$p"; done
mkdir build; cd build; cmake -GNinja -DNO_MAN_PAGES=1 -DIN_PLACE=1 .. >/dev/null; ninja >/dev/null'
ls -l "$OUT/rdma-core/build/lib/libusb4_rdma-rdmav65.so"
