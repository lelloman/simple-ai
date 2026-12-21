#!/usr/bin/env bash
# Prepare one Strix Halo for the two-machine DeepSeek V4.1 Flash runner.
#   sudo ./setup-host.sh          run on halo2 first, then halo1; reboot afterwards
# Builds the USB4 RDMA driver for the new kernel BEFORE changing boot settings.
# Does not reboot, load modules, touch firmware (no USB4 H2H) or any simple-ai config.
set -euo pipefail

DRIVER_REPO=https://github.com/gufo-org/donnerkeule.git
DRIVER_COMMIT=bc3fee1dad2a383a54b16dc75a786392f2c69dfe
SRC=/usr/local/src/donnerkeule

die() { echo "ERROR: $*" >&2; exit 1; }
step() { echo; echo "== $*"; }
[ "$(id -u)" = 0 ] || die "run with sudo"

case $(hostname -s) in
  halo1) LINK_IP=192.168.240.1; PEER_LAN=192.168.1.103 ;;
  halo2) LINK_IP=192.168.240.2; PEER_LAN=192.168.1.102 ;;
  *) die "expected halo1 or halo2, this is $(hostname -s)" ;;
esac

OWNER=${SUDO_USER:-lelloman}
if compgen -G "$(getent passwd "$OWNER" | cut -d: -f6)/gufo-models/deepseek41-q2/UD-Q2_K_XL/*.part" >/dev/null; then
  die "the model download is still running here; the reboot would interrupt it"
fi

step "Packages and kernel"
dnf install -y --refresh dkms gcc make git patch xz curl kmod mokutil openssl rdma-core libibverbs-utils perftest
dnf upgrade -y kernel kernel-core kernel-modules kernel-modules-core
KVER=$(rpm -q --qf '%{BUILDTIME} %{VERSION}-%{RELEASE}.%{ARCH}\n' kernel-core | sort -n | tail -1 | cut -d' ' -f2)
case $KVER in 7.2.*|7.3.*) ;; *) die "kernel $KVER is outside 7.2/7.3, which the driver supports" ;; esac
dnf install -y "kernel-devel-$KVER"
echo "target kernel: $KVER"

step "USB4 driver $DRIVER_COMMIT"
[ -d "$SRC/.git" ] || git clone "$DRIVER_REPO" "$SRC"
git -C "$SRC" fetch -q origin
git -C "$SRC" checkout -q --detach "$DRIVER_COMMIT"
[ -z "$(git -C "$SRC" status --porcelain --untracked-files=no)" ] || die "$SRC has local changes"
# Both DKMS builds happen here; a failure stops the script before boot settings change.
"$SRC/tools/install-strix-halo.sh" --kver "$KVER" --no-h2h
modinfo -k "$KVER" -n thunderbolt_ibverbs thunderbolt

step "Driver configuration"
cat > /etc/modprobe.d/thunderbolt-ibverbs.conf <<'EOF'
# thunderbolt_net takes the DMA rings the RDMA driver needs
blacklist thunderbolt_net
options thunderbolt_ibverbs roce_netdev=tbv0
EOF
echo thunderbolt_ibverbs > /etc/modules-load.d/thunderbolt-ibverbs.conf
if nmcli -g NAME connection show | grep -qx tbv0; then
  nmcli connection modify tbv0 ipv4.method manual ipv4.addresses "$LINK_IP/24" ipv6.method disabled
else
  nmcli connection add type dummy ifname tbv0 con-name tbv0 \
    ipv4.method manual ipv4.addresses "$LINK_IP/24" ipv6.method disabled
fi
# rdma-core must not rename usb4_rdma*: the userspace provider matches by name
RULE=60-rdma-persistent-naming.rules
if [ -f "/usr/lib/udev/rules.d/$RULE" ]; then
  sed 's/^\([^#].*\)\(PROGRAM="rdma_rename\)/KERNEL!="usb4_rdma*", \1\2/' \
    "/usr/lib/udev/rules.d/$RULE" > "/etc/udev/rules.d/$RULE"
  if grep -v '^#' "/etc/udev/rules.d/$RULE" | grep rdma_rename | grep -qv 'KERNEL!="usb4_rdma\*"'; then
    die "could not exclude usb4_rdma* in /etc/udev/rules.d/$RULE"
  fi
fi

step "Locked memory"
mkdir -p /etc/systemd/system/user@.service.d
printf '[Service]\nLimitMEMLOCK=infinity\n' > /etc/systemd/system/user@.service.d/90-memlock.conf
printf '%s - memlock unlimited\n' "$OWNER" > /etc/security/limits.d/90-gufo-memlock.conf
systemctl daemon-reload

step "Firewall: pairing ports, from the other Halo only"
if systemctl is-active -q firewalld; then
  R="rule family=ipv4 source address=$PEER_LAN/32 port port=29600-29602 protocol=tcp accept"
  Z=$(firewall-cmd --get-zone-of-interface=eno1)
  firewall-cmd --permanent --zone="$Z" --add-rich-rule="$R"
  firewall-cmd --zone="$Z" --add-rich-rule="$R"
fi

step "GPU memory limit and boot parameters (kernel $KVER only)"
# Everything except 4 GiB. Older kernels keep their current arguments as a fallback.
GTT=$(( $(awk '/^MemTotal:/ {print $2}' /proc/meminfo) / 1024 - 4096 ))
grubby --update-kernel="/boot/vmlinuz-$KVER" --remove-args="amdgpu.gttsize ttm.pages_limit" \
  --args="amd_iommu=off amdgpu.gttsize=$GTT ttm.pages_limit=$(( GTT * 256 ))"
dracut -f --kver "$KVER"
grubby --set-default="/boot/vmlinuz-$KVER"
grubby --info="/boot/vmlinuz-$KVER" | grep -E '^(kernel|args)'

if mokutil --sb-state 2>/dev/null | grep -q enabled; then
  step "Secure Boot: enroll the DKMS signing key"
  [ -f /var/lib/dkms/mok.pub ] || die "/var/lib/dkms/mok.pub is missing"
  if mokutil --test-key /var/lib/dkms/mok.pub 2>&1 | grep -q 'already enrolled'; then
    echo "already enrolled"
  else
    echo "Choose a one-time password. At the next boot, on this machine's screen:"
    echo "Enroll MOK -> Continue -> Yes -> that password -> Reboot."
    mokutil --import /var/lib/dkms/mok.pub
  fi
fi

step "Done. Nothing is active until you reboot."
