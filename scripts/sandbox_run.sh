#!/usr/bin/env bash
# Run a command inside a bubblewrap sandbox: no network, no home directory, no host environment.
# Made for ntl-segrun, a binary built by another competitor (output of the notebook estopadilla/ntl-glm-prefix-ab),
# and for the GGUF segment files it parses: neither is trusted with this machine's credentials.
#
# What the command sees:
#   /usr (and /bin, /lib, /lib64, /sbin -> /usr/...)   read-only. Without --sysroot: this machine's /usr.
#                                                       With --sysroot DIR: DIR/usr, another system's file tree.
#                                                       ntl-segrun needs it: it was built on Kaggle and asks for
#                                                       glibc 2.38, this machine (Ubuntu 22.04) has 2.35, so it runs
#                                                       on the Ubuntu 24.04 base tree of Canonical (glibc 2.39)
#                                                       unpacked in data/ext/glm_local/rootfs-noble. Nothing of this
#                                                       machine's /usr is visible then, except what is listed below.
#   /etc/ld.so.cache, ld.so.conf, ld.so.conf.d          read-only: the library loader's index (of the same tree)
#   /etc/alternatives                                   read-only: links into /usr (awk, ...); nothing else of /etc
#   /sys/devices/system/cpu                             read-only: CPU count and topology, nothing else of /sys
#   /py/base, /py/site-packages                         read-only: the Python interpreter of .venv and its packages
#   /proc, /dev                                         new and minimal: its own processes, standard devices
#   /tmp, /run, /home                                   empty, in memory
#   / itself                                            an in-memory root made read-only: nothing can be created
#                                                       outside /tmp, /run, /home, /dev/shm and the --rw folders
#   what --ro and --rw add                              e.g. the tool, the segments, one output folder
#   with --gpu: /dev/nvidia0, nvidiactl, nvidia-uvm, nvidia-uvm-tools (the GPU cannot be used without them);
#               and with --sysroot, in /hostlib: this machine's NVIDIA driver libraries (they must be of the same
#               version as the kernel module, so they cannot come from the other tree; they ask for glibc 2.9 at
#               most), nvidia-smi, and libgomp.so.1 (not in the base tree). It is what GPU containers do.
# What it does not have:
#   - network: its own empty network namespace (no interface but a loopback that is down), so nothing can be sent;
#   - the home directory, the repo, /etc, /var, /opt, /mnt, /media, /snap, the host's /tmp and /run: not mounted;
#   - the host's environment variables: cleared, then PATH, HOME=/tmp, LANG, PYTHONPATH, LD_LIBRARY_PATH (the --ld
#     folders, then /hostlib) and what --env adds;
#   - the host's processes, IPC and terminal: own PID, IPC, UTS, cgroup and user namespaces, own session.
# What remains: with --gpu the command talks to the NVIDIA kernel driver, so a flaw in the driver is still exposed.
# scripts/sandbox_check.sh checks all of the above with a harmless shell.
#
#   scripts/sandbox_run.sh [--sysroot DIR] [--gpu] [--ro SRC DST]... [--rw SRC DST]... [--ld DIR]... [--env NAME VALUE]...
#                          -- COMMAND [ARGS...]
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
PYBIN=$(readlink -f "$REPO/.venv/bin/python"); PYBASE=$(dirname "$(dirname "$PYBIN")")
SITE=$(ls -d "$REPO"/.venv/lib/python3.*/site-packages | head -1)
HOSTLIB=/usr/lib/x86_64-linux-gnu
GPU=0; SYS=""; LDP=""; EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --gpu)     GPU=1; shift ;;
    --sysroot) SYS=$(readlink -f "$2"); shift 2 ;;
    --ro)      EXTRA+=(--ro-bind "$(readlink -f "$2")" "$3"); shift 3 ;;
    --rw)      EXTRA+=(--bind "$(readlink -f "$2")" "$3"); shift 3 ;;
    --ld)      LDP="$LDP$2:"; shift 2 ;;
    --env)     EXTRA+=(--setenv "$2" "$3"); shift 3 ;;
    --)        shift; break ;;
    *)         echo "sandbox_run.sh: unknown option $1" >&2; exit 2 ;;
  esac
done
[ $# -gt 0 ] || { echo "sandbox_run.sh: no command" >&2; exit 2; }
if [ -n "$SYS" ]; then
  [ -x "$SYS/usr/bin/bash" ] && [ -e "$SYS/usr/lib/x86_64-linux-gnu/libc.so.6" ] || { echo "sandbox_run.sh: $SYS is not a system tree" >&2; exit 2; }
  USR=$SYS/usr; ETC=$SYS/etc
else
  USR=/usr; ETC=/etc
fi
BASE=(--ro-bind "$USR" /usr --symlink usr/bin /bin --symlink usr/sbin /sbin --symlink usr/lib /lib --symlink usr/lib64 /lib64)
for f in ld.so.cache ld.so.conf ld.so.conf.d alternatives; do [ -e "$ETC/$f" ] && BASE+=(--ro-bind "$ETC/$f" "/etc/$f"); done
DEV=(); PATHS=/py/base/bin:/usr/bin
if [ "$GPU" = 1 ]; then
  for d in /dev/nvidia0 /dev/nvidiactl /dev/nvidia-uvm /dev/nvidia-uvm-tools; do
    [ -e "$d" ] || { echo "sandbox_run.sh: missing $d" >&2; exit 2; }
    DEV+=(--dev-bind "$d" "$d")
  done
  if [ -n "$SYS" ]; then
    VER=$(sed -n 's/.*Kernel Module  *\([0-9.]*\).*/\1/p' /proc/driver/nvidia/version | head -1)
    [ -f "$HOSTLIB/libcuda.so.$VER" ] || { echo "sandbox_run.sh: no $HOSTLIB/libcuda.so.$VER for the kernel module $VER" >&2; exit 2; }
    for n in libcuda libnvidia-ml libnvidia-ptxjitcompiler libnvidia-nvvm libnvidia-gpucomp libnvidia-cfg libnvidia-allocator; do
      f=$HOSTLIB/$n.so.$VER; [ -f "$f" ] || continue
      so=$(readelf -d "$f" | sed -n 's/.*SONAME.*\[\(.*\)\]/\1/p')
      DEV+=(--ro-bind "$f" "/hostlib/$n.so.$VER"); [ -n "$so" ] && [ "$so" != "$n.so.$VER" ] && DEV+=(--symlink "$n.so.$VER" "/hostlib/$so")
    done
    DEV+=(--ro-bind /usr/bin/nvidia-smi /hostlib/bin/nvidia-smi); PATHS=$PATHS:/hostlib/bin
    [ -e "$USR/lib/x86_64-linux-gnu/libgomp.so.1" ] || DEV+=(--ro-bind "$(readlink -f $HOSTLIB/libgomp.so.1)" /hostlib/libgomp.so.1)
    LDP="$LDP/hostlib:"
  fi
fi
[ -n "$LDP" ] && EXTRA+=(--setenv LD_LIBRARY_PATH "${LDP%:}")
exec bwrap --unshare-all --die-with-parent --new-session --hostname sandbox \
  --clearenv --setenv PATH "$PATHS" --setenv HOME /tmp --setenv LANG C.UTF-8 \
  --setenv PYTHONPATH /py/site-packages --setenv PYTHONDONTWRITEBYTECODE 1 \
  "${BASE[@]}" \
  --ro-bind /sys/devices/system/cpu /sys/devices/system/cpu \
  --proc /proc --dev /dev "${DEV[@]}" \
  --tmpfs /tmp --tmpfs /run --tmpfs /home \
  --ro-bind "$PYBASE" /py/base --ro-bind "$SITE" /py/site-packages \
  "${EXTRA[@]}" --remount-ro / --chdir /tmp -- "$@"
