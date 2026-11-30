#!/usr/bin/env bash
# Check of scripts/sandbox_run.sh with a harmless shell, before anything untrusted is run in it.
# Mounts what a GLM scoring run would mount (the tool folder, the segment folders, one output folder, the GPU
# devices) and checks from inside that: the credentials, the home directory and the repo are not there; there is no
# network; the environment is clean; only the output folder can be written; only its own processes are visible; the
# Python packages of the pipeline import; the tool file is the expected one (hashed, NOT executed); the GPU answers a
# status query (nvidia-smi: no memory allocated, nothing computed). Each line is PASS or FAIL; exit code 1 on any FAIL.
# The sandbox runs on the Ubuntu 24.04 tree (--sysroot data/ext/glm_local/rootfs-noble), as the tool needs glibc 2.38:
# checked too are the glibc in use, that this machine's NVIDIA driver libraries load in it, and that the system
# loader finds every library and version the tool asks for (the loader lists them; the tool's code does not run).
# The same paths are tested on the host first (existence only, nothing is printed of their content), to show that
# the checks can fail.
#
#   scripts/sandbox_check.sh 2>&1 | tee logs/sandbox_check.out
set -uo pipefail
cd "$(dirname "$0")/.."; REPO=$(pwd)
TOOL=data/ext/glm_local/tool; SYSROOT=data/ext/glm_local/rootfs-noble; SHA=a9e071e1529b46f2c79b11a1c0466a83e897bfd01bd0d3fc28f3a859626f25b0
[ -x $TOOL/ntl-segrun ] && [ -d $SYSROOT/usr ] || { echo "missing $TOOL/ntl-segrun (scripts/run_glm_local_scores.sh prep) or $SYSROOT"; exit 1; }
OUT=$(mktemp -d "$REPO/logs/.sandbox_check.XXXXXX")
SECRETS=("$HOME/.kaggle/kaggle.json" "$HOME/.kaggle/access_token" "$REPO/.env" "$HOME/.ssh" "$HOME/.claude" "$REPO/src" "$REPO/train.csv")

echo "== on the host (for comparison) =="
for f in "${SECRETS[@]}"; do [ -e "$f" ] && echo "  exists: $f" || echo "  absent on the host too: $f"; done
echo "  environment variables whose name looks like a secret: $(env | cut -d= -f1 | grep -c -i -E 'KAGGLE|TOKEN|SECRET|PASSWORD|API_KEY|ANTHROPIC|HF_|SSH_AUTH' || true)"
echo "  network interfaces: $(awk -F: 'NR>2 {gsub(/ /, "", $1); printf "%s ", $1}' /proc/net/dev)"
echo "  processes visible: $(ls /proc | grep -c '^[0-9]')"

PROBE='
BAD=0; pass() { echo "PASS  $1"; }; fail() { echo "FAIL  $1"; BAD=1; }
SHA=$1; shift
echo "-- files --"
for f in "$@"; do [ -e "$f" ] && fail "visible: $f" || pass "not there: $f"; done
[ -z "$(ls -A /home)" ] && pass "/home is empty" || fail "/home holds: $(ls -A /home | tr "\n" " ")"
[ -z "$(ls -A /run)" ] && pass "/run is empty (no session sockets)" || fail "/run holds: $(ls -A /run | tr "\n" " ")"
[ -z "$(ls -A /tmp)" ] && pass "/tmp is empty (not the host one)" || fail "/tmp holds: $(ls -A /tmp | tr "\n" " ")"
echo "      top level: $(ls / | tr "\n" " ")"
echo "      /etc: $(ls /etc | tr "\n" " ")"
echo "      /dev: $(ls /dev | tr "\n" " ")"
echo "-- network --"
IF=$(tail -n +3 /proc/net/dev | cut -d: -f1 | tr -d " " | tr "\n" " ")
[ "$IF" = "lo " ] && pass "only interface: lo" || fail "interfaces: $IF"
python3 - <<P && pass "TCP connection to 1.1.1.1:443 refused by the kernel, name lookup fails" || fail "network reachable"
import socket, sys
ok = True
try: socket.create_connection(("1.1.1.1", 443), timeout=3); ok = False; print("      connected!")
except OSError as e: print("      connect:", e)
try: socket.getaddrinfo("www.kaggle.com", 443); ok = False; print("      resolved!")
except OSError as e: print("      lookup:", e)
sys.exit(0 if ok else 1)
P
echo "-- environment --"
env | sort | sed "s/^/      /"
env | cut -d= -f1 | grep -q -i -E "KAGGLE|TOKEN|SECRET|PASSWORD|API_KEY|ANTHROPIC|HF_|SSH_AUTH" && fail "a secret-like variable is set" || pass "no secret-like variable"
echo "-- writing --"
for d in / /usr /usr/lib/x86_64-linux-gnu /etc /etc/alternatives /sys/devices/system/cpu /hostlib /tool /tool/lib /segs/flash /segs/glm53a /py/base /py/site-packages; do
  if touch "$d/.probe" 2>/dev/null; then fail "could write in $d"; else pass "read-only: $d"; fi
done
for d in /out /tmp; do touch $d/.probe 2>/dev/null && pass "writable: $d" || fail "cannot write in $d"; done
echo "-- processes and identity --"
N=$(ls /proc | grep -c "^[0-9]"); [ "$N" -le 6 ] && pass "$N processes visible (its own)" || fail "$N processes visible"
echo "      $(id)"
case " $(id -G) " in *" 27 "*|*" 4 "*|*" 0 "*) fail "sudo/adm/root group kept";; *) pass "no sudo, adm or root group";; esac
echo "-- what the run needs --"
python3 -c "import numpy, pandas, scipy; print(\"      numpy\", numpy.__version__, \"pandas\", pandas.__version__, \"scipy\", scipy.__version__)" && pass "python packages import" || fail "python packages"
[ "$(sha256sum /tool/ntl-segrun | cut -d" " -f1)" = "$SHA" ] && pass "ntl-segrun has the expected sha256 (hashed, not run)" || fail "ntl-segrun sha256"
for l in libcudart.so.13 libcublas.so.13 libcublasLt.so.13; do [ -s /tool/lib/$l ] && pass "$l in /tool/lib" || fail "$l missing"; done
echo "      /hostlib: $(ls /hostlib | tr "\n" " ")"
python3 - <<P && pass "glibc 2.38 or later in use, libstdc++ has GLIBCXX_3.4.32" || fail "system libraries too old for the tool"
import os, sys
v = os.confstr("CS_GNU_LIBC_VERSION"); print("      in use:", v)
ok = tuple(int(x) for x in v.split()[1].split(".")[:2]) >= (2, 38)
ok &= b"GLIBCXX_3.4.32" in open("/usr/lib/x86_64-linux-gnu/libstdc++.so.6", "rb").read()
sys.exit(0 if ok else 1)
P
for l in libcuda.so.1 libnvidia-ml.so.1 libgomp.so.1 libstdc++.so.6; do
  python3 -c "import ctypes; ctypes.CDLL(\"$l\")" 2>/dev/null && pass "$l loads" || fail "$l does not load"
done
L=$(/usr/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2 --list /tool/ntl-segrun 2>&1); RC=$?
echo "$L" | sed "s/^[[:space:]]*/      /"
[ $RC = 0 ] && ! echo "$L" | grep -q "not found" && pass "the loader finds every library and version ntl-segrun asks for (listed, not run)" || fail "the loader cannot resolve ntl-segrun"
echo "      segments: flash $(ls /segs/flash/*.gguf 2>/dev/null | wc -l), glm53 part a $(ls /segs/glm53a/*.gguf 2>/dev/null | wc -l)"
G=$(nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader 2>&1) && pass "GPU status query: $G" || fail "GPU status query: $G"
exit $BAD
'
echo; echo "== inside the sandbox =="
scripts/sandbox_run.sh --sysroot "$SYSROOT" --gpu --ro "$TOOL" /tool --ro upload/ntl-glm53-flash-iq3xxs-segs /segs/flash \
  --ro upload/ntl-glm53-iq3xxs-segs-a /segs/glm53a --rw "$OUT" /out --ld /tool/lib \
  -- bash -c "$PROBE" probe "$SHA" "${SECRETS[@]}" "$REPO" "$HOME"
RC=$?
echo; echo "== back on the host =="
echo "  files left in the output folder: $(ls -A "$OUT" | tr '\n' ' ')"; rm -rf "$OUT"
LEFT=$(ls -d "$SYSROOT/.probe" "$SYSROOT/usr/.probe" "$SYSROOT/usr/lib/x86_64-linux-gnu/.probe" "$SYSROOT/etc/.probe" /usr/lib/x86_64-linux-gnu/.probe /.probe /usr/.probe /etc/.probe /etc/alternatives/.probe /tmp/.probe "$TOOL/.probe" "$TOOL/lib/.probe" upload/ntl-glm53-flash-iq3xxs-segs/.probe upload/ntl-glm53-iq3xxs-segs-a/.probe 2>/dev/null | tr '\n' ' ')
[ -z "$LEFT" ] && echo "  no probe file anywhere else on the host" || { echo "  FAIL: probe files on the host: $LEFT"; RC=1; }
[ $RC = 0 ] && echo "RESULT: all checks passed" || echo "RESULT: at least one check FAILED (exit $RC)"
exit $RC
