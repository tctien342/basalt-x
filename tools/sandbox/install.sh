#!/bin/bash
# Install the python sandbox of the mini tools on the serving host (CT100): bubblewrap, the system user basalt-sbx
# (no shell, no home) and a root-owned venv /opt/basalt-sandbox/venv from the system python3 with the hash-pinned
# packages of requirements.txt. Idempotent; ends with a self-check. Run as root.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
VENV=/opt/basalt-sandbox/venv
[ "$(id -u)" = 0 ] || { echo "run as root" >&2; exit 1; }

dpkg -s bubblewrap >/dev/null 2>&1 || DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends bubblewrap
getent passwd basalt-sbx >/dev/null || useradd --system --no-create-home --home-dir /nonexistent \
    --shell /usr/sbin/nologin --user-group basalt-sbx

if [ ! -x "$VENV/bin/python" ]; then
    install -d -o root -g root -m 0755 /opt/basalt-sandbox
    /usr/bin/python3 -m venv "$VENV"
    PIP_DISABLE_PIP_VERSION_CHECK=1 "$VENV/bin/python" -m pip install --no-cache-dir --require-hashes --no-deps \
        --only-binary :all: -r "$here/requirements.txt"
    "$VENV/bin/python" -m pip uninstall -y -q pip    # nothing installs at run time
fi
chown -R root:root /opt/basalt-sandbox
chmod -R go-w /opt/basalt-sandbox

# self-check: versions, and one sandboxed run as basalt-sbx with no network
bwrap --version
"$VENV/bin/python" -I -c 'import numpy, sympy, mpmath; print("numpy", numpy.__version__, "sympy", sympy.__version__, "mpmath", mpmath.__version__)'
setpriv --reuid=basalt-sbx --regid=basalt-sbx --clear-groups --no-new-privs -- \
    bwrap --unshare-all --die-with-parent --new-session --cap-drop ALL --clearenv --setenv PATH /usr/bin \
    --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 --symlink usr/bin /bin \
    --ro-bind /opt/basalt-sandbox /opt/basalt-sandbox --proc /proc --dev /dev --tmpfs /tmp --chdir /tmp \
    "$VENV/bin/python" -I -c 'import os, socket; print("uid", os.getuid(), "ifaces", [n for _, n in socket.if_nameindex()])'
echo "INSTALL OK"
