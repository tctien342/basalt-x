#!/bin/bash
# The browser that checks the pages of a comparison (serve/compare/check.py): Lightpanda, one program, started for a check inside the python sandbox (install.sh) and ended after it.
#   tools/sandbox/browser.sh [FOLDER]        install or renew it in FOLDER, else /opt/basalt-browser. Run as root.
# It is AGPL-3.0 software of its own, used unchanged; it is not part of this repository. With another version, make serve/compare/gaps.json anew (serve/compare/gaps.py).
set -euo pipefail
VERSION=1.0.11
SHA256=8734662871929c56651670a4ce382d5a08e8aa701db5cff333fff8296a1ec120
FOLDER=${1:-/opt/basalt-browser}
[ "$(id -u)" = 0 ] || { echo "run as root" >&2; exit 1; }
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
curl -fsSL --retry 3 --max-time 170 -o "$T/lightpanda" "https://github.com/lightpanda-io/browser/releases/download/$VERSION/lightpanda-x86_64-linux"
echo "$SHA256  $T/lightpanda" | sha256sum -c --quiet -
install -d -o root -g root -m 0755 "$FOLDER"
install -o root -g root -m 0755 "$T/lightpanda" "$FOLDER/lightpanda"
echo "INSTALL OK: $FOLDER/lightpanda $VERSION"
