#!/bin/bash
# The browsers that check the pages of a comparison (serve/compare/check.py), each started for one check inside the python sandbox (install.sh) and ended after it.
#   tools/sandbox/browser.sh [FOLDER]        install or renew them in FOLDER, else /opt/basalt-browser. Run as root.
# - chrome-headless-shell, from Google's Chrome for Testing: the one that is used. It is Google's build under Google's terms for Chrome (ABOUT), made of Chromium (BSD-3-Clause) and the parts named in
#   LICENSE.headless_shell; both files stay beside it. It is loaded from Google by whoever runs this and not passed on. It needs the libraries named in its deb.deps and /etc/fonts; what is missing is said at the end and not installed.
# - Lightpanda: the fallback while there is no shell. AGPL-3.0. With another version, make serve/compare/gaps.json anew (serve/compare/gaps.py).
# Both are software of their own, used unchanged; they are not part of this repository.
set -euo pipefail
SHELL_VERSION=159.0.8154.112
SHELL_SHA256=698e182d4e1144476a76e1453057a7cd8b4a5532270ff8813942df620b02a802
LIGHT_VERSION=1.0.11
LIGHT_SHA256=8734662871929c56651670a4ce382d5a08e8aa701db5cff333fff8296a1ec120
FOLDER=${1:-/opt/basalt-browser}
[ "$(id -u)" = 0 ] || { echo "run as root" >&2; exit 1; }
command -v unzip >/dev/null || { echo "unzip is missing" >&2; exit 1; }
install -d -o root -g root -m 0755 "$FOLDER"
T=$(mktemp -d -p "$FOLDER"); trap 'rm -rf "$T"' EXIT        # in FOLDER: what is ready is put in its place by one rename

get() {        # URL SHA256 FILE
    curl -fsSL --retry 3 --max-time 300 -o "$3" "$1"
    echo "$2  $3" | sha256sum -c --quiet -
}

get "https://github.com/lightpanda-io/browser/releases/download/$LIGHT_VERSION/lightpanda-x86_64-linux" "$LIGHT_SHA256" "$T/lightpanda"
chown root:root "$T/lightpanda"; chmod 0755 "$T/lightpanda"
mv -f "$T/lightpanda" "$FOLDER/lightpanda"

HOME_OF="$FOLDER/chrome-headless-shell-$SHELL_VERSION"
if [ ! -x "$HOME_OF/chrome-headless-shell" ]; then
    get "https://storage.googleapis.com/chrome-for-testing-public/$SHELL_VERSION/linux64/chrome-headless-shell-linux64.zip" "$SHELL_SHA256" "$T/shell.zip"
    unzip -q "$T/shell.zip" -d "$T"
    chown -R root:root "$T/chrome-headless-shell-linux64"; chmod -R u=rwX,go=rX "$T/chrome-headless-shell-linux64"
    mv -T "$T/chrome-headless-shell-linux64" "$HOME_OF"
fi
ln -sfn "chrome-headless-shell-$SHELL_VERSION" "$T/now"
mv -fT "$T/now" "$FOLDER/chrome-headless-shell"
if ldd "$HOME_OF/chrome-headless-shell" | grep "not found"; then echo "libraries are missing: see $HOME_OF/deb.deps" >&2; exit 1; fi
echo "INSTALL OK: $FOLDER: lightpanda $LIGHT_VERSION, chrome-headless-shell $SHELL_VERSION"
