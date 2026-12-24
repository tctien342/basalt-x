#!/bin/bash
# The programs that system tools find besides the machine's own: node, npm, npx, bun, bunx, uv, uvx, python with the usual packages, fetch.
#   serve/tools_kit.sh        install or renew them in /opt/basalt-tools, after serve/tools_user.sh
# Owned by root, so that a tool uses them and cannot change them; what npx, uvx and bunx load lands in the user's home. Archives are checked against the makers' checksums.
set -euo pipefail
NAME=basalt-tools; KIT=/opt/basalt-tools
[ "$(id -u)" = 0 ] || { echo "run as root" >&2; exit 1; }
getent passwd "$NAME" >/dev/null || { echo "run serve/tools_user.sh first" >&2; exit 1; }
HOME_DIR=$(getent passwd "$NAME" | cut -d: -f6)
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT; cd "$T"
get() { curl -fsSL --retry 3 --max-time 170 -o "$2" "$1"; }
as() { setpriv --reuid="$NAME" --regid="$NAME" --clear-groups --no-new-privs env -i HOME="$HOME_DIR" LANG=C.UTF-8 PATH="$KIT/bin:/usr/bin:/bin" "$@"; }
node() { local v; v=$(curl -fsSL https://nodejs.org/dist/index.json | jq -r '[.[] | select(.lts)][0].version'); mkdir n; cd n
    get "https://nodejs.org/dist/$v/node-$v-linux-x64.tar.xz" "node-$v-linux-x64.tar.xz"; get "https://nodejs.org/dist/$v/SHASUMS256.txt" sums; grep " node-$v-linux-x64.tar.xz$" sums | sha256sum -c --quiet -
    mkdir x; tar -xJf node-*.tar.xz -C x --strip-components=1 --no-same-owner; }
bun() { mkdir b; cd b; get https://github.com/oven-sh/bun/releases/latest/download/bun-linux-x64.zip bun-linux-x64.zip; get https://github.com/oven-sh/bun/releases/latest/download/SHASUMS256.txt sums
    grep " bun-linux-x64.zip$" sums | sha256sum -c --quiet -; unzip -q bun-linux-x64.zip; }
uv() { mkdir u; cd u; local f=uv-x86_64-unknown-linux-gnu.tar.gz; get "https://github.com/astral-sh/uv/releases/latest/download/$f" "$f"; get "https://github.com/astral-sh/uv/releases/latest/download/$f.sha256" sums; sha256sum -c --quiet sums; tar -xzf "$f" --strip-components=1 --no-same-owner; }
(node) & a=$!; (bun) & b=$!; (uv) & c=$!; wait $a; wait $b; wait $c
install -d -m 0755 "$KIT" "$KIT/bin"; rm -rf "$KIT/node" "$KIT/py"; mv n/x "$KIT/node"; chown -R root:root "$KIT/node"
install -m 0755 b/bun-linux-x64/bun u/uv u/uvx "$KIT/bin/"; ln -sfn bun "$KIT/bin/bunx"
for x in node npm npx; do ln -sfn "../node/bin/$x" "$KIT/bin/$x"; done
cd "$HOME_DIR"
install -d -o "$NAME" -g "$NAME" "$KIT/py"     # packages are installed as the user, then belong to root
as uv venv -q --python /usr/bin/python3 --allow-existing "$KIT/py"; as uv pip install -q --python "$KIT/py/bin/python" --link-mode copy requests httpx beautifulsoup4 lxml trafilatura pyyaml pysocks
chown -R root:root "$KIT/py"; rm -f "$KIT/bin/python"
printf '#!/bin/sh\nexec %s/py/bin/python "$@"\n' "$KIT" > "$KIT/bin/python"; chmod 0755 "$KIT/bin/python"     # a link would hide the packages
cat > "$KIT/bin/fetch" <<'P'
#!/opt/basalt-tools/py/bin/python -Wignore
"""fetch URL [--raw]: the text of a web page as Markdown; --raw, or what is not HTML: as it came."""
import sys
import httpx
import trafilatura
args = [a for a in sys.argv[1:] if a != "--raw"]
if len(args) != 1:
    sys.exit(__doc__)
got = httpx.get(args[0], follow_redirects=True, timeout=20, headers={"User-Agent": "Mozilla/5.0 (compatible; fetch)"})
html = "html" in got.headers.get("content-type", "") and "--raw" not in sys.argv
print((trafilatura.extract(got.text, output_format="markdown", include_links=True, include_tables=True) if html else None) or got.text)
sys.exit(0 if got.is_success else f"HTTP {got.status_code}")
P
chmod 0755 "$KIT/bin/fetch"
for x in node npm npx bun bunx uv uvx python; do printf '%-7s %s\n' "$x" "$(as "$x" --version 2>&1 | head -1)"; done
