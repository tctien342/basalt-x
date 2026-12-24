#!/bin/bash
# The user `basalt-tools` that the server's own "system" tools run as (serve/tool_runner.py): no login, no password, no groups, a home of its own.
#   serve/tools_user.sh          make it, or put it right; then check
#   serve/tools_user.sh check    change nothing: what is there, and which files that may hold secrets this user could read (names only)
# Run as root. It gives no rights: a command that needs more is allowed by root alone, by hand, with `visudo -f /etc/sudoers.d/basalt-tools`.
set -uo pipefail
NAME=basalt-tools
HOME_DIR=/var/lib/basalt-tools
SUDOERS=/etc/sudoers.d/$NAME
[ "$(id -u)" = 0 ] || { echo "run as root" >&2; exit 1; }
case "${1:-}" in "" | check) ;; *) echo "usage: $0 [check]" >&2; exit 2 ;; esac
bad=0
say() { printf '%-5s %s\n' "$1" "$2"; [ "$1" = BAD ] && bad=1; return 0; }

if [ "${1:-}" != check ]; then
    getent group "$NAME" >/dev/null || groupadd --system "$NAME" || exit 1
    getent passwd "$NAME" >/dev/null || useradd --system --gid "$NAME" --no-create-home --home-dir "$HOME_DIR" --shell /usr/sbin/nologin "$NAME" || exit 1
    usermod --gid "$NAME" --groups "" --home "$HOME_DIR" --shell /usr/sbin/nologin --lock "$NAME" || exit 1
    install -d -o "$NAME" -g "$NAME" -m 0700 "$HOME_DIR" || exit 1
fi

for tool in /usr/bin/python3 systemd-run systemctl setpriv; do
    command -v "$tool" >/dev/null && say ok "$tool" || say BAD "$tool is missing"
done
if getent passwd "$NAME" >/dev/null; then
    who=$NAME
    [ "$(getent passwd "$NAME" | cut -d: -f6,7)" = "$HOME_DIR:/usr/sbin/nologin" ] && say ok "$NAME has no login, home $HOME_DIR" || say BAD "$NAME: another home or shell"
    [ "$(id -Gn "$NAME")" = "$NAME" ] && say ok "in no other group" || say BAD "in more groups: $(id -Gn "$NAME")"
    [ "$(stat -c '%U %a' "$HOME_DIR" 2>/dev/null)" = "$NAME 700" ] && say ok "the home is its own" || say BAD "$HOME_DIR is not its own with mode 700"
    case "$(passwd -S "$NAME" | cut -d' ' -f2)" in L*) say ok "no password" ;; *) say BAD "the password is not locked" ;; esac
else
    who=nobody                  # the files below are then those that any user without groups can read
    say BAD "the user $NAME is missing"
fi
[ -e "$SUDOERS" ] && say note "$SUDOERS exists: its commands run with more rights" || say ok "no sudoers file: no command has more rights"

# ---- secrets this user could read ----
as() { setpriv --reuid="$who" --regid="$(id -g "$who")" --clear-groups --no-new-privs -- "$@"; }
skip='fuse.lxcfs|proc|sysfs|dev(tmpfs|pts)|cgroup2?|mqueue|debugfs|tracefs|securityfs|pstore|bpf|configfs|fusectl|hugetlbfs|autofs|nsfs|rpc_pipefs|binfmt_misc|efivarfs|squashfs'
names=()
for n in '*token*' '*secret*' '*webhook*' '*credential*' '*password*' '*passwd*' '*api?key*' '*.key' '*.pem' '*.p12' '*.pfx' 'id_rsa*' 'id_ed25519*' 'id_ecdsa*' '.env' '*.env' '.netrc' '.npmrc' \
         '.pgpass' '.git-credentials' '.*_history' '*.helper.json' '*.settings.json' '*.warm.json' '*.tools.sqlite' '*chats*.sqlite*' '*notes*.sqlite*' '*notes*.db*' 'jobs.sqlite*' 'basalt*.json' 'strata*.json'; do
    names+=(-o -iname "$n")
done
noise=()                        # names that only sound like it: tokenizers, sources, documents
for n in '*tokeni[sz]*' '*_tokens*.json' '*.md' '*.py' '*.pyc' '*.c' '*.cpp' '*.h' '*.hpp' '*.o' '*.js' '*.ts' '*.html' '*.css' '*.txt' '*.model'; do noise+=(! -iname "$n"); done
prune=(-path /var/lib/dpkg -o -path /var/lib/pam -o -path /etc/pam.d -o -path /etc/apparmor.d -o -path '/etc/passwd*' -o -path /usr -o -path /etc/ssl/certs -o -path /boot -o -name site-packages -o -name dist-packages -o -name node_modules -o -name __pycache__ -o -name .git)
word='(api[_-]?key|token|secret|passw(or)?d|bearer|webhook)["'"'"']?[[:space:]]*[=:][[:space:]]*["'"'"']?[A-Za-z0-9_./+-]{16,}|hf_[A-Za-z0-9]{30,}|-----BEGIN [A-Z ]*PRIVATE KEY'
found=$(mktemp); trap 'rm -f "$found"' EXIT
while read -r at kind; do
    [[ $kind =~ ^($skip)$ ]] && continue
    as timeout 120 find "$at" -xdev \( "${prune[@]}" \) -prune -o -type f -readable "${noise[@]}" \( "${names[@]:1}" \) -print 2>/dev/null >>"$found"
    [ $? = 124 ] && say note "$at: stopped after 120 s, the list may lack files"
    as timeout 120 find "$at" -xdev \( "${prune[@]}" \) -prune -o -type f -readable -size -1024k \( -name '*.json' -o -name '*.toml' -o -name '*.y*ml' -o -name '*.conf' -o -name '*.cfg' \
        -o -name '*.ini' -o -name '*.sh' -o -name '*.service' -o -name 'environment' \) -print0 2>/dev/null | as timeout 120 xargs -0 -r grep -lEi -e "$word" 2>/dev/null >>"$found"
done < <(findmnt -rno TARGET,FSTYPE | sort -u)
if [ -s "$found" ]; then
    echo "files that may hold secrets and that $who can read (by name or content; look at each):"
    sort -u "$found" | sed 's/^/    /'
else
    say ok "no file with a secret found that $who can read"
fi
# every user sees every command line
for p in /proc/[0-9]*; do
    tr '\0' '\n' <"$p/cmdline" 2>/dev/null | grep -qEi -e '^--?[a-z-]*(key|token|secret|password)(=.|$)' && say note "process ${p#/proc/} ($(cat "$p/comm" 2>/dev/null)): an option named like a key stands on its command line"
done
exit $bad
