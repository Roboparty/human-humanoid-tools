#!/usr/bin/env bash
# Run as root ONLY in a disposable Ubuntu amd64 container, with the .deb and its .sha256 mounted.
set -euo pipefail
: "${1:?Usage: verify.sh /artifacts/hhtools-VERSION-linux-amd64.deb}"
[[ -e /.dockerenv ]] || { echo 'Run inside a disposable Docker container' >&2; exit 2; }
# shellcheck disable=SC1091
. /etc/os-release
case "$ID:$VERSION_ID:$(dpkg --print-architecture)" in ubuntu:22.04:amd64|ubuntu:24.04:amd64|ubuntu:26.04:amd64) ;; *) exit 2;; esac
deb=$(realpath "$1"); version=$(dpkg-deb -f "$deb" Version); pkg=$(dpkg-deb -f "$deb" Package)
(cd "$(dirname "$deb")" && sha256sum -c "$(basename "$deb").sha256")
export DEBIAN_FRONTEND=noninteractive
apt-get -o Acquire::Retries=2 update -qq
apt-get -o Acquire::Retries=2 install -y --no-install-recommends "$deb" xvfb xauth dbus-x11
apt-get check
test "$(dpkg-query -W -f='${Status} ${Version}' "$pkg")" = "install ok installed $version"
case "$VERSION_ID" in 22.04) alsa=libasound2;; *) alsa=libasound2t64;; esac
test "$(dpkg-query -W -f='${Status}' "$alsa")" = 'install ok installed'
echo "ALSA provider: $(dpkg-query -W "$alsa")"
app='/opt/Human-Humanoid Tools'; bootstrap="$app/resources/bootstrap"; (cd "$bootstrap" && sha256sum -c SHA256SUMS)
ldd "$app/hhtools-desktop" > /tmp/electron-ldd; ! grep -F 'not found' /tmp/electron-ldd || exit 1
useradd -m -u 15017 smoke
# Optionally share a download cache only. Each container still installs its own runtime.
cache=${SMOKE_UV_CACHE:-/home/smoke/.cache/hhtools/uv}; install -d -o smoke -g smoke "$cache"
runuser -u smoke -- env HOME=/home/smoke HHTOOLS_CACHE_DIR="$cache" "$bootstrap/install.sh"
runuser -u smoke -- /home/smoke/.local/bin/hhtools --version | grep -Fx "hhtools $version"
runuser -u smoke -- /home/smoke/.local/share/hhtools/tools/hhtools/bin/python - <<'PY'
import frax, elastiqp, jax, jax.numpy as jnp
from hhtools.web.server.launch import run_desktop_sidecar
assert int(jax.jit(lambda n: n+1)(jnp.int32(41))) == 42
print('FRAX imports and JAX compiled computation OK:', jax.devices())
PY
# Xvfb/software GL and --no-sandbox are for isolated Docker smoke testing only.
# The inner shell owns the pid and expands its variables in the Xvfb session.
# shellcheck disable=SC2016
runuser -u smoke -- env HOME=/home/smoke HHTOOLS_LOG_DIR=/home/smoke/logs xvfb-run -a dbus-run-session -- bash -ec '
  /usr/bin/hhtools-desktop --no-sandbox --hhtools-software-rendering > /tmp/hhtools-electron.log 2>&1 & pid=$!
  trap "kill $pid 2>/dev/null || true; wait $pid || true" EXIT
  for ((i=0;i<180;i++)); do
    if grep -q "Desktop window opened" "$HHTOOLS_LOG_DIR"/desktop-*.log 2>/dev/null; then exit 0; fi
    kill -0 "$pid" 2>/dev/null || break; sleep 1
  done
  cat /tmp/hhtools-electron.log >&2; cat "$HHTOOLS_LOG_DIR"/desktop-*.log >&2; exit 1
'
printf 'PASS Ubuntu %s (%s), %s %s: apt, runtime, FRAX/JAX, desktop window + sidecar\n' "$VERSION_ID" "$(getconf GNU_LIBC_VERSION)" "$pkg" "$version"
