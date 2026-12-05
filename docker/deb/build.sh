#!/usr/bin/env bash
# Build one desktop .deb in Jammy; release robots are a pinned, pre-staged input.
set -euo pipefail
repo=$(git rev-parse --show-toplevel)
cd "$repo"
: "${HHTOOLS_BUNDLED_ROBOT_DIR:?Set HHTOOLS_BUNDLED_ROBOT_DIR to the curated robots directory}"
robots=$(realpath -e "$HHTOOLS_BUNDLED_ROBOT_DIR")
output=$(realpath -m "${1:-desktop/release}")
mkdir -p "$output"
image=hhtools-deb-builder:jammy
docker build --platform linux/amd64 -t "$image" docker/deb
# Send tracked working-tree files, not host node_modules, Python envs, or Git credentials.
# Write to /tmp inside the container; the only writable host mount is the output.
git ls-files -z | tar --null -T - -cf - | docker run -i --rm --platform linux/amd64 \
  --user "$(id -u):$(id -g)" -e HOME=/tmp/home \
  -v "$robots:/release-robots:ro" -v "$output:/out" -e HHTOOLS_BUNDLED_ROBOT_DIR=/release-robots \
  "$image" bash -ec '
    set -o pipefail
    mkdir -p "$HOME" /tmp/src; cd /tmp/src; tar xf -
    . /etc/os-release; test "$VERSION_ID" = 22.04; test "$(dpkg --print-architecture)" = amd64
    echo "build: $PRETTY_NAME, $(getconf GNU_LIBC_VERSION), node $(node -v), $(uv --version)"
    (cd hhtools/web/frontend && npm ci --no-audit --no-fund && npm run build)
    cd desktop; npm ci --no-audit --no-fund; npm run dist:linux
    version=$(node -p "require(\"./package.json\").version"); deb="release/hhtools-$version-amd64.deb"
    test "$(dpkg-deb -f "$deb" Version)" = "$version"
    test "$(dpkg-deb -f "$deb" Architecture)" = amd64
    name="hhtools-$version-linux-amd64.deb"; install -m644 "$deb" "/out/$name"
    cd /out; sha256sum "$name" > "$name.sha256"; sha256sum -c "$name.sha256"
  '
