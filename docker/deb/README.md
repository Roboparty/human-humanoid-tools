# Build the Linux amd64 desktop package on Ubuntu 22.04

From the repository root, point the build at the **seven curated robots**, not a user's calibration directory. Provision (or refresh) this input using the project environment so all 7 × 7 = 49 validated default calibrations are generated: `uv run python scripts/install_builtin_robots.py --destination /path/to/release-robots --replace` (each robot must report `7 default calibrations`). The staging step checks each preset, its file hashes, and all 49 default calibration files.

```sh
HHTOOLS_BUNDLED_ROBOT_DIR=/path/to/release-robots \
  docker/deb/build.sh desktop/release/0.1.7
```

The frontend, Electron main/preload, Python wheel, locked runtime bootstrap and final `.deb` are all built inside Jammy. The resulting `hhtools-0.1.7-linux-amd64.deb` and adjacent `.sha256` are local artifacts, not a published release. The build uses **tracked working-tree contents** (including version edits), not untracked files or host-installed Node/Python dependencies. It does not update the host desktop package. Package building and initial Python runtime setup require network access.

## Test the exact same artifact on three Ubuntu LTS releases

```sh
out=$(realpath desktop/release/0.1.7)
for version in 22.04 24.04 26.04; do
  docker run --rm --init --platform linux/amd64 --shm-size=512m \
    -v "$out:/artifacts:ro" -v "$PWD/docker/deb:/verification:ro" \
    "ubuntu:$version" bash /verification/verify.sh /artifacts/hhtools-0.1.7-linux-amd64.deb || exit 1
done
```

Each disposable container uses its own apt database, home and installed runtime. The test checks the artifact checksum, apt dependency resolution, Electron shared libraries, embedded bootstrap hashes, first-run install as a regular user, HHTools doctor, a CPU JAX computation, and an Electron/Xvfb window with its packaged Python sidecar. Software rendering and the Docker-only sandbox switch are test settings, not deployment instructions. This does not certify GPU/driver configurations, Wayland, or a physical display.
