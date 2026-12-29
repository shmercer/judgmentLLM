#!/usr/bin/env bash
# Run the versioned offline release witness in a disposable OS account.
set -euo pipefail
umask 077

fail() {
  printf 'Installed a4 CI preflight: %s\n' "$*" >&2
  exit 1
}

[[ "${GITHUB_ACTIONS:-}" == true && "${RUNNER_ENVIRONMENT:-}" == github-hosted ]] ||
  fail 'requires a GitHub-hosted Actions runner'
[[ "$#" == 3 ]] || fail 'expected the producer, rubricLLM and pairwiseLLM checkout paths'

producer=$(realpath -e "$1") || fail 'producer checkout path is unavailable'
rubric=$(realpath -e "$2") || fail 'rubricLLM checkout path is unavailable'
pairwise=$(realpath -e "$3") || fail 'pairwiseLLM checkout path is unavailable'
test "$(git -C "$producer" rev-parse HEAD)" = 01e625eeaa30ece6253ba1ca91b625e91b7e5b87 ||
  fail 'producer checkout does not match its exact commit'
test "$(git -C "$rubric" rev-parse HEAD)" = 8bb76b2450d9a75f264967154cd54fbc9f4911bc ||
  fail 'rubricLLM checkout does not match its exact commit'
test "$(git -C "$pairwise" rev-parse HEAD)" = 660cfba46460cdd135f54fa447ab7b8e26996bca ||
  fail 'pairwiseLLM checkout does not match its exact commit'
test "$(git -C "$producer" show -s --format=%ct HEAD)" = 1798482503 ||
  fail 'producer commit timestamp does not match the reviewed build epoch'
cmp -s "$rubric/inst/backend-release.json" "$pairwise/inst/backend-release.json" ||
  fail 'the exact R backend release manifests differ or are unavailable'

pin_role=managed_project_storage_candidate
pin_fields='.[$role] | {commit, tree, version, uv_lock_sha256, wheel, wheel_sha256, package_payload_sha256}'
rubric_pin=$(jq -Se --arg role "$pin_role" "$pin_fields" "$rubric/inst/compatibility.json") ||
  fail 'could not read the rubricLLM producer pin'
pairwise_pin=$(jq -Se --arg role "$pin_role" "$pin_fields" "$pairwise/inst/judgmentllm-compatibility.json") ||
  fail 'could not read the pairwiseLLM producer pin'
[[ "$rubric_pin" == "$pairwise_pin" ]] || fail 'the two exact R producer pins differ'
# The receipt identifies the scientific wheel. The installation manifest
# identifies the kit that wraps that wheel with the corrected launcher.
manifest="$rubric/inst/backend-release.json"
printf '%s  %s\n' fe2c044b1142e4e38da0193ff0a02621170c2b53573157eafaa777bc8f715a25 "$manifest" |
  sha256sum --check --status || fail 'unexpected backend kit manifest'
jq -e --argjson wheel "$rubric_pin" '
  .producer_commit == "19201dadac58462db353c5db664f8cb07a782ac3" and
  .producer_tree == "6b7bbd904fe1c3bffe19144c203da12305f71646" and
  .wheel_sha256 == $wheel.wheel_sha256 and .payload_sha256 == $wheel.package_payload_sha256
' "$manifest" >/dev/null || fail 'the kit does not contain the reviewed scientific wheel'
printf 'Verified the exact checkouts, scientific wheel pin and epoch, and separate installer kit.\n'

barrier_ext4() {
  local filesystem options
  read -r filesystem options <<< "$1"
  [[ "$filesystem" == ext4 ]] || return 1
  case ",$options," in
    *,ro,*|*,nobarrier,*|*,barrier=0,*) return 1 ;;
  esac
}

require_headroom() {
  local free_kib
  free_kib=$(df -Pk "$1" | awk 'END {print $4}') ||
    fail "could not determine free space at $1"
  [[ "$free_kib" =~ ^[0-9]+$ ]] && ((free_kib >= 8388608)) ||
    fail "expected at least 8 GiB free at $1, got ${free_kib:-unknown} KiB"
}

# Keep the disposable account beneath root-owned ancestry. A hosted root with
# disabled barriers uses a private ext4 fixture, as in the standard CI job.
root_mount=$(findmnt -n -o FSTYPE,OPTIONS -T /var/tmp) || fail 'could not identify the /var/tmp mount'
require_headroom /var/tmp
printf 'Host /var/tmp mount: %s\n' "$root_mount"
base=$(sudo -n mktemp -d /var/tmp/jllm-a4-ci.XXXXXXXX) || fail 'could not create root-owned scratch'
# The witness opens each ancestor as a read-only directory. Keep writes
# root-only here and restrict the account home and its authority to 0700.
sudo -n chmod 0755 "$base" || fail 'could not protect root-owned scratch'
mounted=
account=
cleanup() {
  local status=$?
  trap - EXIT
  if [[ -n "$account" ]] && ! sudo -n userdel "$account"; then
    printf 'Installed a4 CI cleanup: could not remove the disposable account.\n' >&2
    ((status != 0)) || status=1
  fi
  if [[ -n "$mounted" ]] && ! sudo -n umount "$mounted"; then
    printf 'Installed a4 CI cleanup: could not unmount the ext4 fixture.\n' >&2
    ((status != 0)) || status=1
  fi
  exit "$status"
}
trap cleanup EXIT

fixture="$base"
if ! barrier_ext4 "$root_mount"; then
  image="$base/fixture.ext4"
  fixture="$base/scratch"
  sudo -n install -m 0600 /dev/null "$image" || fail 'could not create the private fixture image'
  sudo -n truncate -s 16G "$image" || fail 'could not size the private fixture image'
  sudo -n mkfs.ext4 -q -F -m 0 "$image" || fail 'could not format the private ext4 fixture'
  sudo -n mkdir "$fixture" || fail 'could not create the fixture mount point'
  sudo -n mount -t ext4 -o loop,nodev,nosuid,barrier=1 "$image" "$fixture" ||
    fail 'could not mount the private barrier-enabled ext4 fixture'
  mounted="$fixture"
  sudo -n chmod 0755 "$fixture" || fail 'could not protect the mounted fixture'
fi
fixture_mount=$(findmnt -n -o FSTYPE,OPTIONS -T "$fixture") || fail 'could not identify the authority fixture mount'
printf 'Authority fixture mount: %s\n' "$fixture_mount"
barrier_ext4 "$fixture_mount" || fail 'authority fixture must be writable ext4 with barriers enabled'
require_headroom "$fixture"

suffix=$(printf '%s' "${base##*.}" | tr '[:upper:]' '[:lower:]')
test_account="jllma4-$suffix"
home="$fixture/home"
sudo -n useradd --no-create-home --home-dir "$home" --user-group --shell /usr/sbin/nologin "$test_account" ||
  fail 'could not create the disposable OS account'
account="$test_account"
sudo -n install -d -m 0700 -o "$account" -g "$account"     "$home" "$home/tools" "$home/src-rubric" "$home/src-pairwise" "$home/stage"     "$home/library" "$home/dependencies" "$home/temp" "$home/projects"
sudo -n chmod 0775 "$home/projects"
test "$(getent passwd "$account" | cut -d: -f6)" = "$home" || fail 'isolated account home differs from the verified fixture'
printf 'Isolated OS account %s with ext4 home %s\n' "$account" "$home"

# R setup resolves dependencies before the network-denied install and witness.
# Copy only the provisioned R library trees and the approved uv executable.
mapfile -t libraries < <(Rscript --vanilla -e 'cat(setdiff(rev(.libPaths()), .Library), sep = "\n")')
for library in "${libraries[@]}"; do
    sudo -n cp -aL -- "$library/." "$home/dependencies/"
done
sudo -n chown -R "$account:$account" "$home/dependencies"
sudo -n install -m 0700 -o "$account" -g "$account" "$(command -v uv)" "$home/tools/uv"

r=$(realpath "$(command -v R)")
rscript=$(realpath "$(command -v Rscript)")
run_as_witness() {
    # The restricted account cannot traverse the runner checkout.
    sudo -n -u "$account" env -i HOME="$home" USER="$account" \
        PATH="$home/tools:$(dirname "$r"):/usr/bin:/bin" \
        TMPDIR="$home/temp" LANG=C.UTF-8 \
        R_PROFILE_USER=/dev/null R_ENVIRON_USER=/dev/null \
        R_LIBS_USER="$home/library:$home/dependencies" \
        /bin/bash -c 'cd -- "$HOME" && exec "$@"' witness "$@"
}
# Bundle only Git objects for the exact producer. Checkout credentials never enter the home.
bundle=$(mktemp -d "$RUNNER_TEMP/a4-object-bundle.XXXXXXXX")
git -C "$producer" bundle create "$bundle/producer.bundle" HEAD
sudo -n install -m 0600 -o "$account" -g "$account" "$bundle/producer.bundle" "$home/producer.bundle"
run_as_witness git clone --no-checkout "$home/producer.bundle" "$home/producer"
# Git bundles transfer the shallow commit, but omit the checkout's shallow boundary.
shallow_boundary=$(git -C "$producer" rev-parse --path-format=absolute --git-path shallow)
if [[ -f "$shallow_boundary" ]]; then
  run_as_witness tee "$home/producer/.git/shallow" <"$shallow_boundary" >/dev/null
fi
run_as_witness git -C "$home/producer" checkout --detach 01e625eeaa30ece6253ba1ca91b625e91b7e5b87
git -C "$rubric" archive HEAD | run_as_witness tar -xf - -C "$home/src-rubric"
git -C "$pairwise" archive HEAD | run_as_witness tar -xf - -C "$home/src-pairwise"
run_as_witness bash "$home/producer/ci/managed-r/install.sh"     "$home/src-rubric/inst/compatibility.json" "$home/producer" "$home/stage" study-batch "$pin_role"
sudo -n cat "$home/stage/installed-identity.json" > "$RUNNER_TEMP/installed-r-a4-identity.json"
jq -e '.data.package_version == "0.1.0a4" and
       .data.package_payload_sha256 == "fd9c64783a4d2aa6be49a4c50328d3b169811903131021743bb44975f1e5ec6f"'    "$RUNNER_TEMP/installed-r-a4-identity.json" >/dev/null

run_as_witness "$home/stage/backend/bin/python" -IB - "$base" "$home" "$r" "$rscript" <<'PY'
import os
from pathlib import Path
import pwd
import runpy
import stat
import subprocess
import sys

base, home, r, rscript = map(Path, sys.argv[1:])
uid = os.geteuid()
assert uid != 0 and Path(pwd.getpwuid(uid).pw_dir) == home
authority = home / ".judgmentllm-projects"
assert not os.path.lexists(authority)
socket_filter = home / "src-rubric/scripts/check-installed-backend.py"
runpy.run_path(str(socket_filter))["block_sockets"](allow_unix=True)

def check_directory(path, owner, mode):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        info = os.fstat(fd)
        assert (info.st_uid, stat.S_IMODE(info.st_mode)) == (owner, mode), (
            f"{path}: expected uid {owner} mode {mode:04o}, "
            f"got uid {info.st_uid} mode {stat.S_IMODE(info.st_mode):04o}"
        )
    finally:
        os.close(fd)


def check_layout():
    for ancestor in {base, home.parent}:
        check_directory(ancestor, 0, 0o755)
        assert not os.access(ancestor, os.W_OK), f"Writable fixture ancestor: {ancestor}"
    check_directory(home, uid, 0o700)
    check_directory(home / "projects", uid, 0o775)


check_layout()
print("Verified readable root-owned fixture, private home and group-writable projects", flush=True)
for source in ("src-rubric", "src-pairwise"):
    subprocess.run([r, "CMD", "INSTALL", "--clean", f"--library={home / 'library'}",
                    home / source], cwd=home, check=True, timeout=420)
console = str(home / "stage/backend/bin/judgmentllm")
environment = dict(os.environ, RUBRICLLM_BACKEND=console, PAIRWISELLM_BACKEND=console)
driver = home / "producer/scripts/r-release/verify-installed.R"
for phase in ("prepare", "reopen"):
    subprocess.run([rscript, "--vanilla", driver, phase], cwd=home / "projects",
                   env=environment, check=True, timeout=900)
    check_layout()
    check_directory(authority, uid, 0o700)
    check_directory(authority / "storage", uid, 0o700)
    print(f"Installed a4 walkthrough {phase} passed", flush=True)
assert (authority / "profile.json").is_file()
PY
