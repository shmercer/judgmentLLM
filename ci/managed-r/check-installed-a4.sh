#!/usr/bin/env bash
# Run the versioned offline release witness in a disposable OS account.
set -euo pipefail
umask 077
[[ "${GITHUB_ACTIONS:-}" == true && "${RUNNER_ENVIRONMENT:-}" == github-hosted ]]

producer=$(realpath "$1")
rubric=$(realpath "$2")
pairwise=$(realpath "$3")
test "$(git -C "$producer" rev-parse HEAD)" = bab249445c594a9909366b3603e034bad53691d2
test "$(git -C "$rubric" rev-parse HEAD)" = 700baf2cad27bd1dbd677ba874a3598d2637abaf
test "$(git -C "$pairwise" rev-parse HEAD)" = 452d8521726dcaa7c59f3860e25404c92c6c5820
test "$(git -C "$producer" show -s --format=%ct HEAD)" = 1798406796
cmp "$rubric/inst/backend-release.json" "$pairwise/inst/backend-release.json"

pin_role=managed_project_storage_candidate
pin_fields='.[$role] | {commit, tree, version, uv_lock_sha256, wheel, wheel_sha256, package_payload_sha256}'
cmp <(jq -Se --arg role "$pin_role" "$pin_fields" "$rubric/inst/compatibility.json")     <(jq -Se --arg role "$pin_role" "$pin_fields" "$pairwise/inst/judgmentllm-compatibility.json")

# Use a root-owned ancestry so the account's authority can qualify the volume.
read -r filesystem options < <(findmnt -n -o FSTYPE,OPTIONS -T /var/tmp)
[[ "$filesystem" == ext4 ]]
case ",$options," in *,ro,*|*,nobarrier,*|*,barrier=0,*) exit 1 ;; esac
test "$(df -Pk /var/tmp | awk 'END {print $4}')" -ge 8388608
base=$(sudo -n mktemp -d /var/tmp/jllm-a4-ci.XXXXXXXX)
sudo -n chmod 0711 "$base"
suffix=$(printf '%s' "${base##*.}" | tr '[:upper:]' '[:lower:]')
account="jllma4-$suffix"
home="$base/home"
sudo -n useradd --no-create-home --home-dir "$home" --user-group     --shell /usr/sbin/nologin "$account"
trap 'sudo -n userdel "$account"' EXIT
sudo -n install -d -m 0700 -o "$account" -g "$account"     "$home" "$home/tools" "$home/src-rubric" "$home/src-pairwise" "$home/stage"     "$home/library" "$home/dependencies" "$home/temp" "$home/projects"
sudo -n chmod 0775 "$home/projects"
test "$(getent passwd "$account" | cut -d: -f6)" = "$home"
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
    sudo -n -u "$account" env -i HOME="$home" USER="$account"         PATH="$home/tools:$(dirname "$r"):/usr/bin:/bin"         TMPDIR="$home/temp" LANG=C.UTF-8         R_PROFILE_USER=/dev/null R_ENVIRON_USER=/dev/null         R_LIBS_USER="$home/library:$home/dependencies" "$@"
}
# Bundle only Git objects for the exact producer. Checkout credentials never enter the home.
bundle=$(mktemp -d "$RUNNER_TEMP/a4-object-bundle.XXXXXXXX")
git -C "$producer" bundle create "$bundle/producer.bundle" HEAD
sudo -n install -m 0600 -o "$account" -g "$account" "$bundle/producer.bundle" "$home/producer.bundle"
run_as_witness git clone --no-checkout "$home/producer.bundle" "$home/producer"
run_as_witness git -C "$home/producer" checkout --detach bab249445c594a9909366b3603e034bad53691d2
git -C "$rubric" archive HEAD | run_as_witness tar -xf - -C "$home/src-rubric"
git -C "$pairwise" archive HEAD | run_as_witness tar -xf - -C "$home/src-pairwise"
run_as_witness bash "$home/producer/ci/managed-r/install.sh"     "$home/src-rubric/inst/compatibility.json" "$home/producer" "$home/stage" study-batch "$pin_role"
sudo -n cat "$home/stage/installed-identity.json" > "$RUNNER_TEMP/installed-r-a4-identity.json"
jq -e '.data.package_version == "0.1.0a4" and
       .data.package_payload_sha256 == "37a97250a7572d06ea096c2c45b00a08e17835725121fd5c9bb580f59a62c830"'    "$RUNNER_TEMP/installed-r-a4-identity.json" >/dev/null

run_as_witness "$home/stage/backend/bin/python" -IB - "$home" "$r" "$rscript" <<'PY'
import os
from pathlib import Path
import pwd
import runpy
import subprocess
import sys

home, r, rscript = map(Path, sys.argv[1:])
assert Path(pwd.getpwuid(os.geteuid()).pw_dir) == home
assert not (home / ".judgmentllm-projects").exists()
socket_filter = home / "src-rubric/scripts/check-installed-backend.py"
runpy.run_path(str(socket_filter))["block_sockets"](allow_unix=True)

for source in ("src-rubric", "src-pairwise"):
    subprocess.run([r, "CMD", "INSTALL", "--clean", f"--library={home / 'library'}",
                    home / source], cwd=home, check=True, timeout=420)
console = str(home / "stage/backend/bin/judgmentllm")
environment = dict(os.environ, RUBRICLLM_BACKEND=console, PAIRWISELLM_BACKEND=console)
driver = home / "producer/scripts/r-release/verify-installed.R"
for phase in ("prepare", "reopen"):
    subprocess.run([rscript, "--vanilla", driver, phase], cwd=home / "projects",
                   env=environment, check=True, timeout=900)
    print(f"Installed a4 walkthrough {phase} passed", flush=True)
assert (home / ".judgmentllm-projects/profile.json").is_file()
PY
