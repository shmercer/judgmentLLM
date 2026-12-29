#!/usr/bin/env bash
# Build a private managed test installation from the R package's reviewed pin.
set -euo pipefail

pin=$(realpath "$1")
source=$(realpath "$2")
stage=$(realpath "$3")
sdk_set=${4:-anthropic}
pin_role=${5:-managed_study_backend}
case "$sdk_set" in
  anthropic) provider_extras=(--extra anthropic) ;;
  study-batch) provider_extras=(--extra anthropic --extra openai --extra google) ;;
  *) printf 'Unknown managed R provider SDK set: %s\n' "$sdk_set" >&2; exit 2 ;;
esac
printf 'Managed R provider SDK set: %s\n' "$sdk_set"
runtime_name=cpython-3.12.16+20261211-x86_64-unknown-linux-gnu-install_only.tar.gz
runtime_url=https://github.com/astral-sh/python-build-standalone/releases/download/20261211/${runtime_name/+/%2B}

managed() {
  jq -er --arg role "$pin_role" --arg field "$1" '.[$role] | getpath($field | split("."))' "$pin"
}
verify() {
  [[ "$1" =~ ^[a-f0-9]{64}$ ]]
  printf '%s  %s\n' "$1" "$2" | sha256sum --check --strict
}

commit=$(managed commit)
tree=$(managed tree)
[[ "$commit" =~ ^[a-f0-9]{40}$ && "$tree" =~ ^[a-f0-9]{40}$ ]]
test "$(git -C "$source" rev-parse HEAD)" = "$commit"
test "$(git -C "$source" rev-parse 'HEAD^{tree}')" = "$tree"
git -C "$source" diff --quiet HEAD --
verify "$(managed uv_lock_sha256)" "$source/uv.lock"
printf 'Backend source %s, tree %s\n' "$commit" "$tree"

if [[ "$pin_role" == managed_study_backend_h_release || "$pin_role" == managed_project_storage_candidate ]]; then
  # A launcher-only kit refresh can retain an identical, already reviewed
  # wheel. Rebuild it with the exact wheel epoch recorded for this producer.
  if ! wheel_epoch=$(jq -er --arg commit "$commit" '
    .wheel_build_source_date_epochs[$commit]
    | select(type == "number")
    | select(. == floor and . >= 315532800 and . <= 4354819199)
  ' "$pin"); then
    printf 'Missing or invalid release wheel build epoch for producer %s\n' "$commit" >&2
    exit 1
  fi
else
  wheel_epoch=$(git -C "$source" show -s --format=%ct "$commit")
fi
printf 'Backend wheel build epoch: %s\n' "$wheel_epoch"

mkdir "$stage/runtime" "$stage/wheelhouse" "$stage/source"
curl --fail --silent --show-error --location --retry 2 "$runtime_url" -o "$stage/$runtime_name"
archive_sha=$(managed runtimes.linux.archive_sha256)
verify "$archive_sha" "$stage/$runtime_name"
tar -xzf "$stage/$runtime_name" -C "$stage/runtime"
runtime="$stage/runtime/python/bin/python3.12"
git -C "$source" archive "$commit" | tar -xf - -C "$stage/source"
cd "$stage/source"
export SOURCE_DATE_EPOCH="$wheel_epoch"
export UV_PYTHON="$runtime" UV_NO_PYTHON_DOWNLOADS=1

wheel_name=$(managed wheel)
[[ "$wheel_name" =~ ^judgmentllm-[0-9a-z.]+-py3-none-any\.whl$ ]]
uv export --locked --only-group dev --no-emit-project -o "$stage/build.txt" >/dev/null
uv build --python "$runtime" --wheel --force-pep517 \
  --build-constraints "$stage/build.txt" --require-hashes --out-dir "$stage/wheelhouse"
verify "$(managed wheel_sha256)" "$stage/wheelhouse/$wheel_name"
uv export --locked --no-default-groups "${provider_extras[@]}" --no-emit-project \
  -o "$stage/install.txt" >/dev/null
"$runtime" -I -m pip --isolated download --only-binary=:all: --require-hashes \
  --index-url https://pypi.org/simple --dest "$stage/wheelhouse" --requirement "$stage/install.txt"

profile=$(managed runtimes.linux.profile_id)
payload=$(managed package_payload_sha256)
export MANAGED_R_PROFILE="$profile" MANAGED_R_PAYLOAD="$payload" MANAGED_R_VERSION
MANAGED_R_VERSION=$(managed version)
"$runtime" -I - "$stage/wheelhouse" <<'PY'
import hashlib
import json
import os
import sys
from pathlib import Path

house = Path(sys.argv[1])
manifest = {
    "schema_version": 2,
    "package_version": os.environ["MANAGED_R_VERSION"],
    "package_payload_sha256": os.environ["MANAGED_R_PAYLOAD"],
    "managed_runtime_profile_id": os.environ["MANAGED_R_PROFILE"],
    "wheels": {
        wheel.name: hashlib.sha256(wheel.read_bytes()).hexdigest()
        for wheel in sorted(house.glob("*.whl"))
    },
}
(house / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
PY
"$runtime" -I "$stage/source/scripts/install_linux.py" "$stage/wheelhouse/manifest.json" "$stage/backend"
"$stage/backend/bin/judgmentllm" installed-identity --managed --json > "$stage/installed-identity.json"
jq -e --arg profile "$profile" --arg payload "$payload" --arg archive "$archive_sha" '
  .status == "ok" and .command == "installed-identity" and
  .data.managed_runtime_profile_id == $profile and .data.package_payload_sha256 == $payload and
  .data.runtime_archive_sha256 == $archive and .data.runtime_platform == "linux"
' "$stage/installed-identity.json" >/dev/null
cat "$stage/installed-identity.json"
