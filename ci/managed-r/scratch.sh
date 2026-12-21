#!/usr/bin/env bash
# Select writable barrier-enabled ext4 before running synthetic managed tests.
set -euo pipefail

is_qualified() {
  local filesystem options
  if ! read -r filesystem options < <(findmnt -n -o FSTYPE,OPTIONS -T "$1"); then
    return 1
  fi
  [[ "$filesystem" == ext4 ]] || return 1
  case ",$options," in
    *,ro,*|*,nobarrier,*|*,barrier=0,*) return 1 ;;
  esac
}

for parent in "$RUNNER_TEMP" "$HOME" /tmp; do
  if [[ -d "$parent" && -w "$parent" ]] && is_qualified "$parent"; then
    scratch=$(mktemp -d "$parent/jllm-managed-ci.XXXXXXXX")
    printf 'directory=%s\n' "$scratch" >> "$GITHUB_OUTPUT"
    exit 0
  fi
done

stage=$(mktemp -d "$RUNNER_TEMP/jllm-managed-ci.XXXXXXXX")
image="$stage/fixture.ext4"
scratch="$stage/scratch"
truncate -s 16G "$image"
mkfs.ext4 -q -F -m 0 "$image"
mkdir "$scratch"
sudo -n mount -t ext4 -o loop,nodev,nosuid,barrier=1 "$image" "$scratch"
# Record the mount before subsequent operations that might fail.
printf 'mounted-directory=%s\n' "$scratch" >> "$GITHUB_OUTPUT"
sudo -n chown "$(id -u):$(id -g)" "$scratch"
chmod 700 "$scratch"
findmnt -n -o TARGET,FSTYPE,OPTIONS -T "$scratch"
is_qualified "$scratch"
printf 'directory=%s\n' "$scratch" >> "$GITHUB_OUTPUT"
