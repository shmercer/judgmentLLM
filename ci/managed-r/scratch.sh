#!/usr/bin/env bash
# Select writable barrier-enabled ext4 before running synthetic managed tests.
set -euo pipefail
shopt -s inherit_errexit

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

select_scratch() {
  local parent stage image scratch
  for parent in "$RUNNER_TEMP" "$HOME" /tmp; do
    if [[ -d "$parent" && -w "$parent" ]] && is_qualified "$parent"; then
      mktemp -d "$parent/jllm-managed-ci.XXXXXXXX"
      return
    fi
  done

  stage=$(mktemp -d "$RUNNER_TEMP/jllm-managed-ci.XXXXXXXX")
  image="$stage/fixture.ext4"
  scratch="$stage/scratch"
  truncate -s 16G "$image"
  mkfs.ext4 -q -F -m 0 "$image"
  mkdir "$scratch"
  sudo -n mount -t ext4 -o loop,nodev,nosuid,barrier=1 "$image" "$scratch"
  # Register the mount before additional checks can fail.
  printf 'mounted-directory=%s\n' "$scratch" >> "$GITHUB_OUTPUT"
  sudo -n chown "$(id -u):$(id -g)" "$scratch"
  chmod 700 "$scratch"
  printf '%s\n' "$scratch"
}

prepare_project_profile() {
  [[ "${GITHUB_ACTIONS:-}" == true && "${RUNNER_ENVIRONMENT:-}" == github-hosted ]]
  local account_home anchor
  account_home=$(getent passwd "$(id -u)" | cut -d: -f6)
  [[ -n "$account_home" && "$account_home" == "$HOME" && -d "$account_home" && -O "$account_home" ]]
  anchor="$account_home/.judgmentllm-projects"
  if [[ -e "$anchor" || -L "$anchor" ]]; then
    printf 'The disposable CI account already has a project authority profile.\n' >&2
    return 1
  fi
  if is_qualified "$account_home"; then
    return
  fi
  mkdir -m 0700 "$1/project-authority" "$anchor"
  sudo -n mount --bind "$1/project-authority" "$anchor"
  printf 'mounted-profile=%s\n' "$anchor" >> "$GITHUB_OUTPUT"
  findmnt -n -o TARGET,FSTYPE,OPTIONS -T "$anchor"
  is_qualified "$anchor"
  # Standard has already synced its CLI. The managed R job provisions
  # this same empty mount later, with its own verified installation.
  if [[ -n "${2:-}" ]]; then
    mountpoint -q "$anchor"
    local contents
    contents=$(ls -A -- "$anchor")
    [[ -z "$contents" ]]
    "$2" runs project-reserve --store "$1/profile-bootstrap" \
      --run ci-profile-bootstrap --json
  fi
}

scratch=$(select_scratch)
findmnt -n -o TARGET,FSTYPE,OPTIONS -T "$scratch"
is_qualified "$scratch"
printf 'directory=%s\n' "$scratch" >> "$GITHUB_OUTPUT"
if [[ "${1:-}" == --project-profile ]]; then
  prepare_project_profile "$scratch" "${2:-}"
fi
