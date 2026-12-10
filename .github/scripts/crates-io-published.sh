#!/usr/bin/env bash
# Used by release.yml: is cord-rs at the tagged version ($GITHUB_REF_NAME,
# vX.Y.Z) already on crates.io? Writes `already=true|false` to
# $GITHUB_OUTPUT.
#
# A version already on crates.io counts only when it was published from the
# tagged commit itself ($GITHUB_SHA) — a re-run after the GitHub-release step
# failed. `.cargo_vcs_info.json` in the published package records that
# commit. Anything else is a version collision and fails: crates.io never
# replaces a published version, so release the next one instead.
set -euo pipefail

version="${GITHUB_REF_NAME#v}"
ua='cord-rs release workflow (https://github.com/avityuk/cord-rs)'
code="$(curl -sS -o /dev/null -w '%{http_code}' -A "$ua" \
  "https://crates.io/api/v1/crates/cord-rs/$version")"
case "$code" in
  404) echo "already=false" >> "$GITHUB_OUTPUT"; exit 0 ;;
  200) ;;
  *) echo "::error::unexpected crates.io response $code"; exit 1 ;;
esac

crate="$(mktemp)"
trap 'rm -f "$crate"' EXIT
curl -sSfL -A "$ua" -o "$crate" \
  "https://crates.io/api/v1/crates/cord-rs/$version/download"
if ! vcs="$(tar -xzOf "$crate" "cord-rs-$version/.cargo_vcs_info.json")"; then
  echo "::error::cord-rs $version is already on crates.io, with no record of its commit"
  exit 1
fi
sha="$(jq -r '.git.sha1' <<<"$vcs")"
dirty="$(jq -r '.git.dirty // false' <<<"$vcs")"
if [ "$sha" != "$GITHUB_SHA" ] || [ "$dirty" != false ]; then
  echo "::error::cord-rs $version is already on crates.io, published from $sha (dirty: $dirty), not $GITHUB_SHA; release the next version instead"
  exit 1
fi
echo "cord-rs $version is already on crates.io from $GITHUB_SHA; only the GitHub release is left"
echo "already=true" >> "$GITHUB_OUTPUT"
