#!/usr/bin/env bash
# Prepare pretrain_pythia/gpt-neox: official GPT-NeoX v1.0 (the submodule) plus
# the DAR changes in patches/, applied as commits with `git am`.
#
# usage: bash setup_neox.sh
#
# Safe to re-run: it does nothing if the patches are already applied, and
# re-applies them after `git submodule update` resets gpt-neox to v1.0. It
# refuses to touch a gpt-neox checkout that is in any other state.
set -euo pipefail

BASE=71df4d5017f9f4919566a11454fe3a507ffdc632           # EleutherAI/gpt-neox v1.0
PATCHED_TREE=3e046d0e994a0371113813a675e6bbd2d7078faf   # tree after all patches

cd "$(dirname "$(realpath "$0")")"
if [[ ! -e gpt-neox/.git ]]; then
  git submodule update --init gpt-neox
fi
cd gpt-neox

tree=$(git rev-parse HEAD^{tree})
if [[ "$tree" == "$PATCHED_TREE" ]] && git diff --quiet HEAD; then
  echo "gpt-neox already has the DAR patches applied."
  exit 0
fi
if [[ "$(git rev-parse HEAD)" != "$BASE" ]] || ! git diff --quiet HEAD; then
  echo "gpt-neox is neither clean v1.0 nor the patched tree; not touching it." >&2
  echo "To start over (discards local changes in gpt-neox):" >&2
  echo "  git -C $(pwd) checkout --force $BASE" >&2
  exit 1
fi

# git am records a committer; supply one if git has no identity configured.
identity=()
if ! git config user.email > /dev/null; then
  identity=(-c user.name="DAR setup" -c user.email="dar-setup@localhost")
fi
git ${identity[@]+"${identity[@]}"} am --quiet --committer-date-is-author-date ../patches/*.patch

if [[ "$(git rev-parse HEAD^{tree})" != "$PATCHED_TREE" ]]; then
  echo "patched gpt-neox does not match the expected tree $PATCHED_TREE" >&2
  exit 1
fi
echo "gpt-neox: official v1.0 + $(ls ../patches/*.patch | wc -l) DAR patches applied:"
git log --oneline "$BASE..HEAD"
