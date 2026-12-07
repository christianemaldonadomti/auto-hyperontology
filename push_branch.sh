#!/usr/bin/env bash
set -euo pipefail

BRANCH_NAME="feat/4layer-mtt-kolesnikova"
REPO_URL="https://github.com/christianemaldonadomti/auto-hyperontology.git"

echo "=== Pushing alternate branch ${BRANCH_NAME} to ${REPO_URL} ==="
if [ ! -d ".git" ]; then
  git init
  git remote add origin "${REPO_URL}"
fi

git fetch origin main || true
git checkout -B "${BRANCH_NAME}"
git add -A
git commit -m "feat(mtt): implement 4-layer neurosymbolic architecture (Kolesnikova LFs, Sidorov sn-grams, Soft Cosine, CRT) + dual-branch Colab"
git push -u origin "${BRANCH_NAME}"
echo "Done! Branch ${BRANCH_NAME} is now live on GitHub."
