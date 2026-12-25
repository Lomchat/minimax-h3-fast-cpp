#!/usr/bin/env bash
# Turnkey helper to publish this repository to GitHub via `gh` CLI.
# Review all files first, then run:
#   bash scripts/publish_github.sh [repo-name]
set -euo pipefail

REPO_NAME="${1:-minimax-h3-fast-cpp}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

cd "${REPO_ROOT}"

echo "==> Checking gh authentication..."
gh auth status

echo "==> Creating public GitHub repository '${REPO_NAME}' and pushing..."
gh repo create "${REPO_NAME}" \
    --public \
    --source=. \
    --remote=origin \
    --description "Pure C++/CUDA optimization patches for MiniMax-H3 20B on stable-diffusion.cpp: 35x faster BigVGAN Audio VAE, 2.3x faster Sol-H3-VAE, 4.0s GPU / 5s 480p+audio at ~$0.005/video" \
    --push

echo "==> Setting repository topics..."
OWNER="$(gh api user -q .login)"
gh repo edit "${OWNER}/${REPO_NAME}" \
    --add-topic minimax-h3 \
    --add-topic stable-diffusion-cpp \
    --add-topic cuda \
    --add-topic video-generation \
    --add-topic blackwell \
    --add-topic bigvgan \
    --add-topic ggml

echo ""
echo "Published: https://github.com/${OWNER}/${REPO_NAME}"
