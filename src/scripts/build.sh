#!/usr/bin/env bash
set -euo pipefail

IMAGE_TAG="${1:-fra.ocir.io/frntrd2vyxvi/models:mistraltraining-nsys-v1}"

echo "Building Docker image with nsys profiling: $IMAGE_TAG"
docker build -t "$IMAGE_TAG" -f docker/Dockerfile.nsys-final .

echo "Build complete. Run './scripts/push.sh $IMAGE_TAG' to push to OCIR."
