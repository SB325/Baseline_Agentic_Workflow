#!/usr/bin/env bash
set -euo pipefail

PROFILE="${AWS_PROFILE:-bedrock-local}"
REGION="${AWS_REGION:-us-east-1}"

echo "PROFILE: $PROFILE"
export AWS_ACCESS_KEY_ID=$(aws configure get aws_access_key_id --profile "$PROFILE")
export AWS_SECRET_ACCESS_KEY=$(aws configure get aws_secret_access_key --profile "$PROFILE")
unset AWS_SESSION_TOKEN
export AWS_PROFILE="$PROFILE"
export AWS_REGION="$REGION"

echo "==> Long-term credentials loaded"
echo "    AWS_ACCESS_KEY_ID: ${AWS_ACCESS_KEY_ID:0:8}..."

