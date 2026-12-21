data "aws_caller_identity" "current" {}

# ---------------------------------------------------------------------------
# Scoped IAM policy for Bedrock InvokeModel access.
#
# Attach this policy to your SSO permission set / IAM role. Do NOT create
# long-term access keys — authenticate locally via `aws sso login` and let
# boto3/LiteLLM resolve short-lived credentials from the default chain.
# ---------------------------------------------------------------------------
resource "aws_iam_policy" "bedrock_invoke_policy" {
  name        = "agentic-baseline-bedrock-invoke"
  description = "Scoped Bedrock InvokeModel access for Agentic Baseline"
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid = "AllowBedrockInvoke"
        Effect = "Allow"
        Action = [
          "bedrock:InvokeModel",
          "bedrock:InvokeModelWithResponseStream"
        ]
        Resource = "arn:aws:bedrock:${var.aws_region}:${data.aws_caller_identity.current.account_id}:foundation-model/${var.bedrock_model_id}"
      },
      {
        Sid = "AllowListModels"
        Effect = "Allow"
        Action = [
          "bedrock:ListFoundationModels"
        ]
        Resource = "*"
      }
    ]
  })
}

output "bedrock_invoke_policy_arn" {
  value       = aws_iam_policy.bedrock_invoke_policy.arn
  description = "Attach this policy ARN to your SSO permission set / IAM role"
}