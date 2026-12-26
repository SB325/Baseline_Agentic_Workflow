data "aws_caller_identity" "current" {}
data "aws_region" "current" {}

# ---------------------------------------------------------------------------
# Bedrock model invocation logging (optional but recommended for audit/cost)
# Delivers invocation logs to S3 + CloudWatch.
# ---------------------------------------------------------------------------
# resource "aws_cloudwatch_log_group" "bedrock_logs" {
#   name              = "/aws/bedrock/agentic-baseline"
#   retention_in_days = 30
# }

resource "aws_s3_bucket" "bedrock_logs" {
  bucket = "agentic-baseline-bedrock-logs-${data.aws_caller_identity.current.account_id}"

  force_destroy = true
}

# resource "aws_iam_role" "bedrock_logging_role" {
#   name = "agentic-baseline-bedrock-logging-role"
#   assume_role_policy = jsonencode({
#     Version = "2012-10-17"
#     Statement = [
#       {
#         Effect = "Allow"
#         Principal = {
#           Service = "bedrock.amazonaws.com"
#         }
#         Action = "sts:AssumeRole"
#         Condition = {
#           StringEquals = {
#             "aws:SourceAccount" = data.aws_caller_identity.current.account_id
#           }
#           ArnLike = {
#             "aws:SourceArn" = "arn:aws:bedrock:${data.aws_region.current.name}:${data.aws_caller_identity.current.account_id}:*"
#           }
#         }
#       }
#     ]
#   })
# }

# resource "aws_iam_role_policy" "bedrock_logging_policy" {
#   name = "agentic-baseline-bedrock-logging-policy"
#   role = aws_iam_role.bedrock_logging_role.id
#   policy = jsonencode({
#     Version = "2012-10-17"
#     Statement = [
#       {
#         Effect = "Allow"
#         Action = [
#           "logs:CreateLogStream",
#           "logs:PutLogEvents",
#         ]
#         Resource = "${aws_cloudwatch_log_group.bedrock_logs.arn}:*"
#       },
#       {
#         Effect = "Allow"
#         Action = [
#           "s3:PutObject",
#           "s3:GetObject",
#           "s3:GetObjectVersion",
#         ]
#         Resource = "${aws_s3_bucket.bedrock_logs.arn}/agentic-baseline/*"
#       },
#     ]
#   })
# }

# resource "aws_bedrock_model_invocation_logging_configuration" "config" {
#   depends_on = [
#     aws_cloudwatch_log_group.bedrock_logs,
#     aws_iam_role_policy.bedrock_logging_policy,
#     aws_iam_role.bedrock_logging_role,
#     # aws_s3_bucket_policy.bedrock_logs, # keep if you manage the S3 bucket policy in TF
#   ]

#   logging_config {
#     cloudwatch_config {
#       role_arn = aws_iam_role.bedrock_logging_role.arn
#       log_group_name = aws_cloudwatch_log_group.bedrock_logs.name
#     }

#     s3_config {
#       bucket_name = aws_s3_bucket.bedrock_logs.id
#       key_prefix  = "agentic-baseline/"
#     }

#     embedding_data_delivery_enabled  = true
#     image_data_delivery_enabled = true
#     text_data_delivery_enabled = true
#   }
# }

resource "aws_sns_topic" "bedrock_alerts" {
  name = "agentic-baseline-bedrock-alerts"
}

# 1. Server-side Bedrock errors
resource "aws_cloudwatch_metric_alarm" "bedrock_server_errors" {
  alarm_name          = "agentic-baseline-bedrock-5xx"
  comparison_operator = "GreaterThanThreshold"
  evaluation_periods  = 2
  metric_name         = "InvocationServerErrors"
  namespace           = "AWS/Bedrock"
  period              = 60
  statistic           = "Sum"
  threshold           = 0
  treat_missing_data  = "notBreaching"
  alarm_actions       = [aws_sns_topic.bedrock_alerts.arn]
}

# 2. Count records actually landing in the CloudWatch log group
# resource "aws_cloudwatch_log_metric_filter" "bedrock_logged_events" {
#   name           = "agentic-baseline-logged-events"
#   log_group_name = aws_cloudwatch_log_group.bedrock_logs.name
#   pattern        = "{ $.requestId = * }"

#   metric_transformation {
#     name          = "LoggedInvocations"
#     namespace     = "AgenticBaseline/Logging"
#     value         = "1"
#     default_value = "0"
#   }
# }