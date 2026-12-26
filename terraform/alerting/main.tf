# ---------------------------------------------------------------------------
# Alerting: SNS topic + AWS Budgets for monthly Bedrock spend
# ---------------------------------------------------------------------------
resource "aws_sns_topic" "bedrock_alerts" {
  name = "agentic-baseline-bedrock-alerts"
}

resource "aws_sns_topic_subscription" "email_alert" {
  topic_arn = aws_sns_topic.bedrock_alerts.arn
  protocol  = "email"
  endpoint  = var.alert_email
}

resource "aws_budgets_budget" "bedrock_monthly" {
  name             = "agentic-baseline-bedrock-monthly"
  budget_type      = "COST"
  limit_amount     = var.bedrock_monthly_budget_usd
  limit_unit       = "USD"
  time_unit        = "MONTHLY"
  time_period_start       = "2026-01-01_15:04"
  cost_filter {
    name   = "Service"
    values = ["Amazon Bedrock"]
  }

  notification {
    comparison_operator = "GREATER_THAN"
    threshold           = 80
    threshold_type      = "PERCENTAGE"
    notification_type   = "ACTUAL"
    subscriber_email_addresses = [var.alert_email]
    subscriber_sns_topic_arns  = [aws_sns_topic.bedrock_alerts.arn]
  }

  notification {
    comparison_operator = "GREATER_THAN"
    threshold           = 100
    threshold_type      = "PERCENTAGE"
    notification_type   = "ACTUAL"
    subscriber_email_addresses = [var.alert_email]
    subscriber_sns_topic_arns  = [aws_sns_topic.bedrock_alerts.arn]
  }
}

output "sns_topic_arn" {
  value = aws_sns_topic.bedrock_alerts.arn
}

resource "aws_cloudwatch_metric_alarm" "estimated_charges" {
  provider             = aws.useast1
  alarm_name           = "agentic-baseline-estimated-charges"
  comparison_operator  = "GreaterThanThreshold"
  evaluation_periods   = 1
  metric_name          = "EstimatedCharges"
  namespace            = "AWS/Billing"
  period               = 21600
  statistic            = "Maximum"
  threshold            = var.estimated_charges_threshold_usd
  treat_missing_data   = "notBreaching"
  alarm_actions        = [aws_sns_topic.bedrock_alerts.arn]

  dimensions = {
    Currency = "USD"
  }
}