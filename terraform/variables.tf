variable "aws_region" {
  description = "Target AWS region"
  type        = string
  default     = "us-east-1"
}

variable "bedrock_model_id" {
  description = "Bedrock foundation model ID"
  type        = string
  default     = "anthropic.claude-3-sonnet-20240229-v1:0"
}

variable "bedrock_monthly_budget_usd" {
  description = "Monthly Bedrock spend budget in USD for alerts"
  type        = number
  default     = 50
}

variable "alert_email" {
  description = "Email address for Bedrock spend alerts (SNS subscription)"
  type        = string
  default     = ""
}