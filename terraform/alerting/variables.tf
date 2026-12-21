variable "alert_email" {
  description = "Email address for Bedrock spend alerts (SNS subscription)"
  type        = string
  default     = ""
}

variable "bedrock_monthly_budget_usd" {
  description = "Monthly Bedrock spend budget in USD for alerts"
  type        = number
  default     = 50
}

variable "aws_region" {
  description = "Target AWS region"
  type        = string
  default     = "us-east-1"
}