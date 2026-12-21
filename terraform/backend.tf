terraform {
  backend "s3" {
    bucket         = "tf-state-agentic-baseline" # must be globally unique; change if taken
    key            = "prod/agentic-baseline/terraform.tfstate"
    aws_region     = "us-east-1"
    encrypt        = true # SSE-KMS via bootstrap module
    dynamodb_table = "terraform-lock-table-agentic-baseline"
  }
}