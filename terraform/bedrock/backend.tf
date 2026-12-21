terraform {
  backend "s3" {
    bucket         = "tf-state-agentic-baseline"
    key            = "prod/agentic-baseline/bedrock.tfstate"
    encrypt        = true
    dynamodb_table = "terraform-lock-table-agentic-baseline"
  }
}
