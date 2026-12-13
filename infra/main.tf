# AWS resources for Agentic Data Layer: a private bucket for the original uploads and an IAM policy
# that lets the app read/write it and call the Bedrock models. Attach the policy to the role or
# user the app runs as (optional: pass attach_to_role).
#
#   cd infra && terraform init && terraform apply -var bucket_name=my-agentic-data-layer-uploads
#
# Bedrock model access itself is enabled once per account in the Bedrock console.

terraform {
  required_version = ">= 1.5"
  required_providers {
    aws = { source = "hashicorp/aws", version = ">= 5.0" }
  }
}

variable "region" {
  type    = string
  default = "us-east-1"
}

variable "bucket_name" {
  type        = string
  description = "Globally unique name for the uploads bucket."
}

variable "prefix" {
  type    = string
  default = "agentic-data-layer/uploads"
}

variable "attach_to_role" {
  type        = string
  default     = ""
  description = "Name of an existing IAM role to attach the policy to (e.g. an ECS task role). Empty: attach nothing."
}

variable "upload_retention_days" {
  type        = number
  default     = 0
  description = "Delete original uploads after this many days. 0 keeps them."
}

provider "aws" {
  region = var.region
}

resource "aws_s3_bucket" "uploads" {
  bucket = var.bucket_name
}

resource "aws_s3_bucket_public_access_block" "uploads" {
  bucket                  = aws_s3_bucket.uploads.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_server_side_encryption_configuration" "uploads" {
  bucket = aws_s3_bucket.uploads.id
  rule {
    apply_server_side_encryption_by_default { sse_algorithm = "AES256" }
  }
}

resource "aws_s3_bucket_ownership_controls" "uploads" {
  bucket = aws_s3_bucket.uploads.id
  rule { object_ownership = "BucketOwnerEnforced" }
}

resource "aws_s3_bucket_lifecycle_configuration" "uploads" {
  count  = var.upload_retention_days > 0 ? 1 : 0
  bucket = aws_s3_bucket.uploads.id
  rule {
    id     = "expire-uploads"
    status = "Enabled"
    filter { prefix = "${var.prefix}/" }
    expiration { days = var.upload_retention_days }
  }
}

data "aws_iam_policy_document" "app" {
  statement {
    sid     = "InvokeExtractionAndEmbeddingModels"
    # Scope these down to the exact model and inference-profile ARNs you enable.
    actions = ["bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream"]
    resources = [
      "arn:aws:bedrock:*::foundation-model/*",
      "arn:aws:bedrock:*:*:inference-profile/*",
      "arn:aws:bedrock:*::foundation-model/amazon.titan-embed-text-v2:0",
    ]
  }
  statement {
    sid       = "KeepOriginalsInS3"
    actions   = ["s3:PutObject", "s3:GetObject"]
    resources = ["${aws_s3_bucket.uploads.arn}/${var.prefix}/*"]
  }
}

resource "aws_iam_policy" "app" {
  name   = "agentic-data-layer-app"
  policy = data.aws_iam_policy_document.app.json
}

resource "aws_iam_role_policy_attachment" "app" {
  count      = var.attach_to_role == "" ? 0 : 1
  role       = var.attach_to_role
  policy_arn = aws_iam_policy.app.arn
}

output "env" {
  description = "Lines to put in .env"
  value       = "AWS_REGION=${var.region}\nADL_S3_BUCKET=${aws_s3_bucket.uploads.bucket}\nADL_S3_PREFIX=${var.prefix}"
}

output "policy_arn" {
  value = aws_iam_policy.app.arn
}
