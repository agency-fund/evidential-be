"""The environment variables that point the integration tests at cloud data warehouses, and markers that skip a test
when the variables it needs are unset.

Developer environments set them in .env. CI sets them from GitHub secrets and variables named XNGIN_CI_*.
"""

import os

import pytest

# Path of a key for a service account that may run BigQuery jobs and create datasets in its project. Tests create
# their datasets in that project, and delete them afterwards.
GCP_CREDENTIALS_VAR = "XNGIN_DEVDWH_GCP_CREDENTIALS"

# Path of a key for a second service account in the same project, which may run BigQuery jobs but read no dataset.
GCP_CREDENTIALS_RESTRICTED_VAR = "XNGIN_DEVDWH_GCP_CREDENTIALS_RESTRICTED"

# The BigQuery location that tests create their datasets in.
GCP_BQ_LOCATION_VAR = "XNGIN_DEVDWH_GCP_BQ_LOCATION"

# A Redshift user that may create schemas, with sslmode=verify-full.
AWS_RS_DSN_VAR = "XNGIN_DEVDWH_AWS_REDSHIFT_DSN"

# The S3 bucket that Redshift COPY files are staged in, writable with the AWS credentials in the environment.
AWS_BUCKET_VAR = "XNGIN_DEVDWH_AWS_BUCKET"

# The ARN of the role that Redshift assumes to read the bucket.
AWS_RS_IAM_ROLE_VAR = "XNGIN_DEVDWH_AWS_REDSHIFT_IAM_ROLE"

# An empty value, which CI passes for an unset GitHub variable, also selects the default.
GCP_BQ_LOCATION = os.environ.get(GCP_BQ_LOCATION_VAR) or "us-west1"


def _skip_unless_set(*names: str, tests: str) -> pytest.MarkDecorator:
    *others, last = names
    listed = f"{', '.join(others)} and {last}" if others else last
    return pytest.mark.skipif(
        not all(os.environ.get(name) for name in names),
        reason=f"{listed} {'are' if others else 'is'} required for {tests}",
    )


skip_unless_gcp_credentials = _skip_unless_set(GCP_CREDENTIALS_VAR, tests="BigQuery integration tests")

skip_unless_gcp_restricted_credentials = _skip_unless_set(
    GCP_CREDENTIALS_RESTRICTED_VAR, tests="BigQuery permission tests"
)

skip_unless_aws_redshift = _skip_unless_set(AWS_RS_DSN_VAR, tests="Redshift integration tests")

# For tests that load data into Redshift, which also stages it in S3.
skip_unless_aws_redshift_loading = _skip_unless_set(
    AWS_RS_DSN_VAR, AWS_BUCKET_VAR, AWS_RS_IAM_ROLE_VAR, tests="Redshift integration tests"
)
