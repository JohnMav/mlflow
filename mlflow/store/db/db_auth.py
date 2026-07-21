"""Passwordless / workload-identity authentication for the SQLAlchemy backend store.

When enabled via ``MLFLOW_BACKEND_STORE_AUTH_MODE``, MLflow injects a short-lived cloud IAM
auth token as the database password on every new connection, instead of requiring a static
password in the backend store URI. This lets the tracking server authenticate to a managed
Postgres/MySQL backend using a workload identity (EKS IRSA / Pod Identity, GKE Workload
Identity, AKS Workload Identity) with no password secret.

A SQLAlchemy ``do_connect`` event listener is used so the token is refreshed on each new
physical connection, keeping the (password-less) engine cache key stable while tokens rotate.
"""

import logging

import sqlalchemy

from mlflow.environment_variables import MLFLOW_BACKEND_STORE_AUTH_REGION
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import INVALID_PARAMETER_VALUE

_logger = logging.getLogger(__name__)

_DEFAULT_PORTS = {"postgresql": 5432, "mysql": 3306}

# OAuth2 scope for GCP Cloud SQL IAM database authentication.
_GCP_SQL_LOGIN_SCOPE = "https://www.googleapis.com/auth/sqlservice.login"
# Entra ID scope for Azure Database for PostgreSQL / MySQL flexible servers.
_AZURE_OSSRDBMS_SCOPE = "https://ossrdbms-aad.database.windows.net/.default"


def _require_username(url: sqlalchemy.engine.URL) -> str:
    if not url.username:
        raise MlflowException(
            "Passwordless backend store authentication requires a database username in the "
            "backend store URI (e.g. 'postgresql://mlflow_user@host:5432/mlflow'), but none was "
            "found.",
            error_code=INVALID_PARAMETER_VALUE,
        )
    return url.username


def _import_error(mode: str, package: str, extra: str) -> MlflowException:
    return MlflowException(
        f"Passwordless backend store authentication mode '{mode}' requires the '{package}' "
        f"package, which is not installed. Install it with `pip install mlflow[{extra}]` or "
        f"`pip install {package}`.",
        error_code=INVALID_PARAMETER_VALUE,
    )


def _aws_iam_token(url: sqlalchemy.engine.URL) -> str:
    try:
        import boto3
    except ImportError as e:
        raise _import_error("aws-iam", "boto3", "db-auth") from e

    region = MLFLOW_BACKEND_STORE_AUTH_REGION.get()
    client = boto3.client("rds", region_name=region)
    port = url.port or _DEFAULT_PORTS[url.get_backend_name()]
    return client.generate_db_auth_token(
        DBHostname=url.host,
        Port=port,
        DBUsername=url.username,
        Region=region or client.meta.region_name,
    )


def _gcp_iam_token(url: sqlalchemy.engine.URL) -> str:
    try:
        import google.auth
        import google.auth.transport.requests
    except ImportError as e:
        raise _import_error("gcp-iam", "google-auth", "db-auth") from e

    credentials, _ = google.auth.default(scopes=[_GCP_SQL_LOGIN_SCOPE])
    credentials.refresh(google.auth.transport.requests.Request())
    return credentials.token


def _azure_token(url: sqlalchemy.engine.URL) -> str:
    try:
        from azure.identity import DefaultAzureCredential
    except ImportError as e:
        raise _import_error("azure", "azure-identity", "db-auth") from e

    credential = DefaultAzureCredential()
    return credential.get_token(_AZURE_OSSRDBMS_SCOPE).token


_TOKEN_PROVIDERS = {
    "aws-iam": _aws_iam_token,
    "gcp-iam": _gcp_iam_token,
    "azure": _azure_token,
}


def get_auth_token(mode: str, url: sqlalchemy.engine.URL) -> str:
    """Return a short-lived database auth token for the given provider ``mode`` and DB ``url``."""
    provider = _TOKEN_PROVIDERS.get(mode)
    if provider is None:
        valid = ", ".join(sorted(_TOKEN_PROVIDERS))
        raise MlflowException(
            f"Invalid MLFLOW_BACKEND_STORE_AUTH_MODE value: {mode!r}. Must be one of: {valid}.",
            error_code=INVALID_PARAMETER_VALUE,
        )
    _require_username(url)
    return provider(url)


def register_passwordless_auth(engine: sqlalchemy.engine.Engine, mode: str) -> None:
    """Register a ``do_connect`` listener that injects a fresh auth token as the DB password.

    The listener runs on every new physical connection, so tokens are refreshed as the connection
    pool opens connections. Setting ``cparams["password"]`` works for both the psycopg2 (Postgres)
    and PyMySQL (MySQL) DBAPI drivers.
    """
    url = engine.url

    @sqlalchemy.event.listens_for(engine, "do_connect")
    def _provide_token(dialect, conn_rec, cargs, cparams):
        cparams["password"] = get_auth_token(mode, url)

    _logger.info("Enabled passwordless backend store authentication (mode=%s)", mode)
