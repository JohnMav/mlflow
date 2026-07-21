from unittest import mock

import pytest
import sqlalchemy

from mlflow.exceptions import MlflowException
from mlflow.store.db import db_auth


def test_get_auth_token_invalid_mode():
    url = sqlalchemy.engine.make_url("postgresql://user@host:5432/db")
    with pytest.raises(MlflowException, match="Invalid MLFLOW_BACKEND_STORE_AUTH_MODE"):
        db_auth.get_auth_token("not-a-mode", url)


@pytest.mark.parametrize("mode", ["aws-iam", "gcp-iam", "azure"])
def test_get_auth_token_requires_username(mode):
    url = sqlalchemy.engine.make_url("postgresql://host:5432/db")
    with pytest.raises(MlflowException, match="requires a database username"):
        db_auth.get_auth_token(mode, url)


def test_aws_iam_token(monkeypatch):
    monkeypatch.setenv("MLFLOW_BACKEND_STORE_AUTH_REGION", "us-west-2")
    url = sqlalchemy.engine.make_url("postgresql://mlflow_user@my-db.rds.amazonaws.com:5432/mlflow")
    mock_client = mock.Mock()
    mock_client.generate_db_auth_token.return_value = "aws-token"
    mock_boto3 = mock.Mock()
    mock_boto3.client.return_value = mock_client
    with mock.patch.dict("sys.modules", {"boto3": mock_boto3}):
        token = db_auth.get_auth_token("aws-iam", url)

    assert token == "aws-token"
    mock_boto3.client.assert_called_once_with("rds", region_name="us-west-2")
    mock_client.generate_db_auth_token.assert_called_once_with(
        DBHostname="my-db.rds.amazonaws.com",
        Port=5432,
        DBUsername="mlflow_user",
        Region="us-west-2",
    )


def test_aws_iam_token_default_port(monkeypatch):
    monkeypatch.delenv("MLFLOW_BACKEND_STORE_AUTH_REGION", raising=False)
    url = sqlalchemy.engine.make_url("mysql+pymysql://mlflow_user@host/mlflow")
    mock_client = mock.Mock()
    mock_client.generate_db_auth_token.return_value = "aws-token"
    mock_client.meta.region_name = "eu-central-1"
    mock_boto3 = mock.Mock()
    mock_boto3.client.return_value = mock_client
    with mock.patch.dict("sys.modules", {"boto3": mock_boto3}):
        db_auth.get_auth_token("aws-iam", url)

    mock_client.generate_db_auth_token.assert_called_once_with(
        DBHostname="host",
        Port=3306,
        DBUsername="mlflow_user",
        Region="eu-central-1",
    )


def test_gcp_iam_token():
    url = sqlalchemy.engine.make_url("postgresql://mlflow_user@host:5432/mlflow")
    mock_credentials = mock.Mock(token="gcp-token")
    mock_google = mock.Mock()
    mock_google.auth.default.return_value = (mock_credentials, "project")
    modules = {
        "google": mock_google,
        "google.auth": mock_google.auth,
        "google.auth.transport": mock_google.auth.transport,
        "google.auth.transport.requests": mock_google.auth.transport.requests,
    }
    with mock.patch.dict("sys.modules", modules):
        token = db_auth.get_auth_token("gcp-iam", url)

    assert token == "gcp-token"
    mock_google.auth.default.assert_called_once_with(scopes=[db_auth._GCP_SQL_LOGIN_SCOPE])
    mock_credentials.refresh.assert_called_once()


def test_azure_token():
    url = sqlalchemy.engine.make_url("postgresql://mlflow_user@host:5432/mlflow")
    mock_credential = mock.Mock()
    mock_credential.get_token.return_value = mock.Mock(token="azure-token")
    mock_identity = mock.Mock()
    mock_identity.DefaultAzureCredential.return_value = mock_credential
    with mock.patch.dict("sys.modules", {"azure": mock.Mock(), "azure.identity": mock_identity}):
        token = db_auth.get_auth_token("azure", url)

    assert token == "azure-token"
    mock_credential.get_token.assert_called_once_with(db_auth._AZURE_OSSRDBMS_SCOPE)


def test_aws_iam_token_missing_boto3():
    url = sqlalchemy.engine.make_url("postgresql://mlflow_user@host:5432/mlflow")
    with mock.patch.dict("sys.modules", {"boto3": None}):
        with pytest.raises(MlflowException, match="requires the 'boto3' package"):
            db_auth.get_auth_token("aws-iam", url)


def test_register_passwordless_auth_injects_token():
    engine = mock.Mock()
    engine.url = sqlalchemy.engine.make_url("postgresql://mlflow_user@host:5432/mlflow")
    captured = {}

    def fake_listens_for(target, event_name):
        def decorator(fn):
            captured["target"] = target
            captured["event"] = event_name
            captured["fn"] = fn
            return fn

        return decorator

    with (
        mock.patch("sqlalchemy.event.listens_for", side_effect=fake_listens_for),
        mock.patch(
            "mlflow.store.db.db_auth.get_auth_token", return_value="the-token"
        ) as mock_get_token,
    ):
        db_auth.register_passwordless_auth(engine, "aws-iam")

        assert captured["target"] is engine
        assert captured["event"] == "do_connect"

        cparams = {}
        captured["fn"](mock.Mock(), None, [], cparams)

    assert cparams["password"] == "the-token"
    mock_get_token.assert_called_once_with("aws-iam", engine.url)
