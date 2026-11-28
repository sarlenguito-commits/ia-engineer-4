import importlib

import pytest
from fakes import FakeEmbeddings
from pinecone.exceptions import PineconeApiException, UnauthorizedException
from urllib3.exceptions import MaxRetryError

SCRIPTS = ["setup_index", "ingest", "ejemplo", "evaluate"]


class FailingClient:
    def __init__(self, error):
        self.error = error

    def has_index(self, name):
        raise self.error


@pytest.mark.parametrize("script", SCRIPTS)
@pytest.mark.parametrize(
    "error,mensaje",
    [
        (UnauthorizedException(status=401, reason="Unauthorized"), "Pinecone rechazó la clave"),
        (PineconeApiException(status=500, reason="Internal Server Error"), "error: Internal Server Error"),
        (MaxRetryError(None, "/indexes"), "No se pudo conectar con Pinecone"),
    ],
)
def test_un_error_de_pinecone_se_explica_sin_traceback(script, error, mensaje, monkeypatch, caplog):
    modulo = importlib.import_module(script)
    monkeypatch.setenv("PINECONE_API_KEY", "clave-falsa")
    monkeypatch.setattr("sys.argv", [f"{script}.py"])
    monkeypatch.setattr(modulo, "connect", lambda clave: FailingClient(error))
    monkeypatch.setattr(modulo, "build_embeddings", lambda settings: FakeEmbeddings())
    assert modulo.main() == 1
    assert mensaje in caplog.text
    assert "clave-falsa" not in caplog.text
