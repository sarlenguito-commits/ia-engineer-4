import json
import socket

import pytest
from fakes import CATEGORIAS, DOCUMENTOS, FakeEmbeddings, FakePinecone, words

from config import Settings
from ingest import ingest
from retriever import RAGSystem


@pytest.fixture(scope="session", autouse=True)
def offline_tests():
    connect = socket.socket.connect

    def deny_network(*args, **kwargs):
        raise AssertionError("Los tests no pueden acceder a la red")

    def local_connect(connection, address):
        if isinstance(address, tuple) and address[0] in {"127.0.0.1", "::1"}:
            return connect(connection, address)
        deny_network()

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("HF_HUB_OFFLINE", "1")
        patch.setenv("HF_HUB_DISABLE_TELEMETRY", "1")
        patch.setattr(socket.socket, "connect", local_connect)
        patch.setattr(socket, "getaddrinfo", deny_network)
        patch.setattr("config.load_dotenv", lambda *args, **kwargs: None)
        yield


@pytest.fixture
def settings(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    for nombre, texto in DOCUMENTOS.items():
        (data / nombre).write_text(texto, encoding="utf-8")
    categorias = tmp_path / "categorias.json"
    categorias.write_text(json.dumps(CATEGORIAS), encoding="utf-8")
    return Settings(
        data_dir=data,
        categorias_path=categorias,
        golden_path=tmp_path / "golden_set.json",
        embedding_cache_dir=tmp_path / "cache",
        batch_size=2,
        min_score=0.1,
    )


@pytest.fixture
def embeddings():
    return FakeEmbeddings()


@pytest.fixture
def client():
    return FakePinecone()


@pytest.fixture
def index(client, settings, embeddings):
    ingest(client, settings, embeddings, length_function=words)
    return client.Index(settings.index_name)


@pytest.fixture
def system(index, settings, embeddings):
    return RAGSystem(index, embeddings, settings)
