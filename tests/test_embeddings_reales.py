import os

import pytest
from fakes import FakePinecone

from config import load_settings
from embeddings import build_embeddings
from ingest import ingest, load_categories, load_documents, split_documents
from retriever import RAGSystem, tokenize

SETTINGS = load_settings(
    {"EMBEDDING_CACHE_DIR": os.environ["EMBEDDING_CACHE_DIR"]} if "EMBEDDING_CACHE_DIR" in os.environ else {}
)

pytestmark = pytest.mark.skipif(
    not any(SETTINGS.embedding_cache_dir.glob("**/*.onnx")),
    reason="el modelo de embeddings no está descargado",
)


@pytest.fixture(scope="module")
def modelo():
    return build_embeddings(SETTINGS)


def test_ningun_fragmento_se_trunca(modelo):
    fragmentos = split_documents(
        load_documents(SETTINGS.data_dir), load_categories(SETTINGS.categorias_path), SETTINGS, modelo.count_tokens
    )
    assert len(fragmentos) > 25
    assert max(modelo.count_tokens(f.page_content) for f in fragmentos) <= modelo.max_tokens - 2


def test_recupera_con_el_modelo_real(modelo):
    client = FakePinecone()
    ingest(client, SETTINGS, modelo)
    sistema = RAGSystem(client.Index(SETTINGS.index_name), modelo, SETTINGS)
    fuentes = [d.metadata["fuente"] for d in sistema.search("¿Qué es Reciprocal Rank Fusion?")]
    assert "busqueda-hibrida-bm25-y-rrf.md" in fuentes


def test_vector_recupera_una_parafrasis_sin_terminos_clave(modelo):
    consulta = "¿Cómo hago para volver a probar algo que falló dejando pasar más tiempo entre cada vez?"
    assert not set(tokenize(consulta)).intersection({"with_retry", "reintentos", "backoff", "resiliencia", "logs"})
    client = FakePinecone()
    ingest(client, SETTINGS, modelo)
    sistema = RAGSystem(client.Index(SETTINGS.index_name), modelo, SETTINGS)
    fuentes = [d.metadata["fuente"] for d in sistema.search(consulta, modo="vector")]
    assert "resiliencia-y-logs.md" in fuentes
