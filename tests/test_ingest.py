import json

import pytest
from fakes import CATEGORIAS, FakeEmbeddings, FakeIndex, words

from ingest import (
    EmbeddingMismatchError,
    IngestError,
    ingest,
    fetch_metadata,
    load_documents,
    locate_section,
    split_documents,
    wait_for_metadata,
)
from schemas import MetadataFragmento


def fragmentar(settings):
    return split_documents(load_documents(settings.data_dir), CATEGORIAS, settings, words)


def test_metadatos_de_cada_fragmento(settings):
    fragmentos = fragmentar(settings)
    assert [f.metadata["id"] for f in fragmentos] == ["indices.md#0", "reintentos.md#0", "validacion.md#0"]
    metadata = fragmentos[0].metadata
    assert (metadata["fuente"], metadata["categoria"], metadata["pagina"]) == ("indices.md", "bases-vectoriales", 1)
    MetadataFragmento(**metadata)


def test_ids_y_hash_deterministas(settings):
    assert [f.metadata for f in fragmentar(settings)] == [f.metadata for f in fragmentar(settings)]


def test_seccion_donde_empieza_el_fragmento():
    texto = "# Título\n\nintro\n\n## Uno\naaa\n\n## Dos\nbbb"
    assert locate_section(texto, 0) == (1, "Título")
    assert locate_section(texto, texto.index("aaa")) == (2, "Uno")
    assert locate_section(texto, texto.index("bbb")) == (3, "Dos")


def test_falta_la_categoria(settings):
    with pytest.raises(IngestError, match="Falta la categoría de"):
        split_documents(load_documents(settings.data_dir), {}, settings, words)


def test_carpeta_sin_documentos(tmp_path):
    with pytest.raises(IngestError, match="No hay archivos"):
        load_documents(tmp_path)


def test_primera_ingesta_sube_por_lotes_y_guarda_el_texto(client, settings, embeddings):
    resumen = ingest(client, settings, embeddings, length_function=words)
    index = client.Index(settings.index_name)
    assert resumen == {"subidos": 3, "sin_cambios": 0, "borrados": 0}
    assert index.upserts == [2, 1]
    registro = index.namespaces["apuntes"]["reintentos.md#0"]["metadata"]
    assert "with_retry" in registro["text"]


def test_segunda_ingesta_no_vuelve_a_calcular(client, index, settings):
    embeddings = FakeEmbeddings()
    resumen = ingest(client, settings, embeddings, length_function=words)
    assert resumen == {"subidos": 0, "sin_cambios": 3, "borrados": 0}
    assert embeddings.embedded == []


def test_solo_sube_el_documento_modificado(client, index, settings):
    (settings.data_dir / "validacion.md").write_text("# Validación\n\ntexto nuevo", encoding="utf-8")
    embeddings = FakeEmbeddings()
    resumen = ingest(client, settings, embeddings, length_function=words)
    assert resumen == {"subidos": 1, "sin_cambios": 2, "borrados": 0}
    assert embeddings.embedded == ["# Validación\n\ntexto nuevo"]


def test_borra_lo_que_ya_no_existe(client, index, settings):
    (settings.data_dir / "validacion.md").unlink()
    resumen = ingest(client, settings, FakeEmbeddings(), length_function=words)
    assert resumen == {"subidos": 0, "sin_cambios": 2, "borrados": 1}
    assert sorted(index.namespaces["apuntes"]) == ["indices.md#0", "reintentos.md#0"]


def test_cambiar_la_categoria_actualiza_el_registro(client, index, settings):
    nuevas = {**CATEGORIAS, "indices.md": "otra"}
    settings.categorias_path.write_text(json.dumps(nuevas), encoding="utf-8")
    assert ingest(client, settings, FakeEmbeddings(), length_function=words)["subidos"] == 1


def test_force_sube_todo(client, index, settings):
    assert ingest(client, settings, FakeEmbeddings(), force=True, length_function=words)["subidos"] == 3


def test_otro_modelo_de_embeddings_se_rechaza(client, index, settings):
    otro = settings.model_copy(update={"embedding_model": "otro-modelo"})
    with pytest.raises(EmbeddingMismatchError, match="otro-modelo"):
        ingest(client, otro, FakeEmbeddings(), length_function=words)
    assert ingest(client, otro, FakeEmbeddings(), force=True, length_function=words)["subidos"] == 3


def test_no_toca_otros_namespaces(client, index, settings):
    index.upsert([{"id": "ajeno#0", "values": [1.0], "metadata": {}}], namespace="otro")
    ingest(client, settings, FakeEmbeddings(), length_function=words)
    assert list(index.namespaces["otro"]) == ["ajeno#0"]


def test_chunk_size_mayor_que_el_modelo(client, settings, embeddings):
    grande = settings.model_copy(update={"chunk_size": 511})
    with pytest.raises(IngestError, match="no puede superar 510"):
        ingest(client, grande, embeddings)


def test_chunk_size_en_el_limite_del_modelo(client, settings, embeddings):
    justo = settings.model_copy(update={"chunk_size": 510})
    assert ingest(client, justo, embeddings)["subidos"] == 3


def test_si_pinecone_no_muestra_los_hashes_avisa():
    with pytest.raises(IngestError, match="3 fragmentos que no coinciden"):
        wait_for_metadata(FakeIndex(), "apuntes", {"a": "1", "b": "2", "c": "3"}, 2, timeout=0, pausa=0)


def test_espera_actualizaciones_sin_cambio_de_conteo(client, index, settings, monkeypatch):
    anterior = fetch_metadata(index, settings.namespace, settings.batch_size)
    index.update_delay = 2
    (settings.data_dir / "validacion.md").write_text("# Validación\n\ntexto nuevo", encoding="utf-8")
    pausas = []
    monkeypatch.setattr("ingest.time.sleep", lambda segundos: pausas.append(segundos))
    ingest(client, settings, FakeEmbeddings(), length_function=words)
    actual = fetch_metadata(index, settings.namespace, settings.batch_size)
    assert len(actual) == len(anterior)
    assert actual["validacion.md#0"]["hash"] != anterior["validacion.md#0"]["hash"]
    assert len(pausas) == 2


def test_la_espera_rechaza_hash_viejo_y_sobrantes(index, settings):
    esperados = {i: m["hash"] for i, m in fetch_metadata(index, settings.namespace, 2).items()}
    esperados["indices.md#0"] = "nuevo"
    esperados.pop("validacion.md#0")
    with pytest.raises(IngestError, match="2 fragmentos que no coinciden"):
        wait_for_metadata(index, settings.namespace, esperados, 2, timeout=0, pausa=0)


def test_fetch_metadata_recupera_todas_las_paginas(index, settings):
    index.page_size = 1
    registros = fetch_metadata(index, settings.namespace, 2)
    assert set(registros) == {"indices.md#0", "reintentos.md#0", "validacion.md#0"}
    assert all("hash" in metadata for metadata in registros.values())
