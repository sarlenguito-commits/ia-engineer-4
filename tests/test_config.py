import pytest

from config import ConfigError, load_api_key, load_settings


def test_valores_por_defecto():
    settings = load_settings({})
    assert (settings.index_name, settings.namespace, settings.region) == ("ia-engineer-4", "apuntes", "us-east-1")
    assert (settings.chunk_size, settings.chunk_overlap, settings.top_k, settings.batch_size) == (500, 50, 5, 100)
    assert settings.data_dir.name == "data"


def test_variables_de_entorno():
    settings = load_settings({"INDEX_NAME": "otro-indice", "TOP_K": "3", "BM25_WEIGHT": "0.3", "MIN_SCORE": " "})
    assert (settings.index_name, settings.top_k, settings.bm25_weight, settings.min_score) == ("otro-indice", 3, 0.3, 0.25)


def test_ruta_de_preguntas_ajenas():
    assert load_settings({}).preguntas_ajenas_path.name == "preguntas_ajenas.json"
    assert load_settings({"PREGUNTAS_AJENAS_PATH": "otras.json"}).preguntas_ajenas_path.name == "otras.json"


@pytest.mark.parametrize(
    "variable,valor",
    [("CHUNK_SIZE", "200"), ("CHUNK_SIZE", "800"), ("TOP_K", "1"), ("TOP_K", "10"), ("BATCH_SIZE", "200")],
)
def test_en_el_limite_se_acepta(variable, valor):
    load_settings({variable: valor})


@pytest.mark.parametrize(
    "variable,valor,mensaje",
    [
        ("CHUNK_SIZE", "199", "mayor o igual a 200"),
        ("CHUNK_SIZE", "801", "menor o igual a 800"),
        ("TOP_K", "0", "mayor o igual a 1"),
        ("TOP_K", "11", "menor o igual a 10"),
        ("BATCH_SIZE", "201", "menor o igual a 200"),
        ("BM25_WEIGHT", "1.1", "menor o igual a 1"),
        ("TOP_K", "cinco", "tiene que ser un número"),
        ("CHUNK_OVERLAP", "500", "menor que chunk_size"),
        ("INDEX_NAME", "Índice_Malo", "index_name"),
    ],
)
def test_fuera_de_rango_avisa_en_espanol(variable, valor, mensaje):
    with pytest.raises(ConfigError, match=mensaje):
        load_settings({variable: valor})


def test_clave_de_pinecone():
    clave = load_api_key({"PINECONE_API_KEY": " clave-falsa "})
    assert clave.get_secret_value() == "clave-falsa"
    assert "clave-falsa" not in repr(clave)


def test_falta_la_clave():
    with pytest.raises(ConfigError, match="Falta PINECONE_API_KEY"):
        load_api_key({})
