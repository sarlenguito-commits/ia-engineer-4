import pytest
from fakes import FakeEmbeddings, FakeIndex
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

from ingest import EmbeddingMismatchError
from retriever import MAX_CONSULTA, BM25WithMatches, EmptyIndexError, RAGSystem, tokenize


def ids(documentos):
    return [d.metadata["id"] for d in documentos]


@pytest.mark.parametrize("textos", [["namespace cliente"], ["namespace cliente", "pydantic esquema"]])
def test_bm25_encuentra_coincidencias_con_corpus_chico(textos):
    documentos = [Document(page_content=t) for t in textos]
    recuperador = BM25WithMatches.from_documents(documentos, preprocess_func=tokenize, k=1)
    assert recuperador.invoke("namespace") == [documentos[0]]
    assert recuperador.invoke("zanahoria") == []


@pytest.mark.parametrize("peso,modo", [(1, "bm25"), (0, "vector")])
def test_extremos_del_peso_solo_invocan_el_recuperador_elegido(system, index, monkeypatch, peso, modo):
    system.settings.bm25_weight = peso
    esperado = ids(system.search("field_validator", modo=modo))
    def prohibido(*args):
        raise AssertionError("Se construyó el recuperador de peso cero")
    monkeypatch.setattr(system, "_semantic" if peso == 1 else "_lexical", prohibido)
    consultas = len(index.queries)
    assert ids(system.search("field_validator")) == esperado
    assert len(index.queries) - consultas == (0 if peso == 1 else 1)


def test_bm25_se_construye_una_vez_por_categoria(system, monkeypatch):
    construir = BM25WithMatches.from_documents
    llamadas = []
    def contar(*args, **kwargs):
        llamadas.append(1)
        return construir(*args, **kwargs)
    monkeypatch.setattr(BM25WithMatches, "from_documents", contar)
    for categoria in (None, "fundamentos", "bases-vectoriales"):
        primero = system.build_retriever("bm25", categoria)
        system.search("namespace esquema", "bm25", categoria)
        assert system.build_retriever("bm25", categoria) is primero
    assert len(llamadas) == 3


def test_tokenize_quita_tildes_signos_y_palabras_vacias():
    assert tokenize("¿Para qué sirve with_retry en la cadena?") == ["sirve", "with_retry", "cadena"]


def test_carga_el_corpus_desde_el_indice(system):
    assert ids(system.documents) == ["indices.md#0", "reintentos.md#0", "validacion.md#0"]
    assert system.documents[0].metadata["pagina"] == 1
    assert isinstance(system.documents[0].metadata["pagina"], int)
    assert "text" not in system.documents[0].metadata


@pytest.mark.parametrize("modo", ["hibrido", "bm25", "vector"])
def test_la_seccion_vuelve_como_entero_en_todos_los_modos(system, modo):
    for documento in system.search("namespace propio de cada cliente", modo=modo):
        assert type(documento.metadata["pagina"]) is int
        assert type(documento.metadata["fragmento"]) is int


def test_hibrido_usa_ensemble_con_bm25_y_vectorial(system):
    retriever = system.build_retriever()
    assert isinstance(retriever, EnsembleRetriever)
    assert isinstance(retriever.retrievers[0], BM25Retriever)
    assert retriever.weights == [0.5, 0.5]


def test_el_hibrido_no_repite_fragmentos(system):
    resultado = ids(system.search("with_retry espera exponencial"))
    assert resultado[0] == "reintentos.md#0"
    assert len(resultado) == len(set(resultado))


def test_bm25_solo_devuelve_lo_que_comparte_palabras(system):
    assert ids(system.search("field_validator", modo="bm25")) == ["validacion.md#0"]
    assert system.search("zanahoria", modo="bm25") == []


def test_vectorial_descarta_lo_que_no_llega_al_umbral(index, settings):
    estricto = settings.model_copy(update={"min_score": 0.99})
    sistema = RAGSystem(index, FakeEmbeddings(), estricto)
    assert sistema.search("with_retry", modo="vector") == []


def test_sin_relacion_no_devuelve_nada(system):
    assert system.search("zanahoria") == []


def test_el_vectorial_informa_la_similitud(system):
    primero = system.search("namespace del cliente", modo="vector")[0]
    assert 0 < primero.metadata["similitud"] <= 1


def test_respeta_top_k(index, settings):
    sistema = RAGSystem(index, FakeEmbeddings(), settings.model_copy(update={"top_k": 1, "min_score": 0.0}))
    assert len(sistema.search("cadena datos logs cliente")) == 1


def test_filtro_por_categoria(system, index):
    resultado = system.search("datos del cliente y su esquema", categoria="bases-vectoriales")
    assert {d.metadata["categoria"] for d in resultado} == {"bases-vectoriales"}
    assert index.queries[-1]["filter"] == {"categoria": {"$eq": "bases-vectoriales"}}
    assert index.queries[-1]["namespace"] == "apuntes"


def test_categoria_inexistente(system):
    with pytest.raises(ValueError, match="Opciones: bases-vectoriales, fundamentos"):
        system.search("datos", categoria="nada")


def test_modo_inexistente(system):
    with pytest.raises(ValueError, match="Modo desconocido"):
        system.search("datos", modo="magia")


def test_consulta_vacia(system):
    with pytest.raises(ValueError, match="vacía"):
        system.search("   ")


def test_consulta_en_el_limite(system):
    system.search("a" * MAX_CONSULTA)


def test_consulta_demasiado_larga(system):
    with pytest.raises(ValueError, match="no puede superar 1000"):
        system.search("a" * (MAX_CONSULTA + 1))


def test_indice_vacio(settings):
    with pytest.raises(EmptyIndexError, match="correr primero ingest.py"):
        RAGSystem(FakeIndex(), FakeEmbeddings(), settings)


def test_no_consulta_con_otro_modelo(index, settings):
    otro = settings.model_copy(update={"embedding_model": "otro-modelo"})
    with pytest.raises(EmbeddingMismatchError, match="otro-modelo"):
        RAGSystem(index, FakeEmbeddings(), otro)
