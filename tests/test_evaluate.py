import json

import pytest

from config import BASE_DIR, load_settings
from evaluate import GoldenSetError, calibrate, load_golden_set, precision_at_k, precision_ceiling, recall_at_k, run
from langchain_core.documents import Document
from ingest import load_categories, load_documents
from schemas import CasoGolden

PREGUNTAS = [
    ("with_retry espera exponencial", "reintentos.md"),
    ("intento registrado en logs", "reintentos.md"),
    ("field_validator esquema", "validacion.md"),
    ("namespace propio del cliente", "indices.md"),
    ("zanahoria", "indices.md"),
]


def casos():
    return [CasoGolden(pregunta=p, documento_id_esperado=d) for p, d in PREGUNTAS]


def escribir(settings, contenido):
    settings.golden_path.write_text(contenido, encoding="utf-8")


def test_recall_y_precision():
    fuentes = ["a.md", "b.md", "a.md", "c.md", "d.md"]
    assert recall_at_k(fuentes, "a.md") == 1.0
    assert recall_at_k(fuentes, "z.md") == 0.0
    assert precision_at_k(fuentes, "a.md", 5) == 0.4
    assert precision_at_k(["a.md"], "a.md", 5) == 0.2


def test_carga_el_golden_set(settings):
    escribir(settings, json.dumps([{"pregunta": p, "documento_id_esperado": d} for p, d in PREGUNTAS]))
    assert load_golden_set(settings) == casos()


@pytest.mark.parametrize(
    "contenido,mensaje",
    [
        ("no es json", "no es un JSON válido"),
        (json.dumps([{"pregunta": "a"}]), "falta el campo 0.documento_id_esperado"),
        (json.dumps([{"pregunta": "a", "documento_id_esperado": "b", "extra": 1}]), "sobra el campo 0.extra"),
        (json.dumps([{"pregunta": "a", "documento_id_esperado": "b"}] * 4), "al menos 5 preguntas; tiene 4"),
    ],
)
def test_golden_set_invalido(settings, contenido, mensaje):
    escribir(settings, contenido)
    with pytest.raises(GoldenSetError, match=mensaje):
        load_golden_set(settings)


def test_precision_maxima_posible(system):
    assert precision_ceiling(system, casos()) == pytest.approx(0.2)


def test_documento_esperado_que_no_existe(system):
    with pytest.raises(GoldenSetError, match="nada.md"):
        precision_ceiling(system, [CasoGolden(pregunta="a", documento_id_esperado="nada.md")])


def test_reporte_de_los_tres_modos(system):
    reporte = run(system, casos())
    assert "Recall@5" in reporte and "Precision@5" in reporte
    for modo in ("hibrido", "bm25", "vector"):
        assert f"{modo:10}       0.80" in reporte
        assert f"top 5 ({modo}):\n  - zanahoria (esperado: indices.md)" in reporte
    assert "Calibración del umbral vectorial" in reporte


def test_calibracion_usa_todos_los_fragmentos_sin_umbral(system, tmp_path, monkeypatch):
    ruta = tmp_path / "ajenas.json"
    ruta.write_text(json.dumps(["pregunta ajena"]), encoding="utf-8")
    system.settings.preguntas_ajenas_path = ruta
    system.settings.min_score = 0.9
    llamadas = []
    def buscar(consulta, k):
        llamadas.append((consulta, k))
        if consulta == "pregunta ajena":
            return [(Document(page_content="", metadata={"fuente": "otro.md"}), 0.23)]
        return [
            (Document(page_content="", metadata={"fuente": "reintentos.md"}), 0.30),
            (Document(page_content="", metadata={"fuente": "indices.md"}), 0.60),
            (Document(page_content="", metadata={"fuente": "indices.md"}), 0.10),
        ]
    monkeypatch.setattr(system.store, "similarity_search_with_score", buscar)
    reporte = calibrate(system, [
        CasoGolden(pregunta="primera", documento_id_esperado="reintentos.md"),
        CasoGolden(pregunta="segunda", documento_id_esperado="indices.md"),
    ])
    assert "MIN_SCORE configurado: 0.9000" in reporte
    assert "golden set: 0.3000" in reporte
    assert "preguntas ajenas: 0.2300" in reporte
    assert llamadas == [("primera", 3), ("segunda", 3), ("pregunta ajena", 3)]


def test_el_golden_set_del_repo_apunta_a_documentos_que_existen():
    settings = load_settings({})
    fuentes = {d.metadata["fuente"] for d in load_documents(BASE_DIR / "data")}
    esperados = {c.documento_id_esperado for c in load_golden_set(settings)}
    assert esperados <= fuentes
    assert set(load_categories(settings.categorias_path)) == fuentes
