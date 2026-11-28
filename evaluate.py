import json
import logging
import sys
from collections import Counter

from pydantic import TypeAdapter, ValidationError

from config import ConfigError, Settings, load_api_key, load_settings
from embeddings import build_embeddings
from ingest import EmbeddingMismatchError
from retriever import MODOS, EmptyIndexError, RAGSystem
from schemas import CasoGolden, explicar_errores
from setup_index import PINECONE_ERRORS, IndexSetupError, connect, ensure_index, explain_pinecone_error

logger = logging.getLogger("rag")


class GoldenSetError(Exception):
    pass


def load_golden_set(settings: Settings) -> list[CasoGolden]:
    if not settings.golden_path.is_file():
        raise GoldenSetError(f"No existe el golden set: {settings.golden_path}")
    try:
        contenido = json.loads(settings.golden_path.read_text(encoding="utf-8"))
        casos = TypeAdapter(list[CasoGolden]).validate_python(contenido)
    except json.JSONDecodeError as error:
        raise GoldenSetError(f"El golden set no es un JSON válido: {error}") from error
    except ValidationError as error:
        raise GoldenSetError(f"Golden set inválido: {explicar_errores(error)}") from error
    if len(casos) < 5:
        raise GoldenSetError(f"El golden set necesita al menos 5 preguntas; tiene {len(casos)}")
    return casos


def recall_at_k(fuentes: list[str], esperado: str) -> float:
    return 1.0 if esperado in fuentes else 0.0


def precision_at_k(fuentes: list[str], esperado: str, k: int) -> float:
    return fuentes[:k].count(esperado) / k


def evaluate(sistema: RAGSystem, casos: list[CasoGolden], modo: str) -> dict:
    k = sistema.settings.top_k
    detalle = []
    for caso in casos:
        fuentes = [d.metadata["fuente"] for d in sistema.search(caso.pregunta, modo)]
        detalle.append(
            {
                "pregunta": caso.pregunta,
                "esperado": caso.documento_id_esperado,
                "recall": recall_at_k(fuentes, caso.documento_id_esperado),
                "precision": precision_at_k(fuentes, caso.documento_id_esperado, k),
                "fuentes": fuentes,
            }
        )
    return {
        "modo": modo,
        "recall": sum(d["recall"] for d in detalle) / len(detalle),
        "precision": sum(d["precision"] for d in detalle) / len(detalle),
        "detalle": detalle,
    }


def precision_ceiling(sistema: RAGSystem, casos: list[CasoGolden]) -> float:
    k = sistema.settings.top_k
    por_fuente = Counter(d.metadata["fuente"] for d in sistema.documents)
    desconocidos = sorted({c.documento_id_esperado for c in casos} - set(por_fuente))
    if desconocidos:
        raise GoldenSetError(f"El golden set nombra documentos que no están en el índice: {', '.join(desconocidos)}")
    return sum(min(por_fuente[c.documento_id_esperado], k) / k for c in casos) / len(casos)


def format_report(resultados: list[dict], casos: list[CasoGolden], techo: float, k: int, fragmentos: int) -> str:
    lineas = [
        "",
        f"Evaluación sobre {len(casos)} preguntas y {fragmentos} fragmentos",
        "",
        f"{'modo':10} {f'Recall@{k}':>10} {f'Precision@{k}':>13}",
    ]
    for r in resultados:
        lineas.append(f"{r['modo']:10} {r['recall']:>10.2f} {r['precision']:>13.2f}")
    lineas.append("")
    lineas.append(
        f"Precision@{k} máxima posible: {techo:.2f} (cada documento tiene menos fragmentos que lugares en el top)."
    )
    for r in resultados:
        fallas = [d for d in r["detalle"] if not d["recall"]]
        if fallas:
            lineas.append(f"\nSin el documento esperado en el top {k} ({r['modo']}):")
            lineas.extend(f"  - {d['pregunta']} (esperado: {d['esperado']})" for d in fallas)
    return "\n".join(lineas)


def run(sistema: RAGSystem, casos: list[CasoGolden]) -> str:
    techo = precision_ceiling(sistema, casos)
    resultados = [evaluate(sistema, casos, modo) for modo in MODOS]
    reporte = format_report(resultados, casos, techo, sistema.settings.top_k, len(sistema.documents))
    return reporte + "\n\n" + calibrate(sistema, casos)


def calibrate(sistema: RAGSystem, casos: list[CasoGolden]) -> str:
    ruta = sistema.settings.preguntas_ajenas_path
    try:
        preguntas = TypeAdapter(list[str]).validate_python(json.loads(ruta.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError, ValidationError) as error:
        raise GoldenSetError(f"No se pudieron cargar las preguntas ajenas: {ruta}") from error
    if not preguntas:
        raise GoldenSetError("Se necesita al menos una pregunta ajena para calibrar")
    k = len(sistema.documents)
    esperados = []
    for caso in casos:
        resultados = sistema.store.similarity_search_with_score(caso.pregunta, k=k)
        puntajes = [float(p) for d, p in resultados if d.metadata["fuente"] == caso.documento_id_esperado]
        if not puntajes:
            raise GoldenSetError(f"No se obtuvo similitud para el documento esperado: {caso.documento_id_esperado}")
        esperados.append(max(puntajes))
    ajenos = [float(p) for pregunta in preguntas for _, p in sistema.store.similarity_search_with_score(pregunta, k=k)]
    if not ajenos:
        raise GoldenSetError("No se obtuvieron similitudes para las preguntas ajenas")
    return "\n".join([
        "Calibración del umbral vectorial",
        f"MIN_SCORE configurado: {sistema.settings.min_score:.4f}",
        f"Similitud mínima del documento esperado en el golden set: {min(esperados):.4f}",
        f"Similitud máxima en preguntas ajenas: {max(ajenos):.4f}",
    ])


def main() -> int:
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    try:
        settings = load_settings()
        casos = load_golden_set(settings)
        client = connect(load_api_key().get_secret_value())
        embeddings = build_embeddings(settings)
        index = ensure_index(client, settings, len(embeddings.embed_query("dimensión")))
        print(run(RAGSystem(index, embeddings, settings), casos))
    except (ConfigError, IndexSetupError, EmptyIndexError, EmbeddingMismatchError, GoldenSetError) as error:
        logger.error("%s", error)
        return 1
    except PINECONE_ERRORS as error:
        logger.error("%s", explain_pinecone_error(error))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
