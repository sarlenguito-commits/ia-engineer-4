import argparse
import logging
import sys

from config import ConfigError, load_api_key, load_settings
from embeddings import build_embeddings
from ingest import EmbeddingMismatchError
from retriever import MODOS, EmptyIndexError, RAGSystem
from setup_index import PINECONE_ERRORS, IndexSetupError, connect, ensure_index, explain_pinecone_error

logger = logging.getLogger("rag")

CONSULTAS = [
    "¿Para qué sirve with_retry en una cadena?",
    "¿Cómo evito que un usuario vea los datos de otro?",
]


def show(consulta: str, documentos) -> None:
    print(f"\nConsulta: {consulta}")
    if not documentos:
        print("  Sin resultados: no se encontró información relacionada.")
    for posicion, documento in enumerate(documentos, 1):
        m = documento.metadata
        print(f"  {posicion}. {m['id']}  [{m['categoria']}, sección {m['pagina']}: {m['seccion']}]")
        print(f"     {' '.join(documento.page_content.split())[:110]}...")


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(description="Consulta el recuperador híbrido")
    parser.add_argument("consulta", nargs="?", help="pregunta a buscar; sin ella se corren dos de ejemplo")
    parser.add_argument("--modo", choices=MODOS, default="hibrido")
    parser.add_argument("--categoria", help="limita la búsqueda a una categoría")
    argumentos = parser.parse_args()
    try:
        settings = load_settings()
        client = connect(load_api_key().get_secret_value())
        embeddings = build_embeddings(settings)
        index = ensure_index(client, settings, len(embeddings.embed_query("dimensión")))
        sistema = RAGSystem(index, embeddings, settings)
        for consulta in [argumentos.consulta] if argumentos.consulta else CONSULTAS:
            show(consulta, sistema.search(consulta, argumentos.modo, argumentos.categoria))
    except (ConfigError, IndexSetupError, EmptyIndexError, EmbeddingMismatchError, ValueError) as error:
        logger.error("%s", error)
        return 1
    except PINECONE_ERRORS as error:
        logger.error("%s", explain_pinecone_error(error))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
