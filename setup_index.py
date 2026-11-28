import logging
import sys
import time

from pinecone import Pinecone, ServerlessSpec
from pinecone.exceptions import PineconeException
from urllib3.exceptions import HTTPError

from config import ConfigError, Settings, load_api_key, load_settings
from embeddings import build_embeddings

logger = logging.getLogger("rag")

METRIC = "cosine"
PINECONE_ERRORS = (PineconeException, HTTPError)


class IndexSetupError(Exception):
    pass


def explain_pinecone_error(error: Exception) -> str:
    if isinstance(error, HTTPError):
        return "No se pudo conectar con Pinecone: revisar la conexión a internet"
    if getattr(error, "status", None) == 401:
        return "Pinecone rechazó la clave: revisar PINECONE_API_KEY en el .env"
    return f"Pinecone devolvió un error: {getattr(error, 'reason', None) or error}"


def connect(api_key: str) -> Pinecone:
    return Pinecone(api_key=api_key)


def ensure_index(client, settings: Settings, dimension: int, timeout: float = 120, pausa: float = 2):
    if client.has_index(settings.index_name):
        logger.info("El índice %s ya existe", settings.index_name)
    else:
        client.create_index(
            name=settings.index_name,
            dimension=dimension,
            metric=METRIC,
            spec=ServerlessSpec(cloud=settings.cloud, region=settings.region),
        )
        logger.info("Índice %s creado (serverless, %s %s)", settings.index_name, settings.cloud, settings.region)
    descripcion = client.describe_index(settings.index_name)
    if descripcion.dimension != dimension:
        raise IndexSetupError(
            f"El índice {settings.index_name} tiene dimensión {descripcion.dimension} y el modelo de embeddings produce "
            f"{dimension}. Usar otro INDEX_NAME o borrar el índice desde la consola de Pinecone."
        )
    if descripcion.metric != METRIC:
        raise IndexSetupError(f"El índice {settings.index_name} usa la métrica {descripcion.metric} y se necesita {METRIC}")
    limite = time.monotonic() + timeout
    while not descripcion.status["ready"]:
        if time.monotonic() >= limite:
            raise IndexSetupError(f"El índice {settings.index_name} no quedó listo en {timeout:.0f} s")
        time.sleep(pausa)
        descripcion = client.describe_index(settings.index_name)
    return client.Index(settings.index_name)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        settings = load_settings()
        client = connect(load_api_key().get_secret_value())
        dimension = len(build_embeddings(settings).embed_query("dimensión"))
        ensure_index(client, settings, dimension)
    except (ConfigError, IndexSetupError) as error:
        logger.error("%s", error)
        return 1
    except PINECONE_ERRORS as error:
        logger.error("%s", explain_pinecone_error(error))
        return 1
    logger.info("Índice listo: %s, dimensión %d, métrica %s", settings.index_name, dimension, METRIC)
    return 0


if __name__ == "__main__":
    sys.exit(main())
