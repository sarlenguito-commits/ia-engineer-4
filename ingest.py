import argparse
import hashlib
import json
import logging
import sys
import time
from collections.abc import Callable
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import ValidationError

from config import ConfigError, Settings, load_api_key, load_settings
from embeddings import build_embeddings
from schemas import MetadataFragmento, explicar_errores
from setup_index import PINECONE_ERRORS, IndexSetupError, connect, ensure_index, explain_pinecone_error

logger = logging.getLogger("rag")


class IngestError(Exception):
    pass


class EmbeddingMismatchError(Exception):
    pass


def load_categories(path: Path) -> dict[str, str]:
    if not path.is_file():
        raise IngestError(f"No existe el archivo de categorías: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_documents(data_dir: Path) -> list[Document]:
    if not data_dir.is_dir():
        raise IngestError(f"No existe la carpeta de documentos: {data_dir}")
    documentos = []
    for archivo in sorted(data_dir.glob("*.md")):
        texto = archivo.read_text(encoding="utf-8").strip()
        if texto:
            documentos.append(Document(page_content=texto, metadata={"fuente": archivo.name}))
    if not documentos:
        raise IngestError(f"No hay archivos .md con texto en {data_dir}")
    return documentos


def locate_section(texto: str, posicion: int) -> tuple[int, str]:
    pagina = 1
    seccion = texto.splitlines()[0].lstrip("# ").strip()
    desplazamiento = 0
    for linea in texto.splitlines(keepends=True):
        if desplazamiento > posicion:
            break
        if linea.startswith("## "):
            pagina += 1
            seccion = linea[3:].strip()
        desplazamiento += len(linea)
    return pagina, seccion


def fingerprint(texto: str, metadata: dict) -> str:
    contenido = json.dumps({"texto": texto, **metadata}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(contenido.encode("utf-8")).hexdigest()


def split_documents(
    documentos: list[Document],
    categorias: dict[str, str],
    settings: Settings,
    length_function: Callable[[str], int],
) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        length_function=length_function,
    )
    fragmentos = []
    for documento in documentos:
        fuente = documento.metadata["fuente"]
        if fuente not in categorias:
            raise IngestError(f"Falta la categoría de {fuente} en el archivo de categorías")
        texto = documento.page_content
        desde = 0
        for numero, parte in enumerate(splitter.split_text(texto)):
            posicion = texto.find(parte, desde)
            desde = posicion + 1
            pagina, seccion = locate_section(texto, posicion)
            base = {
                "id": f"{fuente}#{numero}",
                "fuente": fuente,
                "pagina": pagina,
                "seccion": seccion,
                "categoria": categorias[fuente],
                "fragmento": numero,
                "modelo": settings.embedding_model,
            }
            try:
                metadata = MetadataFragmento(**base, hash=fingerprint(parte, base))
            except ValidationError as error:
                raise IngestError(f"Metadatos inválidos en {fuente}: {explicar_errores(error)}") from error
            fragmentos.append(Document(page_content=parte, metadata=metadata.model_dump()))
    return fragmentos


def fetch_metadata(index, namespace: str, batch_size: int) -> dict[str, dict]:
    ids = [identificador for pagina in index.list(namespace=namespace) for identificador in pagina]
    registros = {}
    for inicio in range(0, len(ids), batch_size):
        respuesta = index.fetch(ids=ids[inicio : inicio + batch_size], namespace=namespace)
        for identificador, vector in respuesta.vectors.items():
            registros[identificador] = dict(vector.metadata or {})
    return registros


def wait_for_metadata(index, namespace: str, esperados: dict[str, str], batch_size: int, timeout: float = 90, pausa: float = 2) -> None:
    limite = time.monotonic() + timeout
    while True:
        actuales = fetch_metadata(index, namespace, batch_size)
        distintos = sum(actuales.get(i, {}).get("hash") != valor for i, valor in esperados.items())
        distintos += len(set(actuales) - set(esperados))
        if not distintos:
            return
        if time.monotonic() >= limite:
            raise IngestError(f"Pinecone tiene {distintos} fragmentos que no coinciden después de {timeout:.0f} s")
        time.sleep(pausa)


def sync(index, fragmentos: list[Document], embeddings, settings: Settings, force: bool = False) -> dict[str, int]:
    existentes = fetch_metadata(index, settings.namespace, settings.batch_size)
    otros = {r.get("modelo") for r in existentes.values()} - {settings.embedding_model}
    if otros and not force:
        raise EmbeddingMismatchError(
            f"El namespace {settings.namespace} tiene vectores de {', '.join(sorted(map(str, otros)))} y el modelo "
            f"configurado es {settings.embedding_model}. Usar --force para reindexar."
        )
    cambiados = [
        f
        for f in fragmentos
        if force or existentes.get(f.metadata["id"], {}).get("hash") != f.metadata["hash"]
    ]
    for inicio in range(0, len(cambiados), settings.batch_size):
        lote = cambiados[inicio : inicio + settings.batch_size]
        vectores = embeddings.embed_documents([f.page_content for f in lote])
        index.upsert(
            vectors=[
                {"id": f.metadata["id"], "values": valores, "metadata": {**f.metadata, "text": f.page_content}}
                for f, valores in zip(lote, vectores, strict=True)
            ],
            namespace=settings.namespace,
        )
        logger.info("Lote subido: %d fragmentos", len(lote))
    sobrantes = sorted(set(existentes) - {f.metadata["id"] for f in fragmentos})
    for inicio in range(0, len(sobrantes), settings.batch_size):
        index.delete(ids=sobrantes[inicio : inicio + settings.batch_size], namespace=settings.namespace)
    return {"subidos": len(cambiados), "sin_cambios": len(fragmentos) - len(cambiados), "borrados": len(sobrantes)}


def ingest(client, settings: Settings, embeddings, force: bool = False, length_function=None) -> dict[str, int]:
    inicio = time.perf_counter()
    if length_function is None:
        maximo = embeddings.max_tokens - 2
        if settings.chunk_size > maximo:
            raise IngestError(f"CHUNK_SIZE no puede superar {maximo} tokens con este modelo; se recibió {settings.chunk_size}")
        length_function = embeddings.count_tokens
    fragmentos = split_documents(
        load_documents(settings.data_dir), load_categories(settings.categorias_path), settings, length_function
    )
    dimension = len(embeddings.embed_query("dimensión"))
    index = ensure_index(client, settings, dimension)
    resumen = sync(index, fragmentos, embeddings, settings, force)
    wait_for_metadata(index, settings.namespace, {f.metadata["id"]: f.metadata["hash"] for f in fragmentos}, settings.batch_size)
    logger.info(
        "Ingesta lista en %.1f s: %d fragmentos (%d subidos, %d sin cambios, %d borrados)",
        time.perf_counter() - inicio,
        len(fragmentos),
        resumen["subidos"],
        resumen["sin_cambios"],
        resumen["borrados"],
    )
    return resumen


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(description="Sube los documentos de data a Pinecone")
    parser.add_argument("--force", action="store_true", help="vuelve a calcular y subir todos los fragmentos")
    argumentos = parser.parse_args()
    try:
        settings = load_settings()
        client = connect(load_api_key().get_secret_value())
        ingest(client, settings, build_embeddings(settings), force=argumentos.force)
    except (ConfigError, IndexSetupError, IngestError, EmbeddingMismatchError) as error:
        logger.error("%s", error)
        return 1
    except PINECONE_ERRORS as error:
        logger.error("%s", explain_pinecone_error(error))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
