import logging
import re
import time
import unicodedata

from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_pinecone import PineconeVectorStore

from config import Settings
from ingest import EmbeddingMismatchError, fetch_metadata

logger = logging.getLogger("rag")

MODOS = ("hibrido", "bm25", "vector")
MAX_CONSULTA = 1000
STOPWORDS = frozenset(
    "a al ante como con cual cuando de del desde donde el ella en entre es esta este esto la las le les lo los "
    "mas me mi no o para pero por porque que se si sin sobre son su sus un una uno y ya".split()
)


class EmptyIndexError(Exception):
    pass


def tokenize(texto: str) -> list[str]:
    sin_tildes = unicodedata.normalize("NFKD", texto.lower()).encode("ascii", "ignore").decode("ascii")
    return [palabra for palabra in re.findall(r"[a-z0-9_]+", sin_tildes) if palabra not in STOPWORDS]


def restore_integers(metadata: dict) -> dict:
    for campo in ("pagina", "fragmento"):
        metadata[campo] = int(metadata[campo])
    return metadata


class BM25WithMatches(BM25Retriever):
    def _get_relevant_documents(self, query, *, run_manager):
        palabras = self.preprocess_func(query)
        terminos = set(palabras)
        puntajes = self.vectorizer.get_scores(palabras)
        orden = sorted(range(len(self.docs)), key=lambda i: puntajes[i], reverse=True)
        return [self.docs[i] for i in orden if terminos.intersection(self.preprocess_func(self.docs[i].page_content))][: self.k]


class ThresholdVectorRetriever(BaseRetriever):
    store: PineconeVectorStore
    k: int
    min_score: float
    filtro: dict | None = None

    def _get_relevant_documents(self, query, *, run_manager):
        resultados = self.store.similarity_search_with_score(query, k=self.k, filter=self.filtro)
        documentos = []
        for documento, puntaje in resultados:
            if puntaje >= self.min_score:
                restore_integers(documento.metadata)
                documento.metadata["similitud"] = round(float(puntaje), 4)
                documentos.append(documento)
        return documentos


def load_corpus(index, settings: Settings) -> list[Document]:
    registros = fetch_metadata(index, settings.namespace, settings.batch_size)
    if not registros:
        raise EmptyIndexError(
            f"El namespace {settings.namespace} del índice {settings.index_name} está vacío: correr primero ingest.py"
        )
    otros = {r.get("modelo") for r in registros.values()} - {settings.embedding_model}
    if otros:
        raise EmbeddingMismatchError(
            f"El índice se cargó con {', '.join(sorted(map(str, otros)))} y se está consultando con "
            f"{settings.embedding_model}. Reindexar con ingest.py --force."
        )
    documentos = []
    for identificador in sorted(registros):
        metadata = restore_integers(dict(registros[identificador]))
        texto = metadata.pop("text")
        documentos.append(Document(id=identificador, page_content=texto, metadata=metadata))
    return documentos


class RAGSystem:
    def __init__(self, index, embeddings, settings: Settings):
        self.settings = settings
        self.store = PineconeVectorStore(index=index, embedding=embeddings, namespace=settings.namespace)
        self.documents = load_corpus(index, settings)
        self.lexical_cache: dict[str | None, BM25WithMatches] = {}

    def _lexical(self, categoria: str | None) -> BM25WithMatches:
        if categoria in self.lexical_cache:
            return self.lexical_cache[categoria]
        documentos = [d for d in self.documents if categoria is None or d.metadata["categoria"] == categoria]
        if not documentos:
            disponibles = ", ".join(sorted({d.metadata["categoria"] for d in self.documents}))
            raise ValueError(f"No hay documentos de la categoría {categoria!r}. Opciones: {disponibles}")
        recuperador = BM25WithMatches.from_documents(documentos, preprocess_func=tokenize, k=self.settings.top_k)
        self.lexical_cache[categoria] = recuperador
        return recuperador

    def _semantic(self, categoria: str | None) -> ThresholdVectorRetriever:
        return ThresholdVectorRetriever(
            store=self.store,
            k=self.settings.top_k,
            min_score=self.settings.min_score,
            filtro={"categoria": {"$eq": categoria}} if categoria else None,
        )

    def build_retriever(self, modo: str = "hibrido", categoria: str | None = None) -> BaseRetriever:
        if modo not in MODOS:
            raise ValueError(f"Modo desconocido: {modo!r}. Opciones: {', '.join(MODOS)}")
        if modo == "bm25":
            return self._lexical(categoria)
        if modo == "vector":
            return self._semantic(categoria)
        peso = self.settings.bm25_weight
        if peso == 1:
            return self._lexical(categoria)
        if peso == 0:
            return self._semantic(categoria)
        return EnsembleRetriever(
            retrievers=[self._lexical(categoria), self._semantic(categoria)],
            weights=[peso, 1 - peso],
            id_key="id",
        )

    def search(self, consulta: str, modo: str = "hibrido", categoria: str | None = None) -> list[Document]:
        consulta = consulta.strip()
        if not consulta:
            raise ValueError("La consulta está vacía")
        if len(consulta) > MAX_CONSULTA:
            raise ValueError(f"La consulta no puede superar {MAX_CONSULTA} caracteres; se recibieron {len(consulta)}")
        retriever = self.build_retriever(modo, categoria)
        inicio = time.perf_counter()
        documentos = retriever.invoke(consulta)[: self.settings.top_k]
        logger.info(
            "Recuperación %s: %d fragmentos en %.0f ms", modo, len(documentos), (time.perf_counter() - inicio) * 1000
        )
        return documentos
