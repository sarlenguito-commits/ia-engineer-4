import hashlib
import math
from types import SimpleNamespace

from langchain_core.embeddings import Embeddings

from retriever import tokenize

DOCUMENTOS = {
    "reintentos.md": "# Reintentos\n\n## with_retry\nLa cadena usa with_retry para repetir la llamada con espera exponencial.\n\n## Logs\nCada intento se registra en los logs.",
    "validacion.md": "# Validación\n\n## Pydantic\nPydantic valida el esquema con field_validator antes de aceptar los datos.",
    "indices.md": "# Índices\n\n## Namespace\nCada cliente usa un namespace propio del índice para separar sus datos.",
}

CATEGORIAS = {"reintentos.md": "fundamentos", "validacion.md": "fundamentos", "indices.md": "bases-vectoriales"}


def words(texto: str) -> int:
    return len(texto.split())


class FakeEmbeddings(Embeddings):
    max_tokens = 512

    def __init__(self, dimension: int = 64):
        self.dimension = dimension
        self.embedded: list[str] = []

    def count_tokens(self, texto: str) -> int:
        return words(texto)

    def _vector(self, texto: str) -> list[float]:
        vector = [0.0] * self.dimension
        for palabra in tokenize(texto):
            vector[int(hashlib.md5(palabra.encode()).hexdigest(), 16) % self.dimension] += 1.0
        norma = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norma for v in vector]

    def embed_documents(self, textos: list[str]) -> list[list[float]]:
        self.embedded.extend(textos)
        return [self._vector(t) for t in textos]

    def embed_query(self, texto: str) -> list[float]:
        return self._vector(texto)


def cosine(a: list[float], b: list[float]) -> float:
    producto = sum(x * y for x, y in zip(a, b))
    normas = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return producto / normas if normas else 0.0


class FakeIndex:
    def __init__(self, page_size: int = 3):
        self.page_size = page_size
        self.namespaces: dict[str, dict[str, dict]] = {}
        self.upserts: list[int] = []
        self.queries: list[dict] = []
        self.update_delay = 0
        self.pending: dict[str, dict] = {}
        self.list_calls = 0
        self.config = SimpleNamespace(host="https://indice-falso.invalid", api_key="clave-falsa")

    def upsert(self, vectors, namespace):
        registros = self.namespaces.setdefault(namespace, {})
        self.upserts.append(len(vectors))
        for vector in vectors:
            metadata = {
                k: float(v) if isinstance(v, int) else v for k, v in vector["metadata"].items()
            }
            registro = {"values": list(vector["values"]), "metadata": metadata}
            if self.update_delay and vector["id"] in registros:
                self.pending.setdefault(namespace, {})[vector["id"]] = registro
            else:
                registros[vector["id"]] = registro

    def list(self, namespace):
        self.list_calls += 1
        if self.pending.get(namespace):
            if self.update_delay:
                self.update_delay -= 1
            else:
                self.namespaces[namespace].update(self.pending.pop(namespace))
        ids = sorted(self.namespaces.get(namespace, {}))
        for inicio in range(0, len(ids), self.page_size):
            yield ids[inicio : inicio + self.page_size]

    def fetch(self, ids, namespace):
        registros = self.namespaces.get(namespace, {})
        return SimpleNamespace(
            vectors={i: SimpleNamespace(metadata=dict(registros[i]["metadata"])) for i in ids if i in registros}
        )

    def delete(self, ids, namespace):
        for identificador in ids:
            self.namespaces.get(namespace, {}).pop(identificador, None)

    def query(self, vector, top_k, include_metadata, namespace, filter=None):
        self.queries.append({"top_k": top_k, "namespace": namespace, "filter": filter})
        resultados = [
            {"id": i, "score": cosine(vector, r["values"]), "metadata": dict(r["metadata"])}
            for i, r in self.namespaces.get(namespace, {}).items()
            if all(r["metadata"].get(campo) == regla["$eq"] for campo, regla in (filter or {}).items())
        ]
        return {"matches": sorted(resultados, key=lambda m: m["score"], reverse=True)[:top_k]}


class FakePinecone:
    def __init__(self, ready_after: int = 0):
        self.indexes: dict[str, dict] = {}
        self.created: list[dict] = []
        self.ready_after = ready_after
        self.describes = 0

    def has_index(self, name):
        return name in self.indexes

    def create_index(self, name, dimension, metric, spec):
        self.created.append({"name": name, "dimension": dimension, "metric": metric, "spec": spec})
        self.indexes[name] = {"dimension": dimension, "metric": metric, "index": FakeIndex()}

    def describe_index(self, name):
        self.describes += 1
        datos = self.indexes[name]
        return SimpleNamespace(
            dimension=datos["dimension"],
            metric=datos["metric"],
            status={"ready": self.describes > self.ready_after},
        )

    def Index(self, name):
        return self.indexes[name]["index"]
