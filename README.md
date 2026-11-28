# Sistema RAG escalable en la nube con Pinecone

Módulo de recuperación: ingesta de documentos a un índice Serverless de Pinecone, recuperador híbrido (BM25 y
vectorial) y evaluación con Recall@5 y Precision@5 sobre un golden set.

## Correspondencia con la consigna

| Consigna | Dónde está |
|---|---|
| Variables en `.env` (`PINECONE_API_KEY`, `INDEX_NAME`) | `config.py`, `.env.example` |
| Script que verifica si el índice existe y lo crea (Serverless) | `setup_index.py`, función `ensure_index` |
| Ingesta con `RecursiveCharacterTextSplitter`, embeddings, texto y fuente en la metadata | `ingest.py` |
| Metadatos avanzados (fuente, página, categoría) | `schemas.py` (`MetadataFragmento`), `categorias.json` |
| Clase `RAGSystem` con `EnsembleRetriever` (BM25Retriever y Pinecone), top 5 | `retriever.py` |
| Namespaces | `PINECONE_NAMESPACE`, usado en la ingesta y en las consultas |
| `evaluate.py` con Recall@5 y Precision@5 | `evaluate.py`, `golden_set.json` |
| Chunks de un tamaño medio (500 tokens) | `CHUNK_SIZE=500`, `CHUNK_OVERLAP=50` |

La consigna usa de ejemplo los embeddings de OpenAI (1536 dimensiones). Este proyecto usa un modelo local,
`jinaai/jina-embeddings-v2-base-es` (768 dimensiones, español e inglés), así que no necesita clave de ningún proveedor de
modelos: la única clave es la de Pinecone. El índice se crea con la dimensión que produce el modelo y `ensure_index`
rechaza un índice existente de otra dimensión o de otra métrica.

## Cómo replicar el índice

Requisitos: Python 3.12, [uv](https://docs.astral.sh/uv/) y una cuenta de [Pinecone](https://www.pinecone.io/) (el plan
gratuito alcanza; solo permite índices en AWS `us-east-1`).

1. Crear el entorno e instalar las dependencias (Windows PowerShell):

   ```powershell
   uv venv --python 3.12
   uv pip install -r requirements.txt
   ```

   En Linux o macOS son los mismos dos comandos.

2. Copiar `.env.example` como `.env` y completar `PINECONE_API_KEY` con la clave de la consola de Pinecone
   (sección "API keys").

3. Crear el índice. Si ya existe, solo verifica la dimensión, la métrica y que esté listo:

   ```powershell
   uv run python setup_index.py
   ```

   La primera vez descarga el modelo de embeddings (unos 610 MB) en `.cache\modelos`.

4. Subir los documentos:

   ```powershell
   uv run python ingest.py
   ```

5. Consultar y evaluar:

   ```powershell
   uv run python ejemplo.py
   uv run python ejemplo.py "¿Qué es Reciprocal Rank Fusion?" --modo bm25
   uv run python ejemplo.py "¿Cómo separo los datos de cada cliente?" --categoria bases-vectoriales
   uv run python evaluate.py
   ```

## Cómo funciona

- **Dataset:** 12 apuntes en `data\` sobre los módulos 1 a 4 del curso; con el tokenizador del modelo dan 35 fragmentos.
- **Metadatos:** cada vector guarda `id`, `fuente`, `pagina` (número de sección donde empieza el fragmento, porque son
  Markdown), `seccion`, `categoria`, `fragmento`, `modelo`, `hash` y el texto en `text`. El esquema es estricto
  (`extra="forbid"`).
- **Ingesta incremental:** los ids son deterministas (`archivo.md#n`) y cada fragmento lleva un hash. Al repetir la
  ingesta solo se calculan y suben los que cambiaron (por lotes de `BATCH_SIZE`) y se borran los que ya no existen.
  `--force` vuelve a subir todo. Después espera hasta 90 segundos a que los hashes visibles coincidan id por id y no
  queden ids sobrantes, porque el índice es eventualmente consistente. Si vence la espera, informa cuántos fragmentos
  no coinciden.
- **Modelo no coincidente:** la ingesta y las consultas rechazan un namespace cargado con otro modelo de embeddings.
- **Corpus de BM25:** `RAGSystem` lo lee desde Pinecone, así los dos recuperadores usan los mismos fragmentos y los
  mismos ids, sin otra base de datos. Conserva el recuperador BM25 construido por categoría en la instancia.
- **Híbrido:** `EnsembleRetriever` fusiona las dos listas con Reciprocal Rank Fusion ponderado (`BM25_WEIGHT`) y se
  devuelven los primeros `TOP_K`. Con peso 1 usa solo BM25 y con peso 0 solo el vectorial.
- **BM25:** el texto se pasa a minúsculas, sin tildes ni signos, y sin palabras vacías; conserva el guion bajo para
  buscar identificadores como `with_retry`. Solo devuelve fragmentos que comparten al menos una palabra.
- **Umbral:** la parte vectorial descarta lo que tiene similitud menor que `MIN_SCORE`. El valor 0,25 sale de medir: en
  las 12 preguntas del golden set el documento esperado tuvo 0,30 o más, y en 6 preguntas ajenas al tema el máximo fue
  0,23. Las seis preguntas ajenas están en `preguntas_ajenas.json`, y `evaluate.py` vuelve a medir esos dos valores y los
  muestra al final del reporte.
- **Logs:** cada consulta registra el modo, la cantidad de fragmentos y el tiempo; la ingesta, los lotes y el tiempo
  total.
- **Errores de Pinecone:** si rechaza la clave, responde con error o no hay conexión, los cuatro scripts lo informan en
  una línea y terminan con código 1.

## Evaluación

`golden_set.json` tiene 12 preguntas con su `documento_id_esperado` (el archivo fuente), escritas antes de medir: unas con
términos exactos y otras con paráfrasis.

- **Recall@5:** 1 si el documento esperado aparece entre los 5 fragmentos recuperados; se promedia.
- **Precision@5:** fracción de los 5 lugares ocupada por fragmentos del documento esperado. Como cada documento tiene 2 a
  4 fragmentos, el máximo posible no es 1: el reporte lo calcula y lo muestra.

`evaluate.py` compara los tres modos (híbrido, solo BM25 y solo vectorial) y lista las preguntas sin acierto.

### Resultado con el índice real (28/11/2026)

```
Evaluación sobre 12 preguntas y 35 fragmentos

modo         Recall@5   Precision@5
hibrido          1.00          0.43
bm25             1.00          0.35
vector           1.00          0.37

Precision@5 máxima posible: 0.58 (cada documento tiene menos fragmentos que lugares en el top).

Calibración del umbral vectorial
MIN_SCORE configurado: 0.2500
Similitud mínima del documento esperado en el golden set: 0.3046
Similitud máxima en preguntas ajenas: 0.2308
```

Los tres modos encuentran el documento esperado en las 12 preguntas, así que con este corpus el Recall@5 no los
distingue. La diferencia está en la precisión: el híbrido llena más lugares del top con el documento correcto (0,43 contra
0,37 del vectorial y 0,35 de BM25).

## Salida de la ingesta y de una consulta

Primera y segunda ejecución de `ingest.py` (la segunda no vuelve a calcular nada):

```
INFO El índice ia-engineer-4 ya existe
INFO Lote subido: 35 fragmentos
INFO Ingesta lista en 19.1 s: 35 fragmentos (35 subidos, 0 sin cambios, 0 borrados)

INFO El índice ia-engineer-4 ya existe
INFO Ingesta lista en 3.3 s: 35 fragmentos (0 subidos, 35 sin cambios, 0 borrados)
```

Primera consulta de `ejemplo.py`:

```
INFO Recuperación hibrido: 5 fragmentos en 855 ms

Consulta: ¿Para qué sirve with_retry en una cadena?
  1. langchain-lcel.md#1  [orquestacion, sección 6: Funciones y ramas dentro de una cadena]
  2. resiliencia-y-logs.md#2  [fundamentos, sección 9: Tests de resiliencia]
  3. busqueda-hibrida-bm25-y-rrf.md#0  [recuperacion, sección 1: Apuntes: búsqueda híbrida, BM25 y RRF]
  4. rag-grounding-y-top-k.md#1  [recuperacion, sección 5: Validar la salida con un esquema]
  5. langchain-lcel.md#0  [orquestacion, sección 1: Apuntes: LangChain y LCEL]
```

(Cada resultado muestra además el comienzo del fragmento.)

## Tests

No usan red ni claves: Pinecone se simula en memoria (`tests\fakes.py`).

```powershell
uv run python -m pytest -q
```

Con el modelo ya descargado: 95 tests. En una máquina nueva, 92 pasan y los 3 que usan el modelo real se saltean.

Los límites tienen test en el valor justo y por encima: tamaño de chunk (200 a 800 y el máximo del modelo, 510), `TOP_K`
(1 a 10), `BATCH_SIZE` (hasta 200) y largo de la consulta (1000 caracteres).

## Variables de entorno

| Variable | Por defecto | Qué hace |
|---|---|---|
| `PINECONE_API_KEY` | (obligatoria) | Clave de Pinecone |
| `INDEX_NAME` | `ia-engineer-4` | Nombre del índice |
| `PINECONE_NAMESPACE` | `apuntes` | Namespace del índice |
| `PINECONE_CLOUD`, `PINECONE_REGION` | `aws`, `us-east-1` | Dónde se crea el índice |
| `CHUNK_SIZE`, `CHUNK_OVERLAP` | 500, 50 | Tokens por fragmento y solapamiento |
| `TOP_K` | 5 | Fragmentos que devuelve la búsqueda |
| `MIN_SCORE` | 0.25 | Similitud mínima de la parte vectorial |
| `BM25_WEIGHT` | 0.5 | Peso de BM25 en la fusión |
| `BATCH_SIZE` | 100 | Vectores por lote |
| `EMBEDDING_CACHE_DIR` | `.cache/modelos` | Carpeta del modelo |
| `PREGUNTAS_AJENAS_PATH` | `preguntas_ajenas.json` | Preguntas ajenas para calibrar el umbral |

## Límites conocidos

- Solo lee archivos `.md`.
- Precision@5 se mide por documento fuente: cuenta cualquier fragmento del archivo esperado, tenga o no la respuesta.
- Si `data` queda vacía, la ingesta frena y no borra nada del índice, como protección contra un borrado accidental.
- BM25 necesita todo el corpus en memoria; la parte que escala con Pinecone es la vectorial.
- El umbral filtra la parte vectorial. Una pregunta ajena puede traer resultados por BM25 si comparte una palabra común
  con los apuntes.
- El corpus es chico (35 fragmentos): Recall@5 sale alto en los tres modos y la diferencia se ve en la precisión.
- `langchain-community`, de donde viene `BM25Retriever`, avisa que dejó de mantenerse. Se usa porque la consigna pide ese
  recuperador.
