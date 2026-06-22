"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    PASO 1-4: PIPELINE DE INGESTA RAG                       ║
║                                                                              ║
║  Flujo:                                                                      ║
║  JSON → Texto → Chunks → Embeddings → ChromaDB                              ║
╚══════════════════════════════════════════════════════════════════════════════╝

Ejecutar:  python -m app.ingest
           python -m app.ingest --force  (re-ingesta aunque ya existan datos)
"""

import sys
import argparse
from typing import List

import chromadb
from sentence_transformers import SentenceTransformer

from app.models import Chunk, IngestStats
from app.utils import (
    load_documents,
    build_chunks_from_institution,
    institution_to_text,
    get_data_path,
    get_chroma_path,
)

# Nombre de la colección en ChromaDB.
# Una colección es como una "tabla" en una base de datos vectorial.
COLLECTION_NAME = "engineer_ai"

# Modelo de embeddings: all-MiniLM-L6-v2
# Es un modelo pequeño (80MB), rápido y efectivo para texto en inglés y español.
# Genera vectores de 384 dimensiones. Descargado automáticamente de HuggingFace
# la primera vez que se usa.
EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"


def print_section(title: str) -> None:
    print(f"\n{'═' * 70}")
    print(f"  {title}")
    print(f"{'═' * 70}")


# ─── PASO 1: Carga de Documentos ─────────────────────────────────────────────

def step1_load_and_show(data_path) -> List[dict]:
    print_section("PASO 1: Cargando documentos JSON")

    documents = load_documents(data_path)

    print(f"\n✓ Cargados {len(documents)} documentos desde: {data_path}")
    print("\nPrimera institución como texto plano (así lo verá el LLM):\n")
    print("─" * 60)
    print(institution_to_text(documents[0]))
    print("─" * 60)

    # ¿Por qué texto y no JSON?
    # Los modelos de embeddings fueron entrenados con texto natural.
    # Un diccionario Python {"clave": "valor"} no es natural para ellos.
    # La representación en texto maximiza la calidad de los embeddings.

    return documents


# ─── PASO 2: Chunking ────────────────────────────────────────────────────────

def step2_chunking(documents: List[dict]) -> List[Chunk]:
    print_section("PASO 2: Chunking — dividiendo documentos en fragmentos")

    print("""
¿QUÉ ES EL CHUNKING?
═══════════════════
Un documento completo puede tener 1500+ caracteres. Los modelos de embeddings
tienen un límite (512 tokens ≈ 400 palabras). Si no dividimos, el modelo
trunca la información y perdemos datos importantes.

Al dividir en chunks:
  • Cada fragmento cabe en la ventana del modelo de embeddings.
  • Recuperamos sólo la parte relevante (no todo el documento).
  • La búsqueda es más precisa y la respuesta más concreta.
""")

    all_chunks: List[Chunk] = []

    for doc_idx, doc in enumerate(documents):
        chunks = build_chunks_from_institution(doc, doc_idx)
        all_chunks.extend(chunks)

        print(f"\n  [{doc['institucion']}]")
        print(f"  Texto original: {len(institution_to_text(doc))} caracteres")
        print(f"  Dividido en:    {len(chunks)} chunks")

        for i, chunk in enumerate(chunks[:2]):  # mostramos sólo los primeros 2
            print(f"\n    Chunk {i}: (chars: {len(chunk.contenido)})")
            print(f"    '{chunk.contenido[:120]}...'")

        if len(chunks) > 2:
            print(f"    ... y {len(chunks) - 2} chunk(s) más")

    print(f"\n✓ Total de chunks generados: {len(all_chunks)}")
    return all_chunks


# ─── PASO 3: Embeddings ──────────────────────────────────────────────────────

def step3_embeddings(chunks: List[Chunk], model: SentenceTransformer):
    print_section("PASO 3: Generando Embeddings")

    print("""
¿QUÉ ES UN EMBEDDING?
════════════════════
Un embedding es la representación numérica de un texto.
El modelo convierte cada chunk en un vector de 384 números.

  "Universidad en Santiago"  →  [0.12, -0.34, 0.89, ..., 0.02]  (384 números)

¿Por qué esto es poderoso?
  • Textos con significado SIMILAR generan vectores CERCANOS en el espacio.
  • "modalidad online" y "clases a distancia" tendrán vectores muy próximos.
  • Esto permite buscar por SIGNIFICADO, no sólo por palabras exactas.

Visualización conceptual (simplificado a 2D):
  Vectores cercanos = textos similares
      ·(online)
     ··(a distancia)
                    ·(presencial)
                    ·(en campus)
""")

    texts = [chunk.contenido for chunk in chunks]
    print(f"  Generando embeddings para {len(texts)} chunks...")

    # encode() transforma texto(s) en vectores. batch_size controla cuántos
    # procesamos a la vez (más grande = más rápido si tienes GPU).
    embeddings = model.encode(texts, batch_size=32, show_progress_bar=False)

    dim = embeddings.shape[1]
    print(f"\n  ✓ Embeddings generados")
    print(f"  ✓ Dimensión de cada vector: {dim}")
    print(f"\n  Ejemplo — vector del primer chunk (primeros 8 valores):")
    print(f"  {embeddings[0][:8].tolist()}")
    print(f"  ... ({dim - 8} valores más, todos entre -1 y 1)")

    return embeddings


# ─── PASO 4: Base de Datos Vectorial ─────────────────────────────────────────

def step4_store_chromadb(
    chunks: List[Chunk],
    embeddings,
    chroma_path: str,
    force: bool = False,
) -> chromadb.Collection:
    print_section("PASO 4: Almacenando en ChromaDB (Base de Datos Vectorial)")

    print("""
¿QUÉ ES UNA BASE DE DATOS VECTORIAL?
════════════════════════════════════
Una Vector DB almacena embeddings y permite buscar los K vectores más cercanos
a una consulta, en milisegundos, incluso con millones de registros.

Diferencia con PostgreSQL:
  PostgreSQL: "SELECT * WHERE ciudad = 'Santiago'"  → búsqueda exacta
  ChromaDB:   "Dame los 3 textos más similares a esta pregunta"  → búsqueda semántica

ChromaDB usa el algoritmo HNSW (Hierarchical Navigable Small World) internamente,
que permite búsquedas aproximadas de vecinos cercanos con O(log n) complejidad.
""")

    # PersistentClient guarda los datos en disco. Si reiniciamos el servidor,
    # los datos siguen ahí. Sin esto, todo se pierde al apagar el proceso.
    client = chromadb.PersistentClient(path=chroma_path)

    # Si la colección ya existe y no queremos forzar re-ingesta, la devolvemos.
    existing = [c.name for c in client.list_collections()]
    if COLLECTION_NAME in existing and not force:
        print(f"  ⚠ La colección '{COLLECTION_NAME}' ya existe.")
        print(f"  Usa --force para re-ingestar. Usando datos existentes.\n")
        return client.get_collection(COLLECTION_NAME)

    # Eliminamos la colección anterior si existe y queremos re-ingestar.
    if COLLECTION_NAME in existing:
        client.delete_collection(COLLECTION_NAME)
        print(f"  Colección anterior eliminada.")

    # cosine: medimos similitud por ángulo entre vectores, no por distancia euclidiana.
    # Es la métrica estándar para embeddings de texto porque los vectores no tienen
    # magnitud significativa — sólo la dirección importa.
    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    # Preparamos los datos para insertar en lote.
    ids = [chunk.chunk_id for chunk in chunks]
    documents = [chunk.contenido for chunk in chunks]
    # Guardamos ciudad y modalidad como metadatos filtrables.
    # Esto permite RAG híbrido: buscar semánticamente Y filtrar por ciudad/modalidad
    # cuando la pregunta lo requiere (ej: "instituciones en Valparaíso").
    metadatas = [
        {
            "institucion": chunk.institucion,
            "ciudad": chunk.ciudad,
            "modalidad": chunk.modalidad,
        }
        for chunk in chunks
    ]
    embeddings_list = embeddings.tolist()

    collection.add(
        ids=ids,
        embeddings=embeddings_list,
        documents=documents,
        metadatas=metadatas,
    )

    print(f"  ✓ Colección '{COLLECTION_NAME}' creada en: {chroma_path}")
    print(f"  ✓ Registros almacenados: {collection.count()}")
    print(f"\n  Ejemplo de 2 registros guardados:")

    sample = collection.get(limit=2, include=["documents", "metadatas"])
    for i, (doc_id, doc, meta) in enumerate(
        zip(sample["ids"], sample["documents"], sample["metadatas"])
    ):
        print(f"\n  [{i+1}] ID: {doc_id}")
        print(f"       Institución: {meta['institucion']}")
        print(f"       Texto: '{doc[:100]}...'")

    return collection


# ─── Entry Point ─────────────────────────────────────────────────────────────

def run_ingest(force: bool = False) -> IngestStats:
    """
    Ejecuta el pipeline completo de ingesta.
    Retorna estadísticas del proceso.
    """
    print("\n" + "█" * 70)
    print("█  SISTEMA RAG — PIPELINE DE INGESTA                                 █")
    print("█  Flujo: JSON → Texto → Chunks → Embeddings → ChromaDB              █")
    print("█" * 70)

    data_path = get_data_path()
    chroma_path = get_chroma_path()

    # Paso 1
    documents = step1_load_and_show(data_path)

    # Paso 2
    all_chunks = step2_chunking(documents)

    # Paso 3: Cargamos el modelo de embeddings una vez y lo reutilizamos
    print(f"\n  Cargando modelo de embeddings: {EMBEDDING_MODEL} ...")
    model = SentenceTransformer(EMBEDDING_MODEL)
    embeddings = step3_embeddings(all_chunks, model)

    # Paso 4
    collection = step4_store_chromadb(all_chunks, embeddings, chroma_path, force=force)

    stats = IngestStats(
        documents_processed=len(documents),
        chunks_generated=len(all_chunks),
        embeddings_dimension=embeddings.shape[1],
        collection_name=COLLECTION_NAME,
    )

    print_section("INGESTA COMPLETADA")
    print(f"\n  Documentos procesados : {stats.documents_processed}")
    print(f"  Chunks generados      : {stats.chunks_generated}")
    print(f"  Dimensión embeddings  : {stats.embeddings_dimension}")
    print(f"  Colección ChromaDB    : {stats.collection_name}")
    print(f"\n  Ahora puedes ejecutar la API: uvicorn app.api:app --reload")

    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingesta de documentos en ChromaDB")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-ingestar aunque ya existan datos en ChromaDB",
    )
    args = parser.parse_args()
    run_ingest(force=args.force)
