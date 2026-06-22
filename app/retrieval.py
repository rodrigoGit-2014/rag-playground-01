"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    PASO 5: RETRIEVAL (Recuperación)                         ║
║                                                                              ║
║  Estrategia: RAG Híbrido                                                    ║
║    1. Detecta si la pregunta menciona una ciudad o modalidad conocida.      ║
║    2. Si hay match → aplica filtro exacto en metadatos de ChromaDB          ║
║       (garantiza incluir los chunks correctos).                             ║
║    3. Siempre complementa con búsqueda semántica para el resto del contexto.║
║                                                                              ║
║  ¿Por qué híbrido?                                                          ║
║  "¿Instituciones en Valparaíso?" es una consulta estructural (filtro),      ║
║  no semántica. La búsqueda vectorial no garantiza recuperar el chunk         ║
║  correcto cuando el criterio es un nombre propio geográfico exacto.         ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

from typing import List, Optional
import re

import chromadb
from sentence_transformers import SentenceTransformer

from app.models import RetrievedChunk
from app.utils import get_chroma_path, load_documents, get_data_path

COLLECTION_NAME = "engineer_ai"
# Modelo multilingüe: maneja español correctamente a diferencia de all-MiniLM-L6-v2
# que fue entrenado principalmente en inglés.
EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
TOP_K = 5


def _build_known_values() -> dict:
    """
    Lee el JSON de datos para construir los índices de ciudades y modalidades
    conocidas. Así el detector de filtros no tiene valores hardcodeados.
    """
    try:
        docs = load_documents(get_data_path())
        return {
            "ciudades": list({d["ciudad"].lower() for d in docs}),
            "modalidades": list({d["modalidad"].lower() for d in docs}),
        }
    except Exception:
        return {"ciudades": [], "modalidades": []}


# Se construye una vez al importar el módulo.
_KNOWN = _build_known_values()


def _detect_metadata_filter(question: str) -> Optional[dict]:
    """
    Detecta si la pregunta menciona una ciudad o modalidad conocida y retorna
    el filtro de metadatos correspondiente para ChromaDB.

    Ejemplos:
        "¿Instituciones en Valparaíso?"  → {"ciudad": "Valparaíso"}
        "Opciones en modalidad online"   → {"modalidad": "Online"}
        "¿Cuánto dura en Santiago?"      → {"ciudad": "Santiago"}

    Si la pregunta no menciona ningún valor conocido, retorna None y se usa
    búsqueda semántica pura.

    ¿Por qué esto funciona mejor que sólo semántica?
    La búsqueda vectorial mide similitud de significado. "Valparaíso" en la
    pregunta y "Ciudad: Valparaíso" en el chunk tienen significados parecidos,
    pero hay 5 instituciones que todas hablan de "Engineer AI" — el modelo no
    puede distinguir cuál tiene qué ciudad con certeza desde el embedding.
    Un filtro exacto resuelve esto en O(1).
    """
    q_lower = question.lower()

    # Busca ciudades conocidas en la pregunta (case-insensitive)
    for ciudad in _KNOWN["ciudades"]:
        if ciudad in q_lower:
            # Recuperamos el valor con capitalización original del JSON
            docs = load_documents(get_data_path())
            original = next(d["ciudad"] for d in docs if d["ciudad"].lower() == ciudad)
            return {"ciudad": original}

    # Busca modalidades conocidas en la pregunta
    for modalidad in _KNOWN["modalidades"]:
        if modalidad in q_lower:
            docs = load_documents(get_data_path())
            original = next(d["modalidad"] for d in docs if d["modalidad"].lower() == modalidad)
            return {"modalidad": original}

    return None


class RAGRetriever:
    """
    Retriever con estrategia híbrida: filtro exacto + búsqueda semántica.

    Flujo de retrieve():
    1. Detecta si la pregunta tiene un filtro estructural (ciudad, modalidad).
    2. Si lo tiene:
       a. Busca con WHERE filter en ChromaDB → garantiza incluir chunks relevantes.
       b. Complementa con búsqueda semántica sin filtro para contexto adicional.
       c. Deduplica y devuelve hasta top_k chunks.
    3. Si no hay filtro → búsqueda semántica pura (comportamiento original).
    """

    def __init__(self, verbose: bool = False):
        self.verbose = verbose

        if verbose:
            print(f"\n  Cargando modelo de embeddings: {EMBEDDING_MODEL}...")

        self.model = SentenceTransformer(EMBEDDING_MODEL)

        chroma_path = get_chroma_path()
        self.client = chromadb.PersistentClient(path=chroma_path)

        try:
            self.collection = self.client.get_collection(COLLECTION_NAME)
        except Exception:
            raise RuntimeError(
                f"La colección '{COLLECTION_NAME}' no existe en ChromaDB.\n"
                f"Ejecuta primero: python -m app.ingest"
            )

        if verbose:
            print(f"  ✓ Modelo cargado. Colección '{COLLECTION_NAME}' lista.")
            print(f"  ✓ Documentos en colección: {self.collection.count()}")

    def retrieve(self, question: str, top_k: int = TOP_K) -> List[RetrievedChunk]:
        """
        Retorna los chunks más relevantes para la pregunta.

        Aplica RAG híbrido automáticamente cuando detecta filtros estructurales.
        """
        if self.verbose:
            self._print_retrieval_flow(question)

        query_embedding = self.model.encode([question])[0].tolist()
        metadata_filter = _detect_metadata_filter(question)

        if self.verbose and metadata_filter:
            print(f"\n  ★ Filtro estructural detectado: {metadata_filter}")
            print(f"  → Aplicando RAG Híbrido (filtro + semántica)")

        if metadata_filter:
            retrieved = self._hybrid_retrieve(query_embedding, metadata_filter, top_k)
        else:
            retrieved = self._semantic_retrieve(query_embedding, top_k)

        if self.verbose:
            self._print_results(retrieved)

        return retrieved

    def _semantic_retrieve(
        self, query_embedding: list, top_k: int
    ) -> List[RetrievedChunk]:
        """Búsqueda semántica pura — comportamiento original."""
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        return self._parse_results(results)

    def _hybrid_retrieve(
        self, query_embedding: list, where_filter: dict, top_k: int
    ) -> List[RetrievedChunk]:
        """
        RAG Híbrido: combina filtro exacto por metadato + búsqueda semántica.

        Paso 1 — Filtro exacto: recupera TODOS los chunks que coincidan con
        el filtro (ej: ciudad=Valparaíso). Garantiza que no se pierda ninguno.

        Paso 2 — Semántica sin filtro: recupera top_k chunks por similitud
        para enriquecer el contexto con información adicional relevante.

        Paso 3 — Merge: combina ambos resultados, deduplica por chunk_id,
        y ordena por score. Los chunks filtrados van primero si hay empate.
        """
        # ── Paso 1: chunks que cumplen el filtro exacto ──────────────────────
        filtered_chunks: List[RetrievedChunk] = []
        try:
            filtered_results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=self.collection.count(),  # traemos todos para el filtro
                where=where_filter,
                include=["documents", "metadatas", "distances"],
            )
            filtered_chunks = self._parse_results(filtered_results)
        except Exception:
            pass  # Si no hay ningún match, continuamos con semántica sola

        # ── Paso 2: búsqueda semántica complementaria ────────────────────────
        semantic_chunks = self._semantic_retrieve(query_embedding, top_k)

        # ── Paso 3: merge sin duplicados, filtrados primero ──────────────────
        seen_ids: set = set()
        merged: List[RetrievedChunk] = []

        for chunk in filtered_chunks + semantic_chunks:
            if chunk.chunk_id not in seen_ids:
                seen_ids.add(chunk.chunk_id)
                merged.append(chunk)
            if len(merged) >= top_k:
                break

        return merged

    def _parse_results(self, results: dict) -> List[RetrievedChunk]:
        """Convierte el resultado crudo de ChromaDB en RetrievedChunks."""
        retrieved = []
        for chunk_id, doc, meta, distance in zip(
            results["ids"][0],
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            retrieved.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    institucion=meta.get("institucion", ""),
                    ciudad=meta.get("ciudad", ""),
                    modalidad=meta.get("modalidad", ""),
                    contenido=doc,
                    score=round(distance, 4),
                )
            )
        return retrieved

    def _print_retrieval_flow(self, question: str) -> None:
        print(f"\n{'─' * 60}")
        print(f"  RETRIEVAL — Búsqueda Semántica + Híbrida")
        print(f"{'─' * 60}")
        print(f"\n  Pregunta: \"{question}\"")

    def _print_results(self, chunks: List[RetrievedChunk]) -> None:
        print(f"\n  Chunks recuperados:")
        for i, chunk in enumerate(chunks):
            print(f"\n  [{i+1}] Score: {chunk.score} | {chunk.institucion} ({chunk.ciudad})")
            print(f"       '{chunk.contenido[:150]}...'")
        print(f"\n  ✓ {len(chunks)} chunks recuperados.")


def retrieve(question: str, top_k: int = TOP_K, verbose: bool = False) -> List[RetrievedChunk]:
    """Función de conveniencia para retrieval sin instanciar la clase."""
    retriever = RAGRetriever(verbose=verbose)
    return retriever.retrieve(question, top_k=top_k)


if __name__ == "__main__":
    preguntas_demo = [
        "¿Qué instituciones ofrecen Engineer AI en Valparaíso?",
        "¿Qué opciones hay en modalidad online?",
        "¿Cuál institución tiene mayor empleabilidad?",
    ]

    retriever = RAGRetriever(verbose=True)
    for pregunta in preguntas_demo:
        print(f"\n{'█' * 70}")
        retriever.retrieve(pregunta)
