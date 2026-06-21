"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    PASO 5: RETRIEVAL (Recuperación)                         ║
║                                                                              ║
║  Flujo:                                                                      ║
║  Pregunta → Embedding → Búsqueda Vectorial → Top-K Chunks                  ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

from typing import List

import chromadb
from sentence_transformers import SentenceTransformer

from app.models import RetrievedChunk
from app.utils import get_chroma_path

COLLECTION_NAME = "engineer_ai"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
TOP_K = 3  # Recuperamos los 3 chunks más relevantes


class RAGRetriever:
    """
    Encapsula la lógica de búsqueda semántica.

    Usamos una clase para cargar el modelo y el cliente de ChromaDB una sola vez
    (en __init__) y reutilizarlos en cada búsqueda. Cargar SentenceTransformer
    tarda ~2 segundos — hacerlo en cada query sería inaceptable en producción.
    """

    def __init__(self, verbose: bool = False):
        self.verbose = verbose

        if verbose:
            print(f"\n  Cargando modelo de embeddings: {EMBEDDING_MODEL}...")

        self.model = SentenceTransformer(EMBEDDING_MODEL)

        chroma_path = get_chroma_path()
        self.client = chromadb.PersistentClient(path=chroma_path)

        # Intentamos obtener la colección. Si no existe, guiamos al usuario.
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
        Dado una pregunta en texto, retorna los `top_k` chunks más relevantes.

        ¿Cómo funciona la búsqueda por similitud?
        ══════════════════════════════════════════
        1. Convertimos la pregunta a un embedding (vector de 384 números).
        2. ChromaDB calcula la distancia coseno entre ese vector y TODOS los
           embeddings almacenados.
        3. Retorna los K más cercanos.

        La distancia coseno mide el ángulo entre dos vectores:
          • 0.0 = vectores idénticos (textos iguales)
          • 0.5 = vectores moderadamente similares
          • 1.0 = vectores ortogonales (sin relación)
          • 2.0 = vectores opuestos

        En ChromaDB con métrica coseno, el score que devuelve es la DISTANCIA,
        no la similitud. Por eso: score bajo = más relevante.
        """
        if self.verbose:
            self._print_retrieval_flow(question)

        # Paso 1: Convertir la pregunta a embedding
        query_embedding = self.model.encode([question])[0]

        if self.verbose:
            print(f"\n  Embedding de la pregunta (primeros 6 valores):")
            print(f"  {query_embedding[:6].tolist()}")
            print(f"  ... (384 valores en total)")

        # Paso 2: Buscar en ChromaDB los top_k chunks más cercanos
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        # Paso 3: Construir la lista de RetrievedChunks
        retrieved: List[RetrievedChunk] = []
        for chunk_id, doc, meta, distance in zip(
            results["ids"][0],
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            retrieved.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    institucion=meta["institucion"],
                    contenido=doc,
                    score=round(distance, 4),
                )
            )

        if self.verbose:
            self._print_results(retrieved)

        return retrieved

    def _print_retrieval_flow(self, question: str) -> None:
        print(f"\n{'─' * 60}")
        print(f"  RETRIEVAL — Búsqueda Semántica")
        print(f"{'─' * 60}")
        print(f"\n  Pregunta: \"{question}\"")
        print(f"\n  Flujo:")
        print(f"  Pregunta → Embedding (384D) → Similarity Search → Top-{TOP_K}")

    def _print_results(self, chunks: List[RetrievedChunk]) -> None:
        print(f"\n  Chunks recuperados:")
        for i, chunk in enumerate(chunks):
            print(f"\n  [{i+1}] Score de distancia: {chunk.score} (menor = más relevante)")
            print(f"       Institución: {chunk.institucion}")
            print(f"       Contenido: '{chunk.contenido[:150]}...'")

        print(f"\n  ✓ Recuperación completada. {len(chunks)} chunks encontrados.")


def retrieve(question: str, top_k: int = TOP_K, verbose: bool = False) -> List[RetrievedChunk]:
    """Función de conveniencia para retrieval sin instanciar la clase."""
    retriever = RAGRetriever(verbose=verbose)
    return retriever.retrieve(question, top_k=top_k)


if __name__ == "__main__":
    preguntas_demo = [
        "¿Qué instituciones ofrecen Engineer AI en modalidad online?",
        "¿Cuál institución tiene mayor empleabilidad?",
        "¿Qué universidades enseñan MLOps?",
    ]

    retriever = RAGRetriever(verbose=True)

    for pregunta in preguntas_demo:
        print(f"\n{'█' * 70}")
        chunks = retriever.retrieve(pregunta)
        print(f"\n  → Respuesta será generada con {len(chunks)} fragmentos de contexto.")
