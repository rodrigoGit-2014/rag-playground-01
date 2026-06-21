"""
╔══════════════════════════════════════════════════════════════════════════════╗
║              PIPELINE RAG COMPLETO — Orquestador Principal                  ║
║                                                                              ║
║  Este módulo conecta todas las piezas del sistema RAG:                      ║
║  Pregunta → Retrieval → Augmentation → Generation → Respuesta               ║
╚══════════════════════════════════════════════════════════════════════════════╝

Diagrama del flujo completo:

  Usuario hace una pregunta
         │
         ▼
  ┌─────────────────┐
  │  RAGPipeline    │
  │                 │
  │  1. Retrieval   │ ──── Embedding pregunta ──→ ChromaDB ──→ Top-3 chunks
  │                 │
  │  2. Augmentation│ ──── Chunks + Pregunta ──→ Prompt enriquecido
  │                 │
  │  3. Generation  │ ──── Prompt ──→ Ollama (llama3.2) ──→ Respuesta
  └─────────────────┘
         │
         ▼
  Respuesta + Fuentes
"""

from typing import List

from app.models import QueryResponse, RetrievedChunk
from app.retrieval import RAGRetriever
from app.generation import generate, build_augmented_prompt


class RAGPipeline:
    """
    Orquestador del pipeline RAG completo.

    Diseño de la clase:
    - Cargamos el retriever una vez en __init__ (modelo de embeddings cuesta ~2s).
    - El método `ask` ejecuta el flujo completo para cada pregunta.
    - `verbose=True` muestra el flujo interno paso a paso (ideal para aprendizaje).
    """

    def __init__(self, verbose: bool = False):
        self.verbose = verbose
        self.retriever = RAGRetriever(verbose=verbose)

    def ask(self, question: str) -> QueryResponse:
        """
        Procesa una pregunta a través del pipeline RAG completo.

        Returns:
            QueryResponse con la respuesta generada, fuentes y metadata.
        """
        if self.verbose:
            self._print_pipeline_start(question)

        # ── Etapa 1: Retrieval ─────────────────────────────────────────────
        chunks: List[RetrievedChunk] = self.retriever.retrieve(
            question, verbose=self.verbose
        )

        # ── Etapa 2: Augmentation (implícita en generation.generate) ───────
        # ── Etapa 3: Generation ────────────────────────────────────────────
        answer = generate(question, chunks, verbose=self.verbose)

        # Deduplicamos las fuentes (puede haber varios chunks de la misma institución)
        sources = list(dict.fromkeys(chunk.institucion for chunk in chunks))

        return QueryResponse(
            answer=answer,
            sources=sources,
            chunks_retrieved=len(chunks),
        )

    def get_augmented_prompt(self, question: str) -> str:
        """Retorna el prompt aumentado sin llegar a generar la respuesta. Útil para debug."""
        chunks = self.retriever.retrieve(question)
        return build_augmented_prompt(question, chunks)

    def _print_pipeline_start(self, question: str) -> None:
        print(f"\n{'█' * 70}")
        print(f"█  PIPELINE RAG — Nueva Consulta")
        print(f"{'█' * 70}")
        print(f"\n  Pregunta: \"{question}\"")
        print(f"\n  Flujo: Pregunta → Retrieval → Augmentation → Generation")


# ─── Demo de Casos de Uso ─────────────────────────────────────────────────────

DEMO_CASES = [
    {
        "titulo": "Pregunta factual",
        "pregunta": "¿Cuánto dura Engineer AI en el Instituto Tecnológico Andes?",
        "descripcion": "El sistema debe recuperar el chunk que contiene la duración exacta.",
    },
    {
        "titulo": "Comparación",
        "pregunta": "Compara las instituciones según empleabilidad.",
        "descripcion": "Multi-chunk: el sistema debe combinar datos de varias instituciones.",
    },
    {
        "titulo": "Recomendación contextual",
        "pregunta": "Trabajo durante el día. ¿Qué alternativa de Engineer AI podría adaptarse mejor?",
        "descripcion": "El sistema debe razonar sobre la modalidad online/híbrida.",
    },
    {
        "titulo": "Pregunta fuera del conocimiento",
        "pregunta": "¿Cuál será la empleabilidad de Engineer AI en el año 2045?",
        "descripcion": "El sistema debe reconocer que no tiene esta información.",
    },
    {
        "titulo": "Multi-hop (ciudad + modalidad)",
        "pregunta": "Vivo en Concepción y necesito modalidad online. ¿Qué opciones tengo?",
        "descripcion": "Combina filtrado por ciudad Y modalidad desde múltiples chunks.",
    },
]


def run_demo():
    """Ejecuta todos los casos de uso de demostración."""
    print("\n" + "█" * 70)
    print("█  DEMO — CASOS DE USO DEL SISTEMA RAG")
    print("█" * 70)

    pipeline = RAGPipeline(verbose=False)

    for i, case in enumerate(DEMO_CASES, 1):
        print(f"\n{'═' * 70}")
        print(f"  CASO {i}: {case['titulo']}")
        print(f"{'═' * 70}")
        print(f"  Descripción: {case['descripcion']}")
        print(f"  Pregunta: \"{case['pregunta']}\"")
        print(f"{'─' * 70}")

        try:
            response = pipeline.ask(case["pregunta"])
            print(f"\n  RESPUESTA:")
            print(f"  {response.answer}")
            print(f"\n  FUENTES USADAS: {', '.join(response.sources)}")
            print(f"  CHUNKS RECUPERADOS: {response.chunks_retrieved}")
            print(f"  GENERADO CON: {response.generated_with}")
        except Exception as e:
            print(f"\n  [ERROR] {e}")


# ─── Arquitecturas Avanzadas (Conceptual) ────────────────────────────────────

HYBRID_RAG_ARCHITECTURE = """
┌─────────────────────────────────────────────────────────────┐
│          RAG HÍBRIDO: Vectorial + Estructurado              │
└─────────────────────────────────────────────────────────────┘

Pregunta del usuario
        │
        ├─── Query Analyzer ────────────────────┐
        │    (determina tipo de consulta)       │
        │                                       │
        ▼                                       ▼
┌──────────────┐                    ┌──────────────────┐
│  ChromaDB    │                    │   PostgreSQL     │
│  (Semántico) │                    │  (Estructurado)  │
│              │                    │                  │
│ "¿Qué es     │                    │ SELECT * WHERE   │
│  MLOps?"     │                    │ empleabilidad >  │
│              │                    │ '90%' AND        │
│              │                    │ ciudad='Santiago' │
└──────────────┘                    └──────────────────┘
        │                                       │
        └──────────── Fusion ───────────────────┘
                          │
                          ▼
                    LLM Generation
                          │
                          ▼
                    Respuesta Híbrida

Cuándo usar PostgreSQL:
  • Filtros exactos: ciudad = 'Santiago'
  • Rangos numéricos: salario > 2.000.000
  • Conteos: COUNT(*) WHERE modalidad = 'Online'

Cuándo usar ChromaDB:
  • Búsquedas semánticas: "¿cuál es mejor para trabajar y estudiar?"
  • Preguntas abiertas sin criterios exactos
"""

AGENTIC_RAG_ARCHITECTURE = """
┌─────────────────────────────────────────────────────────────┐
│                    AGENTIC RAG                              │
│         El agente decide qué herramientas usar              │
└─────────────────────────────────────────────────────────────┘

Usuario: "Soy ingeniero civil con 3 años de experiencia,
         busco reconvertirme. ¿Qué opción me recomiendas?"
                          │
                          ▼
              ┌─────────────────────┐
              │   Agente LLM        │
              │   (Planificador)    │
              └─────────────────────┘
                   │    │    │
         ┌─────────┘    │    └─────────┐
         ▼              ▼              ▼
  ┌────────────┐  ┌───────────┐  ┌──────────────┐
  │  Tool 1:   │  │  Tool 2:  │  │  Tool 3:     │
  │  Perfil    │  │  RAG      │  │  Comparador  │
  │  Usuario   │  │  Search   │  │  de Opciones │
  │            │  │           │  │              │
  │  - Exp: 3y │  │  Recupera │  │  Rankeado    │
  │  - BG: CI  │  │  info de  │  │  por fit con │
  │  - Horario │  │  modali-  │  │  el perfil   │
  │    diurno  │  │  dad      │  │  del usuario │
  └────────────┘  └───────────┘  └──────────────┘
         │              │              │
         └──────────────┴──────────────┘
                          │
                          ▼
              ┌─────────────────────┐
              │   Agente LLM        │
              │   (Sintetizador)    │
              │   Combina toda      │
              │   la información    │
              └─────────────────────┘
                          │
                          ▼
          "Para tu perfil, te recomiendo la
           Universidad Innovación Austral (online)
           porque permite compatibilizar con trabajo
           diurno y tiene 91% de empleabilidad..."
"""


if __name__ == "__main__":
    run_demo()

    print("\n\n" + "═" * 70)
    print("  ARQUITECTURAS AVANZADAS (Referencia)")
    print("=" * 70)
    print("\n  RAG HÍBRIDO:")
    print(HYBRID_RAG_ARCHITECTURE)
    print("\n  AGENTIC RAG:")
    print(AGENTIC_RAG_ARCHITECTURE)
