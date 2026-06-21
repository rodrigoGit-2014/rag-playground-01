"""
╔══════════════════════════════════════════════════════════════════════════════╗
║         VERSIÓN LANGCHAIN — RAG Engineer AI                                 ║
║                                                                              ║
║  Comparación directa con la implementación manual (app/).                   ║
║  Mismo resultado, menos código, pero más "magia" oculta.                    ║
╚══════════════════════════════════════════════════════════════════════════════╝

Instalar dependencias adicionales:
  pip install langchain langchain-community langchain-chroma langchain-ollama langchain-huggingface

Ejecutar:
  python langchain_version/rag_langchain.py
"""

# ─── Importaciones LangChain ──────────────────────────────────────────────────
# LangChain provee abstracciones de alto nivel. Cada componente tiene su
# paquete separado desde LangChain v0.2 (langchain-community, langchain-chroma, etc.)

from pathlib import Path
import json

from langchain_community.document_loaders import JSONLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain.schema import Document


# ─── Configuración ────────────────────────────────────────────────────────────

DATA_PATH = Path(__file__).parent.parent / "data" / "engineer_ai_documents.json"
CHROMA_PATH = str(Path(__file__).parent.parent / "chroma_db_langchain")
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "llama3.2"


# ─── PASO 1-2: Carga y Chunking con LangChain ────────────────────────────────

def load_and_chunk() -> list[Document]:
    """
    LangChain equivale a nuestros steps 1-2 combinados.

    En nuestra implementación manual:
      • load_documents()             → JSONLoader
      • institution_to_text()       → jq_schema / page_content
      • chunk_text()                → RecursiveCharacterTextSplitter

    LangChain lo hace con 2 objetos, pero oculta el control fino.
    """
    with open(DATA_PATH) as f:
        data = json.load(f)

    # Convertimos manualmente a Documents de LangChain porque el JSONLoader
    # con jq puede ser complicado para estructuras anidadas como malla_curricular.
    documents = []
    for doc in data:
        malla = ", ".join(doc["malla_curricular"])
        text = (
            f"Institución: {doc['institucion']}\n"
            f"Carrera: {doc['carrera']}\n"
            f"Duración: {doc['duracion']}\n"
            f"Modalidad: {doc['modalidad']}\n"
            f"Ciudad: {doc['ciudad']}\n"
            f"Empleabilidad: {doc['empleabilidad']}\n"
            f"Salario Promedio: {doc['salario_promedio']}\n"
            f"Proyección Laboral: {doc['proyeccion_laboral']}\n"
            f"Descripción: {doc['descripcion']}\n"
            f"Malla Curricular: {malla}"
        )
        documents.append(
            Document(
                page_content=text,
                metadata={"institucion": doc["institucion"], "ciudad": doc["ciudad"]},
            )
        )

    # RecursiveCharacterTextSplitter: divide por párrafos, luego oraciones,
    # luego palabras. Más inteligente que nuestro split por palabras.
    # chunk_overlap=50: los chunks se superponen 50 chars para no perder contexto
    # en los bordes (ej: si una oración cae entre dos chunks).
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50,
        length_function=len,
    )
    chunks = splitter.split_documents(documents)

    print(f"  Documentos originales: {len(documents)}")
    print(f"  Chunks generados: {len(chunks)} (con overlap de 50 chars)")

    return chunks


# ─── PASO 3-4: Embeddings + Vector DB con LangChain ─────────────────────────

def build_vectorstore(chunks: list[Document]) -> Chroma:
    """
    LangChain equivale a nuestros steps 3-4 combinados.

    En nuestra implementación manual:
      • SentenceTransformer.encode()  → HuggingFaceEmbeddings
      • chromadb.PersistentClient()   → Chroma(persist_directory=...)
      • collection.add()              → Chroma.from_documents()

    Chroma.from_documents() hace los 3 pasos en una línea.
    """
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_PATH,
        collection_name="engineer_ai_langchain",
    )

    print(f"  VectorStore creado en: {CHROMA_PATH}")
    print(f"  Chunks almacenados: {vectorstore._collection.count()}")

    return vectorstore


# ─── PASO 5-7: Retrieval + Generation con RetrievalQA ────────────────────────

def build_rag_chain(vectorstore: Chroma) -> RetrievalQA:
    """
    LangChain equivale a nuestros steps 5-7 combinados.

    En nuestra implementación manual:
      • retriever.retrieve()         → vectorstore.as_retriever()
      • build_augmented_prompt()     → PromptTemplate
      • generate_response()         → ChatOllama
      • Orquestación manual          → RetrievalQA.from_chain_type()

    Una cadena RetrievalQA encapsula el flujo completo.
    """
    llm = ChatOllama(model=LLM_MODEL, base_url="http://localhost:11434", temperature=0.3)

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3},
    )

    # El mismo prompt que en nuestra implementación manual, pero como template.
    # {context} y {question} son los placeholders que LangChain reemplaza.
    prompt_template = PromptTemplate(
        input_variables=["context", "question"],
        template="""CONTEXTO:
{context}

PREGUNTA:
{question}

INSTRUCCIONES:
Eres un asistente especializado en orientación vocacional para la carrera Engineer AI en Chile.
Responde la pregunta utilizando ÚNICAMENTE la información del contexto proporcionado.
Si el contexto no contiene información suficiente, indícalo explícitamente.
Responde en español de forma clara y útil.

RESPUESTA:""",
    )

    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        chain_type_kwargs={"prompt": prompt_template},
        return_source_documents=True,
    )

    return chain


# ─── Función Principal ────────────────────────────────────────────────────────

def run_langchain_rag(question: str) -> dict:
    print(f"\n{'█' * 70}")
    print(f"█  LANGCHAIN RAG — Consulta")
    print(f"{'█' * 70}\n")

    print("  Paso 1-2: Cargando y fragmentando documentos...")
    chunks = load_and_chunk()

    print("\n  Paso 3-4: Generando embeddings y almacenando en ChromaDB...")
    vectorstore = build_vectorstore(chunks)

    print("\n  Paso 5-7: Construyendo cadena RAG (retrieval + generation)...")
    chain = build_rag_chain(vectorstore)

    print(f"\n  Pregunta: \"{question}\"")
    print("  Generando respuesta...\n")

    result = chain.invoke({"query": question})

    sources = list({
        doc.metadata.get("institucion", "Desconocida")
        for doc in result.get("source_documents", [])
    })

    return {
        "answer": result["result"],
        "sources": sources,
        "chunks_retrieved": len(result.get("source_documents", [])),
    }


# ─── Comparación: Manual vs LangChain ────────────────────────────────────────

COMPARISON = """
╔══════════════════════════════════════════════════════════════════════════════╗
║          COMPARACIÓN: Implementación Manual vs LangChain                   ║
╚══════════════════════════════════════════════════════════════════════════════╝

┌─────────────────────┬──────────────────────┬─────────────────────────────────┐
│ Componente          │ Manual (app/)        │ LangChain                       │
├─────────────────────┼──────────────────────┼─────────────────────────────────┤
│ Carga documentos    │ json.load()          │ JSONLoader / Document            │
│ Conversión a texto  │ institution_to_text()│ page_content del Document       │
│ Chunking            │ chunk_text() manual  │ RecursiveCharacterTextSplitter  │
│ Embeddings          │ SentenceTransformer  │ HuggingFaceEmbeddings           │
│ Vector DB           │ chromadb directo     │ Chroma wrapper                  │
│ Retrieval           │ collection.query()   │ vectorstore.as_retriever()      │
│ Augmentation        │ build_augmented_     │ PromptTemplate con {context}    │
│                     │ prompt() manual      │                                 │
│ Generation          │ ollama.Client.chat() │ ChatOllama                      │
│ Orquestación        │ RAGPipeline manual   │ RetrievalQA.from_chain_type()   │
├─────────────────────┼──────────────────────┼─────────────────────────────────┤
│ Líneas de código    │ ~400 líneas          │ ~120 líneas                     │
│ Control fino        │ Total                │ Limitado (la cadena es opaca)   │
│ Debugging           │ Fácil (ves todo)     │ Difícil (cadena abstracta)      │
│ Personalización     │ Ilimitada            │ Moderada (hooks y callbacks)    │
│ Curva aprendizaje   │ Alta (pero entiendes)│ Baja (pero no entiendes)        │
│ Mantenimiento       │ Más código propio    │ Depende de versiones LangChain  │
│ Portabilidad        │ Fácil               │ Acoplado al ecosistema LC        │
└─────────────────────┴──────────────────────┴─────────────────────────────────┘

¿Cuándo usar cada uno?

  Manual (app/):
    ✓ Cuando necesitas entender RAG a fondo (aprendizaje, investigación).
    ✓ Cuando el control total es crítico (sistemas de producción complejos).
    ✓ Cuando quieres menos dependencias externas.
    ✓ Cuando el debugging debe ser transparente.

  LangChain:
    ✓ Prototipado rápido (POCs, hackathons).
    ✓ Cuando usas múltiples LLMs o vector DBs intercambiables.
    ✓ Proyectos donde la velocidad de desarrollo > el control fino.
    ✓ Cuando el equipo ya conoce LangChain.

  Conclusión para este proyecto educativo:
    La implementación manual enseña RAG. LangChain lo oculta.
    Aprende manual primero, luego usa LangChain si necesitas velocidad.
"""


if __name__ == "__main__":
    print(COMPARISON)

    question = "¿Qué instituciones ofrecen Engineer AI en modalidad online?"
    try:
        result = run_langchain_rag(question)
        print(f"\nRespuesta:\n{result['answer']}")
        print(f"\nFuentes: {result['sources']}")
    except ImportError as e:
        print(f"\n[ERROR] Dependencias LangChain no instaladas: {e}")
        print("Ejecuta: pip install langchain langchain-community langchain-chroma langchain-ollama langchain-huggingface")
