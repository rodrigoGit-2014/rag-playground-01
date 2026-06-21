"""
╔══════════════════════════════════════════════════════════════════════════════╗
║              PASO 8: API REST con FastAPI                                   ║
║                                                                              ║
║  Endpoints:                                                                  ║
║    POST /ask           — Consulta RAG principal                             ║
║    GET  /health        — Estado del sistema                                 ║
║    GET  /institutions  — Lista de instituciones en la base de conocimiento  ║
║    GET  /debug/prompt  — Muestra el prompt aumentado sin generar respuesta  ║
╚══════════════════════════════════════════════════════════════════════════════╝

Ejecutar:  uvicorn app.api:app --reload --port 8000
Docs:      http://localhost:8000/docs  (Swagger UI automático de FastAPI)
"""

from contextlib import asynccontextmanager
from typing import List

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from app.models import QueryRequest, QueryResponse
from app.rag_pipeline import RAGPipeline
from app.utils import load_documents, get_data_path

# ─── Estado Global de la Aplicación ──────────────────────────────────────────
#
# Usamos lifespan (recomendado en FastAPI moderno) para inicializar el pipeline
# una sola vez al arrancar. Si lo inicializáramos en cada request, el modelo de
# embeddings se cargaría 100 veces por segundo bajo carga. Muy ineficiente.
# ─────────────────────────────────────────────────────────────────────────────

pipeline: RAGPipeline | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Inicializa recursos al arrancar y los libera al apagar."""
    global pipeline
    print("[API] Inicializando RAG Pipeline...")
    try:
        pipeline = RAGPipeline(verbose=False)
        print("[API] Pipeline listo. La API está activa.")
    except RuntimeError as e:
        print(f"[API] ADVERTENCIA: {e}")
        print("[API] Ejecuta 'python -m app.ingest' antes de usar /ask")
    yield
    print("[API] Apagando servidor.")


# ─── Aplicación FastAPI ───────────────────────────────────────────────────────

app = FastAPI(
    title="RAG Engineer AI — API",
    description="""
## Sistema RAG para Orientación Vocacional: Carrera Engineer AI

Este sistema implementa **Retrieval Augmented Generation (RAG)** para responder
preguntas sobre la carrera Engineer AI en instituciones chilenas ficticias.

### Flujo RAG
1. **Retrieval**: La pregunta se convierte en embedding y se busca en ChromaDB
2. **Augmentation**: Los chunks recuperados se añaden como contexto al prompt
3. **Generation**: llama3.2 (Ollama) genera la respuesta basada en el contexto

### Cómo usar
1. Ejecuta `python -m app.ingest` para poblar la base de datos vectorial
2. Asegúrate de que Ollama esté corriendo: `ollama serve`
3. Llama al endpoint `POST /ask` con tu pregunta
    """,
    version="1.0.0",
    lifespan=lifespan,
)


# ─── Modelos de Respuesta Adicionales ────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str
    pipeline_ready: bool
    message: str


class InstitutionSummary(BaseModel):
    institucion: str
    ciudad: str
    modalidad: str
    duracion: str
    empleabilidad: str
    salario_promedio: str


class DebugPromptRequest(BaseModel):
    question: str


class DebugPromptResponse(BaseModel):
    question: str
    augmented_prompt: str
    note: str = "Este es el prompt exacto que se envía al LLM. Útil para debugging."


# ─── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["Sistema"])
def health_check():
    """
    Verifica que la API y el pipeline RAG estén operativos.

    Útil para monitoreo y para confirmar que la ingesta fue exitosa.
    """
    ready = pipeline is not None
    return HealthResponse(
        status="ok" if ready else "degraded",
        pipeline_ready=ready,
        message=(
            "Sistema operativo. Pipeline RAG listo para consultas."
            if ready
            else "Pipeline no inicializado. Ejecuta 'python -m app.ingest' primero."
        ),
    )


@app.post("/ask", response_model=QueryResponse, tags=["RAG"])
def ask_question(request: QueryRequest):
    """
    Endpoint principal del sistema RAG.

    Recibe una pregunta en español sobre la carrera Engineer AI y retorna:
    - **answer**: Respuesta generada por llama3.2 usando contexto recuperado.
    - **sources**: Instituciones que sirvieron como fuente de información.
    - **chunks_retrieved**: Número de fragmentos usados como contexto.

    ### Ejemplos de preguntas
    - ¿Qué instituciones ofrecen modalidad online?
    - ¿Cuál tiene mayor empleabilidad?
    - Vivo en Concepción y trabajo de día. ¿Qué opción me recomiendan?
    - ¿Qué universidades enseñan MLOps en su malla?
    """
    if pipeline is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "Pipeline RAG no inicializado. "
                "Ejecuta 'python -m app.ingest' y reinicia el servidor."
            ),
        )

    if not request.question.strip():
        raise HTTPException(status_code=400, detail="La pregunta no puede estar vacía.")

    try:
        response = pipeline.ask(request.question)
        return response
    except ConnectionError as e:
        raise HTTPException(
            status_code=503,
            detail=f"No se puede conectar a Ollama: {str(e)}"
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error interno del pipeline RAG: {str(e)}"
        )


@app.get("/institutions", response_model=List[InstitutionSummary], tags=["Datos"])
def list_institutions():
    """
    Lista todas las instituciones disponibles en la base de conocimiento.

    Retorna un resumen de cada institución sin necesitar consultar ChromaDB.
    Útil para mostrar al usuario qué datos tiene el sistema antes de preguntar.
    """
    data_path = get_data_path()
    documents = load_documents(data_path)

    return [
        InstitutionSummary(
            institucion=doc["institucion"],
            ciudad=doc["ciudad"],
            modalidad=doc["modalidad"],
            duracion=doc["duracion"],
            empleabilidad=doc["empleabilidad"],
            salario_promedio=doc["salario_promedio"],
        )
        for doc in documents
    ]


@app.post("/debug/prompt", response_model=DebugPromptResponse, tags=["Debug"])
def get_augmented_prompt(request: DebugPromptRequest):
    """
    Retorna el prompt aumentado que se enviaría al LLM, sin generar respuesta.

    Útil para entender cómo el sistema construye el contexto y para debugging.
    Esta transparencia es clave para sistemas RAG en producción: siempre debes
    poder inspeccionar el prompt para entender por qué el LLM respondió así.
    """
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline no inicializado.")

    prompt = pipeline.get_augmented_prompt(request.question)
    return DebugPromptResponse(
        question=request.question,
        augmented_prompt=prompt,
    )


@app.get("/", tags=["Sistema"])
def root():
    """Redirección a la documentación."""
    return JSONResponse(
        content={
            "message": "RAG Engineer AI API",
            "docs": "/docs",
            "health": "/health",
            "ask": "POST /ask",
        }
    )
