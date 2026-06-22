"""
Modelos de datos del sistema RAG.

Usamos Pydantic para definir las estructuras de datos. Pydantic valida
automáticamente los tipos en tiempo de ejecución, lo que nos ayuda a detectar
errores tempranos cuando los datos no tienen el formato esperado.
"""

from pydantic import BaseModel, Field
from typing import List, Optional


class Institution(BaseModel):
    """Representa una institución educativa con su carrera Engineer AI."""
    institucion: str
    carrera: str
    duracion: str
    modalidad: str
    ciudad: str
    empleabilidad: str
    salario_promedio: str
    proyeccion_laboral: str
    descripcion: str
    malla_curricular: List[str]


class Chunk(BaseModel):
    """
    Un fragmento (chunk) de texto listo para ser embebido.

    ¿Por qué dividimos los documentos en chunks?
    Los modelos de embeddings tienen una ventana de contexto limitada (típicamente
    512 tokens). Si intentamos embeber un documento completo de 2000 palabras,
    el modelo lo truncará. Al dividir en chunks, cada fragmento cabe perfectamente
    y además la búsqueda es más precisa: recuperamos sólo la parte relevante,
    no el documento completo.

    ciudad y modalidad se guardan como metadatos en ChromaDB para permitir
    filtros exactos (RAG híbrido) cuando la búsqueda semántica no es suficiente.
    """
    chunk_id: str
    institucion: str
    ciudad: str
    modalidad: str
    contenido: str


class RetrievedChunk(BaseModel):
    """Un chunk recuperado de la base de datos vectorial, con su score de similitud."""
    chunk_id: str
    institucion: str
    ciudad: str = ""
    modalidad: str = ""
    contenido: str
    score: float = Field(description="Distancia coseno: 0 = idéntico, 2 = opuesto. Menor = más similar.")


class QueryRequest(BaseModel):
    """Cuerpo de la petición POST /ask."""
    question: str = Field(
        description="Pregunta del usuario sobre la carrera Engineer AI",
        examples=["¿Qué instituciones ofrecen modalidad online?"]
    )


class QueryResponse(BaseModel):
    """Respuesta del sistema RAG al usuario."""
    answer: str = Field(description="Respuesta generada por el LLM usando el contexto recuperado.")
    sources: List[str] = Field(description="Lista de instituciones usadas como fuente.")
    chunks_retrieved: int = Field(description="Número de chunks recuperados de la base vectorial.")
    generated_with: str = Field(default="RAG + llama3 via Ollama")


class IngestStats(BaseModel):
    """Estadísticas del proceso de ingesta."""
    documents_processed: int
    chunks_generated: int
    embeddings_dimension: int
    collection_name: str
