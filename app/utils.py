"""
Utilidades compartidas del sistema RAG.

Este módulo contiene las funciones de bajo nivel que el resto de los componentes
utiliza: conversión de documentos a texto y el algoritmo de chunking.
"""

import json
import os
from pathlib import Path
from typing import List

from app.models import Chunk


# ─── Conversión de Documentos a Texto ────────────────────────────────────────
#
# ¿Por qué convertimos a texto plano?
# Los LLMs y los modelos de embeddings trabajan con texto. Un JSON es útil para
# programas, pero un modelo de lenguaje entiende mejor "Institución: X, Ciudad: Y"
# que {"institucion": "X", "ciudad": "Y"}. El formato texto reproduce cómo un
# humano escribiría la información, y los modelos fueron entrenados mayoritariamente
# con texto humano.
# ─────────────────────────────────────────────────────────────────────────────

def institution_to_text(data: dict) -> str:
    """
    Convierte un diccionario de institución en texto legible para el LLM.

    El formato es deliberadamente simple y estructurado. Usamos etiquetas tipo
    "Campo: Valor" porque los LLMs de texto como llama3.2 reconocen bien este
    patrón — es similar a cómo aparecen fichas técnicas en Wikipedia y libros.
    """
    malla = "\n  - ".join(data.get("malla_curricular", []))
    return (
        f"Institución: {data['institucion']}\n"
        f"Carrera: {data['carrera']}\n"
        f"Duración: {data['duracion']}\n"
        f"Modalidad: {data['modalidad']}\n"
        f"Ciudad: {data['ciudad']}\n"
        f"Empleabilidad: {data['empleabilidad']}\n"
        f"Salario Promedio: {data['salario_promedio']}\n"
        f"Proyección Laboral: {data['proyeccion_laboral']}\n"
        f"Descripción: {data['descripcion']}\n"
        f"Malla Curricular:\n  - {malla}"
    )


# ─── Chunking Manual ──────────────────────────────────────────────────────────
#
# ¿Qué es el chunking?
# Imagina que tienes un libro y lo recortas en páginas individuales. Cada página
# (chunk) contiene una parte de la historia. Cuando alguien pregunta algo, buscamos
# en qué página(s) está la respuesta en lugar de releer todo el libro.
#
# Estrategias de chunking (de simple a avanzado):
#   1. Por caracteres fijos (lo que implementamos aquí) — simple pero efectivo.
#   2. Por oraciones — respeta límites gramaticales.
#   3. Por párrafos — respeta límites semánticos.
#   4. Recursivo con overlap — lo que usa LangChain por defecto.
#   5. Semántico — divide donde cambia el tema (más avanzado).
#
# El tamaño del chunk impacta directamente la calidad del RAG:
#   - Muy pequeño: contexto insuficiente, respuestas incompletas.
#   - Muy grande: demasiado ruido, el LLM se confunde.
#   - 200-500 caracteres: punto dulce para documentos cortos como los nuestros.
# ─────────────────────────────────────────────────────────────────────────────

def chunk_text(text: str, chunk_size: int = 300) -> List[str]:
    """
    Divide un texto en chunks de aproximadamente `chunk_size` caracteres.

    Algoritmo: dividimos por palabras (no por caracteres) para no cortar palabras
    a la mitad. Acumulamos palabras hasta casi llegar al límite, luego guardamos
    el chunk y empezamos uno nuevo.
    """
    words = text.split()
    chunks: List[str] = []
    current_chunk = ""

    for word in words:
        # +1 por el espacio que agregaríamos entre palabras
        if len(current_chunk) + len(word) + 1 <= chunk_size:
            current_chunk += (" " if current_chunk else "") + word
        else:
            if current_chunk:
                chunks.append(current_chunk)
            current_chunk = word

    if current_chunk:
        chunks.append(current_chunk)

    return chunks


def build_chunks_from_institution(data: dict, doc_index: int) -> List[Chunk]:
    """
    Convierte una institución en una lista de Chunks listos para embeber.

    Cada chunk recibe un ID único que incluye el índice del documento y el
    número del fragmento. Esto nos permite rastrear de dónde vino cada chunk
    cuando lo recuperamos más tarde.
    """
    text = institution_to_text(data)
    raw_chunks = chunk_text(text)

    chunks = []
    for chunk_idx, content in enumerate(raw_chunks):
        chunk = Chunk(
            chunk_id=f"doc_{doc_index}_chunk_{chunk_idx}",
            institucion=data["institucion"],
            ciudad=data["ciudad"],
            modalidad=data["modalidad"],
            contenido=content,
        )
        chunks.append(chunk)

    return chunks


def load_documents(data_path: str | Path) -> List[dict]:
    """Carga el JSON de instituciones desde disco."""
    with open(data_path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_data_path() -> Path:
    """Retorna la ruta al archivo de datos, funciona tanto local como en Docker."""
    base = Path(__file__).parent.parent
    return base / "data" / "engineer_ai_documents.json"


def get_chroma_path() -> str:
    """Retorna la ruta al directorio de ChromaDB."""
    base = Path(__file__).parent.parent
    return str(base / "chroma_db")
