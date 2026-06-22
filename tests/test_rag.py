"""
Tests unitarios del sistema RAG.

Ejecutar:  pytest tests/ -v
           pytest tests/ -v --tb=short   (output más compacto)

Filosofía de testing en RAG:
  • Chunking y conversión de texto: tests deterministas (mismo input → mismo output).
  • Embeddings: verificamos propiedades (dimensión, similitud), no valores exactos.
  • Retrieval: verificamos que recuperamos chunks relevantes (tests de integración).
  • Generación de prompts: verificamos estructura, no el texto generado por el LLM.
  • No mockeamos ChromaDB porque los tests de integración deben usar datos reales.
"""

import pytest
import json
from pathlib import Path

from app.models import Chunk, QueryRequest, QueryResponse
from app.utils import (
    institution_to_text,
    chunk_text,
    build_chunks_from_institution,
    load_documents,
    get_data_path,
)
from app.generation import build_augmented_prompt
from app.models import RetrievedChunk


# ─── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_institution():
    """Institución de ejemplo para tests. Evita dependencia del JSON de datos."""
    return {
        "institucion": "Universidad Test",
        "carrera": "Engineer AI",
        "duracion": "4 años",
        "modalidad": "Online",
        "ciudad": "Santiago",
        "empleabilidad": "90%",
        "salario_promedio": "CLP 2.000.000",
        "proyeccion_laboral": "Alta demanda en startups de IA",
        "descripcion": "Universidad ficticia para testing del sistema RAG.",
        "malla_curricular": [
            "Python para IA",
            "Machine Learning",
            "Deep Learning",
            "NLP",
            "MLOps",
            "Visión por Computadora",
            "IA Generativa",
            "Ética en IA",
        ],
    }


@pytest.fixture
def sample_chunks():
    """Chunks de ejemplo para tests de generación de prompts."""
    return [
        RetrievedChunk(
            chunk_id="doc_0_chunk_0",
            institucion="Universidad Test",
            ciudad="Santiago",
            modalidad="Online",
            contenido="Institución: Universidad Test\nModalidad: Online\nCiudad: Santiago",
            score=0.1,
        ),
        RetrievedChunk(
            chunk_id="doc_0_chunk_1",
            institucion="Universidad Test",
            ciudad="Santiago",
            modalidad="Online",
            contenido="Empleabilidad: 90%\nSalario Promedio: CLP 2.000.000",
            score=0.2,
        ),
    ]




# ─── Tests: Conversión a Texto ────────────────────────────────────────────────

class TestInstitutionToText:
    def test_contains_all_fields(self, sample_institution):
        text = institution_to_text(sample_institution)
        assert "Universidad Test" in text
        assert "Engineer AI" in text
        assert "4 años" in text
        assert "Online" in text
        assert "Santiago" in text
        assert "90%" in text
        assert "CLP 2.000.000" in text

    def test_malla_curricular_included(self, sample_institution):
        text = institution_to_text(sample_institution)
        for subject in sample_institution["malla_curricular"]:
            assert subject in text, f"'{subject}' no encontrado en el texto"

    def test_returns_string(self, sample_institution):
        result = institution_to_text(sample_institution)
        assert isinstance(result, str)

    def test_not_empty(self, sample_institution):
        result = institution_to_text(sample_institution)
        assert len(result) > 100


# ─── Tests: Chunking ──────────────────────────────────────────────────────────

class TestChunking:
    def test_short_text_single_chunk(self):
        text = "Texto corto"
        chunks = chunk_text(text, chunk_size=300)
        assert len(chunks) == 1
        assert chunks[0] == "Texto corto"

    def test_long_text_multiple_chunks(self):
        # Texto más largo que el chunk_size
        text = "palabra " * 100  # ~800 caracteres
        chunks = chunk_text(text, chunk_size=100)
        assert len(chunks) > 1

    def test_chunks_respect_size_limit(self):
        text = "Esta es una oración de prueba con varias palabras para el chunking. " * 20
        chunk_size = 200
        chunks = chunk_text(text, chunk_size=chunk_size)
        for chunk in chunks:
            # Toleramos que una palabra muy larga pueda superar el límite marginalmente
            assert len(chunk) <= chunk_size + 50, f"Chunk demasiado largo: {len(chunk)}"

    def test_no_words_lost(self):
        text = "alfa beta gamma delta epsilon"
        chunks = chunk_text(text, chunk_size=15)
        joined = " ".join(chunks)
        # Todas las palabras deben estar presentes en algún chunk
        for word in text.split():
            assert word in joined, f"Palabra '{word}' perdida durante el chunking"

    def test_empty_text_returns_empty_list(self):
        chunks = chunk_text("", chunk_size=300)
        assert chunks == []

    def test_chunk_ids_are_unique(self, sample_institution):
        chunks = build_chunks_from_institution(sample_institution, doc_index=0)
        ids = [c.chunk_id for c in chunks]
        assert len(ids) == len(set(ids)), "Los chunk_ids no son únicos"

    def test_chunk_preserves_metadata(self, sample_institution):
        chunks = build_chunks_from_institution(sample_institution, doc_index=2)
        for chunk in chunks:
            assert chunk.institucion == "Universidad Test"
            assert chunk.ciudad == "Santiago"
            assert chunk.modalidad == "Online"
            assert chunk.chunk_id.startswith("doc_2_")
            assert isinstance(chunk.contenido, str)
            assert len(chunk.contenido) > 0

    def test_chunk_id_format(self, sample_institution):
        chunks = build_chunks_from_institution(sample_institution, doc_index=1)
        for i, chunk in enumerate(chunks):
            assert chunk.chunk_id == f"doc_1_chunk_{i}"


# ─── Tests: Generación de Prompts ────────────────────────────────────────────

class TestPromptBuilding:
    def test_prompt_contains_question(self, sample_chunks):
        question = "¿Qué modalidad ofrece la Universidad Test?"
        prompt = build_augmented_prompt(question, sample_chunks)
        assert question in prompt

    def test_prompt_contains_context(self, sample_chunks):
        prompt = build_augmented_prompt("¿Modalidad?", sample_chunks)
        assert "Universidad Test" in prompt
        assert "Online" in prompt

    def test_prompt_has_instructions(self, sample_chunks):
        prompt = build_augmented_prompt("¿Modalidad?", sample_chunks)
        # Las instrucciones deben estar presentes para prevenir alucinaciones
        assert "ÚNICAMENTE" in prompt or "únicamente" in prompt

    def test_prompt_has_context_section(self, sample_chunks):
        prompt = build_augmented_prompt("¿?", sample_chunks)
        assert "CONTEXTO" in prompt

    def test_prompt_has_question_section(self, sample_chunks):
        prompt = build_augmented_prompt("pregunta de prueba", sample_chunks)
        assert "PREGUNTA" in prompt

    def test_prompt_has_instructions_section(self, sample_chunks):
        prompt = build_augmented_prompt("¿?", sample_chunks)
        assert "INSTRUCCIONES" in prompt

    def test_prompt_is_string(self, sample_chunks):
        prompt = build_augmented_prompt("¿?", sample_chunks)
        assert isinstance(prompt, str)

    def test_multiple_sources_all_included(self):
        chunks = [
            RetrievedChunk(
                chunk_id=f"doc_{i}_chunk_0",
                institucion=f"Universidad {i}",
                ciudad="Santiago",
                modalidad="Online",
                contenido=f"Contenido de la institución {i}",
                score=0.1 * i,
            )
            for i in range(3)
        ]
        prompt = build_augmented_prompt("pregunta", chunks)
        for i in range(3):
            assert f"Universidad {i}" in prompt


# ─── Tests: Detección de Filtros (RAG Híbrido) ───────────────────────────────

class TestMetadataFilter:
    def test_detects_city_in_question(self):
        from app.retrieval import _detect_metadata_filter
        result = _detect_metadata_filter("¿Qué instituciones hay en Valparaíso?")
        assert result is not None
        assert result.get("ciudad") == "Valparaíso"

    def test_detects_online_modalidad(self):
        from app.retrieval import _detect_metadata_filter
        result = _detect_metadata_filter("¿Opciones en modalidad online?")
        assert result is not None
        assert result.get("modalidad") == "Online"

    def test_no_filter_for_generic_question(self):
        from app.retrieval import _detect_metadata_filter
        result = _detect_metadata_filter("¿Cuál tiene mayor empleabilidad?")
        assert result is None

    def test_case_insensitive_city_detection(self):
        from app.retrieval import _detect_metadata_filter
        result = _detect_metadata_filter("quiero estudiar en VALPARAÍSO")
        assert result is not None


# ─── Tests: Modelos Pydantic ──────────────────────────────────────────────────

class TestModels:
    def test_query_request_validation(self):
        req = QueryRequest(question="¿Qué instituciones hay?")
        assert req.question == "¿Qué instituciones hay?"

    def test_retrieved_chunk_model(self):
        chunk = RetrievedChunk(
            chunk_id="doc_0_chunk_0",
            institucion="Universidad X",
            contenido="Texto de prueba",
            score=0.15,
        )
        assert chunk.score == 0.15
        assert chunk.institucion == "Universidad X"

    def test_query_response_defaults(self):
        response = QueryResponse(
            answer="Respuesta de prueba",
            sources=["Universidad X"],
            chunks_retrieved=3,
        )
        assert response.generated_with == "RAG + llama3 via Ollama"
        assert response.chunks_retrieved == 3


# ─── Tests: Carga de Datos ────────────────────────────────────────────────────

class TestDataLoading:
    def test_data_file_exists(self):
        data_path = get_data_path()
        assert data_path.exists(), f"Archivo de datos no encontrado: {data_path}"

    def test_loads_minimum_institutions(self):
        documents = load_documents(get_data_path())
        assert len(documents) >= 5, "Deben haber al menos 5 instituciones"

    def test_all_required_fields_present(self):
        documents = load_documents(get_data_path())
        required_fields = {
            "institucion", "carrera", "duracion", "modalidad", "ciudad",
            "empleabilidad", "salario_promedio", "proyeccion_laboral",
            "descripcion", "malla_curricular",
        }
        for doc in documents:
            missing = required_fields - set(doc.keys())
            assert not missing, f"Campos faltantes en '{doc.get('institucion', '?')}': {missing}"

    def test_malla_has_minimum_subjects(self):
        documents = load_documents(get_data_path())
        for doc in documents:
            assert len(doc["malla_curricular"]) >= 8, (
                f"'{doc['institucion']}' tiene menos de 8 asignaturas en la malla"
            )

    def test_institutions_have_unique_names(self):
        documents = load_documents(get_data_path())
        names = [doc["institucion"] for doc in documents]
        assert len(names) == len(set(names)), "Hay instituciones con nombres duplicados"

    def test_empleabilidad_format(self):
        documents = load_documents(get_data_path())
        for doc in documents:
            assert "%" in doc["empleabilidad"], (
                f"'{doc['institucion']}': empleabilidad debe contener '%'"
            )
