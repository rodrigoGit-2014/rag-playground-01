# RAG Engineer AI — Guía Educativa Completa

Sistema de orientación vocacional construido con **Retrieval Augmented Generation (RAG)**.  
Un proyecto diseñado para entender RAG desde cero, paso a paso.

---

## ¿Qué es RAG?

**RAG (Retrieval Augmented Generation)** resuelve el problema fundamental de los LLMs: ellos sólo saben lo que vieron durante el entrenamiento. Si les preguntas sobre tu empresa, tu base de datos interna, o documentos recientes, pueden *alucinar* respuestas incorrectas.

**RAG soluciona esto en 3 pasos:**

```
1. RETRIEVAL    — Busca información relevante en tu base de conocimiento
2. AUGMENTATION — Añade esa información al prompt como contexto
3. GENERATION   — El LLM responde basándose en el contexto, no en su memoria
```

**Sin RAG:**
```
Pregunta → LLM → "No sé / invento algo" ← problema
```

**Con RAG:**
```
Pregunta → [Buscar en ChromaDB] → Contexto real + Pregunta → LLM → Respuesta basada en hechos
```

---

## Flujo Completo del Proyecto

```
INGESTA (una vez):
JSON ──► Texto ──► Chunks ──► Embeddings ──► ChromaDB
[5 inst.]  [texto]  [frags]    [vectores]    [base vectorial]

QUERY (por cada pregunta):
Pregunta ──► Embedding ──► Similarity Search ──► Top-3 Chunks ──► Prompt ──► LLM ──► Respuesta
              [vector]       [ChromaDB]           [contexto]      [aug.]   [llama3.2]
```

---

## Estructura del Proyecto

```
rag-engineer-ai/
│
├── app/
│   ├── models.py        — Modelos Pydantic (tipos de datos)
│   ├── utils.py         — Conversión de texto y chunking manual
│   ├── ingest.py        — Pipeline de ingesta completo (pasos 1-4)
│   ├── retrieval.py     — Búsqueda semántica en ChromaDB (paso 5)
│   ├── generation.py    — Augmentation + llamada a Ollama (pasos 6-7)
│   ├── rag_pipeline.py  — Orquestador: conecta todos los componentes
│   └── api.py           — FastAPI: POST /ask, GET /health, GET /institutions
│
├── data/
│   └── engineer_ai_documents.json  — Base de conocimiento ficticia (5 instituciones)
│
├── chroma_db/           — Base de datos vectorial (generada por ingest.py)
│
├── tests/
│   └── test_rag.py      — Tests unitarios para cada componente
│
├── notebooks/
│   └── rag_explained.ipynb  — Notebook interactivo con visualizaciones
│
├── langchain_version/
│   └── rag_langchain.py     — Misma implementación con LangChain (comparación)
│
├── requirements.txt
├── Dockerfile
└── docker-compose.yml
```

---

## ¿Qué hace cada componente?

### `app/utils.py` — Conversión y Chunking

**`institution_to_text(data)`**: Convierte un JSON a texto natural.

¿Por qué texto? Los LLMs y modelos de embeddings fueron entrenados con texto humano, no con JSON. `{"ciudad": "Santiago"}` → `"Ciudad: Santiago"` mejora la calidad de los embeddings.

**`chunk_text(text, chunk_size=300)`**: Divide el texto en fragmentos.

El modelo de embeddings `all-MiniLM-L6-v2` acepta máximo 512 tokens. Si el documento es más largo, se trunca. Al dividir, cada fragmento cabe perfectamente y la búsqueda es más precisa.

---

### `app/ingest.py` — Pipeline de Ingesta (Pasos 1-4)

Ejecutar una sola vez para poblar ChromaDB:

```bash
python -m app.ingest          # Primera vez
python -m app.ingest --force  # Re-ingestar (borra datos anteriores)
```

**Lo que hace:**
1. Lee `data/engineer_ai_documents.json`
2. Convierte cada institución a texto plano
3. Divide en chunks de ~300 caracteres
4. Genera embeddings con `all-MiniLM-L6-v2` (vectores de 384 dimensiones)
5. Almacena en ChromaDB con metadatos

---

### `app/retrieval.py` — Búsqueda Semántica (Paso 5)

```python
from app.retrieval import RAGRetriever

retriever = RAGRetriever(verbose=True)
chunks = retriever.retrieve("¿Qué instituciones son online?")
# Retorna los 3 chunks más relevantes con su score de similitud
```

**Cómo funciona:**
1. Convierte la pregunta a embedding (mismas 384 dimensiones)
2. ChromaDB calcula distancia coseno entre el embedding de la pregunta y TODOS los chunks
3. Retorna los 3 más cercanos

La distancia coseno mide el ángulo entre vectores: 0 = idénticos, 1 = sin relación.

---

### `app/generation.py` — Augmentation + Generation (Pasos 6-7)

**Paso 6 — Augmentation:** construye el prompt:
```
CONTEXTO:
[Fuente 1 — Universidad X]
Institución: Universidad X...

PREGUNTA:
¿Qué modalidades hay?

INSTRUCCIONES:
Responde ÚNICAMENTE con el contexto. Si no tienes información, dilo.
```

**Paso 7 — Generation:** envía el prompt a Ollama (llama3.2) y retorna la respuesta.

---

### `app/api.py` — API REST con FastAPI (Paso 8)

```bash
uvicorn app.api:app --reload
# Docs interactivas: http://localhost:8000/docs
```

**Endpoints:**

| Método | Ruta | Descripción |
|--------|------|-------------|
| `POST` | `/ask` | Consulta RAG principal |
| `GET` | `/health` | Estado del sistema |
| `GET` | `/institutions` | Lista de instituciones disponibles |
| `POST` | `/debug/prompt` | Muestra el prompt aumentado sin generar respuesta |

**Ejemplo:**
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "¿Qué instituciones ofrecen modalidad online?"}'
```

---

## Instalación y Ejecución

### Prerequisitos

- Python 3.12
- [Ollama](https://ollama.ai) instalado y corriendo
- llama3.2 descargado

### Setup local

```bash
# 1. Clonar/entrar al proyecto
cd rag-engineer-ai

# 2. Instalar dependencias
pip install -r requirements.txt

# 3. Iniciar Ollama
ollama serve

# 4. Descargar el modelo (si no lo tienes)
ollama pull llama3.2

# 5. Ingestar los documentos (poblar ChromaDB)
python -m app.ingest

# 6. Iniciar la API
uvicorn app.api:app --reload --port 8000

# 7. Probar
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "¿Qué instituciones ofrecen Engineer AI?"}'
```

### Con Docker

```bash
# 1. Construir y levantar todo (Ollama + Ingesta + API)
docker-compose up --build

# 2. Primera vez: descargar llama3.2 en el contenedor Ollama
docker exec -it rag_ollama ollama pull llama3.2

# 3. La API estará disponible en http://localhost:8000
```

---

## Ejecutar Tests

```bash
# Todos los tests
pytest tests/ -v

# Tests específicos
pytest tests/test_rag.py::TestChunking -v
pytest tests/test_rag.py::TestPromptBuilding -v
```

Los tests cubren: chunking, conversión de texto, generación de prompts y modelos Pydantic. Los tests de integración (retrieval real) requieren que `python -m app.ingest` se haya ejecutado.

---

## Cómo Agregar Nuevas Instituciones

1. Abre `data/engineer_ai_documents.json`
2. Añade un nuevo objeto con todos los campos requeridos:

```json
{
  "institucion": "Mi Nueva Universidad",
  "carrera": "Engineer AI",
  "duracion": "4 años",
  "modalidad": "Híbrida",
  "ciudad": "Temuco",
  "empleabilidad": "88%",
  "salario_promedio": "CLP 2.200.000",
  "proyeccion_laboral": "Descripción de la proyección laboral...",
  "descripcion": "Descripción de la institución...",
  "malla_curricular": [
    "Asignatura 1",
    "Asignatura 2",
    "... (mínimo 8)"
  ]
}
```

3. Re-ingestar:

```bash
python -m app.ingest --force
```

4. Reiniciar la API si está corriendo.

---

## Cómo Adaptar el Proyecto a Otras Carreras

Este sistema es completamente genérico. Para usarlo con Medicina, Derecho, Arquitectura, etc.:

1. **Cambia el JSON de datos** — reemplaza las instituciones de Engineer AI por las de tu carrera.

2. **Ajusta los campos** según lo que quieres que el sistema sepa:
   - Para medicina: agrega `acreditacion`, `campo_clinico`, `especialidades`
   - Para derecho: agrega `areas_practica`, `baremo`, `universidades_partner`

3. **Cambia el nombre de la colección** en `app/ingest.py` y `app/retrieval.py`:
   ```python
   COLLECTION_NAME = "medicina"  # o "derecho", "arquitectura"
   ```

4. **Ajusta las instrucciones del prompt** en `app/generation.py`:
   ```python
   "Eres un asistente especializado en orientación vocacional para Medicina..."
   ```

5. Re-ingestar con `python -m app.ingest --force`.

---

## Implementación LangChain (Comparación)

En `langchain_version/rag_langchain.py` encontrarás el mismo sistema implementado con LangChain:

```bash
pip install langchain langchain-community langchain-chroma langchain-ollama langchain-huggingface
python langchain_version/rag_langchain.py
```

**Resumen de la comparación:**

| Aspecto | Manual (app/) | LangChain |
|---------|---------------|-----------|
| Líneas de código | ~400 | ~120 |
| Control fino | Total | Limitado |
| Debugging | Transparente | Más difícil |
| Curva de aprendizaje | Alta, pero entiendes | Baja, pero no entiendes |
| Recomendación | Para aprender RAG | Para prototipar rápido |

---

## Arquitecturas Avanzadas

### RAG Híbrido (Vectorial + Estructurado)

Para preguntas que mezclan búsqueda semántica con filtros exactos:

```
"Instituciones en Santiago con más del 90% de empleabilidad"
    │
    ├── PostgreSQL: WHERE ciudad='Santiago' AND empleabilidad > '90%'
    └── ChromaDB: similaridad semántica en descripciones
         │
         └── Fusión de resultados → LLM → Respuesta
```

### Agentic RAG

Un agente LLM que decide qué herramientas usar según la pregunta:

```
Usuario: "Soy ingeniero civil con horario diurno, ¿qué me recomiendan?"
    │
    Agente:
    ├── Tool 1: Perfil del usuario (horario, experiencia)
    ├── Tool 2: RAG Search (modalidades online/híbrida)
    ├── Tool 3: Comparador (ranking por fit con perfil)
    └── Síntesis: recomendación personalizada
```

---

## Notebook Interactivo

```bash
cd rag-engineer-ai
jupyter notebook notebooks/rag_explained.ipynb
```

El notebook ejecuta cada paso del pipeline individualmente con visualizaciones de embeddings, scores de similitud y el prompt aumentado.

---

## Troubleshooting

**`RuntimeError: La colección 'engineer_ai' no existe`**
→ Ejecuta primero: `python -m app.ingest`

**`ConnectionError: No se puede conectar a Ollama`**
→ Verifica que Ollama corre: `ollama serve`
→ Verifica el modelo: `ollama list` (debe aparecer llama3.2)

**Respuestas lentas**
→ llama3.2 en CPU puede tardar 15-30 segundos. Normal. Con GPU/Apple Silicon es 3-5 segundos.

**`ModuleNotFoundError: No module named 'app'`**
→ Ejecuta los comandos desde la raíz del proyecto (`rag-engineer-ai/`), no desde dentro de `app/`.
