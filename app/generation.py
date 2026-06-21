"""
╔══════════════════════════════════════════════════════════════════════════════╗
║              PASOS 6-7: AUGMENTATION + GENERATION                           ║
║                                                                              ║
║  Paso 6 — Augmentation: construir el prompt con contexto recuperado         ║
║  Paso 7 — Generation:   enviar al LLM (llama3.2 vía Ollama)                ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import os
from typing import List

import ollama

from app.models import RetrievedChunk

# Modelo local que usamos. Debe estar descargado en Ollama.
# Para descargarlo: ollama pull llama3.2
OLLAMA_MODEL = "llama3.2"

# La URL de Ollama. En Docker apunta al servicio; localmente es localhost.
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")


# ─── PASO 6: Augmentation (Aumentación del Prompt) ────────────────────────────
#
# ¿Qué es la Aumentación?
# ════════════════════════
# Es la etapa que da nombre a RAG: "Retrieval-AUGMENTED Generation".
# Tomamos la pregunta original y la "aumentamos" añadiendo el contexto
# recuperado de la base de datos vectorial.
#
# Sin RAG (sólo LLM):
#   LLM tiene sólo su conocimiento de entrenamiento → puede alucinar.
#
# Con RAG (pregunta + contexto):
#   LLM recibe hechos concretos → responde basándose en ellos.
#   Si le decimos "responde SOLO con el contexto", eliminamos alucinaciones
#   sobre datos que no conocemos (como nuestra base ficticia de instituciones).
# ──────────────────────────────────────────────────────────────────────────────

def build_augmented_prompt(question: str, chunks: List[RetrievedChunk]) -> str:
    """
    Construye el prompt aumentado que se enviará al LLM.

    La estructura tiene 3 secciones:
    1. CONTEXTO: los chunks recuperados con información factual.
    2. PREGUNTA: lo que el usuario quiere saber.
    3. INSTRUCCIONES: cómo debe responder el LLM.

    Las instrucciones son críticas:
    - "Usa ÚNICAMENTE el contexto" → previene alucinaciones.
    - "Si no hay información suficiente, dilo" → respuesta honesta cuando
       el tema está fuera de nuestra base de conocimiento.
    - "Responde en español" → consistencia lingüística.
    """
    context_parts = []
    for i, chunk in enumerate(chunks, 1):
        context_parts.append(
            f"[Fuente {i} — {chunk.institucion}]\n{chunk.contenido}"
        )

    context = "\n\n".join(context_parts)

    prompt = f"""CONTEXTO:
{context}

PREGUNTA:
{question}

INSTRUCCIONES:
Eres un asistente especializado en orientación vocacional para la carrera Engineer AI en Chile.
Responde la pregunta utilizando ÚNICAMENTE la información del contexto proporcionado.
Si el contexto no contiene información suficiente para responder con certeza, indica explícitamente:
"No tengo información suficiente en mi base de conocimiento para responder esta pregunta con precisión."
Responde en español de forma clara, estructurada y útil para un estudiante que evalúa opciones académicas.

RESPUESTA:"""

    return prompt


def show_augmented_prompt(prompt: str) -> None:
    """Muestra el prompt aumentado de forma educativa."""
    print(f"\n{'═' * 70}")
    print("  PASO 6: AUGMENTATION — Prompt enviado al LLM")
    print(f"{'═' * 70}")
    print(f"\n{prompt}")
    print(f"\n{'─' * 70}")
    print("  ↑ Este es el CONTEXTO que evita las alucinaciones del LLM.")
    print("  El LLM sólo puede responder con lo que está en este bloque.")
    print(f"{'─' * 70}")


# ─── PASO 7: Generation ───────────────────────────────────────────────────────
#
# ¿Por qué Ollama con llama3.2?
# ═════════════════════════════
# Ollama permite ejecutar LLMs localmente, sin enviar datos a APIs externas.
# Esto es ideal para:
#   • Privacidad (datos sensibles no salen de tu máquina).
#   • Sin costos de API (0 pesos por consulta).
#   • Sin dependencia de internet.
#   • Control total del modelo.
#
# llama3.2 (3B parámetros) es un modelo pequeño pero capaz. En un Mac M1/M2
# con 8GB RAM responde en 2-5 segundos. En CPU Intel puede tardar 15-30 seg.
# ──────────────────────────────────────────────────────────────────────────────

def generate_response(prompt: str, verbose: bool = False) -> str:
    """
    Envía el prompt aumentado a Ollama (llama3.2) y retorna la respuesta.

    Si Ollama no está corriendo, lanzamos un error descriptivo con instrucciones
    de cómo iniciarlo, en lugar de un mensaje críptico de conexión rechazada.
    """
    if verbose:
        print(f"\n  Enviando prompt a {OLLAMA_MODEL} vía Ollama...")
        print(f"  Host: {OLLAMA_HOST}")

    client = ollama.Client(host=OLLAMA_HOST)

    try:
        response = client.chat(
            model=OLLAMA_MODEL,
            messages=[{"role": "user", "content": prompt}],
            options={
                "temperature": 0.3,  # Baja temperatura = respuestas más deterministas
                "num_predict": 512,  # Máximo de tokens a generar
            },
        )
        return response["message"]["content"].strip()

    except Exception as e:
        error_msg = str(e)
        if "connection" in error_msg.lower() or "refused" in error_msg.lower():
            raise ConnectionError(
                f"\n[ERROR] No se puede conectar a Ollama en {OLLAMA_HOST}\n"
                f"Solución:\n"
                f"  1. Instala Ollama: https://ollama.ai\n"
                f"  2. Inícialo: ollama serve\n"
                f"  3. Descarga el modelo: ollama pull {OLLAMA_MODEL}\n"
                f"  4. Verifica que corre: curl {OLLAMA_HOST}/api/tags\n"
            ) from e
        raise


def generate(
    question: str,
    chunks: List[RetrievedChunk],
    verbose: bool = False,
) -> str:
    """
    Función principal: recibe la pregunta y los chunks, retorna la respuesta final.

    Orquesta los pasos 6 y 7:
    1. Construye el prompt aumentado (Paso 6).
    2. Lo envía al LLM y obtiene la respuesta (Paso 7).
    """
    prompt = build_augmented_prompt(question, chunks)

    if verbose:
        show_augmented_prompt(prompt)

    answer = generate_response(prompt, verbose=verbose)

    if verbose:
        print(f"\n{'═' * 70}")
        print("  PASO 7: GENERATION — Respuesta del LLM")
        print(f"{'═' * 70}")
        print(f"\n{answer}")
        print(f"\n  ★ Esta respuesta fue generada utilizando RAG.")
        print(f"  ★ Modelo: {OLLAMA_MODEL} | Contexto: {len(chunks)} chunks")

    return answer


if __name__ == "__main__":
    # Demo standalone — requiere que la ingesta ya se haya ejecutado.
    from app.retrieval import retrieve

    pregunta = "¿Cuál institución tiene mayor empleabilidad para Engineer AI?"
    chunks = retrieve(pregunta, verbose=False)
    respuesta = generate(pregunta, chunks, verbose=True)
