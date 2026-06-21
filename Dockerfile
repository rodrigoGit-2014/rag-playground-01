FROM python:3.12-slim

WORKDIR /app

# Copiamos requirements primero para aprovechar el cache de Docker.
# Si sólo cambia el código (no las dependencias), esta capa se reutiliza
# y la imagen se construye en segundos en vez de minutos.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Precargamos el modelo de embeddings para no descargarlo en runtime.
# SentenceTransformers descarga all-MiniLM-L6-v2 (~80MB) de HuggingFace.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

COPY . .

# Exponemos el puerto de FastAPI
EXPOSE 8000

# Comando por defecto: iniciar la API
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
