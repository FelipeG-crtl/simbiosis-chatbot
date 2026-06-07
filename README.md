# Manual de Uso – Chatbot RAG Simbiosis

## Descripción General

El sistema desarrollado corresponde a un chatbot basado en una arquitectura RAG (Retrieval-Augmented Generation) orientada a consultas turísticas. El sistema utiliza una base documental vectorizada mediante ChromaDB, modelos generativos locales ejecutados con Ollama y una interfaz web desarrollada en Streamlit.

## Requisitos Previos

Antes de ejecutar el sistema es necesario contar con:

* Python 3.10 o superior.
* Ollama instalado y configurado.
* Modelos descargados en Ollama:

  * llama3.2:3b
  * mistral
* Entorno virtual de Python.

## Instalación

1. Clonar el repositorio:

```bash
git clone <URL_DEL_REPOSITORIO>
cd simbiosis-chatbot
```

2. Crear y activar el entorno virtual:

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

3. Instalar dependencias:

```bash
pip install -r requirements.txt
```

## Creación de la Base Vectorial

Si se modifica la base documental, reconstruir el vectorstore ejecutando:

```bash
python rag/create_vectorstore.py
```

Este proceso genera los embeddings y almacena los vectores en ChromaDB dentro de la carpeta:

```text
data/vectorstore
```

## Ejecución del Chatbot

Verificar que Ollama esté ejecutándose.

Iniciar la aplicación:

```bash
streamlit run app.py
```

La interfaz permitirá:

* Seleccionar el modelo generativo.
* Realizar consultas al sistema.
* Visualizar el contexto recuperado.
* Observar el modelo utilizado para cada respuesta.

## Evaluación con DeepEval

Para ejecutar las métricas automáticas:

```bash
python -m evaluation.deepeval_experiment
```

Las evaluaciones calculan:

* Answer Relevancy
* Faithfulness
* Hallucination

## Observabilidad con Opik

Las trazas de ejecución se registran automáticamente mediante Opik, permitiendo analizar:

* Inputs y outputs.
* Latencia.
* Modelo utilizado.
* Comportamiento de los agentes.

## Estructura General del Proyecto

```text
agents/
evaluation/
notebooks/
rag/
data/
app.py
requirements.txt
```

## Consideraciones Finales

El sistema fue diseñado de manera modular para facilitar futuras ampliaciones, incluyendo integración con bases de datos reales, nuevos agentes especializados y expansión de la base documental.
