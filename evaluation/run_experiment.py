# Todo esto es la base de los experimentos con opik
#
# Ejecutará:
# todos los test cases con llama3.2 y luego con mistral
# Guardará 
# Pregunta , modelo, respuesta, contexto

### Automáticamente:
# recorre casos de prueba, cambia entre modelos, ejecuta agentes, genera respuestas, recupera contexto, registra trazas Opik
#

from evaluation.test_cases import test_cases

from agents.retriever_agent import retriever_agent
from agents.generator_agent import generator_agent

from opik.integrations.langchain import OpikTracer

# ====================================
# OPIK
# ====================================

tracer = OpikTracer()

# ====================================
# MODELOS A EVALUAR
# ====================================

modelos = [
    "llama3.2:3b",
    "mistral"
]

# ====================================
# EXPERIMENTO
# ====================================

for modelo in modelos:

    print("\n" + "="*50)
    print(f"MODELO: {modelo}")
    print("="*50)

    for caso in test_cases:

        pregunta = caso["question"]

        print("\nPREGUNTA:")
        print(pregunta)

        # =========================
        # AGENTE RECUPERADOR
        # =========================

        contexto = retriever_agent(
            pregunta,
            k=2
        )

        # =========================
        # AGENTE GENERADOR
        # =========================

        respuesta = generator_agent(
            pregunta=pregunta,
            contexto=contexto,
            modelo=modelo,
            tracer=tracer
        )

        # =========================
        # RESULTADOS
        # =========================

        print("\nRESPUESTA:")
        print(respuesta)

        print("\nCONTEXTO:")
        print(contexto)

        print("\n" + "-"*50)

