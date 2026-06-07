# Automáticamente:
# recorrer test cases
# probar ambos modelos
# calcular métricas
# imprimir scores

from deepeval.metrics import (
    HallucinationMetric,
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    
    # ContextualRecallMetric
)

from deepeval.test_case import LLMTestCase
from deepeval.models import OllamaModel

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

    print("\n" + "="*60)
    print(f"EVALUANDO MODELO: {modelo}")
    print("="*60)

    # =========================
    # MODELO JUEZ
    # =========================

    judge_model = OllamaModel(
        model="llama3.2:3b"
    )

    # =========================
    # MÉTRICAS
    # =========================

    answer_metric = AnswerRelevancyMetric(
        model=judge_model
    )

    faithfulness_metric = FaithfulnessMetric(
        model=judge_model
    )
    
    hallucination_metric = HallucinationMetric(
    model=judge_model
    )   


    # recall_metric = ContextualRecallMetric(
    #     model=judge_model
    # )

    # =========================
    # TEST CASES
    # =========================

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
        # TEST CASE DEEPEVAL
        # =========================

        test_case = LLMTestCase(
            input=pregunta,
            actual_output=respuesta,
            retrieval_context=[contexto],
            context=[contexto]
        )

        # =========================
        # MÉTRICAS
        # =========================

        answer_score = answer_metric.measure(
            test_case
        )

        faithfulness_score = faithfulness_metric.measure(
            test_case
        )
        
        hallucination_score = hallucination_metric.measure(
        test_case
        )

        # recall_score = recall_metric.measure(
        #     test_case
        # )

        # =========================
        # RESULTADOS
        # =========================

        print("\nRESPUESTA:")
        print(respuesta)

        print("\nANSWER RELEVANCY:")
        print(answer_score)

        print("\nFAITHFULNESS:")
        print(faithfulness_score)
        
        print("\nHALLUCINATION:")
        print(hallucination_score)  

        # print("\nCONTEXTUAL RECALL:")
        # print(recall_score)

        print("\n" + "-"*60)


