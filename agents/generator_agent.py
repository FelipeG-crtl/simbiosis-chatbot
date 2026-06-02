# ====================================
# generar respuesta usando contexto
# ====================================


from langchain_ollama import ChatOllama

# ====================================
# AGENTE GENERADOR
# ====================================

def generator_agent(
    pregunta,
    contexto,
    modelo,
    tracer
):

    llm = ChatOllama(
        model=modelo,
        callbacks=[tracer]
    )

    prompt = f"""
    Responde la pregunta usando únicamente el contexto proporcionado.

    Contexto:
    {contexto}

    Pregunta:
    {pregunta}
    """

    respuesta = llm.invoke(prompt)

    return respuesta.content