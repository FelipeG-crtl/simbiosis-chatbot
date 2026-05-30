import streamlit as st
from langchain_ollama import ChatOllama
from opik.integrations.langchain import OpikTracer

st.title("Chatbot Simbiosis")

tracer = OpikTracer()

llm = ChatOllama(
    model="llama3.2:3b",
    callbacks=[tracer]
)

pregunta = st.text_input("Escribe tu pregunta")

if pregunta:
    respuesta = llm.invoke(pregunta)

    st.write(respuesta.content)