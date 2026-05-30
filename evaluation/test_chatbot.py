from deepeval.test_case import LLMTestCase

test_case = LLMTestCase(
    input="Quiero viajar a Villa de Leyva",
    actual_output="Villa de Leyva es un destino turístico colonial ideal para fines de semana."
)

print("Caso de prueba creado correctamente")
print(test_case)