from deepeval.metrics import AnswerRelevancyMetric
from deepeval.test_case import LLMTestCase
from deepeval.models import OllamaModel

judge_model = OllamaModel(model="llama3.2:3b")

metric = AnswerRelevancyMetric(
    model=judge_model
)

test_case = LLMTestCase(
    input="Quiero viajar a Villa de Leyva",
    actual_output="Villa de Leyva es un destino turístico colonial ideal para descansar y conocer arquitectura colonial."
)

score = metric.measure(test_case)

print("Score:", score)