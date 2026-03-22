import json
import os
import re

from datasets import Dataset
from dotenv import load_dotenv
from ragas import evaluate
from ragas.metrics import Faithfulness, ResponseRelevancy
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

load_dotenv()

API_KEY = os.getenv("LLM_API_KEY")
LLM_MODEL = os.getenv("LLM_MODEL")
EMB_MODEL = os.getenv("EMBEDDING_MODEL")


evaluator_llm = LangchainLLMWrapper(
    ChatGoogleGenerativeAI(
        model=LLM_MODEL,
        google_api_key=API_KEY,
        temperature=0,
        max_output_tokens=16000,
    )
)

evaluator_embeddings = LangchainEmbeddingsWrapper(
    GoogleGenerativeAIEmbeddings(
        model=EMB_MODEL,
        google_api_key=API_KEY,
    )
)


def parse_contexts(context_str: str) -> list[str]:
    chunks = re.split(r'<document id="\d+">', context_str)
    cleaned = []
    for chunk in chunks:
        chunk = re.sub(r"</?context>|</document>", "", chunk).strip()
        if chunk:
            cleaned.append(chunk)
    return cleaned


with open("Data/complex.json", "r") as f:
    data = json.load(f)

eval_data = {
    "user_input": [item["rephrased_question"] for item in data],
    "retrieved_contexts": [parse_contexts(item["retrieved_contexts"]) for item in data],
    "response": [item["response"] for item in data],
}


dataset = Dataset.from_dict(eval_data)

results = evaluate(
    dataset=dataset,
    metrics=[
        Faithfulness(llm=evaluator_llm),
        ResponseRelevancy(llm=evaluator_llm, embeddings=evaluator_embeddings,strictness=1),
    ],
)

df = results.to_pandas()
df.insert(0, "id", [item["id"] for item in data])
df.insert(1, "question", [item["question"] for item in data])

print(df[["id", "question", "faithfulness", "answer_relevancy"]])

df.to_csv("Data/ragas_eval_results.csv", index=False)
