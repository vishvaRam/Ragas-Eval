import asyncio
import json
import os
import re
from ragas.llms import llm_factory
from ragas.metrics.collections import AnswerRelevancy
from ragas.embeddings import GoogleEmbeddings
from google import genai
from openai import AsyncOpenAI
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("LLM_API_KEY")
LLM_BASE_URL = os.getenv("LLM_PROVIDER_URL")
LLM_MODEL = os.getenv("LLM_MODEL")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL")

client = AsyncOpenAI(api_key=API_KEY, base_url=LLM_BASE_URL)
genai_client = genai.Client(api_key=API_KEY)


llm = llm_factory(
    "gemini-2.5-flash",
    client=client,
    max_tokens=16000,
)

embeddings = GoogleEmbeddings(
    client=genai_client,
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

print(
    f"Number of retrieved contexts per query: {len(eval_data['retrieved_contexts'][0])}"
)


async def evaluate_answer_relevancy():

    scorer = AnswerRelevancy(llm=llm, embeddings=embeddings)

    tasks = [
        scorer.ascore(
            user_input=user_input,
            response=response,
        )
        for user_input, response in zip(
            eval_data["user_input"],
            eval_data["response"],
        )
    ]

    results = await asyncio.gather(*tasks)
    return results


async def main():
    results = await evaluate_answer_relevancy()

    scores = [r.value for r in results]
    avg_score = sum(scores) / len(scores)

    for i, (item, result) in enumerate(zip(data, results)):
        print(f"[{i + 1}] Q: {item['rephrased_question'][:80]}")
        print(f"     Answer Relevancy: {result.value:.4f}\n")

    print(f"Average Answer Relevancy Score: {avg_score:.4f}")

    # Save results to JSON
    output = [
        {
            "question": item["rephrased_question"],
            "response": item["response"],
            "answer_relevancy_score": result.value,
        }
        for item, result in zip(data, results)
    ]
    with open("Data/answer_relevancy_results.json", "w") as f:
        json.dump(output, f, indent=2)

    print("Results saved to Data/answer_relevancy_results.json")


if __name__ == "__main__":
    asyncio.run(main())
