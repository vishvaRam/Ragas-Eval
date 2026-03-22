import asyncio
import json
import os
import re
from ragas.llms import llm_factory
from ragas.metrics.collections import Faithfulness
from openai import AsyncOpenAI
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("LLM_API_KEY")
LLM_BASE_URL = os.getenv("LLM_PROVIDER_URL")
client = AsyncOpenAI(api_key=API_KEY, base_url=LLM_BASE_URL)

llm = llm_factory(
    "gemini-2.5-flash",
    client=client,
    max_tokens=16000,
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


async def evaluate_faithfulness():

    scorer = Faithfulness(llm=llm)

    tasks = [
        scorer.ascore(
            user_input=user_input,
            response=response,
            retrieved_contexts=contexts,
        )
        for user_input, response, contexts in zip(
            eval_data["user_input"],
            eval_data["response"],
            eval_data["retrieved_contexts"],
        )
    ]

    results = await asyncio.gather(*tasks)
    return results


async def main():
    results = await evaluate_faithfulness()

    scores = [r.value for r in results]
    avg_score = sum(scores) / len(scores)

    for i, (item, result) in enumerate(zip(data, results)):
        print(f"[{i + 1}] Q: {item['rephrased_question'][:80]}")
        print(f"     Faithfulness: {result.value:.4f}\n")

    print(f"Average Faithfulness Score: {avg_score:.4f}")

    # Save results to JSON
    output = [
        {
            "question": item["rephrased_question"],
            "response": item["response"],
            "faithfulness_score": result.value,
        }
        for item, result in zip(data, results)
    ]
    with open("Data/faithfulness_results.json", "w") as f:
        json.dump(output, f, indent=2)

    print("Results saved to Data/faithfulness_results.json")


# if __name__ == "__main__":
#     asyncio.run(main())
