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

client = AsyncOpenAI(api_key=API_KEY, base_url=os.getenv("LLM_PROVIDER_URL"))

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


async def evaluate_faithfulness():

    llm = llm_factory(
        "gemini-2.5-flash",
        client=client,
        max_tokens=16000,
    )

    scorer = Faithfulness(llm=llm)

    result = await scorer.ascore(
        user_input="When was the first super bowl?",
        response="The first superbowl was held on Jan 15, 1967",
        retrieved_contexts=[
            "The First AFL–NFL World Championship Game was an American football game played on January 15, 1967, at the Los Angeles Memorial Coliseum in Los Angeles."
        ],
    )

    return result


async def main():
    result = await evaluate_faithfulness()
    print(f"Faithfulness Score: {result.value}")


if __name__ == "__main__":
    asyncio.run(main())
