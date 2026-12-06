
from google import genai
from google.genai import types
from mem0 import Memory
from dotenv import load_dotenv
import json
import os

load_dotenv()

genai_client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

config = {
    "version": "v1.1",

    "embedder": {
        "provider": "gemini",
        "config": {
            "api_key": os.getenv("GEMINI_API_KEY"),
            "model": "models/gemini-embedding-001",
            "embedding_dims": 768
        }
    },

    "llm": {
        "provider": "gemini",
        "config": {
            "api_key": os.getenv("GEMINI_API_KEY"),
            "model": "gemini-3.1-flash-lite"
        }
    },

    "vector_store": {
        "provider": "qdrant",
        "config": {
            "host": "localhost",
            "port": 6333,
            "embedding_model_dims": 768
        }
    }
}

mem_client = Memory.from_config(config)

while True:

    user_query = input("> ")

    search_memory = mem_client.search(
        query=user_query,
        filters={"user_id": "arjunjaipal"}
    )

    memories = [
        f"ID: {mem.get('id')}\nMemory: {mem.get('memory')}"
        for mem in search_memory.get("results", [])
    ]

    print("Found Memories:", memories)

    SYSTEM_PROMPT = f"""
    Here is the context about the user:
    {json.dumps(memories)}

    Use these memories when they are relevant
    to answer the user's question.
    """

    response = genai_client.models.generate_content(
        model="gemini-3.1-flash-lite",
        contents=user_query,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT
        )
    )

    ai_response = response.text

    print("AI:", ai_response)

    mem_client.add(
        user_id="arjunjaipal",
        messages=[
            {"role": "user", "content": user_query},
            {"role": "assistant", "content": ai_response}
        ]
    )

    print("Memory has been saved")
