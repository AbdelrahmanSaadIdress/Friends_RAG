# Run from `src/`:
#     python -m scripts.indexing              # all

import os
import json

from stores.llm.LLMProviderFactory import LLMProviderFactory
from .knowlegeGraph import KnowledgeGraph
from helpers import get_settings
from dotenv import load_dotenv
load_dotenv()

import os, langsmith
print({k: os.environ.get(k) for k in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2", "LANGSMITH_API_KEY", "LANGSMITH_PROJECT", "LANGSMITH_ENDPOINT")})
print("tracing enabled:", langsmith.utils.tracing_is_enabled())

if __name__ == "__main__":
    app_settings = get_settings()
    episodes_splitted_path = app_settings.OUTPUT_DIR
    meta_path = app_settings.META_DIR

    llm = LLMProviderFactory(get_settings()).create_generation()
    client = LLMProviderFactory(get_settings()).create(app_settings.GENERATION_BACKEND)._build_chat(app_settings.GENERATION_MODEL_ID, app_settings.GENERATION_DAFAULT_TEMPERATURE, app_settings.GENERATION_DAFAULT_MAX_TOKENS)
    knowledge_graph = KnowledgeGraph(llm, client)

    episodes = [
        name for name in os.listdir(episodes_splitted_path)
        if os.path.isdir(os.path.join(episodes_splitted_path, name))
    ]
    print(f"Found {len(episodes)} episodes to process.")
    for i, ep in enumerate(episodes):
        print(f"Processing episode {i}: {ep}")
        
        ep_path = os.path.join(episodes_splitted_path, ep)
        all_captions_path = os.path.join(ep_path, "all_captions.json")

        with open(all_captions_path, "r") as f:
            all_captions = json.load(f)
        for key, val in all_captions.items():
            chunk_path = os.path.join(ep_path, key, "subtitles.json")
            with open(chunk_path, "r") as f:
                chunk_data = json.load(f)
            start_time = chunk_data['subtitles_with_timestamps'][0]['start']
            end_time = chunk_data['subtitles_with_timestamps'][-1]['end']

            all_captions[key]['start_time'] = start_time
            all_captions[key]['end_time'] = end_time


        # knowledge_graph.process_one_epiosde(all_captions)
        merged_chunks_jsons = knowledge_graph.process_one_epiosde(all_captions)

        for i, merged_chunks_json in enumerate(merged_chunks_jsons):
            with open(os.path.join(ep_path, f"merged_chunks_{i}.json"), "w") as f:
                json.dump(merged_chunks_json, f, indent=2)


        break