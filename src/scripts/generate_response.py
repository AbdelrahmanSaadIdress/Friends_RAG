from .knowlegeGraph import KnowledgeGraph
from helpers import get_settings
from stores.llm.LLMProviderFactory import LLMProviderFactory

def naive_query(query):
    llm = LLMProviderFactory(get_settings()).create_generation()
    # res = llm.generate_text(
    #     message = query,
    #     chat_history = None,
    #     max_output_tokens = get_settings().GENERATION_DAFAULT_MAX_TOKENS,
    #     temperature = get_settings().GENERATION_DAFAULT_TEMPERATURE
    # )
    # print(res)
    answer, result = KnowledgeGraph(llm).naive_query(query)
    print("\n")
    print(f"Answer: {answer}\n\n")
    print(f"Result: {result}")
    return answer, result


def query(query):
    llm = LLMProviderFactory(get_settings()).create_generation()
    # llm.generate_text(
    #     message = query,
    #     chat_history = None,
    #     max_output_tokens = get_settings().GENERATION_DAFAULT_MAX_TOKENS,
    #     temperature = get_settings().GENERATION_DAFAULT_TEMPERATURE
    # )
    answer, result = KnowledgeGraph(llm).query(query)
    print("\n")
    print(f"Answer: {answer}\n\n")
    print(f"Result: {result}")
    return answer, result





if __name__ == "__main__":
    qurey = "Find all timesteps and episode name did Joey hold mug?"
    answer, result = naive_query(qurey)
    # answer, result = query(qurey)


    # qurey = "Find all timesteps did any character kiss? and name of episode?"
    # answer, result = naive_query(qurey)
    # answer, result = query(qurey)


    # qurey = "What kinds of food did Joey eat across these episodes?"
    # answer, result = naive_query(qurey)
    # answer, result = query(qurey)


    # qurey = "Who smoked that most?"
    # answer, result = naive_query(qurey)
    # answer, result = query(qurey)
