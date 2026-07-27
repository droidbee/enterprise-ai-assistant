from llm.llm_client import LLMClient


def main():
    """
    Main function to test the LLMClient class.
    """
    llm_client = LLMClient()
    response = llm_client.generate_response("Explain Retrieval-Augmented Generation (RAG) in two sentences.")
    print(response)

if __name__ == "__main__":
    main()