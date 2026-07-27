from ollama import Client

class LLMClient:
    """
    LLMClient is a class that provides a client for the LLM.
    """
    def __init__(self, model: str="llama3.2:3b",host: str="http://localhost:11434"):
        self.model = model
        self.client = Client(host=host)

    def generate_response(self, prompt: str) -> str:
        """
        Generate text using the LLM.
        """
        response = self.client.chat(model=self.model, messages=[{"role": "user", "content": prompt}])
        return response.message.content