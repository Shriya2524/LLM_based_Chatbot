"""
Ollama LLM client for generating responses.
Handles communication with Ollama API using HTTP requests.
"""

import requests
from typing import Optional
from config import MODEL_NAME, TEMPERATURE


class OllamaClient:
    """Client for interacting with Ollama LLM via HTTP API."""
    
    def __init__(self, model_name: str = MODEL_NAME, temperature: float = TEMPERATURE,
                 base_url: str = "http://localhost:11434"):
        """
        Initialize Ollama client.
        
        Args:
            model_name: Name of the Ollama model to use
            temperature: Temperature for generation (0.0 to 1.0)
            base_url: Base URL for Ollama API
        """
        self.model_name = model_name
        self.temperature = temperature
        self.base_url = base_url
        self.api_url = f"{base_url}/api/generate"
        self.timeout = None  # No timeout - allow long-running requests
    
    def check_availability(self) -> bool:
        """
        Check if Ollama server is running and accessible.
        
        Returns:
            True if available, False otherwise
        """
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            return response.status_code == 200
        except Exception:
            return False
    
    def check_model_exists(self) -> bool:
        """
        Check if the configured model is available.
        
        Returns:
            True if model exists, False otherwise
        """
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if response.status_code == 200:
                models = response.json().get("models", [])
                return any(model.get("name", "").startswith(self.model_name) for model in models)
            return False
        except Exception:
            return False
    
    def generate(self, prompt: str, temperature: Optional[float] = None) -> str:
        """
        Generate response using Ollama HTTP API.
        
        Args:
            prompt: The prompt to send to the model
            temperature: Optional temperature override
            
        Returns:
            Generated text response
            
        Raises:
            RuntimeError: If Ollama is not available or generation fails
        """
        # Check if Ollama is available
        if not self.check_availability():
            raise RuntimeError(
                "Ollama server is not running. Please start Ollama with 'ollama serve' "
                "or ensure it's running in the background."
            )
        
        # Check if model exists
        if not self.check_model_exists():
            raise RuntimeError(
                f"Model '{self.model_name}' not found. Please pull it first using: "
                f"ollama pull {self.model_name}"
            )
        
        temp = temperature if temperature is not None else self.temperature
        
        # Prepare API request payload
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temp,
                "num_predict": 2048,
                "top_p": 0.9,
                "top_k": 40
            }
        }
        
        try:
            response = requests.post(
                self.api_url,
                json=payload,
                timeout=self.timeout  # None = no timeout
            )
            
            if response.status_code != 200:
                raise RuntimeError(f"Ollama API error (status {response.status_code}): {response.text}")
            
            result = response.json()
            return result.get("response", "").strip()
            
        except requests.RequestException as e:
            raise RuntimeError(f"Failed to connect to Ollama API: {str(e)}")
        except Exception as e:
            raise RuntimeError(f"Ollama generation failed: {str(e)}")
    
    def generate_with_system(self, system_prompt: str, user_prompt: str, 
                           temperature: Optional[float] = None) -> str:
        """
        Generate response with separate system and user prompts.
        Better for structured responses.
        
        Args:
            system_prompt: System instructions
            user_prompt: User's actual question
            temperature: Optional temperature override
            
        Returns:
            Generated text response
        """
        temp = temperature if temperature is not None else self.temperature
        
        # Combine system and user prompts
        full_prompt = f"""{system_prompt}

---

{user_prompt}"""
        
        return self.generate(full_prompt, temperature=temp)
    
    def check_relevance(self, question: str, context: str) -> bool:
        """
        Check if question is relevant to document context.
        Uses a smarter context selection approach.
        
        Args:
            question: User's question
            context: Document context
            
        Returns:
            True if relevant, False otherwise
        """
        # Use more context (up to 3000 chars) for better relevance checking
        context_sample = context[:3000] if len(context) > 3000 else context
        
        relevance_prompt = f"""You are a document relevance checker.

Given the following document context and a user question, determine if the question can be answered using ONLY the information in the document.

Document Context:
{context_sample}

User Question: {question}

Reply with ONLY "RELEVANT" if the question is about the document content, or "IRRELEVANT" if it asks about topics not covered in the document.

Answer:"""
        
        try:
            response = self.generate(relevance_prompt, temperature=0.1).strip().upper()
            return "RELEVANT" in response
        except Exception as e:
            # If check fails, log warning and assume relevant to avoid blocking
            print(f"Warning: Relevance check failed: {str(e)}")
            return True
    
    def generate_summary(self, qa_history: list) -> str:
        """
        Generate AI summary of Q&A session.
        
        Args:
            qa_history: List of Q&A dictionaries
            
        Returns:
            Generated summary text
        """
        if not qa_history:
            return "No Q&A history available."
        
        qa_combined = "\n\n".join([
            f"Q: {qa['question']}\nA: {qa['answer']}"
            for qa in qa_history
        ])
        
        summary_prompt = f"""Provide a concise summary of the following Q&A session.
Highlight the main topics discussed and key insights:

{qa_combined}

Summary:"""
        
        return self.generate(summary_prompt, temperature=0.5)
