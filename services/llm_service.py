import os
import google.generativeai as genai

class LLMService:
    def __init__(self, config):
        self.config = config
        self.model_name = None # To store the validated model name
        self._initialize_gemini()

    def _initialize_gemini(self):
        """Initializes the Google Gemini API client and validates the model."""
        api_key = self.config.get("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY is not set.")
        genai.configure(api_key=api_key)
        print("[DEBUG] Gemini API client initialized.")

        # Validate and set the generation model
        configured_model_name = self.config.get("GEMINI_GENERATION_MODEL", "gemini-1.5-flash") # Default to gemini-pro
        self.model_name = self._get_supported_model(configured_model_name)
        if not self.model_name:
            # Fallback to a known good model if the configured one isn't found
            print(f"[WARNING] Configured model '{configured_model_name}' not found or not supported for text generation. Attempting to find a suitable alternative.")
            self.model_name = self._get_supported_model("gemini-1.5-pro-latest") or \
                              self._get_supported_model("gemini-1.5-flash-latest") or \
                              self._get_supported_model("gemini-pro")

            if not self.model_name:
                raise RuntimeError("No suitable Gemini model found for text generation. Please check your API key and model availability.")
            print(f"[DEBUG] Using fallback model: {self.model_name}")
        else:
            print(f"[DEBUG] Using configured model: {self.model_name}")


    def _get_supported_model(self, preferred_model_id):
        """
        Checks if a given model ID is available and supports 'generateContent'.
        """
        print(f"[DEBUG] Checking model availability for: {preferred_model_id}")
        try:
            for m in genai.list_models():
                model_id = m.name.split("/")[-1]  # Extract 'gemini-1.5-flash' from 'models/gemini-1.5-flash'
                if preferred_model_id == model_id and 'generateContent' in m.supported_generation_methods:
                    print(f"[DEBUG] Model '{preferred_model_id}' is available and supports generateContent.")
                    return m.name  # Return full model name e.g., 'models/gemini-1.5-flash'
            print(f"[DEBUG] Model '{preferred_model_id}' not found or does not support generateContent.")
            return None
        except Exception as e:
            print(f"[ERROR] Error listing models: {e}")
            return None


    def generate_answer(self, query, context_documents):
        """
        Generates an answer using Gemini restricted strictly to the provided context (from PDF).
        """
        print(f"[DEBUG] Received query: {query}")

        if not context_documents:
            print("[DEBUG] No context found. Returning fallback message.")
            return "I cannot answer this question because no relevant information was found in the uploaded document."

        # Join document chunks into one context
        context = "\n\n".join(context_documents)
        context_preview = context[:300] + "..." if len(context) > 300 else context
        print(f"[DEBUG] Context Preview (first 300 chars):\n{context_preview}\n")

        # Strict and defensive prompt to prevent hallucination
        prompt = f"""
You are a document-specific assistant. The following context was extracted from a document uploaded by the user.

Only answer the question using the provided context. **Do NOT use any external or general knowledge.**
If the answer is not present in the context, clearly respond:

"I cannot answer this question based on the provided document."

---

### Document Context:
{context}

---

### Question:
{query}

### Strictly Bounded Answer (only if answer is present in context):
"""

        print(f"[DEBUG] Sending prompt to Gemini model: {self.model_name}")
        try:
            # Use the validated model name stored in self.model_name
            model = genai.GenerativeModel(self.model_name)
            response = model.generate_content(prompt)
            print("[DEBUG] Gemini model response received.")
            answer = response.text.strip() if response.text else ""
            print(f"[DEBUG] Generated Answer:\n{answer[:300]}...\n" if answer else "[DEBUG] No answer generated.")
            return answer if answer else "I cannot answer this question based on the provided document."
        except Exception as e:
            print(f"[ERROR] Gemini API call failed: {e}")
            # Ensure the error message to the user is clean and doesn't expose raw API errors
            return "Sorry, an error occurred while generating a response from the AI. Please try again later."