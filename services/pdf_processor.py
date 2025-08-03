from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import os

class PDFProcessor:
    def __init__(self, config):
        self.config = config
        self.embedding_model = self._load_embedding_model()

    def _load_embedding_model(self):
        """Loads the sentence transformer model once, optimized for CPU."""
        model_name = self.config.get("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")
        print(f"[INFO] Loading embedding model: {model_name}...")
        model = SentenceTransformer(model_name, device='cpu')
        print("[INFO] Embedding model loaded.")
        return model

    def extract_text(self, pdf_path):
        """Extracts text from a PDF file."""
        text = ""
        try:
            with open(pdf_path, 'rb') as file:
                reader = PdfReader(file)
                for page in reader.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text
            print(f"[INFO] Extracted {len(text)} characters from PDF: {os.path.basename(pdf_path)}")
        except Exception as e:
            print(f"[ERROR] Failed to extract text from PDF '{pdf_path}': {e}")
            raise ValueError(f"Failed to extract text from PDF: {e}")
        return text

    def chunk_text(self, text):
        """Splits text into chunks using LangChain's RecursiveCharacterTextSplitter."""
        chunk_size = self.config.get("TEXT_CHUNK_SIZE", 500)
        chunk_overlap = self.config.get("TEXT_CHUNK_OVERLAP", 50)

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            is_separator_regex=False,
        )
        chunks = text_splitter.split_text(text)
        print(f"[INFO] Split text into {len(chunks)} chunks.")
        return chunks

    def generate_embeddings(self, texts):
        """Generates embeddings for a list of text chunks."""
        if not texts:
            print("[WARN] No texts provided for embedding generation.")
            return []

        print(f"[INFO] Generating embeddings for {len(texts)} chunks...")
        embeddings = self.embedding_model.encode(texts, show_progress_bar=False, device='cpu').tolist()

        print(f"[INFO] Embeddings generated for {len(embeddings)} chunks.")
        if embeddings:
            dim = len(embeddings[0])
            sample_size = min(5, dim)
            print(f"[INFO] Dimension of each embedding: {dim}")
            print(f"[INFO] Sample of first embedding: {embeddings[0][:sample_size]}...")
        return embeddings
