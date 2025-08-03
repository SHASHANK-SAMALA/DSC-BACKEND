from pinecone import Pinecone, PodSpec
from pinecone.exceptions import PineconeApiException
import time

class VectorDB:
    def __init__(self, config):
        self.config = config
        self.pinecone_client = None
        self.pinecone_index = None
        self._initialize_pinecone()

    def _initialize_pinecone(self):
        api_key = self.config.get("PINECONE_API_KEY")
        environment = self.config.get("PINECONE_ENVIRONMENT")
        index_name = self.config.get("PINECONE_INDEX_NAME")
        dimension = self.config.get("PINECONE_DIMENSION")
        metric = self.config.get("PINECONE_METRIC")

        print("[DEBUG] Initializing Pinecone client with provided config...")

        if not (api_key and environment and index_name and dimension and metric):
            raise ValueError("Missing required Pinecone configuration keys. Check your .env and config.py.")

        try:
            self.pinecone_client = Pinecone(api_key=api_key, environment=environment)
            print("[DEBUG] Pinecone client initialized.")

            if index_name not in self.pinecone_client.list_indexes().names():
                print(f"[DEBUG] Index '{index_name}' not found. Creating...")
                self.pinecone_client.create_index(
                    name=index_name,
                    dimension=dimension,
                    metric=metric,
                    spec=PodSpec(environment=environment)
                )
                while not self.pinecone_client.describe_index(index_name).status['ready']:
                    print("[DEBUG] Waiting for index to be ready...")
                    time.sleep(10)
                print(f"[DEBUG] Index '{index_name}' is ready.")
            else:
                print(f"[DEBUG] Index '{index_name}' already exists.")

            self.pinecone_index = self.pinecone_client.Index(index_name)
            print(f"[DEBUG] Connected to Pinecone index '{index_name}'.")

        except Exception as e:
            print(f"[ERROR] Failed to initialize Pinecone: {e}")
            raise

    def upsert_documents(self, documents, embeddings, user_id, metadata_list=None):
        print(f"[DEBUG] Starting upsert for user_id: {user_id} with {len(documents)} documents...")

        if not (documents and embeddings and len(documents) == len(embeddings)):
            raise ValueError("Documents and embeddings must be non-empty and of equal length.")
        if not user_id:
            raise ValueError("user_id must be provided for upsert operation.")

        vectors = []
        timestamp = int(time.time())
        for i, (doc, emb) in enumerate(zip(documents, embeddings)):
            vector_id = f"{user_id}-{timestamp}-{i}"
            metadata = metadata_list[i] if metadata_list and i < len(metadata_list) else {}
            metadata['text_chunk'] = doc
            metadata['user_id'] = str(user_id)
            vectors.append({"id": vector_id, "values": emb, "metadata": metadata})

        try:
            batch_size = 100
            for i in range(0, len(vectors), batch_size):
                batch = vectors[i:i + batch_size]
                print(f"[DEBUG] Upserting batch {i//batch_size + 1} into namespace '{user_id}'...")
                self.pinecone_index.upsert(
                    vectors=batch,
                    namespace=str(user_id)
                )
            print(f"[DEBUG] Successfully upserted {len(vectors)} vectors.")
        except Exception as e:
            print(f"[ERROR] Upsert failed: {e}")
            raise

    def retrieve_relevant_documents(self, query_embedding, user_id, k=4):
        print(f"[DEBUG] Retrieving top {k} documents for user_id: {user_id}...")

        if not self.pinecone_index:
            raise RuntimeError("Pinecone index not initialized.")

        try:
            namespaces = self.pinecone_index.describe_index_stats().get('namespaces', {})
            if str(user_id) not in namespaces:
                print(f"[DEBUG] Namespace '{user_id}' not found. Returning empty results.")
                return []

            results = self.pinecone_index.query(
                vector=query_embedding,
                top_k=k,
                include_metadata=True,
                namespace=str(user_id),
                filter={"user_id": {"$eq": str(user_id)}}
            )

            documents = []
            for match in results.get("matches", []):
                metadata = match.get("metadata", {})
                if 'text_chunk' in metadata:
                    print(f"[DEBUG] Match score {match['score']}: {metadata['text_chunk'][:60]}...")
                    documents.append(metadata['text_chunk'])

            print(f"[DEBUG] Retrieved {len(documents)} documents.")
            return documents
        except Exception as e:
            print(f"[ERROR] Retrieval failed: {e}")
            return []

    # services/vector_store.py

# ... (rest of your imports and class definition)

    def delete_all_vectors(self, user_id=None):
        if not self.pinecone_index:
            raise RuntimeError("Pinecone index not initialized.")

        try:
            if user_id:
                print(f"[DEBUG] Attempting to delete ALL vectors in namespace '{user_id}'...")
                self.pinecone_index.delete(
                    delete_all=True,  # Changed from filter to delete_all for a cleaner full namespace wipe
                    namespace=str(user_id)
                )
                print(f"[DEBUG] Deletion completed for namespace '{user_id}'.")
            else:
                print("[DEBUG] Deleting ALL vectors in index (across all namespaces)...")
                self.pinecone_index.delete(delete_all=True)
                print("[DEBUG] Full index deletion completed.")
        except PineconeApiException as e:
            # Print the full error for debugging purposes
            print(f"[DEBUG_ERROR] PineconeApiException in delete_all_vectors: {e}")
            error_message = str(e)
            # Check for the specific "Namespace not found" error
            if "Namespace not found" in error_message:
                print(f"[DEBUG] Namespace '{user_id}' not found during deletion attempt. This is expected if user had no previous documents. Continuing without error.")
                return # ***CRUCIAL: Explicitly return to prevent re-raising***
            else:
                # Re-raise other unexpected Pinecone API errors
                print(f"[ERROR] Pinecone API error during deletion for user_id {user_id}: {e}")
                raise
        except Exception as e:
            # Catch any other general exceptions and re-raise them if they are not expected
            print(f"[ERROR] Unexpected error during deletion for user_id {user_id}: {e}")
            raise

    def get_index_status(self):
        try:
            status = self.pinecone_client.describe_index(self.config.get("PINECONE_INDEX_NAME")).status
            print(f"[DEBUG] Index status: {status}")
            return status
        except Exception as e:
            print(f"[ERROR] Could not retrieve index status: {e}")
            return {"status": "error", "message": str(e)}

    def check_index_ready(self):
        status = self.get_index_status()
        ready = status.get('ready', False) and status.get('state') == 'Ready'
        print(f"[DEBUG] Index ready: {ready}")
        return ready
