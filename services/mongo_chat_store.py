from pymongo import MongoClient
from datetime import datetime

class ChatStore:
    def __init__(self, mongo_uri, db_name="chat_db"):
        self.client = MongoClient(mongo_uri)
        self.db = self.client[db_name]
        self.collection = self.db['chat_history']
        print("[DEBUG] MongoDB ChatStore connected.")

    def save_chat(self, user_id, query, response, context_docs):
        now = datetime.utcnow()
        entry = {
            "user_id": user_id,
            "query": query,
            "response": response,
            "context_docs": context_docs,
            "query_timestamp": now,
            "response_timestamp": datetime.utcnow()  # Can be same as now or delayed
        }
        result = self.collection.insert_one(entry)
        print(f"[DEBUG] Chat saved with ID: {result.inserted_id}")

    def get_chat_history(self, user_id):
        history = list(self.collection.find({"user_id": user_id}).sort("query_timestamp", -1))
        cleaned = []

        for doc in history:
            cleaned.append({
                "_id": str(doc["_id"]),
                "query": doc["query"],
                "response": doc["response"],
                "context_docs": doc.get("context_docs", []),
                "query_timestamp": doc.get("query_timestamp", datetime.utcnow()).isoformat(),
                "response_timestamp": doc.get("response_timestamp", datetime.utcnow()).isoformat()
            })

        return cleaned
