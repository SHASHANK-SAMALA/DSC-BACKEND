import os
from dotenv import load_dotenv # For loading environment variables
from flask import Flask, request, jsonify
from flask_cors import CORS
from flask_pymongo import PyMongo # For MongoDB integration
from werkzeug.security import generate_password_hash, check_password_hash # For password hashing
from bson.objectid import ObjectId # To work with MongoDB's _id objects

from config import Config
from services.pdf_processor import PDFProcessor
from services.vector_store import VectorDB
from services.llm_service import LLMService
from services.mongo_chat_store import ChatStore # Assuming this handles chat history

# Load environment variables from .env file
load_dotenv()

print("[DEBUG] Loaded MONGO_URI:", os.getenv("MONGO_URI"))

mongo_uri = os.getenv("MONGO_URI")
if not mongo_uri:
    raise ValueError("MONGO_URI is not set in .env")

app = Flask(__name__)
app.config.from_object(Config) # Your existing config

\
CORS(app, resources={r"/*": {"origins": "*"}}, supports_credentials=True, allow_headers="*")


# Initialize Flask-PyMongo for user management
app.config["MONGO_URI"] = os.getenv("MONGO_URI")
mongo = PyMongo(app)

# Access the 'users' collection for user authentication
# This will be created automatically if it doesn't exist
users_collection = mongo.db.users

# Initialize other services
pdf_processor = PDFProcessor(app.config)
vector_store = VectorDB(app.config)
llm_service = LLMService(app.config)
# Ensure ChatStore also uses the same mongo instance or URI
chat_store = ChatStore(app.config['MONGO_URI'])

# --- Existing Routes ---
@app.route('/')
def health_check():
    print("[HealthCheck] Backend is alive.")
    return jsonify({"status": "DocChat Backend is running!"})

@app.route('/upload_pdf', methods=['POST'])
def upload_pdf():
    print("[UploadPDF] Received PDF upload request.")

    if 'pdf' not in request.files or 'user_id' not in request.form:
        return jsonify({"error": "Missing PDF file or user_id"}), 400

    file = request.files['pdf']
    user_id = request.form['user_id'] # user_id is now expected from frontend

    if file.filename == '' or not file.filename.lower().endswith('.pdf'):
        return jsonify({"error": "Invalid PDF file"}), 400

    from werkzeug.utils import secure_filename
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)

    try:
        file.save(filepath)
        raw_text = pdf_processor.extract_text(filepath)

        if not raw_text.strip():
            return jsonify({"error": "No text found. Possibly image-based PDF."}), 400

        chunks = pdf_processor.chunk_text(raw_text)
        embeddings = pdf_processor.generate_embeddings(chunks)

        if not vector_store.check_index_ready():
            return jsonify({"error": "Vector DB not ready. Try again later."}), 503

        # Delete only the user's old vectors associated with this user_id
        # Ensure your VectorDB implementation uses 'user_id' for isolation
        vector_store.delete_all_vectors(user_id=user_id)

        # metadata_list should ideally also include user_id if documents can be shared/distinguished
        metadata_list = [{"filename": filename, "chunk_index": i, "user_id": user_id} for i in range(len(chunks))]
        vector_store.upsert_documents(documents=chunks, embeddings=embeddings, user_id=user_id, metadata_list=metadata_list)

        return jsonify({"message": f"PDF '{file.filename}' processed. {len(chunks)} chunks embedded for user {user_id}."})

    except Exception as e:
        print(f"Error processing PDF: {e}")
        return jsonify({"error": f"Failed to process PDF: {str(e)}"}), 500

    finally:
        if os.path.exists(filepath):
            os.remove(filepath)

@app.route('/ask', methods=['POST'])
def ask_question():
    print("[Ask] Received user query.")
    data = request.json
    query = data.get('query')
    user_id = data.get('user_id') # user_id is now expected from frontend

    if not query or not user_id:
        return jsonify({"error": "Query and user_id are required"}), 400

    if not vector_store.check_index_ready():
        return jsonify({"answer": "Vector DB not ready. Upload PDF first."}), 503

    try:
        query_embedding = pdf_processor.generate_embeddings([query])[0]
        # Retrieve context relevant to the user's documents
        context_docs = vector_store.retrieve_relevant_documents(query_embedding, user_id=user_id)

        if not context_docs:
            return jsonify({"answer": "No relevant context found in the document. Please upload a PDF."})

        answer = llm_service.generate_answer(query, context_docs)

        # Save to MongoDB history using the chat_store service
        chat_store.save_chat(user_id, query, answer, context_docs)

        return jsonify({"answer": answer})

    except Exception as e:
        print(f"Error during question answering: {e}")
        return jsonify({"error": f"Error during question answering: {str(e)}"}), 500

@app.route('/history', methods=['POST'])  # Receives user_id in request body
def get_history():
    try:
        data = request.get_json()
        user_id = data.get('user_id')

        if not user_id:
            return jsonify({"error": "user_id is required"}), 400

        # Fetch chat history from the database
        history = chat_store.get_chat_history(user_id)

        return jsonify({"history": history}), 200

    except Exception as e:
        print(f"[ERROR] Failed to fetch chat history: {e}")
        return jsonify({"error": str(e)}), 500



# --- NEW: User Authentication Routes ---
@app.route('/api/register', methods=['POST'])
def register():
    data = request.get_json()
    print("[DEBUG] Register data:", data)
    fullName = data.get('fullName')
    email = data.get('email')
    password = data.get('password')

    if not fullName or not email or not password:
        return jsonify({"message": "Missing required fields"}), 400

    # Check if user already exists
    if users_collection.find_one({"email": email}):
        return jsonify({"message": "User with that email already exists"}), 409 # 409 Conflict

    # Hash the password
    hashed_password = generate_password_hash(password)

    try:
        # Insert user into MongoDB's 'users' collection
        result = users_collection.insert_one({
            "fullName": fullName,
            "email": email,
            "password": hashed_password
        })

        # Get the MongoDB generated _id and convert to string for JSON
        user_id = str(result.inserted_id)

        return jsonify({
            "message": "User registered successfully!",
            "user_id": user_id,
            "user_name": fullName
        }), 201 # 201 Created

    except Exception as e:
        print(f"Error during registration: {e}")
        return jsonify({"message": "Internal server error during registration."}), 500

@app.route('/api/login', methods=['POST'])
def login():
    data = request.get_json()
    email = data.get('email')
    password = data.get('password')

    if not email or not password:
        return jsonify({"message": "Missing email or password"}), 400

    # Find the user in MongoDB's 'users' collection
    user = users_collection.find_one({"email": email})

    if user and check_password_hash(user['password'], password):
        # Successful login: get user_id and user_name
        user_id = str(user['_id'])
        user_name = user.get('fullName', email) # Default to email if fullName missing

        return jsonify({
            "message": "Login successful!",
            "user_id": user_id,
            "user_name": user_name
        }), 200 # 200 OK
    else:
        return jsonify({"message": "Invalid email or password"}), 401 # 401 Unauthorized

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    debug = os.environ.get('FLASK_ENV') != 'production'
    print(f"[Startup] Starting Flask app on port {port} with debug={debug}")
    app.run(debug=debug, host='0.0.0.0', port=port)