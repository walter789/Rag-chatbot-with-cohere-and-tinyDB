from qdrant_client import QdrantClient,models
from data import documents
from dotenv import load_dotenv
import os
import cohere
from groq import Groq
from tinydb import TinyDB, Query
import uuid
from datetime import datetime


#============================
# INITIALIZATION
#============================

load_dotenv()


# Initialize API clients

co = cohere.ClientV2(api_key=os.getenv("COHERE_API_KEY"))
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))


# Initialize Qdrant

qdrant_url = os.getenv("QDRANT_URL")
qdrant_api_key = os.getenv("QDRANT_API_KEY")
client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key, cloud_inference=True)

# Initialize DB (creates 'conversations.json')
db = TinyDB('conversations.json')

COLLECTION_NAME = "my_books"



#===========================
# SETUP: Vector Database
#===========================


def setup_vector_database():
    """One-time setup: create collection and upload documents"""
    try:
        client.delete_collection(collection_name=COLLECTION_NAME)
        print(f"✓ Deleted existing collection '{COLLECTION_NAME}'")
    except:
        pass

    # Create Collection
    client.create_collection(collection_name=COLLECTION_NAME, 
                             vectors_config=models.VectorParams(size=1024, distance=models.Distance.COSINE))
    print("✓ Created collection with vector size 1024")

    
    # Embed all documents
    print("📚 Embedding documents...")
    embeddings = get_cohere_embeddings(
        [doc["description"] for doc in documents],
        input_type="search_document"
    )

    # Upload to Qdrant
    client.upload_points(
        collection_name=COLLECTION_NAME,
        points=[
            models.PointStruct(
                id=idx,
                vector=embeddings[idx],
                payload=doc
            )
            for idx, doc in enumerate(documents)
        ],
    )
    print(f"✓ Uploaded {len(documents)} documents\n")



# ==========================
# HELPER FUNCTIONS
# ==========================


def get_cohere_embeddings(texts, model="embed-english-v3.0", input_type="search_document"):
    """Convert text to Cohere embeddings"""
    response = co.embed(
        texts=texts,
        model=model,
        input_type=input_type
    )
    return response.embeddings.float_



def search_documents(query, limit=3):
    """Search for relevant documents"""
    query_embedding = get_cohere_embeddings([query], input_type="search_query")[0]
    
    hits = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_embedding,
        limit=limit,
    )
    
    return hits.points

def format_documents(hits):
    """Format retrieved documents for LLM context"""
    return "\n".join([
        f"- {hit.payload['name']} ({hit.payload['year']}): {hit.payload['description']}"
        for hit in hits
    ])

def get_conversation_context():
    """Get past conversations as formatted text for LLM context"""
    all_turns = db.all()
    
    if not all_turns:
        return "No previous conversations."
    
    # Format conversations for readability
    context = "Past conversations with user and assistant:\n\n"
    for turn in all_turns:
        context += f"Q: {turn['question']}\n"
        context += f"A: {turn['answer']}\n\n"
    
    return context


def generate_answer(user_question, retrieved_docs, conversation_context):
    """Generate answer using Groq LLM"""
    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        temperature=0.7,
        messages=[
            {
                "role": "system",
                "content": "You are a helpful book expert. Answer questions using ONLY the provided books. If the books don't contain the answer, say so honestly."
            },
            {
                "role": "user",
                "content": f"""Books in our database:
{retrieved_docs}
 
Previous conversations for context:
{conversation_context}
 
User question: {user_question}
 
Please answer based ONLY on the books provided. You can reference previous conversations if relevant."""
            }
        ],
        max_tokens=500,
    )
    
    return response.choices[0].message.content

def save_conversation(question, answer):
    """Save conversation turn to database"""
    turn = {
        'id': str(uuid.uuid4()),
        'question': question,
        'answer': answer,
        'timestamp': datetime.now().isoformat()
    }
    db.insert(turn)
    return turn
 
def display_search_results(hits):
    """Display retrieved books with scores"""
    print("\n📖 Retrieved books:")
    for hit in hits:
        print(f"   - {hit.payload['name']} (score: {hit.score:.3f})")
 





# ==============================================================
# MAIN EXECUTION
# ==============================================================


if __name__ == "__main__":
    print("=" * 60)
    print("📚 BOOK EXPERT RAG CHATBOT WITH MEMORY")
    print("=" * 60)
    
    # One-time setup
    setup_vector_database()
    
    # Interactive loop
    print("Type 'quit' to exit\n")
    
    while True:
        # Get user input
        user_input = input("📖 You: ").strip()
        
        # Handle exit
        if user_input.lower() in ['quit', 'exit', 'q']:
            print("\n👋 Goodbye!")
            break
        
        # Skip empty input
        if not user_input:
            print("Please enter a question.\n")
            continue
        
        try:
            # STEP 1: Search for relevant documents
            print("\n⏳ Processing...")
            print("   Searching for relevant books...")
            hits = search_documents(user_input, limit=3)
            
            if not hits:
                print("   No relevant books found. Try a different question.\n")
                continue
            
            display_search_results(hits)
            
            # STEP 2: Format retrieved documents
            print("   Formatting documents...")
            retrieved_docs = format_documents(hits)
            
            # STEP 3: Get conversation context
            conversation_context = get_conversation_context()
            
            # STEP 4: Generate answer with LLM
            print("   Generating answer with Groq LLM...\n")
            answer = generate_answer(user_input, retrieved_docs, conversation_context)
            
            # STEP 5: Save to database
            save_conversation(user_input, answer)
            
            # Display answer
            print(f"🤖 Assistant: {answer}\n")
            
        except Exception as e:
            print(f"❌ Error: {str(e)}\n")
            continue