import ollama
import chromadb
import os
from chromadb.api.types import EmbeddingFunction

# Custom embedding function class for Ollama
class OllamaEmbeddingFunction(EmbeddingFunction):
    def __init__(self, ollama_client, model='embeddinggemma:latest'):
        self.ollama_client = ollama_client
        self.model = model

    def __call__(self, texts):
        embeddings = []
        try:
            for text in texts:
                response = self.ollama_client.embeddings(model=self.model, prompt=text)
                embeddings.append(response['embedding'])
            return embeddings
        except ollama.ResponseError as e:
            print(f"Error generating embeddings: {e}")
            raise

# Create a client for both Ollama and ChromaDB
try:
    ollama_client = ollama.Client(host='http://localhost:8080')
except Exception as e:
    print(f"Error connecting to Ollama server: {e}")
    exit()

chroma_client = chromadb.Client()

# --- 1. INGESTION & EMBEDDING ---
script_dir = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(script_dir, 'my_document.txt')

if not os.path.exists(file_path):
    print(f"Error: The file '{file_path}' was not found. Please create it.")
    exit()

print("--- Step 1: Ingesting and embedding document... ---")
with open(file_path, 'r', encoding='utf-8') as file:
    document_content = file.read()
    # A simple way to split text into chunks
    chunks = document_content.split('. ')

# Create an instance of the custom embedding function
embedding_function = OllamaEmbeddingFunction(ollama_client, model='embeddinggemma:latest')

# Create or get the collection with the custom embedding function
try:
    collection = chroma_client.get_or_create_collection(
        name="my_rag_collection",
        embedding_function=embedding_function,
    )
except Exception as e:
    print(f"Error creating Chroma collection: {e}")
    exit()

# Add chunks to the collection
try:
    for i, chunk in enumerate(chunks):
        collection.add(
            documents=[chunk],
            ids=[str(i)]
        )
    print("Ingestion complete. Document chunks are now in the vector database.")
except Exception as e:
    print(f"Error adding chunks to collection: {e}")
    exit()

# --- 2. RETRIEVAL & GENERATION ---
print("\n--- Step 2: Ready for questions! ---")
while True:
    user_query = input("\nAsk a question about the document (or type 'exit' to quit): ")
    if user_query.lower() == 'exit':
        break

    try:
        results = collection.query(
            query_texts=[user_query],
            n_results=2
        )
        
        retrieved_chunks = results['documents'][0]
        
        if not retrieved_chunks:
            print("Sorry, I couldn't find relevant information in the document.")
            continue

        generation_model = 'qwen:0.5b'  # Lightweight model for text generation
        
        prompt = f"Using ONLY the following information, answer the question. If the information doesn't provide the answer, say 'I don't have enough information to answer that'.\n\nContext:\n{' '.join(retrieved_chunks)}\n\nQuestion: {user_query}"

        print(f"\n--- Step 3: Generating a response with {generation_model}... ---")
        response = ollama_client.generate(
            model=generation_model,
            prompt=prompt,
            stream=True
        )
        
        print("Answer: ", end="")
        for chunk in response:
            print(chunk['response'], end='', flush=True)
        print()
    except ollama.ResponseError as e:
        print(f"Error generating response: {e}")
        if "model requires more system memory" in str(e):
            print("The selected model is too large for available memory. Try a smaller model.")
        continue
    except Exception as e:
        print(f"Error processing query: {e}")
        continue

print("\nGoodbye!")