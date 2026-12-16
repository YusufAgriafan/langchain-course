import os
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

if __name__ == '__main__':
    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
    index_name = os.getenv("INDEX_NAME")

    if pc.has_index(index_name):
        print(f"Index '{index_name}' found, deleting...")
        pc.delete_index(index_name)

    pc.create_index(
        name=index_name,
        dimension=768, # Ollabeddings default (nomic-embed-text)
        vector_type="dense",
        metric="cosine", # Cosine for similarity search, Euclidean for distance search, Dot Product for relevance search
        spec=ServerlessSpec(cloud="aws", region="us-east-1"), # AWS, GCP, or Azure
    )

    print(f"Index '{index_name}' created successfully.")