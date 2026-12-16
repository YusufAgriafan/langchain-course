import os
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_unstructured import UnstructuredLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_ollama import ChatOllama
from langchain_ollama import OllamaEmbeddings
from langchain_pinecone import PineconeVectorStore
from ollama import embeddings

load_dotenv()

if __name__ == '__main__':
    print("Ingesting documents...")
    loader = UnstructuredLoader(
        file_path="mediumblog1.txt",
        chunking_strategy="basic",
        chunk_size=1000000,
        chunk_overlap=0,
    )
    document = loader.load()

    print("splitting ...")
    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0,)
    texts = text_splitter.split_documents(document)
    print(f"Created {len(texts)} chunks")

    embeddings = OllamaEmbeddings(model="nomic-embed-text")

    print("ingesting ...")
    PineconeVectorStore.from_documents(
        texts,
        embeddings,
        index_name=os.environ["INDEX_NAME"],
    )
    print("finish")
    
