from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv

load_dotenv()

MyPDF = PyPDFLoader("school_data.pdf")

data = MyPDF.load()

# print(data[0].page_content)

#creating splitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100,
)

#creating chunks using defined splitter
chunks = splitter.split_documents(data)

# print(len(chunks))
# print(chunks[0])


##creating embeddings
embeddings = OpenAIEmbeddings()


##create vector store + embeddings
fiass_store = FAISS.from_documents(chunks, embeddings)

# the above method


# **What happens:**
# ```
# 1. FAISS takes your chunks
# 2. Calls: embeddings_model.embed_documents(chunks)
#    └─> This embeds ALL at once (not one-by-one)
# 3. Gets back list of vectors [vec1, vec2, vec3, ...]
# 4. Stores vectors in FAISS index
# 5. Creates mapping: vector → original chunk



print(f"✅ Created {len(chunks)} embeddings in FAISS")
print(f"✅ FAISS is ready for retrieval")


while True:
    query = input("Enter your question or type 'exit' to quit: ")
    if query.lower() == 'exit':
        break
    
    # Step 1: Retrieve relevant chunks from FAISS

    retrieved_chunks = fiass_store.similarity_search(query, k=3)

    # Step 2: Format the chunks into a single context string
    context = "\n\n".join([chunk.page_content for chunk in retrieved_chunks])

     # Step 3: Create the prompt with context and question
    prompt_template = """
You are a helpful assistant answering questions about a student database.

Use the following context (student information) to answer the question.
If you don't know the answer based on the context, say "I don't have that information in the database."

Context:
{context}

Question: {question}

Answer:

"""
    #fill the prompt
    full_prompt = prompt_template.format(context=context, question=query)

    llm = ChatOpenAI()

    response = llm.invoke(full_prompt)
    print("Answer:", response.content)

    for i, chunk in enumerate(retrieved_chunks, 1):
        print(f"\n\n--- Retrieved Chunk {i+1} ---")
        print(chunk.page_content)
 

