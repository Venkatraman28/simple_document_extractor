import uuid
import pdfplumber
from dotenv import load_dotenv
from base64 import b64decode
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.messages import SystemMessage, HumanMessage
from langchain.storage import InMemoryStore
from langchain.schema.document import Document
from langchain.retrievers.multi_vector import MultiVectorRetriever
from langchain_openai.embeddings import OpenAIEmbeddings
from langchain_chroma import Chroma

load_dotenv()
file_path = "dummy_patient_data.pdf"

print("Step 1: Reading PDF...")
texts = []
with pdfplumber.open(file_path) as pdf:
    print(f"PDF has {len(pdf.pages)} pages")
    for i, page in enumerate(pdf.pages):
        text = page.extract_text()
        if text:
            texts.append(text)
            print(f"Page {i + 1} text length: {len(text)} characters")
        else:
            print(f"Page {i + 1}: No text extracted")
print(f"Total pages with text: {len(texts)}")

print("\nStep 2: Splitting text into chunks...")
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=2000,
    chunk_overlap=100)
chunks = text_splitter.split_text("\n\n".join(texts))
print(f"Created {len(chunks)} chunks")

# Print first chunk to verify content
if chunks:
    print(f"First chunk preview: {chunks[0][:200]}...")

print("\nStep 3: Creating summaries...")
prompt_text = """You are an assistant tasked with summarizing texts
Give a concise summary of the text
Respond only with the summary, no additional comment.
Do not start your message by saying "Here is a summary" or anything like that. Just give the summary as it is.
Text chunk: {element} """

prompt = ChatPromptTemplate.from_template(template=prompt_text)
model = ChatOpenAI(model="gpt-4o-mini", temperature=0)
summarize_chain = prompt | model

# Create summaries
batch_inputs = [{"element": chunk} for chunk in chunks]
summaries = summarize_chain.batch(batch_inputs, {"max_concurrency": 3})
print(f"Created {len(summaries)} summaries")

# Print first summary to verify
if summaries:
    print(f"First summary: {summaries[0].content[:200]}...")

print("\nStep 4: Setting up vector store and retriever...")
vectorstore = Chroma(collection_name="multi_model_rag", embedding_function=OpenAIEmbeddings())
store = InMemoryStore()
id_key = "doc_id"
retriever = MultiVectorRetriever(
    vectorstore=vectorstore,
    docstore=store,
    id_key=id_key)

# Create document IDs and summary documents
doc_ids = [str(uuid.uuid4()) for _ in chunks]
summary_texts = [
    Document(page_content=summary.content, metadata={id_key: doc_ids[i]})
    for i, summary in enumerate(summaries)]
print(f"Adding {len(summary_texts)} summary documents to vector store...")
retriever.vectorstore.add_documents(summary_texts)
print(f"Adding {len(chunks)} original chunks to docstore...")
retriever.docstore.mset(list(zip(doc_ids, chunks)))

print("\nStep 5: Testing retrieval...")
# Test the retriever directly
test_query = "patient name"
retrieved_docs = retriever.invoke(test_query)
print(f"Retrieved {len(retrieved_docs)} documents for query: '{test_query}'")
if retrieved_docs:
    print("Retrieved content preview:")
    for i, doc in enumerate(retrieved_docs[:2]):  # Show first 2 docs
        content = doc if isinstance(doc, str) else str(doc)
        print(f"Doc {i + 1}: {content[:200]}...")
else:
    print("No documents retrieved! This might be the issue.")

def parse_docs(docs):
    """Split base64 images and texts"""
    print(f"parse_docs received {len(docs)} documents")
    b64 = []
    txt = []
    for doc in docs:
        if isinstance(doc, Document):
            try:
                b64decode(doc.page_content)
                b64.append(doc.page_content)
            except Exception:
                txt.append(doc)
        else:
            try:
                b64decode(str(doc))
                b64.append(str(doc))
            except Exception:
                txt.append(Document(page_content=str(doc)))
    print(f"Parsed: {len(b64)} images, {len(txt)} text documents")
    return {"images": b64, "texts": txt}

def build_prompt(kwargs):
    docs_by_type = kwargs["context"]
    user_question = kwargs["question"]
    print(f"build_prompt received context with {len(docs_by_type['texts'])} text docs")
    context_text = ""
    if len(docs_by_type["texts"]) > 0:
        for text_element in docs_by_type["texts"]:
            if isinstance(text_element, Document):
                context_text += text_element.page_content + "\n\n"
            else:
                context_text += str(text_element) + "\n\n"
    print(f"Final context length: {len(context_text)} characters")
    if context_text:
        print(f"Context preview: {context_text[:200]}...")
    prompt_template = f"""Answer the question based only on the following context, which can include text, tables, and images.
Context: {context_text}
Question: {user_question}"""
    return ChatPromptTemplate.from_messages([
        HumanMessage(content=prompt_template)
    ])

print("\nStep 6: Building and testing chain...")
chain = (
        {
            "context": retriever | RunnableLambda(parse_docs),
            "question": RunnablePassthrough()
        }
        | RunnableLambda(build_prompt)
        | ChatOpenAI(model="gpt-4o-mini"))

try:
    print("Invoking chain with question: 'What is the patient name?'")
    result = chain.invoke("What is the patient name?")
    print(f"\nFinal Result: {result.content}")
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()

# Alternative: Test with direct vector store search
print("\nStep 7: Direct vector store similarity search...")
try:
    direct_results = vectorstore.similarity_search("patient name", k=3)
    print(f"Direct similarity search returned {len(direct_results)} results")
    for i, doc in enumerate(direct_results):
        print(f"Result {i + 1}: {doc.page_content[:200]}...")
except Exception as e:
    print(f"Direct search error: {e}")