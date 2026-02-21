from langchain_openai import ChatOpenAI , OpenAIEmbeddings
from youtube_transcript_api import YouTubeTranscriptApi , TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel , RunnablePassthrough , RunnableLambda 
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

llm = ChatOpenAI(model="gpt-4",temperature=0)
llm_embeddings = OpenAIEmbeddings(model="text-embedding-3-small", dimensions=256)
parser = StrOutputParser()


##### Fetching the transcript of the video using youtube_transcript_api
video_id = "Gfr50f6ZBvo" 
try:
    ytt_api = YouTubeTranscriptApi()
    transcript = ytt_api.fetch(video_id)
    transcript_text = " ".join([entry.text for entry in transcript])
except TranscriptsDisabled as e:
    print("Transcripts are disabled for this video.")

##### Splitting the transcript into chunks of 1000 characters
chunk_size = 1000
splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=200)
chunks = splitter.split_text(transcript_text)


##### Storing the embeddings in vector database
vector_store = FAISS.from_texts(texts=chunks, embedding=llm_embeddings)

##### Prepare the retriever
retriever = vector_store.as_retriever(search_kwargs={"k": 3})


##### Prompting the LLM to answer the question based on the retrieved chunks
prompt_template = PromptTemplate(
    input_variables=["query", "context"],
    template="Answer the question based on the following context:\n\nContext: {context}\n\nQuestion: {query}\n\nAnswer:"
)


question          = "is the topic of nuclear fusion discussed in this video? if yes then what was discussed"
retrieved_docs    = retriever.invoke(question)

##### Combining the retrieved chunks into a single context
context = "\n\n".join([doc.page_content for doc in retrieved_docs])
final_prompt = prompt_template.format(query=question, context=context)

response = llm.invoke(final_prompt)
# print(response.content)

def format_docs(docs):
    return "\n\n".join([doc.page_content for doc in docs])

parllel_chain = RunnableParallel(
    {
        'context' : retriever | RunnableLambda(format_docs) ,
        'query' : RunnablePassthrough()
    }
)

final_chain = parllel_chain | prompt_template | llm | parser

print(final_chain.invoke('Can you summarize the video'))