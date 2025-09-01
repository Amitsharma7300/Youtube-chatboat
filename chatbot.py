import os
import re
import streamlit as st
from dotenv import load_dotenv
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled, NoTranscriptFound
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import HuggingFaceHub
from langchain.chains import RetrievalQA
from langchain_community.vectorstores import Chroma
import chromadb
from chromadb.config import Settings
import yt_dlp
import requests

# Load environment variables
load_dotenv()
HUGGINGFACE_API_KEY = os.getenv("HUGGINGFACE_API_KEY")

# Sidebar
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/0/09/YouTube_full-color_icon_%282017%29.svg", width=80)
    st.markdown("## 🎬 YouTube RAG Chatbot")
    st.markdown("""
    - Paste a YouTube link or video ID
    - Ask a question about the video
    - Powered by [LangChain](https://python.langchain.com/) & [Hugging Face](https://huggingface.co/)
    """)
    st.markdown("---")
    st.markdown("Made with ❤️ by Amit\
                ")

st.markdown("<h1 style='text-align: center; color: #FF0000;'>YouTube RAG Chatbot 🤖</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center;'>Ask questions about any YouTube video transcript!</p>", unsafe_allow_html=True)

def extract_video_id(url_or_id):
    regex = r"(?:v=|\/)([0-9A-Za-z_-]{11}).*"
    match = re.search(regex, url_or_id)
    if match:
        return match.group(1)
    elif len(url_or_id) == 11:
        return url_or_id
    else:
        return None

def get_transcript_ytdlp(video_id):
    url = f"https://www.youtube.com/watch?v={video_id}"
    ydl_opts = {
        'skip_download': True,
        'writesubtitles': True,
        'subtitleslangs': ['en'],
        'subtitlesformat': 'json',
        'quiet': True,
        'outtmpl': '%(id)s',
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
            subs = info.get('subtitles') or info.get('automatic_captions')
            if subs and 'en' in subs:
                sub_url = subs['en'][0]['url']
                r = requests.get(sub_url)
                data = r.json()
                return " ".join([e['segs'][0]['utf8'] for e in data['events'] if 'segs' in e])
    except Exception:
        return None
    return None

# Input section in columns
col1, col2 = st.columns([3, 2])
with col1:
    video_input = st.text_input("🎥 YouTube Link or Video ID", placeholder="Paste link or ID here")
with col2:
    query = st.text_input("❓ Your Question", placeholder="Ask about the video...")

st.markdown("<br>", unsafe_allow_html=True)

if st.button("🚀 Get Transcript & Ask"):
    if not video_input or not query:
        st.error("Please provide both a YouTube link/ID and a question.")
        st.stop()

    vid = extract_video_id(video_input)
    if not vid:
        st.error("❌ Invalid YouTube link or video ID.")
        st.stop()

    text = None
    with st.spinner("⏳ Fetching transcript (youtube-transcript-api)..."):
        try:
            transcript = YouTubeTranscriptApi.get_transcript(vid, languages=['en', 'hi'])
            text = " ".join([t['text'] for t in transcript])
            st.success("✅ Transcript generated (youtube-transcript-api)")
        except (TranscriptsDisabled, NoTranscriptFound):
            st.warning("Transcript not available via youtube-transcript-api. Trying yt-dlp fallback...")
        except Exception:
            st.warning("youtube-transcript-api is not available or not working. Trying yt-dlp fallback...")

    if not text:
        with st.spinner("⏳ Fetching transcript (yt-dlp fallback)..."):
            text = get_transcript_ytdlp(vid)
            if text:
                st.success("✅ Transcript generated (yt-dlp fallback)")
            else:
                st.error("❌ Transcript not available for this video.")
                st.stop()

    st.markdown("#### 📄 Transcript Preview")
    st.text_area("", text[:2000], height=200)

    # Split transcript into chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    docs = splitter.create_documents([text])

    # Embed transcript and store in Chroma vector DB
    with st.spinner("🔎 Embedding transcript and building retriever..."):
        embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        persist_dir = "chroma_db"
        if not os.path.exists(persist_dir):
            os.makedirs(persist_dir)
        vectordb = Chroma.from_documents(
            docs,
            embedding,
            persist_directory=persist_dir,
            client_settings=Settings(allow_reset=True)
        )
        retriever = vectordb.as_retriever(search_kwargs={"k": 3})

    # Hugging Face LLM
    if not HUGGINGFACE_API_KEY:
        st.error("Set HUGGINGFACE_API_KEY in your .env file and restart.")
        st.stop()
    with st.spinner("💬 Generating answer..."):
        llm = HuggingFaceHub(
            repo_id="google/flan-t5-base",
            huggingfacehub_api_token=HUGGINGFACE_API_KEY,
            task="text2text-generation",
            model_kwargs={"temperature": 0.2, "max_length": 256}
        )

        # RAG Chain
        qa = RetrievalQA.from_chain_type(
            llm=llm,
            retriever=retriever,
            return_source_documents=True
        )

        result = qa(query)
        st.markdown("### 📝 Answer")
        st.success(result['result'])

        with st.expander("🔍 Show relevant transcript chunks"):
            for doc in result['source_documents']:
                st.write(doc.page_content)

# Footer
st.markdown(
    "<hr style='margin-top: 40px; margin-bottom: 10px;'>"
    "<div style='text-align: center; color: gray;'>"
    "© 2025 YouTube RAG Chatbot | Powered by Streamlit, LangChain, Hugging Face"
    "</div>",
    unsafe_allow_html=True
)
