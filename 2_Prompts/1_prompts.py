import streamlit as st
from langchain.prompts import load_prompt
from langchain.chains import LLMChain
from langchain_groq import ChatGroq
from dotenv import load_dotenv
load_dotenv()

st.set_page_config(page_title="Research Assistant", page_icon="📚", layout="wide")

st.title("📚 Research Assistant") # title

# Famous AI Papers Database
PAPERS = [
    "Attention Is All You Need (2017)",
    "BERT: Pre-training of Deep Bidirectional Transformers (2018)",
    "GPT-3: Language Models are Few-Shot Learners (2020)",
    "Deep Residual Learning for Image Recognition (2015)",
    "AlphaGo: Mastering the game of Go with deep neural networks (2016)"
]

# Style options with detailed instructions
STYLES = {
    "Academic": "Provide a formal academic summary with precise terminology, scholarly tone, and rigorous analysis. Use appropriate academic language and structure.",
    "ELI5 (Explain Like I'm 5)": "Explain this as simply as possible, as if talking to a 5-year-old child. Use very simple words, fun examples, and make it playful and easy to grasp.",
    "Technical": "Give a technical summary focusing on methodology, architecture, implementation details, and technical specifications. Use domain-specific terminology.",
}

# Length options with specific instructions
LENGTH_OPTIONS = {
    "1-2 paragraphs": "Provide a concise summary in exactly 1-2 paragraphs. Keep it brief and focused on the most important points.",
    "3-4 paragraphs": "Write a detailed summary in exactly 3-4 paragraphs. Cover the main concepts, methodology, and key contributions.",
}

template=load_prompt("prompt_template.json")

# Sidebar with dropdowns
st.sidebar.header("Configuration")
selected_paper = st.sidebar.selectbox("📄 Select Paper:",options=PAPERS,index=0)
selected_style = st.sidebar.selectbox("🎨 Select Style:",options=list(STYLES.keys()),
    index=0)
selected_length = st.sidebar.selectbox("📏 Select Length:",options=list(LENGTH_OPTIONS.keys()),
    index=0)

prompt = template.format(
                title=selected_paper,
                style_instruction=STYLES[selected_style],
                length_instruction=LENGTH_OPTIONS[selected_length]
            )

# Summarize button
if st.button("🔍 Summarize", type="primary", use_container_width=True):
    chat_groq = ChatGroq(model='llama-3.1-8b-instant')

    response = chat_groq.invoke(prompt)
    st.markdown(response.content)
