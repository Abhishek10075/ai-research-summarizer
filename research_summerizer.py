import os
import streamlit as st
from google import genai
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate

# --- 1. CONFIGURATION & STYLING ---
load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINIAI_API_KEY"))

st.set_page_config(page_title="AI Research Assistant", page_icon="🔬", layout="wide")

# Custom CSS for a modern Dark Theme look
st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
    }
    .stButton>button {
        width: 100%;
        border-radius: 10px;
        height: 3em;
        background-color: #ff4b4b;
        color: white;
        font-weight: bold;
        border: none;
    }
    .stSelectbox div[data-baseweb="select"] {
        border-radius: 10px;
    }
    .response-container {
        padding: 20px;
        border-radius: 15px;
        background-color: #1e2130;
        border: 1px solid #3d4455;
        margin-top: 20px;
    }
    </style>
    """, unsafe_allow_html=True)

# --- 2. SIDEBAR SETTINGS ---
with st.sidebar:
    st.title("⚙️ Settings")
    st.info("Customize how the AI processes the research paper.")
    
    style_input = st.selectbox(
        'Extraction Style',
        ['Beginner-Friendly', 'Technical', 'Code-Oriented', 'Mathematical']
    )
    
    length_input = st.selectbox(
        'Explanation Length', 
        ['Short (1-2 paragraphs)', 'Medium (3-5 paragraphs)', 'Long (Detailed)']
    )
    
    st.divider()
    st.caption("Powered by Gemini 2.0 Flash")

# --- 3. MAIN INTERFACE ---
st.title("🔬 AI Research Assistant")
st.write("Extract insights, analogies, and mathematical breakdowns from world-class research papers.")

# Main Input Section
paper_input = st.selectbox("Select Research Paper Name", [
    "Select ..",
    "Attention Is All You Need",
    "BERT: Pre-training of Deep Bidirectional Transformers",
    "GPT-3: Language Models are Few-Shot Learners",
    "Diffusion Models: A Comprehensive Survey of Methods and Applications"
])

# Optional: Add a custom input for papers not in the list
custom_paper = st.text_input("OR type a custom paper title...")
final_paper = custom_paper if custom_paper else paper_input

# LangChain Prompt Template
template = PromptTemplate(
    input_variables=["paper_input", "style_input", "length_input"],
    template="""
Please summarize the research paper titled "{paper_input}" with the following specifications:
- Explanation Style: {style_input}
- Explanation Length: {length_input}

1. Mathematical Details:
- Include relevant mathematical equations if present in the paper.
- Explain the mathematical concepts using simple, intuitive code snippets where applicable.

2. Analogies:
- Use relatable analogies to simplify complex ideas.

If certain information is not available in the paper, respond with: "Insufficient information available" instead of guessing.
Ensure the summary is clear, accurate, and aligned with the provided style and length.
"""
)

# --- 4. LOGIC & EXECUTION ---
if st.button("Generate Summary"):
    if final_paper != "Select .." and final_paper.strip() != "":
        
        formatted_prompt = template.format(
            paper_input=final_paper,
            style_input=style_input,
            length_input=length_input
        )

        with st.status("🔍 Analyzing paper and generating summary...", expanded=True) as status:
            try:
                # API Call
                response = client.models.generate_content(
                    model="gemini-2.5-flash", 
                    contents=formatted_prompt
                )
                
                status.update(label="✅ Summary Generated!", state="complete", expanded=False)
                
                # Display Result in a chat-like container
                st.subheader(f"📝 Summary: {final_paper}")
                with st.chat_message("assistant"):
                    st.markdown(response.text)
                
                # Success download button for the summary
                st.download_button(
                    label="Download Summary as Text",
                    data=response.text,
                    file_name=f"{final_paper}_summary.txt",
                    mime="text/plain"
                )

            except Exception as e:
                status.update(label="❌ Error occurred", state="error")
                st.error(f"Something went wrong: {e}")
    else:
        st.warning("⚠️ Please select or type a research paper name first.")

# Footer
st.markdown("---")
st.caption("Research Assistant v2.0 | Designed for Clarity and Speed")