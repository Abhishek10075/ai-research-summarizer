from google import genai
from dotenv import load_dotenv
import os
import streamlit as st

# .env file se API Key load karne ke liye
load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINIAI_API_KEY"))

st.header("Research Assistant")
user_input = st.text_input("Enter your prompt...")

if st.button('Summerize'):
    try:
        # Model name ko "gemini-2.0-flash" ya "gemini-1.5-flash" karein
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=user_input
        )

        st.write("--- Response ---")
        st.write(response.text)

    except Exception as e:
        st.error(f"Error: {e}")