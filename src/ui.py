import os
import requests
import streamlit as st

# The API_URL environment variable is passed via docker-compose
# Defaulting to 'http://api:8000' for containerized deployment
API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Sentiment Analyzer", page_icon="🐦")

st.title("🐦 Twitter Sentiment Analysis")
st.markdown("Enter text below to see if the sentiment is **Positive** or **Negative**.")

# Input area
user_input = st.text_area("Tweet/Text:", placeholder="I am having a great day!")

if st.button("Analyze Sentiment"):
    if not user_input or user_input.strip() == "":
        st.warning("Please enter some text first.")
    else:
        try:
            with st.spinner('Analyzing...'):
                # Send the POST request to the API
                # The endpoint expects JSON: {"text": "..."}
                response = requests.post(f"{API_URL}/predict", json={"text": user_input}, timeout=10)
            
            if response.status_code == 200:
                result = response.json()
                sentiment = result.get('sentiment', 'Unknown')
                confidence = result.get('confidence', 0.0)
                
                # Display results with dynamic styling
                color = "green" if sentiment.lower() == "positive" else "red"
                st.markdown(f"### Result: :{color}[{sentiment.upper()}]")
                
                st.write(f"**Confidence Score:** {confidence:.2%}")
                st.progress(float(confidence))
                
            else:
                st.error(f"API Error: Received status code {response.status_code}")
                
        except requests.exceptions.ConnectionError:
            st.error("Could not connect to the API. Ensure the 'api' service is running.")
        except Exception as e:
            st.error(f"An unexpected error occurred: {e}")