import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import nltk

# NLTK resources download
nltk.download('punkt')

# FAQ Data Knowledge Base
faqs = {
    "What is CodeAlpha?": "CodeAlpha is an online learning platform providing internships, practical projects, and skill-building opportunities for students in software engineering and AI.",
    "How do I submit my internship tasks?": "You can submit your tasks by filling out the official Task Submission Form with your GitHub repository link and optional LinkedIn video post URL.",
    "When will I receive my Certificate and LOR?": "Certificates of Internship and Letters of Recommendation (LOR) are issued after successful evaluation of your submitted tasks.",
    "What technologies are used in this internship?": "Depending on your selected domain, you will work with Python, Machine Learning libraries, Natural Language Processing tools, Streamlit, and APIs.",
    "Who can I contact for support?": "You can contact support via services@codealpha.tech or post your queries in the official WhatsApp internship group."
}

questions = list(faqs.keys())

st.set_page_config(page_title="AI FAQ Chatbot", page_icon="🤖", layout="centered")
st.title("🤖 Smart FAQ AI Chatbot")
st.write("Ask any query regarding the CodeAlpha Internship Program below!")

user_query = st.text_input("Enter your question:", placeholder="e.g., How do I submit my tasks?")

if user_query:
    # Vectorize questions + query using TF-IDF
    vectorizer = TfidfVectorizer()
    all_corpus = questions + [user_query]
    tfidf_matrix = vectorizer.fit_transform(all_corpus)
    
    # Calculate similarity score
    similarity_scores = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1])
    best_match_idx = similarity_scores.argmax()
    highest_score = similarity_scores[0][best_match_idx]
    
    # Threshold condition
    if highest_score > 0.2:
        matched_question = questions[best_match_idx]
        st.success(f"**Answer:** {faqs[matched_question]}")
    else:
        st.warning("Sorry, I couldn't find an accurate answer to your question. Please contact services@codealpha.tech for further support.")