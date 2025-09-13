import streamlit as st
from Streamli_App.database.database import register_user

def register_page():
    st.markdown("""
    <style>
        .stApp {
            background: linear-gradient(135deg, #f0e7ff 0%, #d9ccff 100%);
            font-family: 'Inter', sans-serif;
            color: #2e1a47;
        }
        .glass-card {
            background: rgba(255, 255, 255, 0.2);
            border-radius: 16px;
            padding: 20px;
            margin: 12px 0;
            backdrop-filter: blur(10px);
            box-shadow: 0 4px 20px rgba(31, 38, 135, 0.1);
            border: 1px solid rgba(255, 255, 255, 0.3);
            transition: all 0.3s ease;
        }
        .glass-card:hover {
            transform: translateY(-4px);
            box-shadow: 0 8px 30px rgba(31, 38, 135, 0.2);
        }
        .title {
            color: #4b0082;
            font-weight: 700;
            font-size: 2.5rem;
            margin-bottom: 1rem;
        }
        .text {
            color: #3c2f5f;
            font-size: 1rem;
            line-height: 1.6;
        }
        .stButton>button {
            background: linear-gradient(45deg, #8a2be2, #da70d6);
            color: white;
            border: none;
            border-radius: 12px;
            padding: 10px 20px;
            font-weight: 600;
            transition: all 0.3s ease;
        }
        .stButton>button:hover {
            background: linear-gradient(45deg, #9b30ff, #ff69b4);
            transform: translateY(-2px);
        }
        @media (max-width: 768px) {
            .title { font-size: 2rem; }
            .glass-card { padding: 16px; }
            .stButton>button { padding: 8px 16px; }
        }
    </style>
    """, unsafe_allow_html=True)
    
    st.markdown("<h1 class='title'>Join LearnSphere</h1>", unsafe_allow_html=True)
    st.markdown("<p class='text'>Create your account to start learning!</p>", unsafe_allow_html=True)
    
    with st.container():
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        with st.form("register_form"):
            username = st.text_input("Username", placeholder="Choose a unique username")
            password = st.text_input("Password", type="password", placeholder="Create a strong password")
            email = st.text_input("Email", placeholder="Enter your email")
            learning_style = st.selectbox("Learning Style", ["Visual", "Auditory", "Kinesthetic"], format_func=lambda x: x.title())
            submitted = st.form_submit_button("Create Account")
            
            if submitted:
                if register_user(username, password, email, learning_style.lower()):
                    st.success("Account created! Please log in to continue.")
                    st.session_state.page = 'login'
                    st.rerun()
                else:
                    st.error("Username already exists")
        st.markdown("</div>", unsafe_allow_html=True)
    
    st.markdown("<p class='text'>Already have an account? <a href='#' style='color: #ff69b4;'>Sign in</a></p>", unsafe_allow_html=True)
    if st.button("Back to Login"):
        st.session_state.page = 'login'
        st.rerun()