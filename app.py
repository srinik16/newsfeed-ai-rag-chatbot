"""
Main Streamlit Application
RSS Feed News Aggregator
"""

import streamlit as st
import logging
from datetime import datetime, timedelta
from rss_feeds import DEFAULT_RSS_FEEDS
from feed_aggregator import fetch_multiple_feeds, aggregate_articles
from rag_chatbot import create_chatbot

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="Newsfeed: RAG based Chatbot",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .article-card {
        padding: 1.5rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
        background-color: #f8f9fa;
        margin-bottom: 1rem;
    }
    .source-badge {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        background-color: #1f77b4;
        color: white;
        border-radius: 1rem;
        font-size: 0.75rem;
        font-weight: bold;
        margin-right: 0.5rem;
    }
    .article-title {
        font-size: 1.1rem;
        font-weight: bold;
        margin-bottom: 0.5rem;
    }
    .article-meta {
        font-size: 0.85rem;
        color: #666;
        margin-bottom: 0.5rem;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize session state
if 'articles' not in st.session_state:
    st.session_state.articles = []
if 'last_refresh' not in st.session_state:
    st.session_state.last_refresh = None
if 'chatbot' not in st.session_state:
    st.session_state.chatbot = None
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

# Sidebar Configuration
with st.sidebar:
    st.title("⚙️ Settings")
    
    # OpenAI API Key
    st.subheader("🔑 OpenAI Configuration")
    openai_api_key = st.text_input(
        "OpenAI API Key:",
        type="password",
        help="Required for RAG-based chat feature"
    )
    
    if openai_api_key:
        st.success("✓ OpenAI API key configured")
    
    st.divider()
    
    # Feed selection mode
    feed_mode = st.radio(
        "Select feeds by:",
        ["Default Sources", "Custom URLs"],
        label_visibility="collapsed"
    )
    
    selected_feeds = {}
    
    if feed_mode == "Default Sources":
        st.subheader("Available Sources")
        for feed_name in DEFAULT_RSS_FEEDS.keys():
            if st.checkbox(feed_name, value=True):
                selected_feeds[feed_name] = DEFAULT_RSS_FEEDS[feed_name]
    
    else:  # Custom URLs
        st.subheader("Add Custom Feed URLs")
        num_custom = st.number_input("Number of custom feeds:", min_value=0, max_value=10, value=1)
        for i in range(num_custom):
            col1, col2 = st.columns([1, 3])
            with col1:
                feed_name = st.text_input(f"Name {i+1}:", key=f"custom_name_{i}")
            with col2:
                feed_url = st.text_input(f"URL {i+1}:", key=f"custom_url_{i}")
            if feed_name and feed_url:
                selected_feeds[feed_name] = feed_url
    
    # Sorting options
    st.divider()
    st.subheader("Display Options")
    sort_by = st.selectbox(
        "Sort articles by:",
        ["Recent First", "Source", "Title"]
    )
    
    max_articles = st.slider(
        "Maximum articles to display:",
        min_value=5,
        max_value=100,
        value=50,
        step=5
    )
    
    # Refresh controls
    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        refresh_btn = st.button("🔄 Refresh Feeds", use_container_width=True)
    with col2:
        clear_btn = st.button("🗑️ Clear Cache", use_container_width=True)
    
    if clear_btn:
        st.session_state.articles = []
        st.session_state.last_refresh = None
        if st.session_state.chatbot:
            st.session_state.chatbot.clear()
        st.session_state.chat_history = []
        st.rerun()

# Main content
st.title("📰 News Aggregator")

if not selected_feeds:
    st.warning("Please select at least one feed source from the sidebar.")
    st.stop()

# Fetch feeds
if refresh_btn or not st.session_state.articles:
    with st.spinner("Fetching feeds... Please wait."):
        feed_results = fetch_multiple_feeds(selected_feeds)
        st.session_state.articles = aggregate_articles(feed_results)
        st.session_state.last_refresh = datetime.now()
        
        # Display feed status
        st.subheader("Feed Status")
        col1, col2, col3 = st.columns(3)
        
        successful_feeds = sum(1 for r in feed_results if r['status'] == 'success')
        failed_feeds = sum(1 for r in feed_results if r['status'] == 'error')
        total_articles = len(st.session_state.articles)
        
        with col1:
            st.metric("Successful Feeds", successful_feeds)
        with col2:
            st.metric("Failed Feeds", failed_feeds)
        with col3:
            st.metric("Total Articles", total_articles)
        
        # Show errors
        failed_results = [r for r in feed_results if r['status'] == 'error']
        if failed_results:
            with st.expander("⚠️ Errors"):
                for result in failed_results:
                    st.error(f"**{result['feed_name']}**: {result.get('error', 'Unknown error')}")
        
        # Initialize RAG chatbot if API key is provided
        if openai_api_key and st.session_state.articles:
            try:
                if st.session_state.chatbot is None:
                    with st.spinner("Initializing RAG chatbot..."):
                        st.session_state.chatbot = create_chatbot(openai_api_key)
                        if st.session_state.chatbot:
                            # Build vector store from articles
                            if st.session_state.chatbot.build_vector_store(st.session_state.articles):
                                # Initialize retriever and QA chain
                                if st.session_state.chatbot.initialize_retriever(k=5):
                                    if st.session_state.chatbot.initialize_qa_chain():
                                        st.info("✓ RAG Chatbot ready for questions!")
                                    else:
                                        st.warning("Could not initialize QA chain")
                                else:
                                    st.warning("Could not initialize retriever")
                            else:
                                st.warning("Could not build vector store")
            except Exception as e:
                st.error(f"Error initializing chatbot: {str(e)}")
                st.session_state.chatbot = None

# Display articles
if st.session_state.articles:
    st.divider()
    st.subheader(f"📖 Articles ({len(st.session_state.articles)} total)")
    
    # Sort articles
    articles = st.session_state.articles.copy()
    if sort_by == "Source":
        articles.sort(key=lambda x: x['source'])
    elif sort_by == "Title":
        articles.sort(key=lambda x: x['title'])
    
    # Display articles
    for idx, article in enumerate(articles[:max_articles]):
        with st.container():
            col1, col2 = st.columns([0.15, 0.85])
            
            with col1:
                source_color = hash(article['source']) % 360
                st.markdown(
                    f"<div class='source-badge' style='background-color: hsl({source_color}, 70%, 50%);'>"
                    f"{article['source']}</div>",
                    unsafe_allow_html=True
                )
            
            with col2:
                # Title as link
                if article['link']:
                    st.markdown(
                        f"<a href='{article['link']}' target='_blank' style='text-decoration: none; color: inherit;'>"
                        f"<div class='article-title'>{article['title']}</div></a>",
                        unsafe_allow_html=True
                    )
                else:
                    st.markdown(f"<div class='article-title'>{article['title']}</div>", unsafe_allow_html=True)
            
            # Summary
            if article['summary']:
                # Truncate summary to 250 characters
                summary = article['summary'][:250]
                if len(article['summary']) > 250:
                    summary += "..."
                st.markdown(summary)
            
            # Metadata
            meta_parts = []
            if article['published']:
                meta_parts.append(f"📅 {article['published'][:10]}")
            if article['author']:
                meta_parts.append(f"✍️ {article['author']}")
            
            if meta_parts:
                st.markdown(f"<div class='article-meta'>{' • '.join(meta_parts)}</div>", unsafe_allow_html=True)
            
            st.divider()

# Footer
st.divider()
if st.session_state.last_refresh:
    last_refresh_time = st.session_state.last_refresh.strftime("%Y-%m-%d %H:%M:%S")
    st.markdown(f"<p style='text-align: center; color: #999; font-size: 0.85rem;'>"
                f"Last refreshed: {last_refresh_time}</p>", unsafe_allow_html=True)
else:
    st.markdown("<p style='text-align: center; color: #999; font-size: 0.85rem;'>"
                "Click 'Refresh Feeds' to get started</p>", unsafe_allow_html=True)

# RAG Chatbot Interface
if openai_api_key:
    st.divider()
    st.title("💬 Ask About Articles")
    
    if st.session_state.chatbot is None:
        st.info("Please refresh feeds to enable the chatbot.")
    else:
        # Display chat history
        if st.session_state.chat_history:
            with st.expander("📖 Chat History", expanded=False):
                for i, (question, response) in enumerate(st.session_state.chat_history):
                    st.markdown(f"**Q: {question}**")
                    st.markdown(f"A: {response['answer']}")
                    
                    if response['sources']:
                        with st.expander("📰 Sources", expanded=False):
                            for source in response['sources']:
                                st.markdown(f"- **{source['source']}**: [{source['title']}]({source['link']})")
                    st.divider()
        
        # Chat input
        col1, col2 = st.columns([0.9, 0.1])
        with col1:
            user_question = st.text_input(
                "Ask a question about the news:",
                placeholder="e.g., What are the latest developments in technology?",
                key="user_question"
            )
        with col2:
            ask_btn = st.button("Ask", use_container_width=True)
        
        # Process question
        if ask_btn and user_question:
            with st.spinner("Searching articles and generating response..."):
                try:
                    response = st.session_state.chatbot.query(user_question)
                    
                    # Add to chat history
                    st.session_state.chat_history.insert(0, (user_question, response))
                    
                    # Display response
                    st.subheader("Response:")
                    st.write(response['answer'])
                    
                    # Display sources
                    if response['sources']:
                        st.subheader("📚 Sources:")
                        for source in response['sources']:
                            col1, col2 = st.columns([0.7, 0.3])
                            with col1:
                                st.markdown(f"**{source['source']}**")
                                if source['link']:
                                    st.markdown(f"[Read Article]({source['link']})")
                            with col2:
                                if source['published']:
                                    st.caption(f"📅 {source['published']}")
                            st.divider()
                    
                    # Clear input
                    st.rerun()
                
                except Exception as e:
                    st.error(f"Error processing question: {str(e)}")
else:
    st.divider()
    st.info("🔑 Enter your OpenAI API key in the sidebar to enable the RAG-based chat feature.")
