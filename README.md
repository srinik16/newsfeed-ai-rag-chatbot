# News Aggregator - Streamlit Application

A Python-based web application built with Streamlit that aggregates news from multiple RSS feed sources with RAG-based conversational Q&A capabilities.

## Features

- **Multiple Feed Sources**: Pre-configured feeds from major news outlets (BBC, CNN, Reuters, The Guardian, etc.)
- **Custom Feeds**: Add your own RSS feed URLs
- **Concurrent Feed Fetching**: Efficiently fetch multiple feeds in parallel
- **Smart Sorting**: Sort articles by date, source, or title
- **Error Handling**: Graceful error handling with retry logic
- **Responsive Design**: Clean, modern UI with custom styling
- **Article Filtering**: Display up to 100 articles with customizable limit
- **Feed Status**: Real-time feedback on feed fetch status
- **🆕 RAG-based Chat**: Conversational Q&A over news feeds powered by OpenAI, LangChain, and FAISS
  - Uses HuggingFace embeddings for semantic understanding
  - FAISS vector store for efficient similarity search
  - LangChain RetrievalQA for intelligent context-aware responses
  - Chat history tracking

## Installation

1. Clone or navigate to the project directory:

```bash
cd newsfeed-ai-rag-chatbot
```

2. Create a virtual environment (optional but recommended):

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

## Configuration

### OpenAI API Key

To use the RAG-based chat feature, you need an OpenAI API key:

1. Get your API key from [OpenAI](https://platform.openai.com/api-keys)
2. Enter it in the sidebar under "OpenAI Configuration" when running the app
3. The chatbot will automatically initialize after feeds are refreshed

## Usage

Run the Streamlit application:

```bash
streamlit run app.py
```

The application will open in your default web browser at `http://localhost:8501`

### Using the App

1. **Select Feeds**: Choose between "Default Sources" or add "Custom URLs" in the sidebar
2. **Configure Display**: Set sorting preference and max articles to display
3. **Refresh Feeds**: Click "Refresh Feeds" to fetch the latest articles
4. **Enter API Key** (optional): Paste your OpenAI API key to enable RAG chat
5. **Ask Questions**: Use the chat interface to ask questions about the aggregated news

### RAG Chat Examples

- "What are the latest developments in technology?"
- "Summarize today's business news"
- "What did the Guardian report recently?"
- "Find articles about artificial intelligence"

## Project Structure

```
newsfeed-ai-rag-chatbot/
├── app.py                    # Main Streamlit application
├── feed_aggregator.py        # RSS feed fetching and parsing logic
├── rss_feeds.py             # Feed configuration and sources
├── rag_chatbot.py           # RAG-based chatbot using LangChain & FAISS
├── requirements.txt          # Python dependencies
└── README.md                # This file
```

## Configuration

### Default RSS Feeds

The application comes with pre-configured feeds in `rss_feeds.py`:

- BBC News
- CNN
- Reuters
- The Guardian
- NPR
- TechCrunch
- Hacker News
- Python.org

### Category Feeds

Organized feeds by category:

- **Technology**: TechCrunch, Hacker News, The Verge
- **Science**: Nature, Science Daily
- **Business**: Reuters, Financial Times
- **Sports**: ESPN, BBC Sports

### Adding Custom Feeds

Use the "Custom URLs" option in the sidebar to add your own RSS feed URLs. The app supports:

- Any standard RSS 2.0 feed
- Atom feeds
- Most podcast feeds

## Features in Detail

### Feed Selection

- **Default Sources**: Pre-selected major news outlets
- **Categories**: Filter by topic (Technology, Science, Business, Sports)
- **Custom URLs**: Add up to 10 custom feed URLs

### Display Options

- **Sort By**: Recent First, Source, or Title
- **Max Articles**: Adjust the number of articles displayed (5-100)
- **Refresh Feeds**: Manually refresh all feeds
- **Clear Cache**: Clear cached articles

### Article Information

Each article displays:

- Source badge (color-coded)
- Title (clickable link to original article)
- Summary (truncated to 250 characters)
- Publication date
- Author (if available)

## Technical Details

### Feed Fetching

- **Concurrent fetching**: Uses ThreadPoolExecutor for parallel feed fetching
- **Timeout handling**: 10-second timeout per feed with retry logic
- **Error resilience**: Gracefully handles network errors and malformed feeds

### RAG Chat System

- **Embeddings**: OpenAI embeddings (text-embedding-3-small) for semantic text representation
- **Vector Store**: FAISS (Facebook AI Similarity Search) for efficient similarity search
- **Retriever**: LangChain VectorStoreRetriever with similarity search (k=5 documents)
- **LLM**: OpenAI GPT-3.5-turbo for intelligent response generation
- **Chain**: RetrievalQA chain that combines retrieval and generation
- **Context**: System message guides the model to use article context and cite sources
- **Chat History**: Maintains conversation history in session state

### Article Aggregation

- **Sorting**: Articles sorted by publication date by default
- **Deduplication**: Feed-specific articles to avoid duplicates
- **Parsing**: Robust parsing of various date formats

### Performance

- **Response timeout**: 10 seconds per feed
- **Retry strategy**: Exponential backoff for failed requests
- **Caching**: Session state caching to avoid unnecessary fetches
- **Max articles per feed**: 10 most recent articles per source
- **Vector search**: Fast similarity search on aggregated documents

## Requirements

- Python 3.8+
- streamlit==1.28.1
- feedparser==6.0.10
- python-dateutil==2.8.2
- requests==2.31.0
- Pillow==10.1.0
- langchain==0.1.0
- langchain-openai==0.0.2
- langchain-community==0.0.13
- faiss-cpu==1.7.4
- huggingface-hub==0.19.4
- sentence-transformers==2.2.2
- openai==1.3.9

## Troubleshooting

### Feeds not loading

- Check your internet connection
- Verify RSS feed URLs are valid
- Some feeds may require specific headers (already included)

### Slow performance

- Reduce the number of feeds
- Reduce max articles limit
- Check your internet connection speed

### Feed parsing errors

- Some feeds may have formatting issues
- The app includes error handling for these cases
- Check the error details in the "Errors" expander

### RAG Chat Issues

**"Chatbot not initialized" message**

- Make sure to enter your OpenAI API key in the sidebar
- Click "Refresh Feeds" to populate articles and initialize the chatbot
- Check that you have articles loaded

**"Error initializing chatbot"**

- Verify your OpenAI API key is correct
- Check your internet connection
- Ensure you have sufficient OpenAI API credits

**"Error processing question"**

- Check your internet connection to OpenAI
- The question may be too complex; try simpler queries
- Ensure enough articles are loaded (at least 3-5)

## Future Enhancements

Potential improvements for the application:

- Feed scheduling/auto-refresh
- Article search and filtering
- Save favorite articles
- Export articles as PDF/CSV
- Dark mode theme
- Article read status tracking
- User preferences storage
- Sentiment analysis on articles
- Multi-language support

## License

This project is open source and available for educational and personal use.

## Support

For issues or questions, please check the Streamlit documentation at https://docs.streamlit.io/
