"""
RAG-based Chatbot Module
Implements Retrieval Augmented Generation using LangChain, FAISS, and OpenAI
"""

import os
import logging
from typing import List, Dict, Any, Optional
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain.schema import Document
#from langchain.retrievers import VectorStoreRetriever
from langchain.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate
from langchain.chains import RetrievalQA
from langchain.callbacks.streaming_stdout import StreamingStdOutCallbackHandler

logger = logging.getLogger(__name__)


class NewsRAGChatbot:
    """
    RAG-based chatbot for conversational Q&A over news feeds
    """
    
    def __init__(self, openai_api_key: str, model: str = "gpt-3.5-turbo", temperature: float = 0.7):
        """
        Initialize the RAG chatbot
        
        Args:
            openai_api_key: OpenAI API key
            model: Model name to use (default: gpt-3.5-turbo)
            temperature: Temperature for generation (0-1)
        """
        self.openai_api_key = openai_api_key
        self.model = model
        self.temperature = temperature
        self.vector_store = None
        self.retriever = None
        self.qa_chain = None
        self.documents = []
        
        # Validate API key
        if not openai_api_key:
            raise ValueError("OpenAI API key is required")
        
        os.environ["OPENAI_API_KEY"] = openai_api_key
    
    def build_vector_store(self, articles: List[Dict[str, Any]]) -> bool:
        """
        Build FAISS vector store from articles
        
        Args:
            articles: List of article dictionaries
            
        Returns:
            True if successful, False otherwise
        """
        try:
            if not articles:
                logger.warning("No articles provided for vector store")
                return False
            
            # Convert articles to documents
            self.documents = self._articles_to_documents(articles)
            
            if not self.documents:
                logger.warning("No documents created from articles")
                return False
            
            logger.info(f"Creating embeddings for {len(self.documents)} documents...")
            
            # Create embeddings using HuggingFace
            embeddings = OpenAIEmbeddings(
                model="text-embedding-3-small",
                openai_api_key=self.openai_api_key
            )
            
            # Build FAISS vector store
            self.vector_store = FAISS.from_documents(
                documents=self.documents,
                embedding=embeddings
            )
            
            logger.info("Vector store created successfully")
            return True
            
        except Exception as e:
            logger.error(f"Error building vector store: {str(e)}")
            return False
    
    def _articles_to_documents(self, articles: List[Dict[str, Any]]) -> List[Document]:
        """
        Convert articles to LangChain Document objects
        
        Args:
            articles: List of article dictionaries
            
        Returns:
            List of Document objects
        """
        documents = []
        
        for article in articles:
            # Create document content from article fields
            content = f"{article.get('title', '')}. {article.get('summary', '')}"
            
            # Skip empty documents
            if not content.strip():
                continue
            
            # Create metadata
            metadata = {
                'source': article.get('source', 'Unknown'),
                'link': article.get('link', ''),
                'published': article.get('published', ''),
                'author': article.get('author', ''),
            }
            
            # Create Document
            doc = Document(page_content=content, metadata=metadata)
            documents.append(doc)
        
        return documents
    
    def initialize_retriever(self, k: int = 5) -> bool:
        """
        Initialize the vector store retriever
        
        Args:
            k: Number of documents to retrieve
            
        Returns:
            True if successful, False otherwise
        """
        try:
            if self.vector_store is None:
                logger.error("Vector store not initialized")
                return False
            
            self.retriever = self.vector_store.as_retriever(
                search_type="similarity",
                search_kwargs={"k": k}
            )
            
            logger.info(f"Retriever initialized with k={k}")
            return True
            
        except Exception as e:
            logger.error(f"Error initializing retriever: {str(e)}")
            return False
    
    def initialize_qa_chain(self) -> bool:
        """
        Initialize the QA chain
        
        Returns:
            True if successful, False otherwise
        """
        try:
            if self.retriever is None:
                logger.error("Retriever not initialized")
                return False
            
            # Create LLM
            llm = ChatOpenAI(
                model_name=self.model,
                temperature=self.temperature,
                openai_api_key=self.openai_api_key,
                streaming=False
            )
            
            # Create prompt template
            system_template = """You are an intelligent news assistant. Use the provided context from news articles to answer questions. 
If the information is not available in the context, say so clearly.
Provide factual, accurate information and cite the sources when possible.

Context from news articles:
{context}"""
            
            messages = [
                SystemMessagePromptTemplate.from_template(system_template),
                HumanMessagePromptTemplate.from_template("{question}")
            ]
            
            prompt = ChatPromptTemplate.from_messages(messages)
            
            # Create QA chain
            self.qa_chain = RetrievalQA.from_chain_type(
                llm=llm,
                chain_type="stuff",
                retriever=self.retriever,
                return_source_documents=True,
                chain_type_kwargs={"prompt": prompt}
            )
            
            logger.info("QA chain initialized successfully")
            return True
            
        except Exception as e:
            logger.error(f"Error initializing QA chain: {str(e)}")
            return False
    
    def query(self, question: str) -> Dict[str, Any]:
        """
        Query the RAG chatbot
        
        Args:
            question: User question
            
        Returns:
            Dictionary with answer and source documents
        """
        try:
            if self.qa_chain is None:
                return {
                    'answer': 'Chatbot not initialized. Please refresh feeds first.',
                    'sources': [],
                    'error': True
                }
            
            # Get response from QA chain
            result = self.qa_chain({
                "query": question
            })
            
            # Extract sources
            sources = []
            if 'source_documents' in result:
                for doc in result['source_documents']:
                    sources.append({
                        'title': doc.page_content[:100] + "..." if len(doc.page_content) > 100 else doc.page_content,
                        'source': doc.metadata.get('source', 'Unknown'),
                        'link': doc.metadata.get('link', ''),
                        'published': doc.metadata.get('published', ''),
                    })
            
            return {
                'answer': result['result'],
                'sources': sources,
                'error': False
            }
            
        except Exception as e:
            logger.error(f"Error querying chatbot: {str(e)}")
            return {
                'answer': f'Error processing query: {str(e)}',
                'sources': [],
                'error': True
            }
    
    def clear(self):
        """Clear the chatbot state"""
        self.vector_store = None
        self.retriever = None
        self.qa_chain = None
        self.documents = []
        logger.info("Chatbot cleared")


def create_chatbot(openai_api_key: str) -> Optional[NewsRAGChatbot]:
    """
    Factory function to create a chatbot instance
    
    Args:
        openai_api_key: OpenAI API key
        
    Returns:
        NewsRAGChatbot instance or None if creation fails
    """
    try:
        return NewsRAGChatbot(openai_api_key=openai_api_key)
    except Exception as e:
        logger.error(f"Failed to create chatbot: {str(e)}")
        return None
