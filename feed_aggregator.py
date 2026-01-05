"""
Feed Aggregator Module
Handles fetching and parsing RSS feeds
"""

import feedparser
import logging
from datetime import datetime
from typing import List, Dict, Any
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

logger = logging.getLogger(__name__)


def create_session_with_retries():
    """Create a requests session with retry strategy"""
    session = requests.Session()
    retry_strategy = Retry(
        total=3,
        backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"]
    )
    adapter = HTTPAdapter(max_retries=retry_strategy)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session


def fetch_feed(feed_url: str, feed_name: str, timeout: int = 10) -> Dict[str, Any]:
    """
    Fetch a single RSS feed
    
    Args:
        feed_url: URL of the RSS feed
        feed_name: Name of the feed source
        timeout: Request timeout in seconds
        
    Returns:
        Dictionary containing parsed feed data
    """
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        
        session = create_session_with_retries()
        response = session.get(feed_url, timeout=timeout, headers=headers)
        response.raise_for_status()
        
        feed = feedparser.parse(response.content)
        
        if feed.bozo:
            logger.warning(f"Feed parsing warning for {feed_name}: {feed.bozo_exception}")
        
        articles = []
        for entry in feed.entries[:10]:  # Limit to 10 most recent articles
            article = {
                'title': entry.get('title', 'No title'),
                'link': entry.get('link', ''),
                'summary': entry.get('summary', ''),
                'published': entry.get('published', ''),
                'author': entry.get('author', ''),
                'source': feed_name,
            }
            articles.append(article)
        
        return {
            'status': 'success',
            'feed_name': feed_name,
            'feed_url': feed_url,
            'articles': articles,
            'articles_count': len(articles),
        }
    except requests.exceptions.Timeout:
        logger.error(f"Timeout while fetching {feed_name}")
        return {
            'status': 'error',
            'feed_name': feed_name,
            'feed_url': feed_url,
            'error': f'Timeout while fetching {feed_name}',
            'articles': [],
        }
    except requests.exceptions.RequestException as e:
        logger.error(f"Error fetching {feed_name}: {str(e)}")
        return {
            'status': 'error',
            'feed_name': feed_name,
            'feed_url': feed_url,
            'error': f'Error fetching {feed_name}: {str(e)}',
            'articles': [],
        }
    except Exception as e:
        logger.error(f"Unexpected error fetching {feed_name}: {str(e)}")
        return {
            'status': 'error',
            'feed_name': feed_name,
            'feed_url': feed_url,
            'error': f'Unexpected error: {str(e)}',
            'articles': [],
        }


def fetch_multiple_feeds(feeds: Dict[str, str], max_workers: int = 5) -> List[Dict[str, Any]]:
    """
    Fetch multiple RSS feeds concurrently
    
    Args:
        feeds: Dictionary of feed_name: feed_url pairs
        max_workers: Maximum number of concurrent threads
        
    Returns:
        List of feed data dictionaries
    """
    results = []
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_feed = {
            executor.submit(fetch_feed, url, name): name 
            for name, url in feeds.items()
        }
        
        for future in as_completed(future_to_feed):
            try:
                result = future.result()
                results.append(result)
            except Exception as e:
                feed_name = future_to_feed[future]
                logger.error(f"Exception in thread for {feed_name}: {str(e)}")
                results.append({
                    'status': 'error',
                    'feed_name': feed_name,
                    'error': str(e),
                    'articles': [],
                })
    
    return results


def aggregate_articles(feed_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Aggregate articles from multiple feeds into a single list
    
    Args:
        feed_results: List of feed data dictionaries
        
    Returns:
        Sorted list of all articles
    """
    all_articles = []
    
    for feed_result in feed_results:
        if feed_result['status'] == 'success':
            all_articles.extend(feed_result['articles'])
    
    # Sort by published date (most recent first)
    all_articles.sort(
        key=lambda x: parse_date(x['published']),
        reverse=True
    )
    
    return all_articles


def parse_date(date_string: str) -> datetime:
    """
    Parse date string to datetime object
    
    Args:
        date_string: Date string in various formats
        
    Returns:
        datetime object or current time if parsing fails
    """
    if not date_string:
        return datetime.min
    
    try:
        # Try parsing common formats
        for fmt in [
            '%a, %d %b %Y %H:%M:%S %z',
            '%Y-%m-%dT%H:%M:%SZ',
            '%Y-%m-%d %H:%M:%S',
        ]:
            try:
                return datetime.strptime(date_string[:19], fmt[:19])
            except ValueError:
                continue
        
        # Fallback to feedparser's parsing
        from email.utils import parsedate_to_datetime
        return parsedate_to_datetime(date_string)
    except Exception:
        return datetime.min
