"""
DATA COLLECTION - WEB SCRAPING
================================

WHY WEB SCRAPING?
-----------------
Web scraping extracts data from websites when no API is available. It's useful for:
- Collecting product prices for comparison
- Gathering news articles for sentiment analysis
- Building datasets for machine learning
- Monitoring competitor information

LIBRARIES USED:
---------------
1. requests: Makes HTTP requests to fetch web pages
2. BeautifulSoup: Parses HTML and extracts data
3. selenium: Automates browser for JavaScript-heavy sites
"""

import requests
from bs4 import BeautifulSoup
import pandas as pd
import time
from typing import List, Dict

# ============================================================================
# CONCEPT 1: Basic HTTP Request
# ============================================================================

def fetch_webpage(url: str) -> str:
    """
    Fetches HTML content from a URL.
    
    WHY?
    ----
    Before we can extract data, we need to download the webpage.
    requests.get() sends an HTTP GET request to the server.
    
    PARAMETERS:
    -----------
    url: The website address to fetch
    
    RETURNS:
    --------
    HTML content as a string
    
    COMMON STATUS CODES:
    -------------------
    200: Success
    404: Page not found
    403: Access forbidden
    500: Server error
    """
    try:
        # Send GET request with headers to mimic a real browser
        # WHY headers? Some websites block requests without proper headers
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        
        response = requests.get(url, headers=headers, timeout=10)
        
        # Check if request was successful
        response.raise_for_status()  # Raises exception for 4xx/5xx status codes
        
        return response.text
        
    except requests.exceptions.RequestException as e:
        print(f"Error fetching {url}: {e}")
        return None


# ============================================================================
# CONCEPT 2: Parsing HTML with BeautifulSoup
# ============================================================================

def parse_html(html_content: str) -> BeautifulSoup:
    """
    Parses HTML content into a BeautifulSoup object.
    
    WHY BeautifulSoup?
    ------------------
    Raw HTML is just text. BeautifulSoup creates a tree structure that lets us:
    - Navigate through HTML tags
    - Search for specific elements
    - Extract text and attributes easily
    
    PARSER OPTIONS:
    ---------------
    'html.parser': Built-in Python parser (slower but no dependencies)
    'lxml': Faster parser (requires lxml library)
    'html5lib': Most lenient parser (handles broken HTML)
    """
    return BeautifulSoup(html_content, 'html.parser')


# ============================================================================
# CONCEPT 3: Finding Elements
# ============================================================================

def extract_data_example(soup: BeautifulSoup) -> Dict:
    """
    Demonstrates different ways to find and extract data from HTML.
    
    COMMON METHODS:
    ---------------
    1. find(): Returns first matching element
    2. find_all(): Returns all matching elements
    3. select(): Uses CSS selectors (more powerful)
    4. select_one(): Returns first match using CSS selector
    
    CSS SELECTORS:
    --------------
    'div': All div tags
    '.classname': Elements with class="classname"
    '#id': Element with id="id"
    'div.classname': Div with specific class
    'div > p': Direct child p of div
    'div p': Any p inside div
    """
    data = {}
    
    # Example 1: Find by tag name
    title = soup.find('h1')
    if title:
        data['title'] = title.text.strip()  # .strip() removes whitespace
    
    # Example 2: Find by class
    articles = soup.find_all('div', class_='article')
    data['article_count'] = len(articles)
    
    # Example 3: Find by ID
    main_content = soup.find(id='main-content')
    
    # Example 4: CSS selectors (more flexible)
    links = soup.select('a[href]')  # All <a> tags with href attribute
    data['links'] = [link.get('href') for link in links]
    
    # Example 5: Extract attributes
    images = soup.find_all('img')
    data['image_urls'] = [img.get('src') for img in images if img.get('src')]
    
    return data


# ============================================================================
# CONCEPT 4: Real-World Example - Scraping Quotes
# ============================================================================

def scrape_quotes(url: str = "http://quotes.toscrape.com") -> pd.DataFrame:
    """
    Scrapes quotes from a demo website.
    
    WORKFLOW:
    ---------
    1. Fetch the webpage
    2. Parse HTML
    3. Find all quote elements
    4. Extract text, author, and tags
    5. Store in structured format (DataFrame)
    
    WHY DataFrame?
    --------------
    pandas DataFrame is perfect for structured data because:
    - Easy to manipulate and analyze
    - Can export to CSV, Excel, SQL
    - Integrates with ML libraries
    """
    html = fetch_webpage(url)
    if not html:
        return pd.DataFrame()
    
    soup = parse_html(html)
    
    # Lists to store extracted data
    quotes_list = []
    authors_list = []
    tags_list = []
    
    # Find all quote containers
    quotes = soup.find_all('div', class_='quote')
    
    for quote in quotes:
        # Extract quote text
        text = quote.find('span', class_='text')
        if text:
            quotes_list.append(text.text.strip())
        
        # Extract author
        author = quote.find('small', class_='author')
        if author:
            authors_list.append(author.text.strip())
        
        # Extract tags (multiple tags per quote)
        tags = quote.find_all('a', class_='tag')
        tag_text = ', '.join([tag.text for tag in tags])
        tags_list.append(tag_text)
    
    # Create DataFrame
    df = pd.DataFrame({
        'quote': quotes_list,
        'author': authors_list,
        'tags': tags_list
    })
    
    return df


# ============================================================================
# CONCEPT 5: Handling Pagination
# ============================================================================

def scrape_multiple_pages(base_url: str, max_pages: int = 3) -> pd.DataFrame:
    """
    Scrapes data from multiple pages.
    
    WHY PAGINATION?
    ---------------
    Most websites split data across multiple pages. We need to:
    - Navigate through pages
    - Collect data from each page
    - Combine into single dataset
    
    BEST PRACTICES:
    ---------------
    1. Add delays between requests (be respectful to servers)
    2. Handle errors gracefully
    3. Save progress periodically
    4. Check robots.txt for scraping rules
    """
    all_data = []
    
    for page_num in range(1, max_pages + 1):
        print(f"Scraping page {page_num}...")
        
        # Construct URL for current page
        url = f"{base_url}/page/{page_num}/"
        
        # Scrape current page
        df = scrape_quotes(url)
        
        if df.empty:
            print(f"No data found on page {page_num}")
            break
        
        all_data.append(df)
        
        # IMPORTANT: Add delay to avoid overwhelming the server
        # WHY? Being respectful prevents IP bans and server overload
        time.sleep(1)  # Wait 1 second between requests
    
    # Combine all DataFrames
    if all_data:
        combined_df = pd.concat(all_data, ignore_index=True)
        return combined_df
    
    return pd.DataFrame()


# ============================================================================
# CONCEPT 6: Error Handling and Robustness
# ============================================================================

def robust_scraping(url: str, retries: int = 3) -> pd.DataFrame:
    """
    Implements retry logic for failed requests.
    
    WHY RETRY LOGIC?
    ----------------
    Networks are unreliable. Requests can fail due to:
    - Temporary network issues
    - Server overload
    - Rate limiting
    
    EXPONENTIAL BACKOFF:
    -------------------
    Wait longer between each retry (1s, 2s, 4s, 8s...)
    This gives servers time to recover.
    """
    for attempt in range(retries):
        try:
            df = scrape_quotes(url)
            if not df.empty:
                return df
        except Exception as e:
            print(f"Attempt {attempt + 1} failed: {e}")
            if attempt < retries - 1:
                wait_time = 2 ** attempt  # Exponential backoff
                print(f"Waiting {wait_time} seconds before retry...")
                time.sleep(wait_time)
    
    print("All retry attempts failed")
    return pd.DataFrame()


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("WEB SCRAPING DEMONSTRATION")
    print("=" * 70)
    
    # Example 1: Scrape single page
    print("\n1. Scraping single page...")
    df = scrape_quotes()
    print(f"Scraped {len(df)} quotes")
    print(df.head())
    
    # Example 2: Scrape multiple pages
    print("\n2. Scraping multiple pages...")
    df_multi = scrape_multiple_pages("http://quotes.toscrape.com", max_pages=2)
    print(f"Total quotes scraped: {len(df_multi)}")
    
    # Example 3: Save to CSV
    print("\n3. Saving data...")
    df_multi.to_csv('../data/scraped_quotes.csv', index=False)
    print("Data saved to ../data/scraped_quotes.csv")
    
    # Example 4: Basic analysis
    print("\n4. Quick analysis...")
    print(f"Unique authors: {df_multi['author'].nunique()}")
    print(f"Most quoted author: {df_multi['author'].value_counts().head(1)}")


"""
KEY TAKEAWAYS:
==============

1. ALWAYS check robots.txt before scraping
2. Add delays between requests (respect the server)
3. Use proper headers to avoid being blocked
4. Handle errors gracefully with try-except
5. Save data incrementally for large scraping jobs
6. Consider using APIs when available (more reliable)

LEGAL & ETHICAL CONSIDERATIONS:
===============================
- Check website's Terms of Service
- Respect robots.txt
- Don't overload servers
- Don't scrape personal/private data
- Give attribution when required

WHEN TO USE SELENIUM INSTEAD:
==============================
Use Selenium when:
- Website uses JavaScript to load content
- Need to interact with page (click buttons, fill forms)
- Content loads dynamically (AJAX)
- Need to handle authentication

NEXT STEPS:
===========
- Learn about API integration (often better than scraping)
- Study Scrapy for large-scale scraping projects
- Understand async scraping for speed
- Learn about proxy rotation for large projects
"""
