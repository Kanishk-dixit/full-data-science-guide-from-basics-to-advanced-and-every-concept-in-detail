"""
DATA COLLECTION - API INTEGRATION
==================================

WHAT IS AN API?
---------------
API (Application Programming Interface) is a structured way to request data from services.
Think of it as a waiter in a restaurant - you order (request), they bring food (response).

WHY USE APIs INSTEAD OF WEB SCRAPING?
--------------------------------------
1. More reliable - structured data format (usually JSON)
2. Faster - optimized for data delivery
3. Legal - explicitly allowed by the service
4. Maintained - updates don't break your code
5. Rate limits - clear usage guidelines

COMMON API TYPES:
-----------------
1. REST API: Most common, uses HTTP methods (GET, POST, PUT, DELETE)
2. GraphQL: Query exactly what you need
3. SOAP: Older, XML-based (less common now)
"""

import requests
import pandas as pd
import json
from typing import Dict, List, Optional
import time
from datetime import datetime


# ============================================================================
# CONCEPT 1: Basic GET Request
# ============================================================================

def fetch_api_data(url: str, params: Optional[Dict] = None) -> Dict:
    """
    Makes a GET request to an API endpoint.
    
    HTTP METHODS:
    -------------
    GET: Retrieve data (most common for data collection)
    POST: Send data to create new resources
    PUT: Update existing resources
    DELETE: Remove resources
    
    PARAMETERS:
    -----------
    url: API endpoint URL
    params: Query parameters (filters, pagination, etc.)
    
    EXAMPLE:
    --------
    url = "https://api.example.com/users"
    params = {"age": 25, "city": "NYC"}
    # Results in: https://api.example.com/users?age=25&city=NYC
    """
    try:
        response = requests.get(url, params=params, timeout=10)
        
        # Check status code
        response.raise_for_status()
        
        # Parse JSON response
        # WHY JSON? It's the standard format for APIs - easy to parse and use
        return response.json()
        
    except requests.exceptions.HTTPError as e:
        print(f"HTTP Error: {e}")
        print(f"Status Code: {response.status_code}")
        return {}
    except requests.exceptions.RequestException as e:
        print(f"Request Error: {e}")
        return {}


# ============================================================================
# CONCEPT 2: Authentication
# ============================================================================

def fetch_with_api_key(url: str, api_key: str, params: Optional[Dict] = None) -> Dict:
    """
    Makes authenticated API request using API key.
    
    WHY AUTHENTICATION?
    -------------------
    APIs need to:
    - Track usage per user
    - Enforce rate limits
    - Restrict access to paid features
    - Prevent abuse
    
    AUTHENTICATION METHODS:
    -----------------------
    1. API Key in header (most common)
    2. API Key in URL parameter (less secure)
    3. OAuth 2.0 (for user-specific data)
    4. Basic Auth (username/password)
    5. Bearer Token (JWT)
    """
    headers = {
        'Authorization': f'Bearer {api_key}',
        # Some APIs use different formats:
        # 'X-API-Key': api_key
        # 'api-key': api_key
    }
    
    try:
        response = requests.get(url, headers=headers, params=params, timeout=10)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        print(f"Error: {e}")
        return {}


# ============================================================================
# CONCEPT 3: Handling Pagination
# ============================================================================

def fetch_paginated_data(base_url: str, max_pages: int = 5) -> List[Dict]:
    """
    Fetches data from paginated API endpoints.
    
    WHY PAGINATION?
    ---------------
    APIs limit response size to:
    - Reduce server load
    - Improve response time
    - Prevent timeouts
    
    PAGINATION TYPES:
    -----------------
    1. Offset-based: ?page=1&limit=100
    2. Cursor-based: ?cursor=abc123 (better for real-time data)
    3. Page number: ?page=2
    
    EXAMPLE:
    --------
    Page 1: items 1-100
    Page 2: items 101-200
    Continue until no more data
    """
    all_data = []
    page = 1
    
    while page <= max_pages:
        print(f"Fetching page {page}...")
        
        params = {
            'page': page,
            'per_page': 100  # Items per page
        }
        
        data = fetch_api_data(base_url, params)
        
        # Check if we got data
        if not data or len(data) == 0:
            print("No more data available")
            break
        
        all_data.extend(data)
        page += 1
        
        # Rate limiting - be respectful!
        time.sleep(0.5)  # Wait 500ms between requests
    
    return all_data


# ============================================================================
# CONCEPT 4: Rate Limiting
# ============================================================================

class RateLimiter:
    """
    Implements rate limiting to avoid API throttling.
    
    WHY RATE LIMITING?
    ------------------
    APIs have limits like:
    - 100 requests per minute
    - 1000 requests per hour
    - 10,000 requests per day
    
    Exceeding limits results in:
    - 429 "Too Many Requests" error
    - Temporary ban
    - Account suspension
    
    SOLUTION:
    ---------
    Track requests and add delays to stay within limits.
    """
    
    def __init__(self, max_requests: int, time_window: int):
        """
        Initialize rate limiter.
        
        PARAMETERS:
        -----------
        max_requests: Maximum number of requests allowed
        time_window: Time window in seconds
        
        EXAMPLE:
        --------
        RateLimiter(100, 60) = 100 requests per 60 seconds
        """
        self.max_requests = max_requests
        self.time_window = time_window
        self.requests = []
    
    def wait_if_needed(self):
        """
        Waits if rate limit would be exceeded.
        
        ALGORITHM:
        ----------
        1. Remove old requests outside time window
        2. Check if we're at the limit
        3. If yes, wait until oldest request expires
        4. Record new request timestamp
        """
        now = time.time()
        
        # Remove requests outside time window
        self.requests = [req_time for req_time in self.requests 
                        if now - req_time < self.time_window]
        
        # Check if at limit
        if len(self.requests) >= self.max_requests:
            # Calculate wait time
            oldest_request = self.requests[0]
            wait_time = self.time_window - (now - oldest_request)
            
            if wait_time > 0:
                print(f"Rate limit reached. Waiting {wait_time:.2f} seconds...")
                time.sleep(wait_time)
                self.requests = []
        
        # Record this request
        self.requests.append(time.time())


# ============================================================================
# CONCEPT 5: Real-World Example - GitHub API
# ============================================================================

def fetch_github_repos(username: str, api_key: Optional[str] = None) -> pd.DataFrame:
    """
    Fetches public repositories for a GitHub user.
    
    GITHUB API:
    -----------
    - Free tier: 60 requests/hour (unauthenticated)
    - Authenticated: 5000 requests/hour
    - Returns JSON data about repos
    
    USEFUL FOR:
    -----------
    - Analyzing developer activity
    - Finding popular projects
    - Tracking repository trends
    """
    url = f"https://api.github.com/users/{username}/repos"
    
    headers = {}
    if api_key:
        headers['Authorization'] = f'token {api_key}'
    
    try:
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        repos = response.json()
        
        # Extract relevant fields
        repo_data = []
        for repo in repos:
            repo_data.append({
                'name': repo['name'],
                'description': repo['description'],
                'stars': repo['stargazers_count'],
                'forks': repo['forks_count'],
                'language': repo['language'],
                'created_at': repo['created_at'],
                'updated_at': repo['updated_at'],
                'url': repo['html_url']
            })
        
        df = pd.DataFrame(repo_data)
        return df
        
    except Exception as e:
        print(f"Error fetching GitHub data: {e}")
        return pd.DataFrame()


# ============================================================================
# CONCEPT 6: POST Requests (Sending Data)
# ============================================================================

def post_data_example(url: str, data: Dict) -> Dict:
    """
    Sends data to an API using POST request.
    
    WHEN TO USE POST:
    -----------------
    - Creating new resources
    - Submitting forms
    - Uploading files
    - Complex queries (when GET URL would be too long)
    
    DATA FORMATS:
    -------------
    1. JSON: Most common for APIs
    2. Form data: For traditional web forms
    3. Multipart: For file uploads
    """
    headers = {
        'Content-Type': 'application/json'
    }
    
    try:
        # Send JSON data
        response = requests.post(
            url,
            json=data,  # Automatically converts dict to JSON
            headers=headers,
            timeout=10
        )
        
        response.raise_for_status()
        return response.json()
        
    except Exception as e:
        print(f"POST request failed: {e}")
        return {}


# ============================================================================
# CONCEPT 7: Error Handling and Retry Logic
# ============================================================================

def fetch_with_retry(url: str, max_retries: int = 3) -> Dict:
    """
    Implements exponential backoff retry strategy.
    
    COMMON API ERRORS:
    ------------------
    400: Bad Request (check your parameters)
    401: Unauthorized (check API key)
    403: Forbidden (insufficient permissions)
    404: Not Found (wrong endpoint)
    429: Too Many Requests (rate limited)
    500: Server Error (try again later)
    503: Service Unavailable (server down)
    
    RETRY STRATEGY:
    ---------------
    - Retry on: 429, 500, 503 (temporary issues)
    - Don't retry on: 400, 401, 403, 404 (won't fix itself)
    - Use exponential backoff: 1s, 2s, 4s, 8s...
    """
    retryable_codes = [429, 500, 502, 503, 504]
    
    for attempt in range(max_retries):
        try:
            response = requests.get(url, timeout=10)
            
            # Success!
            if response.status_code == 200:
                return response.json()
            
            # Should we retry?
            if response.status_code in retryable_codes:
                wait_time = 2 ** attempt  # Exponential backoff
                print(f"Error {response.status_code}. Retrying in {wait_time}s...")
                time.sleep(wait_time)
                continue
            else:
                # Don't retry - permanent error
                print(f"Permanent error {response.status_code}: {response.text}")
                return {}
                
        except requests.exceptions.Timeout:
            print(f"Timeout on attempt {attempt + 1}")
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
                continue
        except Exception as e:
            print(f"Error: {e}")
            return {}
    
    print("All retry attempts failed")
    return {}


# ============================================================================
# CONCEPT 8: Caching API Responses
# ============================================================================

class APICache:
    """
    Caches API responses to reduce requests and improve speed.
    
    WHY CACHING?
    ------------
    - Reduces API calls (saves money/quota)
    - Faster response times
    - Works offline with cached data
    - Reduces server load
    
    WHEN TO CACHE:
    --------------
    - Data that doesn't change often
    - Expensive API calls
    - Development/testing
    
    WHEN NOT TO CACHE:
    ------------------
    - Real-time data (stock prices, weather)
    - User-specific data
    - Frequently changing data
    """
    
    def __init__(self, cache_duration: int = 3600):
        """
        Initialize cache.
        
        PARAMETERS:
        -----------
        cache_duration: How long to keep cached data (seconds)
                       3600 = 1 hour
        """
        self.cache = {}
        self.cache_duration = cache_duration
    
    def get(self, key: str) -> Optional[Dict]:
        """Retrieve from cache if not expired."""
        if key in self.cache:
            data, timestamp = self.cache[key]
            
            # Check if expired
            if time.time() - timestamp < self.cache_duration:
                print(f"Cache hit for {key}")
                return data
            else:
                print(f"Cache expired for {key}")
                del self.cache[key]
        
        return None
    
    def set(self, key: str, data: Dict):
        """Store in cache with timestamp."""
        self.cache[key] = (data, time.time())
        print(f"Cached {key}")


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("API INTEGRATION DEMONSTRATION")
    print("=" * 70)
    
    # Example 1: Fetch GitHub repos
    print("\n1. Fetching GitHub repositories...")
    df = fetch_github_repos("torvalds")  # Linux creator
    if not df.empty:
        print(f"Found {len(df)} repositories")
        print(df[['name', 'stars', 'language']].head())
        
        # Save to CSV
        df.to_csv('../data/github_repos.csv', index=False)
        print("Saved to ../data/github_repos.csv")
    
    # Example 2: Rate limiter demo
    print("\n2. Rate limiter demonstration...")
    limiter = RateLimiter(max_requests=5, time_window=10)
    
    for i in range(7):
        limiter.wait_if_needed()
        print(f"Request {i + 1} sent")
    
    # Example 3: Caching demo
    print("\n3. Caching demonstration...")
    cache = APICache(cache_duration=60)
    
    # First call - fetches from API
    data1 = cache.get("test_key")
    if data1 is None:
        print("Cache miss - fetching from API...")
        data1 = {"result": "fresh data"}
        cache.set("test_key", data1)
    
    # Second call - uses cache
    data2 = cache.get("test_key")


"""
KEY TAKEAWAYS:
==============

1. APIs are better than web scraping when available
2. Always handle authentication properly
3. Respect rate limits (use delays and tracking)
4. Implement retry logic for temporary failures
5. Cache responses when appropriate
6. Handle errors gracefully
7. Read API documentation carefully

BEST PRACTICES:
===============

1. AUTHENTICATION:
   - Store API keys in environment variables (never in code!)
   - Use .env files with python-dotenv
   - Rotate keys periodically

2. RATE LIMITING:
   - Check API documentation for limits
   - Implement exponential backoff
   - Monitor your usage

3. ERROR HANDLING:
   - Log errors for debugging
   - Provide meaningful error messages
   - Fail gracefully

4. DATA VALIDATION:
   - Check response structure
   - Handle missing fields
   - Validate data types

POPULAR APIs FOR DATA SCIENCE:
===============================

1. Twitter API: Social media analysis
2. Reddit API: Community data
3. OpenWeatherMap: Weather data
4. Alpha Vantage: Stock market data
5. News API: News articles
6. Google Maps API: Location data
7. Spotify API: Music data
8. GitHub API: Developer data

NEXT STEPS:
===========
- Learn OAuth 2.0 for user authentication
- Study GraphQL for flexible queries
- Explore async requests for parallel API calls
- Build API wrappers for commonly used services
"""
