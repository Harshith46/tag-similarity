import os
import pandas as pd
from dotenv import load_dotenv
from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings
from langchain.prompts import ChatPromptTemplate
from langchain.chains import LLMChain
import lancedb
import time
from typing import List, Dict, Any
import logging
import shutil
from sklearn.cluster import DBSCAN
import numpy as np

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

# Constants
COSINE_SIMILARITY_THRESHOLD = 0.9  # Threshold for considering tags as similar (80%)

# Initialize Azure OpenAI components
embeddings = AzureOpenAIEmbeddings(
    azure_deployment=os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT_NAME"),
    openai_api_version=os.getenv("AZURE_OPENAI_EMBEDDING_API_VERSION"),
    azure_endpoint=os.getenv("AZURE_OPENAI_EMBEDDING_ENDPOINT"),
    api_key=os.getenv("AZURE_OPENAI_EMBEDDING_API_KEY")
)

chat_llm = AzureChatOpenAI(
    deployment_name=os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT_NAME"),
    openai_api_version=os.getenv("AZURE_OPENAI_CHAT_API_VERSION"),
    azure_endpoint=os.getenv("AZURE_OPENAI_CHAT_ENDPOINT"),
    api_key=os.getenv("AZURE_OPENAI_CHAT_API_KEY")
)

# Initialize LanceDB
db = lancedb.connect("./lancedb")
TABLE_NAME = "tags_with_embeddings"

def clear_database() -> None:
    """
    Clear the LanceDB database by removing the directory.
    """
    try:
        if os.path.exists("./lancedb"):
            shutil.rmtree("./lancedb")
            logger.info("Database cleared successfully")
        else:
            logger.info("Database directory does not exist")
    except Exception as e:
        logger.error(f"Error clearing database: {str(e)}")
        raise

def inspect_table(limit: int = 5, show_vectors: bool = False, columns: List[str] = None) -> pd.DataFrame:
    """
    Inspect the contents of the LanceDB table.
    
    Args:
        limit: Number of rows to display
        show_vectors: Whether to show the vector column (default: False)
        columns: Specific columns to show (default: None, shows all columns)
        
    Returns:
        DataFrame with table contents
    """
    try:
        if TABLE_NAME not in db.table_names():
            logger.warning("Table does not exist yet. Please run create_vector_db() first.")
            return pd.DataFrame()
            
        table = db.open_table(TABLE_NAME)
        df = table.to_pandas()
        
        # Handle columns
        if columns:
            # Validate columns exist
            missing_cols = [col for col in columns if col not in df.columns]
            if missing_cols:
                logger.warning(f"Columns not found: {missing_cols}")
                columns = [col for col in columns if col in df.columns]
            df = df[columns]
        
        # Handle vectors
        if not show_vectors and 'vector' in df.columns:
            df = df.drop('vector', axis=1)
            
        return df.head(limit)
        
    except Exception as e:
        logger.error(f"Error inspecting table: {str(e)}")
        raise

def get_table_info() -> Dict[str, Any]:
    """
    Get information about the table.
    
    Returns:
        Dictionary with table information
    """
    try:
        if TABLE_NAME not in db.table_names():
            return {"error": "Table does not exist"}
            
        table = db.open_table(TABLE_NAME)
        df = table.to_pandas()
        
        return {
            "row_count": len(df),
            "columns": list(df.columns),
            "sample_data": df.head(1).to_dict('records')[0] if not df.empty else None
        }
        
    except Exception as e:
        logger.error(f"Error getting table info: {str(e)}")
        raise

def create_embeddings_with_retry(texts: List[str], max_retries: int = 3, retry_delay: int = 5) -> List[List[float]]:
    """
    Create embeddings with retry mechanism for failed attempts.
    
    Args:
        texts: List of texts to create embeddings for
        max_retries: Maximum number of retry attempts
        retry_delay: Delay between retries in seconds
        
    Returns:
        List of embedding vectors
    """
    for attempt in range(max_retries):
        try:
            return embeddings.embed_documents(texts)
        except Exception as e:
            if attempt == max_retries - 1:
                logger.error(f"Failed to create embeddings after {max_retries} attempts: {str(e)}")
                raise
            logger.warning(f"Attempt {attempt + 1} failed: {str(e)}. Retrying in {retry_delay} seconds...")
            time.sleep(retry_delay)
    return []

def create_vector_db() -> None:
    """
    Create or update the LanceDB table with tag data and embeddings.
    Processes tags in batches for efficiency.
    """
    try:
        # Read the CSV file
        df = pd.read_csv("Fortune All Tag list - Fortune All Tag list.csv")
        
        # Process embeddings in batches
        batch_size = 100
        total_rows = len(df)
        all_embeddings = []
        
        logger.info(f"Processing all {total_rows} tags in batches of {batch_size}...")
        
        # Process embeddings in batches
        for i in range(0, total_rows, batch_size):
            batch = df.iloc[i:i+batch_size]
            try:
                # Create embeddings for this batch
                batch_embeddings = create_embeddings_with_retry(batch['name'].tolist())
                all_embeddings.extend(batch_embeddings)
                
                # Log progress
                processed = min(i + batch_size, total_rows)
                logger.info(f"Processed {processed}/{total_rows} tags")
                
            except Exception as e:
                logger.error(f"Error processing batch {i//batch_size + 1}: {str(e)}")
                # Fill failed batch with zero vectors
                all_embeddings.extend([[0.0] * 1536] * len(batch))
        
        # Add embeddings to the dataframe
        df['vector'] = all_embeddings
        
        # Create or update the LanceDB table
        if TABLE_NAME in db.table_names():
            table = db.open_table(TABLE_NAME)
            table.add(df)
        else:
            table = db.create_table(
                TABLE_NAME,
                data=df,
                mode="overwrite"
            )
        
        logger.info(f"Successfully processed {total_rows} tags and stored in LanceDB")
        
    except Exception as e:
        logger.error(f"Error creating vector database: {str(e)}")
        raise

def query_vector_db(prompt: str, top_k: int = 10) -> List[Dict[str, Any]]:
    """
    Query the vector database for similar tags.
    
    Args:
        prompt: The query text
        top_k: Number of similar tags to return
        
    Returns:
        List of similar tags with their metadata
    """
    try:
        # Create embedding for the query
        query_embedding = embeddings.embed_query(prompt)
        
        # Query the vector database with a higher threshold to catch more variations
        table = db.open_table(TABLE_NAME)
        results = table.search(query_embedding).limit(top_k).to_pandas()
        
        # Convert results to list of dictionaries
        return results.to_dict('records')
        
    except Exception as e:
        logger.error(f"Error querying vector database: {str(e)}")
        raise

def find_similar_tags(tag: Dict[str, Any], all_tags: List[Dict[str, Any]], similarity_threshold: float = COSINE_SIMILARITY_THRESHOLD) -> List[Dict[str, Any]]:
    """
    Find tags with similar vector embeddings to the given tag.
    
    Args:
        tag: The tag to find similar tags for
        all_tags: List of all tags
        similarity_threshold: Minimum cosine similarity threshold (defaults to COSINE_SIMILARITY_THRESHOLD)
        
    Returns:
        List of similar tags with their similarity scores
    """
    try:
        # Get the vector for the input tag
        tag_vector = np.array(tag['vector'])
        tag_vector = tag_vector / np.linalg.norm(tag_vector)  # Normalize
        
        similar_tags = []
        
        # Calculate similarity with all other tags
        for other_tag in all_tags:
            if other_tag['tag_id'] == tag['tag_id']:
                continue
                
            other_vector = np.array(other_tag['vector'])
            other_vector = other_vector / np.linalg.norm(other_vector)  # Normalize
            
            # Calculate cosine similarity
            similarity = np.dot(tag_vector, other_vector)
            
            if similarity >= similarity_threshold:
                similar_tags.append({
                    **other_tag,
                    'similarity': float(similarity)  # Convert to Python float for JSON serialization
                })
        
        # Sort by similarity score (highest first)
        similar_tags.sort(key=lambda x: x['similarity'], reverse=True)
        
        return similar_tags
        
    except Exception as e:
        logger.error(f"Error finding similar tags: {str(e)}")
        raise

def get_all_similar_tags(similarity_threshold: float = COSINE_SIMILARITY_THRESHOLD, progress_callback=None) -> List[Dict[str, Any]]:
    """
    Get all tags with their similar tags, ensuring no tag appears more than once.
    
    Args:
        similarity_threshold: Minimum cosine similarity threshold (defaults to COSINE_SIMILARITY_THRESHOLD)
        progress_callback: Callback function to update progress
        
    Returns:
        List of tags with their similar tags
    """
    try:
        # Get all tags from the database
        table = db.open_table(TABLE_NAME)
        all_tags = table.to_pandas().to_dict('records')
        
        results = []
        processed_ids = set()
        
        # Sort tags by story count (descending) to prioritize tags with more stories
        all_tags.sort(key=lambda x: x.get('story_count', 0), reverse=True)
        
        total_tags = len(all_tags)
        
        for i, tag in enumerate(all_tags):
            if tag['tag_id'] in processed_ids:
                continue
                
            similar_tags = find_similar_tags(tag, all_tags, similarity_threshold)
            
            # Filter out any similar tags that have already been processed
            similar_tags = [t for t in similar_tags if t['tag_id'] not in processed_ids]
            
            if similar_tags:  # Only include tags that have similar matches
                results.append({
                    'main_tag': tag,
                    'similar_tags': similar_tags
                })
                # Mark both main tag and similar tags as processed
                processed_ids.add(tag['tag_id'])
                processed_ids.update(t['tag_id'] for t in similar_tags)
            
            # Update progress
            if progress_callback:
                progress = (i + 1) / total_tags * 100
                progress_callback(progress)
        
        return results
        
    except Exception as e:
        logger.error(f"Error getting all similar tags: {str(e)}")
        raise

def get_ai_response(prompt: str, similar_tags: List[Dict[str, Any]]) -> str:
    """
    Get AI response using the similar tags and original prompt.
    
    Args:
        prompt: Original user query
        similar_tags: List of similar tags from vector search
        
    Returns:
        AI-generated response
    """
    try:
        # Create prompt template
        template = """
        You are a helpful assistant that analyzes tags from a content management system.
        Your task is to find and analyze similar tag variations and patterns.

        Here are the most similar tags to the query:
        {similar_tags}

        Original query: {query}

        Please analyze these tags and:
        1. Group similar tag variations together (e.g., "Modi", "Narendra Modi", "Modiji" should be grouped)
        2. Identify any patterns in naming conventions
        3. Suggest any potential missing variations that might be relevant
        4. Explain why these tags are considered similar
        5. Provide recommendations for tag standardization if needed

        Format your response in a clear, structured way with sections for:
        - Similar Tag Groups
        - Analysis
        - Recommendations
        """
        
        # Format similar tags for the prompt
        formatted_tags = "\n".join([
            f"Tag: {tag['name']} (ID: {tag['tag_id']}, Stories: {tag.get('story_count', 'N/A')})"
            for tag in similar_tags
        ])
        
        # Create the prompt
        chat_prompt = ChatPromptTemplate.from_template(template)
        chain = LLMChain(llm=chat_llm, prompt=chat_prompt)
        
        # Get response
        response = chain.run(similar_tags=formatted_tags, query=prompt)
        return response
        
    except Exception as e:
        logger.error(f"Error getting AI response: {str(e)}")
        raise

def process_tag_query(prompt: str) -> str:
    """
    Main function to process a tag query.
    
    Args:
        prompt: The user's query about tags
        
    Returns:
        AI-generated response with analysis of similar tags
    """
    try:
        # Query vector database
        similar_tags = query_vector_db(prompt)
        
        # Get AI response
        response = get_ai_response(prompt, similar_tags)
        
        return response
        
    except Exception as e:
        logger.error(f"Error processing tag query: {str(e)}")
        raise

def reinitialize_db() -> None:
    """
    Reinitialize the LanceDB connection.
    """
    global db
    db = lancedb.connect("./lancedb")

if __name__ == "__main__":
    try:
        # Only clear database if it doesn't exist
        if not os.path.exists("./lancedb"):
            clear_database()
            # Reinitialize LanceDB connection
            reinitialize_db()
            # Create the vector database
            create_vector_db()
        else:
            # Just reinitialize the connection
            reinitialize_db()
        
        # Show table information
        print("\n=== Table Information ===")
        info = get_table_info()
        print(f"Total Tags: {info['row_count']}")
        print(f"Available Columns: {info['columns']}")
        
        # Get all similar tags
        similar_tag_groups = get_all_similar_tags()
        
        # Print similar tag groups
        print("\n=== Similar Tag Groups ===")
        for i, group in enumerate(similar_tag_groups, 1):
            print(f"\nGroup {i}:")
            print(f"Main Tag: {group['main_tag']['name']} (ID: {group['main_tag']['tag_id']})")
            print("Similar Tags:")
            for tag in group['similar_tags']:
                print(f"- {tag['name']} (ID: {tag['tag_id']}, Similarity: {tag['similarity']:.2f})")
        
    except Exception as e:
        logger.error(f"Error in main execution: {str(e)}") 