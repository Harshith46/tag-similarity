import os
import re
import time
from typing import List, Dict, Any

import lancedb
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from langchain.chains import LLMChain
from langchain.prompts import ChatPromptTemplate
from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings

import logging
import shutil

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

# Constants
COSINE_SIMILARITY_THRESHOLD = 0.8  # Default similarity threshold (80%)
ABBREVIATION_THRESHOLD_MULTIPLIER = 0.625  # Abbreviation threshold = user_threshold * 0.625 (e.g., 0.8 -> 0.5)
NEIGHBOR_K = 50  # Number of nearest neighbors to inspect per tag (increased for better abbreviation matching)


_NAME_NORMALIZE_RE = re.compile(r"[\\s._\\-]+")
_PARENS_RE = re.compile(r"\\(([^)]*)\\)")


def normalize_tag_name(name: str) -> str:
    """
    Normalize a tag name for string-based similarity:
    - lowercase
    - remove spaces, dots, underscores, hyphens
    """
    if not isinstance(name, str):
        return ""
    return _NAME_NORMALIZE_RE.sub("", name.strip().lower())


def extract_paren_content(name: str) -> str:
    """Return the first parentheses content, normalized, or empty string."""
    if not isinstance(name, str):
        return ""
    m = _PARENS_RE.search(name)
    if not m:
        return ""
    return normalize_tag_name(m.group(1))


def strip_parens(name: str) -> str:
    """Remove all parentheses content from a name."""
    if not isinstance(name, str):
        return ""
    return _PARENS_RE.sub("", name).strip()


def compute_acronym(text: str) -> str:
    """
    Compute a simple acronym from a phrase:
    - take first letter of each alphabetic token
    - lowercase, normalized
    """
    if not isinstance(text, str):
        return ""
    tokens = re.findall(r"[A-Za-z]+", text)
    if not tokens:
        return ""
    acronym = "".join(t[0] for t in tokens)
    return normalize_tag_name(acronym)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))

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

def get_all_similar_tags(publisher: str, similarity_threshold: float = COSINE_SIMILARITY_THRESHOLD, progress_callback=None) -> List[Dict[str, Any]]:
    """
    Get all tags with their similar tags for a specific publisher.
    
    Args:
        publisher: Name of the publisher
        similarity_threshold: Minimum cosine similarity threshold
        progress_callback: Callback function to update progress
        
    Returns:
        List of tags with their similar tags
    """
    try:
        # Get publisher-specific table
        table_name = f"{publisher}_tags"
        if table_name not in db.table_names():
            raise ValueError(f"No data found for publisher: {publisher}")

        table = db.open_table(table_name)
        df = table.to_pandas()
        if df.empty:
            return []

        # Ensure we have a dense index for graph operations
        df = df.reset_index(drop=True)

        # Ensure required columns exist
        if "vector" not in df.columns:
            raise ValueError(f"Publisher table {table_name} does not contain 'vector' column")

        # Normalize names and derive helper fields for string-based matching
        df["norm_name"] = df["name"].apply(normalize_tag_name)
        df["base_name"] = df["name"].apply(strip_parens)
        df["base_norm"] = df["base_name"].apply(normalize_tag_name)
        df["paren_norm"] = df["name"].apply(extract_paren_content)
        df["acronym"] = df["base_name"].apply(compute_acronym)

        total_tags = len(df)
        logger.info(f"Finding similar tags for publisher '{publisher}' ({total_tags} tags)")

        # Map tag_id -> row index for quick lookup
        id_to_idx: Dict[Any, int] = {row["tag_id"]: idx for idx, row in df.iterrows()}

        # Adjacency list of similar tags (by row index)
        neighbors: List[set] = [set() for _ in range(total_tags)]

        # Phase 1: build neighbor graph using ANN search + cosine + name/abbreviation heuristic
        for idx, row in df.iterrows():
            vec = np.asarray(row["vector"], dtype=float)
            if vec.size == 0:
                continue

            try:
                search_res = (
                    table.search(vec)
                    .limit(NEIGHBOR_K + 1)  # include self, we'll drop it
                    .to_pandas()
                )
            except Exception as e:
                logger.error(f"Error during neighbor search for tag_id={row.get('tag_id')}: {e}")
                continue

            main_norm = row["norm_name"]
            main_paren = row["paren_norm"]
            main_acronym = row["acronym"]

            for _, nb in search_res.iterrows():
                nb_id = nb.get("tag_id")
                if nb_id is None:
                    continue
                nb_idx = id_to_idx.get(nb_id)
                if nb_idx is None or nb_idx == idx:
                    continue

                nb_name = nb.get("name", "")
                nb_norm = normalize_tag_name(nb_name)
                nb_paren = extract_paren_content(nb_name)
                nb_base = strip_parens(nb_name)
                nb_acronym = compute_acronym(nb_base)

                # String-based heuristic:
                # 1) exact normalized name match
                # 2) acronym ↔ long-form relationship via parentheses or base name
                # 3) both tags have the same non-empty abbreviation in parentheses
                string_match = False
                is_abbreviation_match = False

                # Exact normalized name match
                if nb_norm == main_norm:
                    string_match = True
                # Expansion contains acronym in parentheses or as acronym
                elif main_norm and (main_norm == nb_paren or main_norm == nb_acronym):
                    string_match = True
                    is_abbreviation_match = True
                # Reverse: neighbor is short form, main is long form
                elif nb_norm and (nb_norm == main_paren or nb_norm == main_acronym):
                    string_match = True
                    is_abbreviation_match = True
                # Both have the same abbreviation in parentheses (e.g., both end with "(SEBI)")
                elif main_paren and nb_paren and main_paren == nb_paren:
                    string_match = True
                    is_abbreviation_match = True

                if not string_match:
                    continue

                nb_vec = np.asarray(nb.get("vector", []), dtype=float)
                if nb_vec.size == 0:
                    continue

                sim = cosine_similarity(vec, nb_vec)
                # Use lower threshold for abbreviation matches (proportional to user's threshold)
                threshold_to_use = (similarity_threshold * ABBREVIATION_THRESHOLD_MULTIPLIER) if is_abbreviation_match else similarity_threshold
                if sim < threshold_to_use:
                    continue

                neighbors[idx].add(nb_idx)
                neighbors[nb_idx].add(idx)

            # Progress for graph building (0–50%)
            if progress_callback:
                progress = min(((idx + 1) / total_tags) * 50.0, 50.0)
                progress_callback(progress, "Building similarity graph")

        # Phase 2: find connected components so every tag is in exactly one group
        visited = [False] * total_tags
        groups: List[List[int]] = []

        for i in range(total_tags):
            if visited[i]:
                continue
            stack = [i]
            visited[i] = True
            component = []

            while stack:
                cur = stack.pop()
                component.append(cur)
                for nb in neighbors[cur]:
                    if not visited[nb]:
                        visited[nb] = True
                        stack.append(nb)

            groups.append(component)

        # Phase 3: build result objects
        results: List[Dict[str, Any]] = []
        num_groups = len(groups)

        for gi, comp in enumerate(groups):
            comp_df = df.iloc[comp]
            # Choose main tag as one with highest story_count (default 0)
            comp_df = comp_df.copy()
            comp_df["story_count_filled"] = comp_df.get("story_count", 0).fillna(0).astype(int)
            main_row = comp_df.sort_values("story_count_filled", ascending=False).iloc[0]
            main_idx = int(main_row.name)

            similar_tags: List[Dict[str, Any]] = []
            main_vec = np.asarray(main_row["vector"], dtype=float)

            for idx in comp:
                if idx == main_idx:
                    continue
                row = df.iloc[idx]
                nb_vec = np.asarray(row["vector"], dtype=float)
                sim = cosine_similarity(main_vec, nb_vec)
                tag_dict = row.to_dict()
                tag_dict["similarity"] = float(sim)
                similar_tags.append(tag_dict)

            group_obj = {
                "main_tag": main_row.to_dict(),
                "similar_tags": similar_tags,
            }
            results.append(group_obj)

            # Progress for grouping (50–100%)
            if progress_callback:
                progress = 50.0 + ((gi + 1) / num_groups) * 50.0
                progress_callback(min(progress, 100.0), "Grouping similar tags", gi + 1, num_groups)

        logger.info(f"Built {len(results)} groups for publisher '{publisher}'")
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

def create_vector_db_from_csv(csv_path: str, publisher_name: str, progress_callback=None) -> None:
    """
    Create or update the LanceDB table with tag data and embeddings for a specific publisher.
    
    Args:
        csv_path: Path to the CSV file
        publisher_name: Name of the publisher
        progress_callback: Callback function to update progress
    """
    try:
        # Read the CSV file
        df = pd.read_csv(csv_path)
        
        # Process embeddings in batches
        batch_size = 100
        total_rows = len(df)
        all_embeddings = []
        
        logger.info(f"Processing all {total_rows} tags in batches of {batch_size}...")
        
        # Process embeddings in batches
        total_batches = (total_rows + batch_size - 1) // batch_size  # Calculate total batches
        for batch_num, i in enumerate(range(0, total_rows, batch_size), 1):
            batch = df.iloc[i:i+batch_size]
            try:
                # Create embeddings for this batch
                batch_embeddings = create_embeddings_with_retry(batch['name'].tolist())
                all_embeddings.extend(batch_embeddings)
                
                # Log progress - calculate based on actual embeddings created
                embeddings_created = len(all_embeddings)
                progress = min((embeddings_created / total_rows) * 100, 100.0)
                if progress_callback:
                    progress_callback(progress, f"Processing batch {batch_num} of {total_batches}")
                
                logger.info(f"Processed batch {batch_num}/{total_batches} ({embeddings_created}/{total_rows} tags)")
                
            except Exception as e:
                logger.error(f"Error processing batch {batch_num}: {str(e)}")
                # Fill failed batch with zero vectors
                all_embeddings.extend([[0.0] * 1536] * len(batch))
                # Update progress even for failed batches
                embeddings_created = len(all_embeddings)
                progress = min((embeddings_created / total_rows) * 100, 100.0)
                if progress_callback:
                    progress_callback(progress, f"Processing batch {batch_num} of {total_batches} (failed, using zero vectors)")
        
        # Add embeddings to the dataframe
        df['vector'] = all_embeddings
        
        # Update progress to 100% before storing
        if progress_callback:
            progress_callback(100.0, "Storing embeddings in database")
        
        # Create publisher-specific table name
        table_name = f"{publisher_name}_tags"
        
        # Create or update the LanceDB table
        if table_name in db.table_names():
            table = db.open_table(table_name)
            table.add(df)
        else:
            table = db.create_table(
                table_name,
                data=df,
                mode="overwrite"
            )
        
        logger.info(f"Successfully processed {total_rows} tags and stored in LanceDB for publisher {publisher_name}")
        
    except Exception as e:
        logger.error(f"Error creating vector database: {str(e)}")
        raise

def analyze_tag_groups(groups: List[Dict[str, Any]], progress_callback=None) -> List[Dict[str, Any]]:
    """
    Analyze tag groups to identify mergeable tags based on name variations.
    
    Args:
        groups: List of tag groups from get_all_similar_tags
        progress_callback: Callback function to update progress
        
    Returns:
        List of dictionaries containing main tag and mergeable tags
    """
    try:
        mergeable_groups = []
        total_groups = len(groups)
        
        if progress_callback:
            progress_callback(0, "Starting group analysis", 0, total_groups)
        
        for i, group in enumerate(groups):
            main_tag = group['main_tag']
            similar_tags = group['similar_tags']
            
            # Skip if no similar tags
            if not similar_tags:
                continue
                
            # Create prompt for OpenAI to verify name variations
            prompt = f"""
            Analyze these tags and determine if they are name variations of the same entity or organization:

            Main Tag: {main_tag['name']} (Stories: {main_tag.get('story_count', 0)})
            Similar Tags:
            {chr(10).join([f"- {tag['name']} (Stories: {tag.get('story_count', 0)})" for tag in similar_tags])}

            Please analyze if these tags refer to the SAME entity and should be merged, considering:

            1. **Name variations with formatting differences:**
               - Exact names with different separators (e.g., "Share Market" and "ShareMarket")
               - Punctuation differences (e.g., "SEBI" vs "SEBI.")
               - Case differences (e.g., "sebi" vs "SEBI")

            2. **Abbreviation and full form relationships:**
               - Abbreviation alone vs full name with abbreviation in parentheses
                 Example: "SEBI" and "Securities and Exchange Board of India (SEBI)" → SHOULD MERGE
               - Full names with same abbreviation in parentheses
                 Example: "Securities And Exchange Board Of India (SEBI)" and "Securities And Exchanges Board (SEBI)" → SHOULD MERGE
               - Minor variations in full form but same abbreviation
                 Example: "World Health Organization (WHO)" and "World Health Organisation (WHO)" → SHOULD MERGE

            3. **What NOT to merge:**
               - Different entities that are semantically related but have different names
                 Example: "Stock Market" and "Share Market" → DO NOT MERGE (different terms, not variations)
               - Different organizations even if in same domain
                 Example: "Reserve Bank of India (RBI)" and "State Bank of India (SBI)" → DO NOT MERGE

            IMPORTANT: If tags share the same abbreviation in parentheses or one is the abbreviation and another is the full form with that abbreviation, they SHOULD be merged.

            Return your analysis in this format:
            CAN_MERGE: [true/false]
            REASON: [brief explanation - mention if abbreviation/full form relationship, name variation, or why they shouldn't merge]
            """
            
            try:
                # Get AI response
                response = chat_llm.invoke(prompt)
                response_text = response.content
                
                # Parse response
                can_merge = "CAN_MERGE: true" in response_text
                reason = response_text.split("REASON:")[1].strip() if "REASON:" in response_text else ""
                
                if can_merge:
                    mergeable_groups.append({
                        'main_tag': main_tag,
                        'mergeable_tags': similar_tags,
                        'reason': reason
                    })
                
                # Update progress
                if progress_callback:
                    progress = min(((i + 1) / total_groups) * 100, 100.0)
                    progress_callback(
                        progress,
                        f"Analyzing group {i + 1} of {total_groups}",
                        i + 1,
                        total_groups
                    )
                    
            except Exception as e:
                logger.error(f"Error analyzing group with main tag {main_tag['name']}: {str(e)}")
                continue
        
        # Ensure progress reaches 100% when complete
        if progress_callback:
            progress_callback(100.0, "Analysis complete", total_groups, total_groups)
        
        return mergeable_groups
        
    except Exception as e:
        logger.error(f"Error analyzing tag groups: {str(e)}")
        raise

def generate_merge_csv(publisher: str, output_path: str = "mergeable_tags.csv", similarity_threshold: float = COSINE_SIMILARITY_THRESHOLD, progress_callback=None) -> None:
    """
    Generate a CSV file with mergeable tags for a publisher.

    Args:
        publisher: Name of the publisher
        output_path: Path to save the CSV file
        similarity_threshold: Minimum cosine similarity threshold
        progress_callback: Callback function to update progress
    """
    try:
        # Get similar tags
        logger.info(f"Getting similar tags for publisher: {publisher}")
        similar_tag_groups = get_all_similar_tags(publisher, similarity_threshold=similarity_threshold)
        logger.info(f"Found {len(similar_tag_groups)} similar tag groups")
        
        # Analyze groups for mergeable tags
        logger.info("Analyzing groups for mergeable tags")
        mergeable_groups = analyze_tag_groups(similar_tag_groups, progress_callback)
        logger.info(f"Found {len(mergeable_groups)} mergeable groups")
        
        # Create CSV data
        csv_data = []
        for group in mergeable_groups:
            main_tag = group['main_tag']
            for mergeable_tag in group['mergeable_tags']:
                csv_data.append({
                    'Main Tag': main_tag['name'],
                    'Main Tag ID': main_tag['tag_id'],
                    'Main Tag Stories': main_tag.get('story_count', 0),
                    'Mergeable Tag': mergeable_tag['name'],
                    'Mergeable Tag ID': mergeable_tag['tag_id'],
                    'Mergeable Tag Stories': mergeable_tag.get('story_count', 0),
                    'Similarity Score': f"{(mergeable_tag['similarity'] * 100):.1f}%",
                    'Reason': group['reason']
                })
        
        # Create DataFrame and save to CSV
        logger.info(f"Creating CSV with {len(csv_data)} rows")
        df = pd.DataFrame(csv_data)
        df.to_csv(output_path, index=False)
        logger.info(f"Generated mergeable tags CSV at {output_path}")
        
    except Exception as e:
        logger.error(f"Error generating merge CSV: {str(e)}")
        raise

if __name__ == "__main__":
    try:
        # Clear the existing database
        clear_database()
        
        # Reinitialize LanceDB connection
        reinitialize_db()
        
        # Show table information
        print("\n=== Table Information ===")
        info = get_table_info()
        print(f"Total Tags: {info['row_count']}")
        print(f"Available Columns: {info['columns']}")
        
        print("\nDatabase cleared and ready for new data.")
        print("Please use the web interface to upload CSV files and create embeddings.")
        
    except Exception as e:
        logger.error(f"Error in main execution: {str(e)}") 