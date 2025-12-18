# Tag Similarity Explorer

A web application that helps identify and group similar tags using vector embeddings and cosine similarity. The system analyzes tag names, finds variations, and generates a CSV file with mergeable tag recommendations.

## Features

- **CSV File Upload**: Upload tag data for different publishers
- **Vector Embeddings**: Automatic creation of 1536-dimensional embeddings for each tag
- **Similarity Detection**: Find similar tags using cosine similarity
- **AI-Powered Analysis**: OpenAI verifies name variations (not just semantic similarity)
- **Publisher-Specific Indices**: Separate vector databases for each publisher
- **Real-time Progress Tracking**: Monitor embedding creation and analysis progress
- **Mergeable Tags CSV**: Generate CSV files with tag merge recommendations
- **Interactive Web Interface**: Easy-to-use React frontend

## Prerequisites

Before you begin, ensure you have the following installed:

### Required Software

1. **Python 3.9 or higher**
   - Check your version: `python3 --version`
   - Download from: https://www.python.org/downloads/

2. **Node.js 16 or higher and npm**
   - Check your version: `node --version` and `npm --version`
   - Download from: https://nodejs.org/

3. **Git** (optional, for cloning)
   - Check your version: `git --version`

### Required Accounts

- **Azure OpenAI Account** with:
  - Embedding deployment (text-embedding-ada-002)
  - Chat deployment (gpt-4o or similar)
  - API keys and endpoints for both

## Installation Guide

### Step 1: Clone or Download the Repository

If you have the repository URL:
```bash
git clone <repository-url>
cd tag-similarity-explorer
```

Or download and extract the ZIP file to your desired location.

### Step 2: Set Up Python Environment

1. **Navigate to the project directory:**
   ```bash
   cd tag-similarity-explorer
   ```

2. **Create a virtual environment (recommended):**
   ```bash
   python3 -m venv venv
   ```

3. **Activate the virtual environment:**
   
   On macOS/Linux:
   ```bash
   source venv/bin/activate
   ```
   
   On Windows:
   ```bash
   venv\Scripts\activate
   ```

4. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

   This will install:
   - Flask (web framework)
   - Flask-CORS (CORS support)
   - LangChain (AI integration)
   - LangChain-OpenAI (Azure OpenAI integration)
   - Pandas (CSV processing)
   - LanceDB (vector database)
   - NumPy (numerical operations)
   - python-dotenv (environment variables)

### Step 3: Set Up Frontend

1. **Navigate to the frontend directory:**
   ```bash
   cd frontend
   ```

2. **Install Node.js dependencies:**
   ```bash
   npm install
   ```

   This will install:
   - React
   - Vite (build tool)
   - React DOM

### Step 4: Configure Environment Variables

1. **Create a `.env` file in the root directory** (same level as `backend.py`):
   ```bash
   cd ..  # Go back to root directory
   touch .env  # On macOS/Linux
   # Or create .env file manually
   ```

2. **Add your Azure OpenAI credentials to `.env`:**
   ```
   AZURE_OPENAI_EMBEDDING_API_KEY=your-embedding-api-key-here
   AZURE_OPENAI_EMBEDDING_ENDPOINT=https://your-endpoint.openai.azure.com
   AZURE_OPENAI_EMBEDDING_DEPLOYMENT_NAME=text-embedding-ada-002
   AZURE_OPENAI_EMBEDDING_API_VERSION=2023-05-15

   AZURE_OPENAI_CHAT_API_KEY=your-chat-api-key-here
   AZURE_OPENAI_CHAT_ENDPOINT=https://your-chat-endpoint.openai.azure.com
   AZURE_OPENAI_CHAT_DEPLOYMENT_NAME=gpt-4o
   AZURE_OPENAI_CHAT_API_VERSION=2023-05-15
   ```

   **Important:** Replace all placeholder values with your actual Azure OpenAI credentials.

### Step 5: Database Setup

The application uses LanceDB, which is automatically set up when you first run it. No manual database setup is required.

**To clear the database** (if needed):
```bash
python3 clear_db.py
```

This will:
- Remove all existing vector databases
- Clear all publisher indices
- Prepare for fresh data upload

## Running the Application

### Step 1: Start the Backend Server

1. **Open a terminal and navigate to the project root:**
   ```bash
   cd /path/to/tag-similarity-explorer
   ```

2. **Activate your virtual environment** (if using one):
   ```bash
   source venv/bin/activate  # macOS/Linux
   # or
   venv\Scripts\activate  # Windows
   ```

3. **Start the Flask backend:**
   ```bash
   python3 backend.py
   ```

   You should see output like:
   ```
   * Running on http://127.0.0.1:5000
   ```

   **Keep this terminal open** - the backend must stay running.

### Step 2: Start the Frontend Server

1. **Open a NEW terminal window/tab**

2. **Navigate to the frontend directory:**
   ```bash
   cd /path/to/tag-similarity-explorer/frontend
   ```

3. **Start the Vite development server:**
   ```bash
   npm run dev
   ```

   You should see output like:
   ```
   VITE v5.x.x  ready in xxx ms

   ➜  Local:   http://localhost:5173/
   ```

### Step 3: Access the Application

1. **Open your web browser**

2. **Navigate to:** `http://localhost:5173`

3. **You should see the Tag Similarity Explorer interface**

## Usage Guide

### Uploading Tag Data

1. **Prepare your CSV file** with the following columns:
   - `tag_id` - Unique identifier for each tag
   - `name` - Tag name (this will be used for embeddings)
   - `created_at` - Creation timestamp (optional)
   - `publisher_id` - Publisher identifier (optional)
   - `story_count` - Number of stories using this tag

2. **In the web interface:**
   - Click "Choose File" and select your CSV file
   - Enter a publisher name (e.g., "Fortune", "TechCrunch")
   - Click "Upload and Process"

3. **Monitor progress:**
   - Watch the progress bar as embeddings are created
   - The process shows: batch number, percentage, and time taken
   - This may take several minutes for large files

4. **Once complete:**
   - The publisher will appear in the dropdown menu
   - You can now search for similar tags

### Finding Similar Tags

1. **Select a publisher** from the dropdown menu

2. **Adjust similarity threshold** (optional):
   - Use the slider to set threshold (50% to 100%)
   - Higher values = fewer but more precise matches
   - Default is 90%

3. **Click "Show Similar Tags"**
   - The system will find similar tags
   - Progress is shown in real-time
   - Results display in groups

4. **View results:**
   - Each group shows a main tag and similar tags
   - Similarity scores are displayed as percentages
   - Tags are sorted by relevance

### Generating Mergeable Tags CSV

1. **After finding similar tags**, click **"Generate Merge CSV"**

2. **The system will:**
   - Analyze tag groups using OpenAI
   - Verify name variations (not just semantic similarity)
   - Generate a CSV file with merge recommendations

3. **The CSV will download automatically** with columns:
   - Main Tag (name, ID, story count)
   - Mergeable Tag (name, ID, story count)
   - Similarity Score
   - Reason for merging

4. **Processing time:**
   - This may take 10+ minutes for large datasets
   - Progress is shown in real-time
   - Each group is analyzed individually

## How It Works: Logic for Finding Mergeable Tags

### Overview

The tag merging process uses a two-stage approach to identify tags that can be safely merged. This ensures that only actual name variations are merged, not just semantically similar tags.

### Stage 1: Finding Similar Tags (Vector Similarity)

#### Embedding Creation

- Each tag name is converted to a **1536-dimensional vector** using Azure OpenAI's `text-embedding-ada-002`
- These vectors capture semantic meaning of the tag names
- All tag names from the CSV are processed and stored in LanceDB
- Embeddings are created in batches of 100 for efficiency

#### Similarity Search

- Uses **cosine similarity** to compare tag vectors
- **Formula**: `similarity = dot_product(vector1, vector2) / (norm(vector1) * norm(vector2))`
- Returns tags with similarity above the threshold (default 0.9 or 90%)
- The threshold can be adjusted in the frontend (range: 0.5 to 1.0)

#### Grouping

- Tags are grouped by similarity score
- The tag with the **most stories** becomes the "main tag"
- Other similar tags are potential merge candidates
- Each group contains one main tag and its similar tags

### Stage 2: Verifying Name Variations (AI Analysis)

#### OpenAI Analysis

For each group of similar tags, OpenAI GPT-4 analyzes:

- Whether tags are actual **name variations** (e.g., "Share Market" vs "ShareMarket")
- **Not** just semantic similarity (e.g., "Stock Market" ≠ "Share Market")

#### Criteria Checked

The AI verifies name variations based on:

1. **Exact name variations** - Same words in different formats
2. **Common separators** - Dots, spaces, hyphens (e.g., "Share.Market", "Share-Market")
3. **Case differences** - Upper/lower case variations (e.g., "Share Market" vs "share market")
4. **Common abbreviations** - Shortened forms of the same tag

#### Output

- Only tags confirmed as **name variations** are included in the merge CSV
- Each mergeable tag pair includes:
  - Main tag (name, ID, story count)
  - Mergeable tag (name, ID, story count)
  - Similarity score
  - AI-generated reason for merging

### Technical Specifications

#### Dimensions and Algorithm

- **Embedding dimensions**: 1536 (from `text-embedding-ada-002`)
- **Similarity algorithm**: Cosine similarity
- **Grouping**: Based on similarity threshold
- **Verification**: OpenAI GPT-4 for name variation analysis

#### Process Flow

```
CSV File
    ↓
Embeddings (1536-dim vectors)
    ↓
Similarity Search (cosine similarity)
    ↓
Grouping (by similarity threshold)
    ↓
AI Verification (name variations only)
    ↓
CSV Output (mergeable tags)
```

### Example

#### Input Tags
- "Share Market" (1102 stories)
- "ShareMarket" (50 stories)
- "Share.Market" (25 stories)
- "Stock Market" (800 stories)

#### Stage 1 Result
All tags are found to be similar (high cosine similarity)

#### Stage 2 Result
- ✅ "Share Market" (main) + "ShareMarket" (mergeable) - Name variation
- ✅ "Share Market" (main) + "Share.Market" (mergeable) - Name variation
- ❌ "Stock Market" - NOT merged (different name, not a variation)

#### Final CSV Output
| Main Tag | Main Tag Stories | Mergeable Tag | Mergeable Tag Stories | Similarity | Reason |
|----------|------------------|---------------|----------------------|------------|--------|
| Share Market | 1102 | ShareMarket | 50 | 95.2% | Name variation: space removed |
| Share Market | 1102 | Share.Market | 25 | 94.8% | Name variation: dot separator |

### Configuration

#### Similarity Threshold

- **Default**: 0.9 (90%)
- **Range**: 0.5 to 1.0
- **Adjustable**: Via frontend slider
- **Effect**: Higher threshold = fewer but more precise matches

#### CSV Format

The generated CSV contains the following columns:

1. **Main Tag** - The tag name with most stories
2. **Main Tag ID** - Unique identifier
3. **Main Tag Stories** - Number of stories using this tag
4. **Mergeable Tag** - Tag that can be merged into main tag
5. **Mergeable Tag ID** - Unique identifier
6. **Mergeable Tag Stories** - Number of stories using this tag
7. **Similarity Score** - Cosine similarity percentage
8. **Reason** - AI-generated explanation for why tags can be merged

## File Structure

```
Tags/
├── backend.py                 # Flask backend server
├── tag_processor.py           # Core tag processing logic
├── clear_db.py                # Database clearing utility
├── requirements.txt           # Python dependencies
├── .env                       # Environment variables (create this)
├── .gitignore                 # Git ignore rules
├── README.md                  # This file
├── frontend/                  # React frontend
│   ├── src/
│   │   ├── App.jsx           # Main React component
│   │   ├── App.css           # Styles
│   │   └── main.jsx          # Entry point
│   ├── index.html            # HTML template
│   ├── vite.config.js        # Vite configuration
│   └── package.json          # Node.js dependencies
├── lancedb/                   # Vector database (auto-created)
└── uploads/                   # Uploaded CSV files (auto-created)
```

## Troubleshooting

### Backend Issues

**Problem: ModuleNotFoundError**
- **Solution**: Make sure you've installed all dependencies: `pip install -r requirements.txt`
- **Solution**: Ensure you're using Python 3.9+: `python3 --version`

**Problem: Port 5000 already in use**
- **Solution**: Kill the process using port 5000:
  ```bash
  lsof -ti:5000 | xargs kill -9
  ```
- **Solution**: Or change the port in `backend.py`: `app.run(port=5001)`

**Problem: Azure OpenAI API errors**
- **Solution**: Verify your `.env` file has correct credentials
- **Solution**: Check your API keys are valid and have proper permissions
- **Solution**: Ensure your deployment names match your Azure OpenAI setup

### Frontend Issues

**Problem: npm install fails**
- **Solution**: Update npm: `npm install -g npm@latest`
- **Solution**: Clear npm cache: `npm cache clean --force`
- **Solution**: Delete `node_modules` and `package-lock.json`, then run `npm install` again

**Problem: Port 5173 already in use**
- **Solution**: Vite will automatically use the next available port
- **Solution**: Or specify a port in `vite.config.js`

**Problem: 403 Forbidden errors**
- **Solution**: Make sure backend is running on port 5000
- **Solution**: Restart both frontend and backend servers
- **Solution**: Clear browser cache and hard refresh (Ctrl+Shift+R or Cmd+Shift+R)

### Database Issues

**Problem: Database not found errors**
- **Solution**: Upload a CSV file first - the database is created automatically
- **Solution**: Run `python3 clear_db.py` to reset if needed

**Problem: Large database files**
- **Solution**: The LanceDB files can be large (100MB+). This is normal.
- **Solution**: To free space, delete the `lancedb/` directory and re-upload

### Performance Issues

**Problem: Embedding creation is slow**
- **Solution**: This is normal - creating embeddings for thousands of tags takes time
- **Solution**: Progress is shown in real-time - be patient
- **Solution**: Batch size is optimized at 100 tags per batch

**Problem: CSV generation takes too long**
- **Solution**: Each tag group requires an OpenAI API call - this is expected
- **Solution**: For 1000 groups, expect 10-15 minutes
- **Solution**: Progress is shown in real-time

## Configuration Options

### Adjusting Similarity Threshold

The default similarity threshold is 0.8 (80%) and can be changed in `tag_processor.py`:

```python
COSINE_SIMILARITY_THRESHOLD = 0.8  # Change this value (0.5 to 1.0)
```

Or adjust it in the frontend using the slider (50% to 100%).

### Changing Batch Size

To process tags in larger or smaller batches, edit `tag_processor.py`:

```python
batch_size = 100  # Change this value (recommended: 50-200)
```

## API Endpoints

### Backend Endpoints

- `GET /api/publishers` - Get list of all publishers
- `GET /api/progress` - Get current processing progress
- `POST /api/upload` - Upload CSV file and create embeddings
- `GET /api/clusters?publisher=<name>&threshold=<0.5-1.0>` - Get similar tags
- `POST /api/generate-merge-csv` - Generate mergeable tags CSV

## Security Notes

- **Never commit your `.env` file** - it contains sensitive API keys
- The `.env` file is already in `.gitignore`
- Keep your Azure OpenAI API keys secure
- Don't share your `.env` file with others

## Support

If you encounter issues:

1. Check the troubleshooting section above
2. Verify all prerequisites are installed
3. Check backend and frontend terminal logs for errors
4. Ensure your `.env` file is correctly configured
5. Make sure both servers are running

## License

MIT License
