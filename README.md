# Tag Similarity Explorer

A web application that helps identify and group similar tags using vector embeddings and cosine similarity.

## Features

- Vector-based tag similarity detection
- Real-time progress tracking
- Interactive web interface
- Group-based tag organization
- Similarity score visualization

## Tech Stack

- Backend:
  - Python
  - Flask
  - LanceDB
  - Azure OpenAI
  - scikit-learn

- Frontend:
  - React
  - Vite
  - CSS3

## Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd tag-similarity-explorer
```

2. Install backend dependencies:
```bash
pip install -r requirements.txt
```

3. Install frontend dependencies:
```bash
cd frontend
npm install
```

4. Create a `.env` file in the root directory with your Azure OpenAI credentials:
```
AZURE_OPENAI_EMBEDDING_DEPLOYMENT_NAME=your-deployment-name
AZURE_OPENAI_EMBEDDING_API_VERSION=your-api-version
AZURE_OPENAI_EMBEDDING_ENDPOINT=your-endpoint
AZURE_OPENAI_EMBEDDING_API_KEY=your-api-key
AZURE_OPENAI_CHAT_DEPLOYMENT_NAME=your-chat-deployment-name
AZURE_OPENAI_CHAT_API_VERSION=your-chat-api-version
AZURE_OPENAI_CHAT_ENDPOINT=your-chat-endpoint
AZURE_OPENAI_CHAT_API_KEY=your-chat-api-key
```

## Running the Application

1. Start the backend server:
```bash
python backend.py
```

2. In a separate terminal, start the frontend:
```bash
cd frontend
npm run dev
```

3. Open your browser and navigate to `http://localhost:5173`

## Usage

1. Click the "Show Similar Tags" button to start processing
2. Watch the progress bar as tags are processed
3. View the grouped tags with their similarity scores
4. Each group shows a main tag and its similar tags

## Configuration

The similarity threshold can be adjusted in `tag_processor.py`:
```python
COSINE_SIMILARITY_THRESHOLD = 0.9  # Adjust this value to change similarity sensitivity
```

## License

MIT License 