from flask import Flask, request, jsonify
from flask_cors import CORS
from tag_processor import process_tag_query, get_all_similar_tags, reinitialize_db, COSINE_SIMILARITY_THRESHOLD
import lancedb
import threading
import time

app = Flask(__name__)
CORS(app)

# Initialize LanceDB
db = lancedb.connect("./lancedb")
TABLE_NAME = "tags_with_embeddings"

# Global variables for progress tracking
processing_status = {
    'is_processing': False,
    'progress': 0,
    'total_tags': 0,
    'processed_tags': 0
}

def update_progress(progress):
    global processing_status
    processing_status['progress'] = progress

@app.route('/api/clusters', methods=['GET'])
def get_clusters():
    try:
        global processing_status
        processing_status['is_processing'] = True
        processing_status['progress'] = 0
        
        # Reinitialize the database connection
        reinitialize_db()
        
        # Get similar tags with the configured similarity threshold
        similar_tag_groups = get_all_similar_tags(
            similarity_threshold=COSINE_SIMILARITY_THRESHOLD,
            progress_callback=update_progress
        )
        
        # Format the response
        response = []
        for group in similar_tag_groups:
            response.append({
                'main_tag': {
                    'name': group['main_tag']['name'],
                    'id': group['main_tag']['tag_id'],
                    'story_count': group['main_tag'].get('story_count', 0)
                },
                'similar_tags': [
                    {
                        'name': tag['name'],
                        'id': tag['tag_id'],
                        'story_count': tag.get('story_count', 0),
                        'similarity': tag['similarity']
                    }
                    for tag in group['similar_tags']
                ]
            })
        
        processing_status['is_processing'] = False
        return jsonify(response)
        
    except Exception as e:
        processing_status['is_processing'] = False
        return jsonify({'error': str(e)}), 500

@app.route('/api/progress', methods=['GET'])
def get_progress():
    return jsonify({
        'is_processing': processing_status['is_processing'],
        'progress': processing_status['progress']
    })

@app.route('/api/query', methods=['POST'])
def handle_query():
    try:
        data = request.get_json()
        query = data.get('query')
        if not query:
            return jsonify({'error': 'No query provided'}), 400
        
        response = process_tag_query(query)
        return jsonify({'response': response})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(port=5000) 