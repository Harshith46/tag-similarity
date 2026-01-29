from flask import Flask, request, jsonify
from flask_cors import CORS
from tag_processor import process_tag_query, get_all_similar_tags, reinitialize_db, COSINE_SIMILARITY_THRESHOLD, create_vector_db_from_csv, generate_merge_csv
import lancedb
import threading
import time
import os
import pandas as pd
from werkzeug.utils import secure_filename

app = Flask(__name__)
CORS(app, origins="*", allow_headers=["Content-Type", "Authorization"], methods=["GET", "POST", "OPTIONS"])

# Add CORS headers manually as fallback
@app.after_request
def after_request(response):
    response.headers.add('Access-Control-Allow-Origin', '*')
    response.headers.add('Access-Control-Allow-Headers', 'Content-Type,Authorization')
    response.headers.add('Access-Control-Allow-Methods', 'GET,PUT,POST,DELETE,OPTIONS')
    return response

# Initialize LanceDB
db = lancedb.connect("./lancedb")

# Global variables for progress tracking
processing_status = {
    'is_processing': False,
    'progress': 0,
    'total_tags': 0,
    'processed_tags': 0,
    'current_operation': '',
    'time_taken': 0,
    'processed_groups': 0,
    'total_groups': 0
}

def update_progress(progress, operation='', processed_groups=None, total_groups=None):
    global processing_status
    processing_status['progress'] = progress
    processing_status['current_operation'] = operation
    if processed_groups is not None:
        processing_status['processed_groups'] = processed_groups
    if total_groups is not None:
        processing_status['total_groups'] = total_groups

@app.route('/api/upload', methods=['POST', 'OPTIONS'])
def upload_csv():
    if request.method == 'OPTIONS':
        return '', 200
    
    # Debug logging
    print(f"Received {request.method} request to /api/upload")
    print(f"Headers: {dict(request.headers)}")
    print(f"Content-Type: {request.content_type}")
    
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        publisher_name = request.form.get('publisher_name')
        
        if not publisher_name:
            return jsonify({'error': 'Publisher name is required'}), 400
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not file.filename.endswith('.csv'):
            return jsonify({'error': 'Only CSV files are allowed'}), 400
        
        # Create a secure filename
        filename = secure_filename(file.filename)
        
        # Create publisher-specific directory
        publisher_dir = os.path.join('uploads', publisher_name)
        os.makedirs(publisher_dir, exist_ok=True)
        
        # Save the file
        file_path = os.path.join(publisher_dir, filename)
        file.save(file_path)
        
        # Start processing in a separate thread
        processing_status['is_processing'] = True
        processing_status['progress'] = 0
        processing_status['current_operation'] = 'Creating embeddings'
        processing_status['time_taken'] = 0
        
        start_time = time.time()
        
        # Create vector database for this publisher
        create_vector_db_from_csv(
            file_path,
            publisher_name,
            progress_callback=update_progress
        )
        
        processing_status['time_taken'] = time.time() - start_time
        processing_status['is_processing'] = False
        
        # Verify the table was created
        table_name = f"{publisher_name}_tags"
        if table_name in db.table_names():
            print(f"Successfully created table: {table_name}")  # Debug log
        else:
            print(f"Warning: Table {table_name} not found after creation")  # Debug log
        
        return jsonify({
            'message': 'File uploaded and processed successfully',
            'publisher': publisher_name,
            'time_taken': processing_status['time_taken']
        })
        
    except Exception as e:
        processing_status['is_processing'] = False
        print(f"Error in upload: {str(e)}")  # Debug log
        return jsonify({'error': str(e)}), 500

@app.route('/api/publishers', methods=['GET'])
def get_publishers():
    try:
        # Get list of publishers from the database
        publishers = []
        table_names = db.table_names()
        print(f"Available tables: {table_names}")  # Debug log
        
        for table_name in table_names:
            if table_name.endswith('_tags'):
                publisher = table_name.replace('_tags', '')
                publishers.append(publisher)
                print(f"Found publisher: {publisher}")  # Debug log
        
        print(f"Returning publishers: {publishers}")  # Debug log
        return jsonify(publishers)
    except Exception as e:
        print(f"Error getting publishers: {str(e)}")  # Debug log
        return jsonify({'error': str(e)}), 500

@app.route('/api/clusters', methods=['GET'])
def get_clusters():
    try:
        publisher = request.args.get('publisher')
        threshold = request.args.get('threshold', type=float)
        
        if not publisher:
            return jsonify({'error': 'Publisher name is required'}), 400
            
        if threshold is None:
            threshold = COSINE_SIMILARITY_THRESHOLD
            
        global processing_status
        processing_status['is_processing'] = True
        processing_status['progress'] = 0
        processing_status['current_operation'] = 'Finding similar tags'
        
        # Get similar tags with the configured similarity threshold
        similar_tag_groups = get_all_similar_tags(
            publisher=publisher,
            similarity_threshold=threshold,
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
        'progress': processing_status['progress'],
        'current_operation': processing_status['current_operation'],
        'time_taken': processing_status['time_taken'],
        'processed_groups': processing_status['processed_groups'],
        'total_groups': processing_status['total_groups']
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

@app.route('/api/generate-merge-csv', methods=['POST'])
def handle_generate_merge_csv():
    try:
        data = request.get_json()
        publisher = data.get('publisher')
        threshold = data.get('threshold')

        if not publisher:
            return jsonify({'error': 'Publisher name is required'}), 400

        if threshold is None:
            threshold = COSINE_SIMILARITY_THRESHOLD

        print(f"Generating CSV for publisher: {publisher} with threshold: {threshold}")  # Debug log

        # Generate CSV file
        output_path = f"mergeable_tags_{publisher}.csv"
        try:
            generate_merge_csv(publisher, output_path, similarity_threshold=threshold)
        except Exception as e:
            print(f"Error in generate_merge_csv: {str(e)}")  # Debug log
            raise
        
        # Read the generated CSV
        try:
            with open(output_path, 'r') as f:
                csv_content = f.read()
        except Exception as e:
            print(f"Error reading CSV file: {str(e)}")  # Debug log
            raise
        
        return jsonify({
            'message': 'CSV generated successfully',
            'filename': output_path,
            'content': csv_content
        })
        
    except Exception as e:
        print(f"Error in generate_merge_csv endpoint: {str(e)}")  # Debug log
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(port=5000) 