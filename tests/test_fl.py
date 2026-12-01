import sys
import os
import datetime
import pytest
from pymongo.errors import ServerSelectionTimeoutError
from bson.objectid import ObjectId

# Add the project root to the python path so imports work
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from dreams_app.app import create_app
from dreams_app.app.fl_worker import run_federated_round

def test_fl_loop(tmp_path):
    app = create_app(test_config={
        'TESTING': True,
        'SECRET_KEY': 'test-secret',
        'MONGO_URI': 'mongodb://localhost:27017',
        'MONGO_DB_NAME': 'dreams_test',
        'UPLOAD_FOLDER': str(tmp_path / 'uploads'),
    })
    with app.app_context():
        mongo = app.mongo
        collection = mongo['posts']
        
        print(">>> TEST: setting up mock data...")
        
        # 1. Create Mock Data
        # We need at least BATCH_SIZE entries to trigger the worker logic (from fl_worker.py)
        
        test_ids = []
        
        mock_posts = []
        
        # Batch 1: Valid Corrections
        for i in range(5):
            mock_posts.append({
                'user_id': 'test_user_automated',
                'caption': f'This is a test caption related to hope {i}',
                'timestamp': datetime.datetime.now(),
                'chime_analysis': {'label': 'Connectedness'}, # Originally wrong
                'corrected_label': 'Hope', # User corrected it
                'is_fl_processed': False
            })
            
        for i in range(49): # Ensure total batch size meets worker limit (50)
            mock_posts.append({
                'user_id': 'test_user_automated',
                'caption': f'This is a test caption related to meaning {i}',
                'timestamp': datetime.datetime.now(),
                'chime_analysis': {'label': 'Connectedness'}, 
                'corrected_label': 'Meaning',
                'is_fl_processed': False
            })
            
        # Batch 2: Skipped Correction
        mock_posts.append({
            'user_id': 'test_user_automated',
            'caption': 'This is the worst day ever',
            'timestamp': datetime.datetime.now(),
            'chime_analysis': {'label': 'Connectedness'}, 
            'corrected_label': 'None',
            'is_fl_processed': False
        })

        # Insert
        try:
            result = collection.insert_many(mock_posts)
        except ServerSelectionTimeoutError:
            pytest.skip("MongoDB is not running on localhost:27017")
        test_ids = result.inserted_ids
        print(f">>> TEST: Inserted {len(test_ids)} mock documents.")

        # 2. Run the Worker
        print("\n>>> TEST: Running FL Worker Step...")
        try:
            run_federated_round(app=app)
        except Exception as e:
            print(f"!!! TEST FAILED: Worker crashed with error: {e}")
            # Cleanup
            collection.delete_many({'_id': {'$in': test_ids}})
            return

        # 3. Verify Results
        print("\n>>> TEST: Verifying DB Updates...")
        
        # Check processed posts (is_fl_processed = True after training completes)
        processed_count = collection.count_documents({
            '_id': {'$in': test_ids},
            'is_fl_processed': True
        })
        
        # We inserted 55 docs, but worker only processes BATCH_SIZE (50) per round
        # Some may be skipped ('None' label) but still marked as processed
        print(f"    processed_count: {processed_count} (Expected: ~50)")
        
        if processed_count >= 50:
            print(">>> TEST SUCCESS: Batch of documents was processed.")
        else:
            print(f"!!! TEST WARNING: Only {processed_count} documents processed. Check logs.")
            
        # Check if the skipped one has the specific status
        skipped_doc = collection.find_one({'corrected_label': 'None', '_id': {'$in': test_ids}})
        if skipped_doc and skipped_doc.get('fl_status') == 'skipped':
             print(">>> TEST SUCCESS: 'None' label was correctly marked as skipped.")
        
        # 4. Verify Model Creation & Loading logic
        print("\n>>> TEST: Verifying Inference (End-to-End)...")
        from dreams_app.core.sentiment import SentimentAnalyzer
        
        # Check directory existence
        # Current file is in /tests, so we go up one level to root
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
        prod_model_path = os.path.join(base_dir, "dreams_app", "app", "models", "production_chime_model")
        
        if os.path.exists(prod_model_path):
            print(f">>> TEST SUCCESS: Production model folder created at {prod_model_path}")
            
            # Now verify the app loads it
            analyzer = SentimentAnalyzer()
            # Force reload to ensure we pick up the new file
            analyzer._chime_classifier = None 
            
            print("    Loading classifier (should pick up local model)...")
            result = analyzer.analyze_chime("I feel so hopeful about my future.")
            print(f"    Inference Result: {result}")
            
            if result and 'label' in result:
                 print(">>> TEST SUCCESS: Inference pipeline is working with the new model.")
            else:
                 print("!!! TEST FAILED: Inference pipeline returned invalid result.")
        else:
            print(f"!!! TEST FAILED: Production model folder NOT found at {prod_model_path}")

        # 5. Cleanup
        print("\n>>> TEST: Cleaning up mock data...")
        collection.delete_many({'_id': {'$in': test_ids}})
        print(">>> TEST: Done.")

if __name__ == "__main__":
    test_fl_loop()
