import glob
import shutil
import os
import datetime
import random
import uuid
from dreams_app.app import create_app
from dreams_app.core.logger import setup_logger

try:
    import torch
except ImportError:  # pragma: no cover - optional in lightweight test envs
    torch = None

try:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, AutoConfig
except ImportError:  # pragma: no cover - optional in lightweight test envs
    AutoModelForSequenceClassification = None
    AutoTokenizer = None
    AutoConfig = None

# Setup Logger
logger = setup_logger('fl_worker')

# --- CONFIGURATION ---
BASE_MODEL_ID = "ashh007/dreams-chime-bert"
# Determine absolute paths based on app location to ensure robustness
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# dreams_app/app/models/production_chime_model
PRODUCTION_MODEL_DIR = os.path.join(BASE_DIR, "models", "production_chime_model")
# dreams_app/app/models/temp_training_artifact
TEMP_MODEL_DIR = os.path.join(BASE_DIR, "models", "temp_training_artifact")

BATCH_SIZE = 50
# Only the classifier head is trained, so it needs a larger step than full fine-tuning
LEARNING_RATE = 1e-3
EPOCHS = 10
MINIBATCH_SIZE = 8
# Every fifth correction is kept out of training, to compare the new model with the old one
HOLDOUT_EVERY = 5

# Mixed into every training round so the head is not pulled towards one batch of
# corrections. They must differ from ANCHOR_EXAMPLES, which stay unseen.
REPLAY_EXAMPLES = [
    {"text": "I felt close to my family tonight.", "label": "Connectedness"},
    {"text": "My friends stayed with me when I needed them.", "label": "Connectedness"},
    {"text": "Things can get better for me.", "label": "Hope"},
    {"text": "I am looking forward to next week.", "label": "Hope"},
    {"text": "I am learning who I really am.", "label": "Identity"},
    {"text": "I am more than my past.", "label": "Identity"},
    {"text": "Helping others gives my days a reason.", "label": "Meaning"},
    {"text": "This work matters to me.", "label": "Meaning"},
    {"text": "I made that decision for myself.", "label": "Empowerment"},
    {"text": "I can handle this on my own terms.", "label": "Empowerment"},
]

# "Anchor Set": 5 obvious examples that MUST remain correct (Prevent catastrophic forgetting)
ANCHOR_EXAMPLES = [
    {"text": "I feel completely safe and surrounded.", "label": "Connectedness"}, 
    {"text": "I see a bright future ahead.", "label": "Hope"},         
    {"text": "I don't know who I am anymore.", "label": "Identity"},       
    {"text": "My life has deep purpose.", "label": "Meaning"},             
    {"text": "I have the power to change my situation.", "label": "Empowerment"} 
]

def validate_model(model, tokenizer, training_samples, label2id):
    """
    Returns True if model passes BOTH Safety Checks and Improvement Checks.
    """
    model.eval()
    logger.info("Running Validation Gate...")

    # 1. ANCHOR CHECK (Safety)
    correct_anchors = 0
    with torch.no_grad():
        for example in ANCHOR_EXAMPLES:
            inputs = tokenizer(example["text"], return_tensors="pt", truncation=True, padding=True)
            outputs = model(**inputs)
            pred_id = torch.argmax(outputs.logits).item()
            
            # Dynamic Label Check
            target_str = example["label"]
            target_id = label2id.get(target_str)
            
            # If the label exists in model config and matches prediction
            if target_id is not None and pred_id == target_id:
                correct_anchors += 1
            else:
                # Debug print for failure
                # Get the string label for the prediction
                id2label = {v: k for k, v in label2id.items()}
                pred_str = id2label.get(pred_id, "Unknown")
                # SECURITY NOTE: Only logging hardcoded anchor examples, not user data
                logger.debug(f"[Anchor Fail] Text: '{example['text'][:30]}...' Expected: {target_str}, Got: {pred_str}")

    logger.info(f"[Safety Check] Anchor Accuracy: {correct_anchors}/{len(ANCHOR_EXAMPLES)}")
    if correct_anchors < 4: # Stricter check for catastrophic forgetting
        logger.error("FAIL: Model has forgotten basic concepts (Catastrophic Forgetting).")
        return False

    # 2. IMPROVEMENT CHECK (Did it learn?)
    correct_new = 0
    total_new = len(training_samples)
    with torch.no_grad():
        for text, label_idx in training_samples:
            inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
            outputs = model(**inputs)
            pred_label = torch.argmax(outputs.logits).item()
            if pred_label == label_idx:
                correct_new += 1
    
    logger.info(f"[Improvement Check] Training Set Accuracy: {correct_new}/{total_new}")
    
    if total_new > 0 and correct_new / total_new < 0.5:
        logger.error("FAIL: Model failed to learn the new corrections.")
        return False

    return True

def _count_correct(model, tokenizer, samples):
    """Return how many (text, label_id) samples the model predicts correctly."""
    model.eval()
    correct = 0
    with torch.no_grad():
        for text, label_idx in samples:
            inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
            correct += torch.argmax(model(**inputs).logits).item() == label_idx
    return correct


def _utcnow():
    # Timezone-aware UTC, matching the timestamps written by the dashboard routes.
    return datetime.datetime.now(datetime.timezone.utc)


def _release_claims(posts, round_id):
    """Hand back only the documents claimed by this round (never another worker's)."""
    posts.update_many(
        {'fl_round_id': round_id, 'is_fl_processed': 'processing'},
        {'$set': {'is_fl_processed': False}, '$unset': {'processing_started_at': '', 'fl_round_id': ''}}
    )


def _delete_backups():
    """Delete old model backups. A failure is only logged; a later round tries again."""
    # Match only names this worker creates (round ids are 32 hex characters; older versions
    # used plain "_backup"), so a copy somebody made by hand is never deleted.
    prefix = glob.escape(PRODUCTION_MODEL_DIR) + "_backup"
    for path in glob.glob(prefix) + glob.glob(prefix + "_" + "[0-9a-f]" * 32):
        try:
            shutil.rmtree(path)
        except OSError as e:
            logger.warning(f"Could not delete old model backup {path}: {e}")


def run_federated_round(app=None):
    if torch is None or AutoModelForSequenceClassification is None or AutoTokenizer is None or AutoConfig is None:
        logger.warning("Required ML dependencies are not installed; skipping federated round.")
        return

    if app is None:
        app = create_app()

    with app.app_context():
        mongo = app.mongo
        logger.info("FL WORKER: Waking up...")
        round_id = uuid.uuid4().hex
        
        try:
            # CLEANUP: Reset any stale 'processing' documents (older than 1 hour)
            one_hour_ago = _utcnow() - datetime.timedelta(hours=1)
            stale_reset = mongo['posts'].update_many(
                {
                    'is_fl_processed': 'processing',
                    'processing_started_at': {'$lt': one_hour_ago}
                },
                {'$set': {'is_fl_processed': False}, '$unset': {'processing_started_at': '', 'fl_round_id': ''}}
            )
            if stale_reset.modified_count > 0:
                logger.warning(f"Reset {stale_reset.modified_count} stale 'processing' documents.")
            
            # 1. Atomically CLAIM Pending Data (Prevents Race Condition)
            # Step 1a: Find IDs of documents to claim
            query = {
                'corrected_label': {'$exists': True},
                'is_fl_processed': False  # Only unclaimed documents
            }
            
            BATCH_SIZE = app.config.get('FL_BATCH_SIZE', 50)
            candidate_ids = [doc['_id'] for doc in mongo['posts'].find(query, {'_id': 1}).limit(BATCH_SIZE)]
            
            if len(candidate_ids) < BATCH_SIZE:
                logger.info(f"Only {len(candidate_ids)} corrections available. Waiting for {BATCH_SIZE}.")
                return
            
            # Step 1b: Atomically claim these documents by setting status to 'processing'
            claim_result = mongo['posts'].update_many(
                {'_id': {'$in': candidate_ids}, 'is_fl_processed': False},  # Re-check status!
                {'$set': {
                    'is_fl_processed': 'processing',
                    'processing_started_at': _utcnow(),
                    'fl_round_id': round_id
                }}
            )
            
            if claim_result.modified_count < BATCH_SIZE:
                logger.warning(f"Race condition detected: Only claimed {claim_result.modified_count}/{BATCH_SIZE} documents. Another worker may be running. Aborting.")
                # Release only the documents we claimed; the rest belong to another worker
                _release_claims(mongo['posts'], round_id)
                return
            
            # Step 1c: Now fetch the full documents we successfully claimed
            pending_posts = list(mongo['posts'].find({'_id': {'$in': candidate_ids}, 'is_fl_processed': 'processing', 'fl_round_id': round_id}))
            logger.info(f"Successfully claimed {len(pending_posts)} documents for training.")

            # Prepare Data
            # The label ids must come from the model that will be trained. If its config
            # cannot be read, the error handler below returns the claimed posts to the queue.
            if os.path.exists(PRODUCTION_MODEL_DIR):
                load_path = PRODUCTION_MODEL_DIR
            else:
                load_path = BASE_MODEL_ID
            label2id = AutoConfig.from_pretrained(load_path).label2id

            training_data = [] # List of (text, label_idx)
            valid_ids = []

            # SECURITY: Do not log the caption/text content to avoid exposing user data
            for p in pending_posts:
                lbl = p.get('corrected_label')
                caption = p.get('caption')
                valid_label = isinstance(lbl, str) and lbl in label2id
                if valid_label and isinstance(caption, str) and caption.strip():
                    training_data.append((caption, label2id[lbl]))
                    valid_ids.append(p['_id'])
                else:
                    # Mark unusable claimed documents ('None', unknown label, or
                    # missing/blank caption) as processed so they do not stay stuck
                    # in 'processing' or crash tokenization.
                    mongo['posts'].update_one(
                        {'_id': p['_id'], 'is_fl_processed': 'processing', 'fl_round_id': round_id},
                        {'$set': {'is_fl_processed': True, 'fl_status': 'skipped'}, '$unset': {'processing_started_at': '', 'fl_round_id': ''}}
                    )
                    # Log only the document ID, not the content
                    if lbl == 'None':
                        logger.debug(f"Skipped 'None' label for post {p['_id']}")
                    elif not valid_label:
                        logger.warning(f"Skipped unrecognized label for post {p['_id']}")
                    else:
                        logger.warning(f"Skipped missing or blank caption for post {p['_id']}")

            if not training_data:
                logger.info("No usable training samples in batch. Marked skipped and exiting.")
                return

            # SECURITY: Only log counts/statistics, never actual user text
            logger.info(f"Starting Training Round with {len(training_data)} samples.")

            # 2. Load Model (CONTINUOUS LEARNING)
            logger.info(f"Loading model to train from {load_path}...")
            tokenizer = AutoTokenizer.from_pretrained(load_path)
            model = AutoModelForSequenceClassification.from_pretrained(load_path, num_labels=len(label2id))

            # Freeze BERT Base, Train Head
            base_model_prefix = model.base_model_prefix
            if hasattr(model, base_model_prefix):
                base_model = getattr(model, base_model_prefix)
                for param in base_model.parameters():
                    param.requires_grad = False
            else:
                logger.warning(f"Could not find base model with prefix '{base_model_prefix}'. Training all layers, which may be unintended.")
            
            logger.debug("Base layers frozen. Training classifier head only.")
            
            # 3. Training Loop
            held_out = training_data[HOLDOUT_EVERY - 1::HOLDOUT_EVERY]
            train_data = [s for i, s in enumerate(training_data, 1) if i % HOLDOUT_EVERY]
            baseline_correct = _count_correct(model, tokenizer, held_out) if held_out else 0

            samples = train_data + [
                (e["text"], label2id[e["label"]]) for e in REPLAY_EXAMPLES if e["label"] in label2id
            ]
            shuffler = random.Random(0)

            model.train()
            optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=LEARNING_RATE)

            for epoch in range(EPOCHS):
                shuffler.shuffle(samples)
                for start in range(0, len(samples), MINIBATCH_SIZE):
                    batch = samples[start:start + MINIBATCH_SIZE]
                    inputs = tokenizer([text for text, _ in batch], padding=True, truncation=True, return_tensors="pt")
                    labels_tensor = torch.tensor([label_idx for _, label_idx in batch])
                    optimizer.zero_grad()
                    loss = model(**inputs, labels=labels_tensor).loss
                    loss.backward()
                    optimizer.step()
                logger.info(f"[Epoch {epoch+1}/{EPOCHS}] Loss: {loss.item():.4f}")

            # 4. Save to TEMP
            if os.path.exists(TEMP_MODEL_DIR):
                shutil.rmtree(TEMP_MODEL_DIR) # Clean start
            model.save_pretrained(TEMP_MODEL_DIR)
            tokenizer.save_pretrained(TEMP_MODEL_DIR)
            logger.debug(f"Model saved to temp directory: {TEMP_MODEL_DIR}")

            # 5. Validation Gate
            passed = validate_model(model, tokenizer, train_data, label2id)
            if passed and held_out:
                new_correct = _count_correct(model, tokenizer, held_out)
                logger.info(f"[Held-out Check] Before: {baseline_correct}/{len(held_out)}, after: {new_correct}/{len(held_out)}")
                passed = new_correct >= baseline_correct

            fl_status = 'trained' if passed else 'rejected'
            if passed:
                logger.info("Update Accepted! Promoting to Production...")
                # ATOMIC SWAP using os.rename (instant on same filesystem)
                # Unique per round, so a backup that could not be deleted is never in the way
                backup_dir = f"{PRODUCTION_MODEL_DIR}_backup_{round_id}"
                
                # Ensure parent directory exists
                os.makedirs(os.path.dirname(PRODUCTION_MODEL_DIR), exist_ok=True)
                
                try:
                    # Step 1: Move current production to backup (atomic)
                    if os.path.exists(PRODUCTION_MODEL_DIR):
                        os.rename(PRODUCTION_MODEL_DIR, backup_dir)
                    
                    # Step 2: Move temp to production (atomic)
                    os.rename(TEMP_MODEL_DIR, PRODUCTION_MODEL_DIR)
                    
                    logger.info(f"SUCCESS: Central Model updated at {PRODUCTION_MODEL_DIR}")
                except OSError as e:
                    # Rollback: restore backup if swap failed
                    logger.error(f"Atomic swap failed: {e}")
                    if os.path.exists(backup_dir) and not os.path.exists(PRODUCTION_MODEL_DIR):
                        os.rename(backup_dir, PRODUCTION_MODEL_DIR)
                        logger.info("Restored previous production model from backup.")
                    raise

                # Step 3: Remove backups. The new model is live, so this must not fail the round.
                _delete_backups()
            else:
                logger.warning("Update Rejected. Discarding changes.")
            
            # Cleanup Temp
            if os.path.exists(TEMP_MODEL_DIR):
                shutil.rmtree(TEMP_MODEL_DIR)

            # 6. Finish
            logger.info("Updating database records...")
            # Only documents still claimed by this round are finished. A user who re-corrected
            # a post while training ran has put it back in the queue (is_fl_processed False);
            # that newer correction must stay pending rather than be marked as trained.
            finish_result = mongo['posts'].update_many(
                {'_id': {'$in': valid_ids}, 'is_fl_processed': 'processing', 'fl_round_id': round_id},
                {
                    '$set': {
                        'is_fl_processed': True,  # Mark as fully processed (was 'processing')
                        'fl_status': fl_status,
                        'fl_round_date': _utcnow()
                    },
                    '$unset': {'processing_started_at': '', 'fl_round_id': ''}  # Clean up temp fields
                }
            )
            logger.info(f"Round Successfully Completed. Processed {finish_result.modified_count} items.")
            
        except Exception as e:
            logger.error(f"CRITICAL FAILURE during FL round: {str(e)}", exc_info=True)
            # Cleanup temp if it exists after a failure
            if os.path.exists(TEMP_MODEL_DIR):
                shutil.rmtree(TEMP_MODEL_DIR)
            # Release any documents we claimed back to the queue
            try:
                _release_claims(mongo['posts'], round_id)
                logger.info("Released claimed documents back to queue after failure.")
            except Exception as release_error:
                logger.warning(f"Failed to release claimed documents back to queue: {release_error}")


# Allow running as standalone script for manual testing
if __name__ == "__main__":
    run_federated_round()
