from flask import abort, render_template, request, url_for
from flask import current_app
from . import bp
import io
import base64
import threading
import unicodedata
from collections import Counter
from flask_login import login_required, current_user
from flask import jsonify
import datetime
from bson.objectid import ObjectId
from bson.errors import InvalidId
from dreams_app.app.authz import (
    accessible_participant_ids,
    participant_access_required,
)
from dreams_app.core.chime_classifier import CHIME_LABELS
from dreams_app.core.extra.location_analysis import build_location_trend_summaries

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import get_font
    import numpy as np
    import pandas as pd
except ImportError:  # pragma: no cover - optional in lightweight environments
    plt = None
    np = None
    pd = None

try:
    from wordcloud import WordCloud
except ImportError:  # pragma: no cover - optional in lightweight environments
    WordCloud = None

try:
    from dreams_app.core.extra.llms import generate
except ImportError:  # pragma: no cover - optional in lightweight environments
    generate = None

# Security: Whitelist of valid CHIME labels
VALID_CHIME_LABELS = {*CHIME_LABELS, 'None'}

# Security: Rate limiting configuration
MAX_CORRECTIONS_PER_HOUR = 10

# Keeps the page short when there are many different keywords
MAX_TEXT_KEYWORDS = 50

def generate_wordcloud_b64(keywords, colormap):
    """Return a base64-encoded PNG or None if no word cloud is available."""
    if not keywords or WordCloud is None:
        return None

    wordcloud = WordCloud(
        width=800, 
        height=400, 
        background_color='#121212', 
        colormap=colormap
    )
    # WordCloud can filter out every keyword and cannot draw an empty cloud.
    frequencies = wordcloud.process_text(unicodedata.normalize('NFC', ' '.join(keywords)))
    if not frequencies:
        return None
    wordcloud.generate_from_frequencies(frequencies)
    
    buf = io.BytesIO()
    wordcloud.to_image().save(buf, 'png')
    buf.seek(0)
    data = base64.b64encode(buf.read()).decode('utf-8')
    buf.close()
    return data

def text_word_cloud(keywords, colormap):
    """Return keywords to show as page text, or an empty list if the image can show them.

    The image has one font and cuts words at combining marks, so it can't show every
    language. The browser can, so it gets each keyword whole when the image can't.
    """
    if WordCloud is None:
        return []

    keywords = [' '.join(unicodedata.normalize('NFC', keyword).split()) for keyword in keywords]
    text = ' '.join(keywords)
    wordcloud = WordCloud()
    in_font = get_font(wordcloud.font_path).get_charmap()
    has_missing_letters = any(
        ord(char) not in in_font for word in wordcloud.process_text(text) for char in word)
    # The image cuts a word where a letter is followed by a mark or an invisible joiner.
    has_cut_words = any(
        char.isalpha() and unicodedata.category(after) in ('Mn', 'Mc', 'Me', 'Cf')
        for char, after in zip(text, text[1:]))
    if not (has_missing_letters or has_cut_words):
        return []

    # Like the image, leave out numbers, emoji and punctuation on their own.
    counts = Counter(
        keyword for keyword in keywords
        if any(char.isalnum() for char in keyword) and not keyword.isdigit()
    ).most_common(MAX_TEXT_KEYWORDS)
    colors = matplotlib.colormaps[colormap]
    return [
        {
            'text': keyword,
            'size': round(1 + 1.2 * count / counts[0][1], 2),
            # The middle of the colormap is easy to read on the dark page.
            'color': matplotlib.colors.to_hex(colors(0.2 + 0.4 * i / len(counts))),
        }
        for i, (keyword, count) in enumerate(counts)
    ]

@bp.route('/', methods =['GET'])
@login_required
def main():
    unique_users = accessible_participant_ids()
    return render_template('dashboard/main.html', users=unique_users)


def _post_time(value):
    """Compare stored dates and ISO strings as naive UTC, as in the narrative pipeline."""
    try:
        if isinstance(value, str):
            value = datetime.datetime.fromisoformat(value)
        if not isinstance(value, datetime.datetime):
            return None
        if value.tzinfo is not None:
            value = value.astimezone(datetime.timezone.utc).replace(tzinfo=None)
        # Keep the review cursor within the profile chart's timestamp range.
        if pd is not None and not (pd.Timestamp.min <= value <= pd.Timestamp.max):
            return None
        return value
    except (ValueError, OverflowError):
        return None


@bp.route('/user/<string:target>', methods =['GET'])
@login_required
@participant_access_required('target')
def profile(target):
    if plt is None or np is None or pd is None:
        return render_template(
            'dashboard/main.html',
            users=accessible_participant_ids(),
            error_message='Plotting dependencies are not installed.'
        ), 500

    mongo = current_app.mongo['posts']
    

    target_user_id = target
    # Keep equal instants in ID order, even across different timestamp types.
    user_posts = []
    for post in mongo.find({'user_id': target_user_id}).sort('_id', 1):
        timestamp = _post_time(post.get('timestamp'))
        if timestamp is not None:
            post['timestamp'] = timestamp
            user_posts.append(post)

    if not user_posts:
        return "No posts found.", 404

    for post in user_posts:
        # Posts can lack a sentiment (e.g. stored before analysis ran); count them as
        # neutral, as the narrative pipeline does, rather than failing the whole page.
        sentiment = post.get('sentiment') or {}
        post['sentiment_label'] = sentiment.get('label', 'neutral')
        post['sentiment_score'] = sentiment.get('score')

        ts = post['timestamp']
        if not isinstance(ts, datetime.datetime):
            ts = datetime.datetime.fromisoformat(str(ts))
        if ts.tzinfo is not None:
            ts = ts.astimezone(datetime.timezone.utc).replace(tzinfo=None)
        post['timestamp'] = ts

    user_posts.sort(key=lambda post: post['timestamp'])

    df = pd.DataFrame(user_posts)
    df['timestamp'] = pd.to_datetime(df['timestamp'])

    sentiment_map = {
        "positive": 1,
        "neutral": 0,
        "negative": -1
    }
    df['score'] = df['sentiment_label'].map(sentiment_map)

    df["cumulative_score"] = df["score"].cumsum()
    df["rolling_avg"] = df["score"].rolling(window=5, min_periods=1).mean()
    df["ema_score"] = df["score"].ewm(span=5, adjust=False).mean()

    # Create user-friendly visual
    with plt.style.context('dark_background'):
        fig, ax = plt.subplots(figsize=(12, 6), facecolor='#121212')
        ax.set_facecolor('#1e1e1e')

        ax.plot(df["timestamp"], df["cumulative_score"],
                label="Overall Emotional Journey", color="#90caf9", marker="o", alpha=0.5)

        ax.plot(df["timestamp"], df["rolling_avg"],
                label="Average of the Last 5 Posts", color="#ffcc80", linestyle="--", marker="x")

        ax.plot(df["timestamp"], df["ema_score"],
                label="Recent Emotional Trend", color="#a5d6a7", linestyle="-", marker="s")

        ax.axhline(0, color="#555555", linestyle="--", linewidth=1)

        #  Friendly and interpretive title and axis labels
        ax.set_title("How This Person's Feelings Shifted Over Time", fontsize=14, color='white', fontweight='bold')
        ax.set_xlabel("When Posts Were Made", fontsize=12, color='#e0e0e0')
        ax.set_ylabel("Mood Score (Higher = Happier)", fontsize=12, color='#e0e0e0')

        #  Improve legend
        ax.legend(title="What the Lines Mean", fontsize=10, facecolor='#222', edgecolor='#444')
        ax.grid(color='#333333', linestyle=':', alpha=0.5)
        ax.tick_params(axis='x', rotation=45, colors='#888888')
        ax.tick_params(axis='y', colors='#888888')
        fig.tight_layout()


        #  Save to base64 for embedding
        buf = io.BytesIO()
        fig.savefig(buf, format='png', facecolor='#121212')
        buf.seek(0)
        plot_data = base64.b64encode(buf.read()).decode('utf-8')
        buf.close()
        plt.close(fig) # Clear timeline plot

    # --- CHIME Radar Chart ---
    chime_counts = {
        "Connectedness": 0, "Hope": 0, "Identity": 0, 
        "Meaning": 0, "Empowerment": 0
    }
    
    # Optimize lookup for case-insensitivity
    chime_lookup = {k.lower(): k for k in chime_counts}

    for post in user_posts:
        # Prioritize user correction if available
        label_to_use = post.get('corrected_label')
        if not isinstance(label_to_use, str) or not label_to_use:
            chime_analysis = post.get('chime_analysis')
            label_to_use = chime_analysis.get('label', '') if isinstance(chime_analysis, dict) else ''

        if isinstance(label_to_use, str) and label_to_use:
            original_key = chime_lookup.get(label_to_use.lower())
            if original_key:
                chime_counts[original_key] += 1
    
    categories = list(chime_counts.keys())
    values = list(chime_counts.values())
    
    # Radar chart requires closing the loop
    N = len(categories)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    values += values[:1]
    angles += angles[:1]
    
    # Setup the plot with dark theme colors to match dashboard
    with plt.style.context('dark_background'):
        fig, ax = plt.subplots(figsize=(7, 7), facecolor='#121212', subplot_kw={'projection': 'polar'})
        ax.set_facecolor('#1e1e1e') # Slightly lighter plot area
    
    # Set radial limits based on data but with a minimum for visual clarity
        max_val = max(values) if any(values) else 1
        limit = max(2, max_val + 1)
        ax.set_ylim(0, limit)
    
    # Draw axes and labels
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories, color='#00d4ff', size=12, fontweight='bold')
        ax.tick_params(colors='#888888') # Radial scale label color
        ax.grid(color='#444444', linestyle='--')

    # Plot data with vibrant blue fill and markers
        ax.plot(angles, values, color='#00d4ff', linewidth=3, linestyle='solid', marker='o', markersize=8)
        ax.fill(angles, values, color='#00d4ff', alpha=0.3)

        ax.set_title("Personal Recovery Footprint", size=18, color='white', pad=20, fontweight='bold')
        
        buf = io.BytesIO()
    # Save with specific facecolor to ensure transparency/consistency
        fig.savefig(buf, format='png', bbox_inches='tight', facecolor='#121212')
        buf.seek(0)
        chime_plot_data = base64.b64encode(buf.read()).decode('utf-8')
        buf.close()
        plt.close(fig)


    
    # Fetch keywords from MongoDB
    keywords_data = current_app.mongo['keywords'].find_one({'user_id': target_user_id})
    positive_keywords = [item['keyword'] for item in keywords_data.get('positive_keywords', [])] if keywords_data else []
    
    negative_keywords =  [item['keyword'] for item in keywords_data.get('negative_keywords', [])] if keywords_data else []
    
    # Check if thematics exist in the database
    thematics_data = current_app.mongo['thematic_analysis'].find_one({'user_id': str(target_user_id)})
    
    if not thematics_data or "data" not in thematics_data:
        # Without keywords there is nothing to find themes in, so don't ask Gemini.
        if generate is None or not has_keywords(positive_keywords, negative_keywords):
            thematics = {}
        else:
            try:
                thematics = generate(str(target_user_id), positive_keywords, negative_keywords, current_app.mongo['thematic_analysis'])
            except Exception as e:
                current_app.logger.error(f"Error generating thematics: {e}")
                thematics = {}
    else:
        thematics = thematics_data["data"]

    # Keywords that the image can't show are shown as page text
    positive_words = text_word_cloud(positive_keywords, 'GnBu')
    negative_words = text_word_cloud(negative_keywords, 'OrRd')

    # Generate word clouds using helper function
    wordcloud_positive_data = None if positive_words else generate_wordcloud_b64(positive_keywords, 'GnBu')
    wordcloud_negative_data = None if negative_words else generate_wordcloud_b64(negative_keywords, 'OrRd')

    # The most recent entry is the starting point for the review cursor.
    latest_post = max(user_posts, key=lambda post: (post['timestamp'], post.get('_id')))

    return render_template(
        'dashboard/profile.html', 
        plot_url=plot_data, 
        chime_plot_url=chime_plot_data, 
        positive_wordcloud_url=wordcloud_positive_data, 
        negative_wordcloud_url=wordcloud_negative_data, 
        positive_words=positive_words,
        negative_words=negative_words,
        thematics=thematics,
        user_id=str(target_user_id),
        latest_post=latest_post,
        has_earlier_posts=len(user_posts) > 1,
    )

@bp.route('/user/<string:target>/narrative', methods=['GET'])
@login_required
@participant_access_required('target')
def narrative(target):
    """Render the Narrative Structure Analysis visualization page."""
    return render_template('dashboard/narrative.html', user_id=target)

@bp.route('/user/<string:target>/cluster_analysis', methods=['GET'])
@login_required
@participant_access_required('target')
def cluster_analysis(target):
    """Render the stored keyword clusters for a participant."""
    user_doc = current_app.mongo['keywords'].find_one({'user_id': target})
    clustered_data = user_doc.get('clustered_keywords', []) if user_doc else []
    if not isinstance(clustered_data, list):
        current_app.logger.warning(
            "Invalid clustered keyword data for participant %s", target
        )
        clustered_data = []

    clusters = {}
    noise_keywords = []
    for item in clustered_data:
        if not isinstance(item, dict):
            current_app.logger.warning(
                "Skipping malformed clustered keyword for participant %s", target
            )
            continue

        keyword = item.get('keyword')
        cluster_id = item.get('cluster')
        if not isinstance(keyword, str) or not keyword.strip() or not isinstance(
            cluster_id, (int, str)
        ):
            current_app.logger.warning(
                "Skipping malformed clustered keyword for participant %s", target
            )
            continue

        sentiment = item.get('sentiment')
        entry = {
            'keyword': keyword,
            'sentiment': sentiment if isinstance(sentiment, str) else 'unknown',
        }
        if cluster_id in ('noise', -1):
            noise_keywords.append(entry)
        else:
            clusters.setdefault(cluster_id, []).append(entry)

    cluster_groups = [
        {'id': cluster_id, 'keywords': keywords}
        for cluster_id, keywords in clusters.items()
    ]
    keyword_count = sum(len(group['keywords']) for group in cluster_groups)
    keyword_count += len(noise_keywords)

    return render_template(
        'dashboard/cluster_analysis.html',
        user_id=target,
        clusters=cluster_groups,
        noise_keywords=noise_keywords,
        keyword_count=keyword_count,
        cluster_count=len(cluster_groups),
    )

@bp.route('/user/<string:target>/location_analysis', methods=['GET'])
@login_required
@participant_access_required('target')
def location_analysis(target):
    """Render aggregated place-type and CHIME trends for a participant."""
    posts = current_app.mongo['posts'].find(
        {'user_id': target},
        {
            '_id': 0,
            'timestamp': 1,
            'location.place_category': 1,
            'location.place_type': 1,
            'chime_analysis.scores': 1,
        },
    ).sort('timestamp', 1)

    summaries = build_location_trend_summaries(posts)
    return render_template(
        'dashboard/location_analysis.html',
        user_id=target,
        summaries=summaries,
    )

@bp.route('/clusters/<user_id>')
@login_required
@participant_access_required('user_id')
def show_clusters(user_id):
    mongo = current_app.mongo
    user_doc = mongo['keywords'].find_one({'user_id': user_id})

    if not user_doc or 'clustered_keywords' not in user_doc:
        return "No clusters found.", 404

    clustered_data = user_doc['clustered_keywords']

    # Group by sentiment → cluster → keywords
    grouped = {}
    for item in clustered_data:
        sentiment = item['sentiment']
        cluster = item['cluster']
        keyword = item['keyword']

        if sentiment not in grouped:
            grouped[sentiment] = {}
        if cluster not in grouped[sentiment]:
            grouped[sentiment][cluster] = []

        grouped[sentiment][cluster].append(keyword)

    return render_template('dashboard/clusters.html', grouped=grouped)

def has_keywords(*keyword_lists):
    """Return True if any keyword is more than blank space."""
    return any(str(keyword).strip() for keywords in keyword_lists for keyword in keywords)

@bp.route('/refresh_thematic/<user_id>', methods=['POST'])
@login_required
@participant_access_required('user_id')
def thematic_refresh(user_id):
    # profile.html reads `success` and `message` from every response.
    def failure(message, status=500):
        return jsonify({'success': False, 'error': message, 'message': message}), status

    try:
        if generate is None:
            return failure('LLM dependency is not available')

        keywords_data = current_app.mongo['keywords'].find_one({'user_id': str(user_id)})
        positive_keywords = [item['keyword'] for item in keywords_data.get('positive_keywords', [])] if keywords_data else []

        negative_keywords = [item['keyword'] for item in keywords_data.get('negative_keywords', [])] if keywords_data else []

        if not has_keywords(positive_keywords, negative_keywords):
            return failure('There are no keywords to find themes in yet.', 400)

        thematic_data = generate(str(user_id), positive_keywords, negative_keywords, current_app.mongo['thematic_analysis'])
        current_app.logger.info("Refreshed thematic data:")

        return jsonify({
            'success': True,
            'message': 'Thematics refreshed successfully',
            'thematic_data': thematic_data
        }), 200
    except Exception:
        current_app.logger.exception("Error regenerating thematics")
        return failure('Failed to refresh thematics')


def _previous_prediction(posts, owner, timestamp, post_id):
    """Return the closest eligible entry before the (UTC timestamp, ID) cursor."""
    eligible = {
        'user_id': owner,
        'corrected_label': None,
        'chime_analysis.label': {'$in': list(CHIME_LABELS)},
        'caption': {'$regex': r'\S'},
    }
    # BSON dates have millisecond precision. If an ISO cursor falls between
    # milliseconds, all dates in the truncated millisecond precede it.
    if timestamp.microsecond % 1000:
        before = {'timestamp': {'$lte': timestamp}}
    else:
        before = {'$or': [
            {'timestamp': {'$lt': timestamp}},
            {'timestamp': timestamp, '_id': {'$lt': post_id}},
        ]}
    fields = {'timestamp': 1, 'caption': 1, 'chime_analysis.label': 1}
    post = posts.find_one(
        {**eligible, **before}, fields, sort=[('timestamp', -1), ('_id', -1)]
    )

    # MongoDB date comparisons exclude strings. Offsets make lexical ordering
    # unreliable, so compare only legacy timestamps in Python.
    cursor = (timestamp, post_id)
    date = _post_time(post['timestamp']) if post else None
    best = (date, post['_id']) if date is not None else None
    strings = {**eligible, 'timestamp': {'$type': 'string'}}
    for candidate in posts.find(strings, fields):
        instant = _post_time(candidate['timestamp'])
        if instant is None:
            continue
        key = (instant, candidate['_id'])
        if key < cursor and (best is None or key > best):
            best = key
            post = candidate

    if best is None:
        return None
    post['timestamp'] = best[0]
    return post


@bp.route('/review_chime')
@login_required
def review_chime():
    """Show one earlier prediction without rebuilding the profile charts."""
    if current_user.role != 'participant':
        abort(403)

    before = request.args.get('before')
    if not ObjectId.is_valid(before):
        abort(404)

    posts = current_app.mongo['posts']
    owner = current_user.participant_id
    anchor = posts.find_one({'user_id': owner, '_id': ObjectId(before)}, {'timestamp': 1})
    timestamp = _post_time(anchor.get('timestamp')) if anchor else None
    if timestamp is None:
        abort(404)

    post = _previous_prediction(posts, owner, timestamp, anchor['_id'])
    return render_template(
        'dashboard/review_chime.html', post=post, labels=CHIME_LABELS,
        hourly_limit=MAX_CORRECTIONS_PER_HOUR,
    )


@bp.route('/correct_chime', methods=['POST'])
@login_required
def correct_chime():
    # Only participants correct their own posts; providers and admins only view.
    if getattr(current_user, 'role', None) != 'participant':
        return jsonify({'success': False, 'error': 'Forbidden: only participants can correct posts'}), 403

    data = request.get_json()
    if not isinstance(data, dict):
        return jsonify({'success': False, 'error': 'Invalid request body'}), 400

    post_id = data.get('post_id')
    corrected_label = data.get('corrected_label')
    first_review = data.get('first_review', False)
    if not isinstance(first_review, bool):
        return jsonify({'success': False, 'error': 'first_review must be a boolean'}), 400

    if not all([post_id, corrected_label]):
        return jsonify({'success': False, 'error': 'Missing fields'}), 400
    
    # SECURITY: Validate ObjectId format
    try:
        post_object_id = ObjectId(post_id)
    except (InvalidId, TypeError):
        return jsonify({'success': False, 'error': 'Invalid post ID format'}), 400
    
    # SECURITY: Validate label is in allowed set
    if not isinstance(corrected_label, str) or corrected_label not in VALID_CHIME_LABELS:
        return jsonify({'success': False, 'error': 'Invalid label value'}), 400
    
    mongo = current_app.mongo['posts']
    
    # SECURITY: Rate limiting - max corrections per user per hour
    # Count correction events, not posts: re-correcting one post must count each time.
    one_hour_ago = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(hours=1)
    recent = next(iter(mongo.aggregate([
        {'$match': {
            'user_id': current_user.participant_id,
            'correction_history.timestamp': {'$gte': one_hour_ago},
        }},
        {'$unwind': '$correction_history'},
        {'$match': {'correction_history.timestamp': {'$gte': one_hour_ago}}},
        {'$count': 'n'},
    ])), None)
    recent_corrections = recent['n'] if recent else 0

    if recent_corrections >= MAX_CORRECTIONS_PER_HOUR:
        return jsonify({'success': False, 'error': 'Rate limit exceeded. Try again later.'}), 429
    
    # Step 1: ALWAYS save the correction to the queue first
    now = datetime.datetime.now(datetime.timezone.utc)
    query = {'_id': post_object_id, 'user_id': current_user.participant_id}
    if first_review:
        # A stale review page must not overwrite feedback from another tab.
        query['corrected_label'] = None
    result = mongo.update_one(
        query,
        {
            '$set': {
                'corrected_label': corrected_label,  # Current correction
                'is_fl_processed': False,  # Added to queue
                'correction_timestamp': now
            },
            '$push': {
                # AUDIT TRAIL: Keep history of all corrections for auditing
                'correction_history': {
                    'label': corrected_label,
                    'timestamp': now,
                    'user_id': current_user.get_id()
                }
            }
        }
    )
    
    if result.modified_count > 0:
        # Step 2: Check if we should trigger training (non-blocking)
        _maybe_trigger_fl_training(current_app._get_current_object())
        return jsonify({'success': True})
    if first_review:
        return jsonify({'success': False, 'error': 'Entry no longer available for review.'}), 409
    return jsonify({'success': False, 'error': 'Post not found or no change'}), 404


def _maybe_trigger_fl_training(app):
    """
    Check queue size and trigger training if threshold is met.
    Uses atomic database lock to ensure only ONE training runs at a time.
    If lock is busy, the correction is already saved - it will be processed next round.
    """
    FL_BATCH_SIZE = app.config.get('FL_BATCH_SIZE', 50)
    LOCK_TIMEOUT_HOURS = 2  # If lock is older than this, assume it's stale
    STALE_CLAIM_HOURS = 1  # Keep in step with the stale-claim cleanup in fl_worker.py
    
    with app.app_context():
        mongo = app.mongo
        
        # Quick count check. Claims left behind by a stopped round count too: the worker
        # puts them back in the queue, but only once a new round has been started.
        stale_claim_threshold = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(hours=STALE_CLAIM_HOURS)
        pending_count = mongo['posts'].count_documents({
            'corrected_label': {'$exists': True},
            '$or': [
                {'is_fl_processed': False},
                {'is_fl_processed': 'processing', 'processing_started_at': {'$lt': stale_claim_threshold}}
            ]
        })
        
        if pending_count < FL_BATCH_SIZE:
            return  # Not enough corrections yet, exit quickly
        
        # Try to acquire atomic lock
        # Only ONE request can successfully flip is_running from False to True
        lock_collection = mongo['fl_training_lock']
        
        # Ensure lock document exists (first-time setup)
        lock_collection.update_one(
            {'_id': 'singleton'},
            {'$setOnInsert': {'is_running': False}},
            upsert=True
        )
        
        # SECURITY: Check for stale lock (stuck for more than LOCK_TIMEOUT_HOURS)
        stale_threshold = datetime.datetime.now(datetime.timezone.utc)  - datetime.timedelta(hours=LOCK_TIMEOUT_HOURS)
        lock_collection.update_one(
            {'_id': 'singleton', 'is_running': True, 'started_at': {'$lt': stale_threshold}},
            {'$set': {'is_running': False, 'stale_reset_at': datetime.datetime.now(datetime.timezone.utc)}}
        )
        
        # Atomically try to acquire lock
        lock_result = lock_collection.find_one_and_update(
            {'_id': 'singleton', 'is_running': False},
            {'$set': {'is_running': True, 'started_at': datetime.datetime.now(datetime.timezone.utc)}},
            return_document=False  # Return the OLD document
        )
        
        if lock_result is None or lock_result.get('is_running', True):
            # Lock is busy - another training is running
            # Our correction is already saved in queue, it will be processed next round
            return
        
        # We got the lock! Start training in background thread
        def run_training_with_lock():
            # Wrap entire function in app_context since this runs in a separate thread
            with app.app_context():
                try:
                    # Import here to avoid circular dependency (fl_worker imports create_app)
                    from dreams_app.app.fl_worker import run_federated_round
                    run_federated_round(app=app)
                except Exception as e:
                    # Log the error since daemon threads fail silently
                    import logging
                    logging.error(f"FL Training failed in background thread: {str(e)}", exc_info=True)
                finally:
                    # Always release lock when done (success or failure)
                    mongo['fl_training_lock'].update_one(
                        {'_id': 'singleton'},
                        {'$set': {'is_running': False, 'finished_at':datetime.datetime.now(datetime.timezone.utc)}}


                    )
        
        thread = threading.Thread(target=run_training_with_lock, daemon=True)
        thread.start()