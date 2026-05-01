import os
import numpy as np
import cv2
import base64
import warnings
from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv
import spotipy
from spotipy.exceptions import SpotifyException
from spotipy.oauth2 import SpotifyClientCredentials
from deepface import DeepFace

# Suppress TensorFlow warnings
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# Load environment variables
load_dotenv()

app = Flask(__name__)
app.config['JSON_SORT_KEYS'] = False

# Spotify API setup
sp = spotipy.Spotify(
    auth_manager=SpotifyClientCredentials(
        client_id=os.getenv("CLIENT_ID"),
        client_secret=os.getenv("CLIENT_SECRET")
    )
)

# Emotion mapping
EMOTION_KEYWORDS = {
    "happy": "upbeat energetic party",
    "sad": "sad melancholic emotional",
    "angry": "aggressive intense powerful",
    "neutral": "calm relaxing chill",
    "fear": "suspenseful dramatic tension",
    "disgust": "experimental avant-garde",
    "surprise": "uplifting playful fun"
}

# ----------------------------
# Emotion Detection
# ----------------------------
def detect_emotion_from_frame(frame):
    """Detect emotion from a frame using DeepFace"""
    try:
        if frame is None or frame.size == 0:
            print("Invalid frame")
            return "neutral"
        
        # Ensure frame is in BGR format
        if len(frame.shape) == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        
        # Resize if needed (too small or too large)
        if frame.shape[0] < 50 or frame.shape[1] < 50:
            print("Frame too small")
            return "neutral"
        
        # Analyze emotion
        result = DeepFace.analyze(
            frame,
            actions=['emotion'],
            enforce_detection=False,
            silent=True
        )
        
        if result and len(result) > 0:
            emotion = result[0].get("dominant_emotion", "neutral")
            print(f"Detected emotion: {emotion}")
            return emotion
        else:
            return "neutral"
    except Exception as e:
        print(f"Emotion detection error: {type(e).__name__}: {e}")
        return "neutral"


@app.route("/detect_emotion", methods=["POST"])
def detect_emotion():
    """Process uploaded image for emotion detection"""
    file = request.files.get("image")

    if not file:
        return jsonify({"emotion": "neutral", "error": "No image provided"})

    try:
        npimg = np.frombuffer(file.read(), np.uint8)
        frame = cv2.imdecode(npimg, cv2.IMREAD_COLOR)
        emotion = detect_emotion_from_frame(frame)
        return jsonify({"emotion": emotion, "success": True})
    except Exception as e:
        print(f"Error: {e}")
        return jsonify({"emotion": "neutral", "error": str(e), "success": False})


@app.route("/detect_webcam", methods=["POST"])
def detect_webcam():
    """Process webcam frame for emotion detection"""
    try:
        data = request.json
        image_data = data.get("image")
        
        if not image_data:
            return jsonify({"emotion": "neutral", "error": "No image data", "success": False})
        
        # Decode base64 image
        try:
            # Handle both data URL and raw base64
            if "," in str(image_data):
                image_data = image_data.split(",")[1]
            
            # Decode base64
            img_bytes = base64.b64decode(image_data)
            npimg = np.frombuffer(img_bytes, dtype=np.uint8)
            frame = cv2.imdecode(npimg, cv2.IMREAD_COLOR)
            
            if frame is None:
                print("Failed to decode image")
                return jsonify({"emotion": "neutral", "error": "Failed to decode image", "success": False})
            
            print(f"Frame shape: {frame.shape}")
            emotion = detect_emotion_from_frame(frame)
            return jsonify({"emotion": emotion, "success": True})
        except Exception as decode_err:
            print(f"Base64 decode error: {decode_err}")
            return jsonify({"emotion": "neutral", "error": f"Decode error: {decode_err}", "success": False})
    except Exception as e:
        print(f"Webcam detection error: {type(e).__name__}: {e}")
        return jsonify({"emotion": "neutral", "error": str(e), "success": False})


# ----------------------------
# Spotify Playlist/Track Function
# ----------------------------
def get_tracks(emotion, language):
    """Get tracks based on emotion and language with multiple fallback strategies"""
    try:
        tracks = []
        keywords = EMOTION_KEYWORDS.get(emotion, emotion).lower()
        
        # Strategy 1: Try keyword + language
        print(f"[Search 1] Trying: '{keywords} {language}'")
        results = sp.search(q=f"{keywords} {language}", type="track", limit=10)
        
        if results["tracks"]["items"] and len(results["tracks"]["items"]) > 0:
            print(f"[Search 1] ✓ Found {len(results['tracks']['items'])} tracks")
            for track in results["tracks"]["items"][:5]:
                try:
                    track_data = {
                        "name": track["name"],
                        "artist": track["artists"][0]["name"] if track["artists"] else "Unknown",
                        "url": track["external_urls"]["spotify"],
                        "image": track["album"]["images"][0]["url"] if track["album"]["images"] else None,
                        "uri": track["uri"]
                    }
                    tracks.append(track_data)
                except Exception as track_err:
                    print(f"Error processing track: {track_err}")
                    continue
        
        # Strategy 2: If no results, try just the keyword
        if len(tracks) == 0:
            print(f"[Search 2] Trying: '{keywords}' (keyword only)")
            results = sp.search(q=keywords, type="track", limit=10)
            
            if results["tracks"]["items"] and len(results["tracks"]["items"]) > 0:
                print(f"[Search 2] ✓ Found {len(results['tracks']['items'])} tracks")
                for track in results["tracks"]["items"][:5]:
                    try:
                        track_data = {
                            "name": track["name"],
                            "artist": track["artists"][0]["name"] if track["artists"] else "Unknown",
                            "url": track["external_urls"]["spotify"],
                            "image": track["album"]["images"][0]["url"] if track["album"]["images"] else None,
                            "uri": track["uri"]
                        }
                        tracks.append(track_data)
                    except Exception as track_err:
                        print(f"Error processing track: {track_err}")
                        continue
        
        # Strategy 3: If still no results, try just the emotion word
        if len(tracks) == 0:
            print(f"[Search 3] Trying: '{emotion}' (emotion only)")
            results = sp.search(q=emotion, type="track", limit=10)
            
            if results["tracks"]["items"] and len(results["tracks"]["items"]) > 0:
                print(f"[Search 3] ✓ Found {len(results['tracks']['items'])} tracks")
                for track in results["tracks"]["items"][:5]:
                    try:
                        track_data = {
                            "name": track["name"],
                            "artist": track["artists"][0]["name"] if track["artists"] else "Unknown",
                            "url": track["external_urls"]["spotify"],
                            "image": track["album"]["images"][0]["url"] if track["album"]["images"] else None,
                            "uri": track["uri"]
                        }
                        tracks.append(track_data)
                    except Exception as track_err:
                        print(f"Error processing track: {track_err}")
                        continue
        
        # Strategy 4: If still nothing, try generic popular music
        if len(tracks) == 0:
            print(f"[Search 4] Trying: 'popular' (generic fallback)")
            results = sp.search(q="popular music", type="track", limit=10)
            
            if results["tracks"]["items"] and len(results["tracks"]["items"]) > 0:
                print(f"[Search 4] ✓ Found {len(results['tracks']['items'])} tracks")
                for track in results["tracks"]["items"][:5]:
                    try:
                        track_data = {
                            "name": track["name"],
                            "artist": track["artists"][0]["name"] if track["artists"] else "Unknown",
                            "url": track["external_urls"]["spotify"],
                            "image": track["album"]["images"][0]["url"] if track["album"]["images"] else None,
                            "uri": track["uri"]
                        }
                        tracks.append(track_data)
                    except Exception as track_err:
                        print(f"Error processing track: {track_err}")
                        continue
        
        print(f"[Final Result] Total tracks found: {len(tracks)}")
        return tracks, None
        
    except SpotifyException as e:
        print(f"❌ Spotify API error in track search: {type(e).__name__}: {e}")
        return [], str(e)
    except Exception as e:
        print(f"❌ Track search error: {type(e).__name__}: {e}")
        return [], str(e)


def get_playlist(emotion, language):
    """Get playlist based on emotion and language"""
    try:
        keywords = EMOTION_KEYWORDS.get(emotion, emotion).lower()
        
        # Try to find a specific playlist
        print(f"[Playlist Search] Trying: '{keywords} {language}'")
        results = sp.search(q=f"{keywords} {language}", type="playlist", limit=5)
        
        if results["playlists"]["items"] and len(results["playlists"]["items"]) > 0:
            playlist = results["playlists"]["items"][0]
            print(f"[Playlist Found] {playlist['name']}")
            return {
                "type": "playlist",
                "name": playlist["name"],
                "url": playlist["external_urls"]["spotify"],
                "image": playlist["images"][0]["url"] if playlist["images"] else None,
                "uri": playlist["uri"]
            }, None
        
        # Fallback: try without language
        print(f"[Playlist Fallback] Trying: '{emotion}'")
        results = sp.search(q=emotion, type="playlist", limit=5)
        
        if results["playlists"]["items"] and len(results["playlists"]["items"]) > 0:
            playlist = results["playlists"]["items"][0]
            print(f"[Playlist Found] {playlist['name']}")
            return {
                "type": "playlist",
                "name": playlist["name"],
                "url": playlist["external_urls"]["spotify"],
                "image": playlist["images"][0]["url"] if playlist["images"] else None,
                "uri": playlist["uri"]
            }, None

        return None, None
    except SpotifyException as e:
        print(f"❌ Spotify API error in playlist search: {type(e).__name__}: {e}")
        return None, str(e)
    except Exception as e:
        print(f"❌ Playlist search error: {type(e).__name__}: {e}")
        return None, str(e)


# ----------------------------
# Routes
# ----------------------------
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/recommend", methods=["POST"])
def recommend():
    """Form-based recommendation"""
    emotion = request.form.get("emotion", "neutral")
    language = request.form.get("language", "english")

    playlist, playlist_error = get_playlist(emotion, language)
    tracks, tracks_error = get_tracks(emotion, language) if not playlist else ([], None)
    error_message = tracks_error or playlist_error

    return render_template(
        "index.html",
        emotion=emotion,
        playlist=playlist,
        tracks=tracks,
        spotify_error=error_message
    )


@app.route("/get_recommendations", methods=["POST"])
def get_recommendations():
    """API endpoint for getting recommendations based on emotion"""
    try:
        data = request.json
        emotion = data.get("emotion", "neutral")
        language = data.get("language", "english")

        print(f"\n[API Request] Emotion: {emotion}, Language: {language}")
        
        # Always get tracks (more reliable than playlists)
        tracks, tracks_error = get_tracks(emotion, language)
        
        # Try to get playlist as secondary option
        playlist = None
        playlist_error = None
        if len(tracks) == 0:
            print("[Info] No tracks found, trying playlist...")
            playlist, playlist_error = get_playlist(emotion, language)
        
        error_message = tracks_error or playlist_error
        success = error_message is None

        print(f"[API Response] Found {len(tracks)} tracks, playlist: {playlist is not None}, error: {error_message}")

        return jsonify({
            "emotion": emotion,
            "language": language,
            "playlist": playlist,
            "tracks": tracks,
            "success": success,
            "message": error_message if error_message else f"Found {len(tracks)} recommendations",
            "error": error_message
        })
    except Exception as e:
        print(f"❌ Error getting recommendations: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            "emotion": "neutral",
            "playlist": None,
            "tracks": [],
            "error": str(e),
            "success": False,
            "message": f"Error: {e}"
        })


if __name__ == "__main__":
    print("[✓] Starting Emotion Music AI Server")
    print("[✓] Endpoints available:")
    print("    - GET  /              (Homepage)")
    print("    - POST /detect_emotion (Upload image)")
    print("    - POST /detect_webcam  (Webcam emotion detection)")
    print("    - POST /recommend      (Form-based recommendation)")
    print("    - POST /get_recommendations (JSON API)")
    print("[✓] Server running on http://127.0.0.1:5000")
    print("[✓] Emotion keywords configured:", list(EMOTION_KEYWORDS.keys()))
    app.run(debug=True, use_reloader=False)