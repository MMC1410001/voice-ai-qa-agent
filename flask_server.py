from dotenv import load_dotenv
import os
import uuid
import logging
from flask import Flask, jsonify, request, make_response
from flask_cors import CORS 
from livekit import api

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("flask-server")

LIVEKIT_API_KEY = os.getenv("LIVEKIT_API_KEY")
LIVEKIT_API_SECRET = os.getenv("LIVEKIT_API_SECRET")

if not LIVEKIT_API_KEY or not LIVEKIT_API_SECRET:
    raise RuntimeError("LIVEKIT_API_KEY and LIVEKIT_API_SECRET must be set")

app = Flask(__name__)
CORS(app, resources={r"*": {"origins": "*"}})

@app.route('/getToken', methods=['GET', 'OPTIONS'])
def get_token():
    if request.method == 'OPTIONS':
        response = make_response()
        response.headers['Access-Control-Allow-Origin'] = '*'
        response.headers['Access-Control-Allow-Methods'] = 'GET,OPTIONS'
        response.headers['Access-Control-Allow-Headers'] = 'Content-Type,Authorization'
        return response

    identity = request.args.get('identity', f"user-{uuid.uuid4()}")
    name = request.args.get('name', "User")
    email = request.args.get('email', "user@example.com")
    room_name = request.args.get('room', f"room-{uuid.uuid4().hex[:8]}")

    token = api.AccessToken(LIVEKIT_API_KEY, LIVEKIT_API_SECRET) \
        .with_identity(identity) \
        .with_name(name) \
        .with_grants(api.VideoGrants(
            room_join=True,
            room=room_name,
            can_publish=True,
            can_subscribe=True,
            can_publish_data=True
        ))
    
    # Add email as participant metadata (simplest approach)
    import json
    token.with_metadata(json.dumps({"email": email}))
    
    jwt = token.to_jwt()

    response = jsonify({
        "room": room_name, 
        "token": jwt,
        "email": email,
        "identity": identity,
        "name": name
    })
    response.headers['Access-Control-Allow-Origin'] = '*'
    return response

@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "ok", "message": "Flask server is running"})

if __name__ == "__main__":
    from waitress import serve
    logger.info("Starting Flask server on port 8083")
    serve(app, host="0.0.0.0", port=8083)
