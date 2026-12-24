from dotenv import load_dotenv
import os
import uuid
import logging
import asyncio
import requests
import urllib.parse
import yaml
import random
import json
import threading
from datetime import date, datetime, timezone
from typing import Dict, Optional
from flask import Flask, jsonify, request, make_response
from flask_cors import CORS
from livekit import agents, rtc, api
from livekit.agents import AgentSession, Agent, RoomInputOptions, function_tool, stt as agents_stt
from livekit.agents import JobContext, WorkerOptions, cli
from livekit.plugins import (
    openai,
    noise_cancellation,
    silero,
    google,
    deepgram
)

from pymongo import MongoClient
from rag_tools import search_knowledge_base as rag_search_knowledge_base

load_dotenv()

# --------- Environment & Logging ---------
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
for name in logging.root.manager.loggerDict.keys():
    if name not in ["acmevoice-mr", "flask-server", "acmevoice-acmeqa"]:
        logging.getLogger(name).setLevel(logging.WARNING)

logger = logging.getLogger("acmevoice-mr")
logger.setLevel(logging.INFO)

flask_logger = logging.getLogger("flask-server")
flask_logger.setLevel(logging.INFO)

rag_logger = logging.getLogger("acmevoice-acmeqa")
rag_logger.setLevel(logging.INFO)

LIVEKIT_API_KEY = os.getenv("LIVEKIT_API_KEY")
LIVEKIT_API_SECRET = os.getenv("LIVEKIT_API_SECRET")
DEEPGRAM_API_KEY = os.getenv("DEEPGRAM_API_KEY")

# MongoDB configuration
MONGO_USER = os.getenv("MONGO_USER", "admin")
MONGO_PASS = os.getenv("MONGO_PASS", "AcmeaiPharma@123")
MONGO_HOST = os.getenv("MONGO_HOST", "203.0.113.10")
MONGO_PORT = int(os.getenv("MONGO_PORT", "27017"))
MONGO_DB = os.getenv("MONGO_DB", "service-now")
MONGO_AUTHDB = os.getenv("MONGO_AUTHDB", "admin")
MONGO_COLLECTION = os.getenv("MONGO_COLLECTION", "acmevoice_sessions")

_u = urllib.parse.quote_plus(MONGO_USER)
_p = urllib.parse.quote_plus(MONGO_PASS)
MONGO_URI = f"mongodb://{_u}:{_p}@{MONGO_HOST}:{MONGO_PORT}/{MONGO_DB}?authSource={MONGO_AUTHDB}"

if not LIVEKIT_API_KEY or not LIVEKIT_API_SECRET:
    raise RuntimeError("LIVEKIT_API_KEY and LIVEKIT_API_SECRET must be set as environment variables.")

os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = "accounts_key.json"

# --------- Flask Server Setup ---------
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
    
    # Add email as participant metadata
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

def run_flask_server():
    """Run Flask server in a separate thread"""
    from waitress import serve
    flask_logger.info("Starting Flask server on port 8089")
    serve(app, host="0.0.0.0", port=8091)

# --------- Helper Functions ---------
def _join(base: str, path: str) -> str:
    if base.endswith("/") and path.startswith("/"):
        return base[:-1] + path
    if not base.endswith("/") and not path.startswith("/"):
        return base + "/" + path
    return base + path

def _utcnow() -> datetime:
    return datetime.now(timezone.utc)

def _utc_iso(dt: Optional[datetime] = None) -> str:
    dt = dt or _utcnow()
    return dt.isoformat(timespec="seconds").replace("+00:00", "Z")

def _hms(total_seconds: int) -> str:
    h, rem = divmod(total_seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def save_session_to_mongo(room_name: str, user_name: str, started_at: datetime, transcript: list) -> Optional[str]:
    """Save session data to MongoDB."""
    try:
        with MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000) as client:
            db = client[MONGO_DB]
            collection = db[MONGO_COLLECTION]

            ended_dt = _utcnow()
            duration_seconds = int((ended_dt - started_at).total_seconds())

            doc = {
                "session_id": str(uuid.uuid4()),
                "room": {"name": room_name},
                "agent_identity": os.getenv("AGENT_IDENTITY"),
                "user": {
                    "name": user_name
                },
                "transcript": transcript,
                "started_at": _utc_iso(started_at),
                "ended_at": _utc_iso(ended_dt),
                "duration": {
                    "seconds": duration_seconds,
                    "hms": _hms(duration_seconds),
                },
            }

            res = collection.insert_one(doc)
            logger.info(f"[Mongo] Session saved, _id={res.inserted_id}")
            return str(res.inserted_id)
    except Exception as e:
        logger.error(f"[Mongo] Failed to save session: {e}")
        return None

# --------- Main Agent Class ---------
class Assistant(Agent):
    def __init__(self) -> None:
        logger.info("[ASSISTANT INIT] Creating new Assistant instance")
        self.transcript_log = []
        self.kb_search_count = 0
        self.user_issue = ""
        self.tool_call_count = 0
        self.response_count = 0
        
        # Load prompt from YAML file
        # prompt_file = '/home/appuser/acmevoice_help.yaml'
        prompt_file = os.path.join(os.path.dirname(__file__), "acmevoice_help.yaml")
        try:
            logger.info(f"[ASSISTANT INIT] Loading prompt from {prompt_file}")
            with open(prompt_file, 'r', encoding='utf-8') as f:
                prompt_config = yaml.safe_load(f)
                instructions = prompt_config.get('system', '')
            now = datetime.now()
            today_date = f"{now.strftime('%B')} {now.day}, {now.year}"
            instructions = instructions.replace("{{TODAY_DATE}}", today_date)
            logger.info(f"[ASSISTANT INIT] ✓ Successfully loaded prompt from YAML ({len(instructions)} chars)")
            # logger.info(f"[ASSISTANT INIT] Prompt preview: {instructions[:200]}...")
        except FileNotFoundError:
            logger.error(f"[ASSISTANT INIT] ✗ YAML file not found: {prompt_file}")
            instructions = "You are a helpful assistant for the pharma field force who helps with product queries and doctor pitching"
        except Exception as e:
            logger.error(f"[ASSISTANT INIT] ✗ Failed to load YAML prompt: {e}")
            instructions = "You are a helpful assistant for the pharma field force who helps with product queries and doctor pitching"

        super().__init__(instructions=instructions)
        logger.info("[ASSISTANT INIT] Assistant instance created successfully")

    async def stt_node(self, audio, model_settings):
        result = super().stt_node(audio, model_settings)
        if asyncio.iscoroutine(result):
            result = await result
        async for event in result:
            if isinstance(event, agents_stt.SpeechEvent):
                if event.type == agents_stt.SpeechEventType.FINAL_TRANSCRIPT:
                    text = " ".join(
                        [alt.text for alt in event.alternatives if alt.text]
                    ).strip()
                    if text:
                        logger.info("[STT] %s", text)
            elif isinstance(event, str):
                cleaned = event.strip()
                if cleaned:
                    logger.info("[STT] %s", cleaned)
            yield event

    async def tts_node(self, text, model_settings):
        async def _logged_text():
            async for chunk in text:
                cleaned = chunk.strip()
                if cleaned:
                    logger.info("[TTS] %s", cleaned)
                yield chunk

        result = super().tts_node(_logged_text(), model_settings)
        if asyncio.iscoroutine(result):
            result = await result
        async for frame in result:
            yield frame

    @function_tool()
    async def search_knowledge_base(
        self,
        query: str,
        doctor_name: str = "",
        product_name: str = "",
        visit_date: str = "",
    ) -> str:
        user_email = getattr(self, "user_email", "")
        self.tool_call_count += 1
        self.kb_search_count += 1
        logger.info(
            "[KB TOOL CALL] query=%s email=%s doctor_name=%s product_name=%s visit_date=%s",
            query,
            user_email,
            doctor_name,
            product_name,
            visit_date,
        )
        result = await rag_search_knowledge_base(
            query,
            email=user_email,
            doctor_name=doctor_name,
            product_name=product_name,
            visit_date=visit_date,
        )
        self.transcript_log.append(
            {
                "type": "kb_search",
                "query": query,
                "doctor_name": doctor_name,
                "product_name": product_name,
                "visit_date": visit_date,
                "email": user_email,
                "result": result,
                "timestamp": _utc_iso(),
            }
        )
        return result


async def entrypoint(ctx: agents.JobContext):
    logger.info(f"[ENTRYPOINT] Starting agent for room: {ctx.room.name}")
    
    logger.info("[SESSION] Creating AgentSession...")
    
    # Create assistant instance
    assistant = Assistant()
    logger.info(f"[ASSISTANT] Assistant instance created with ID: {id(assistant)}")
    
    session = AgentSession(
        stt=deepgram.STT(
                model="nova-3",
                language="multi",
                api_key=DEEPGRAM_API_KEY
            ),
        llm=google.LLM(
            model="gemini-2.5-flash",
        ),
        tts=google.TTS(
            voice_name="hi-IN-Chirp3-HD-Laomedeia",
            language="hi-IN",
            # voice_name="en-US-Chirp-HD-F",
            # language="en-US"
        ),
        # tts = google.beta.GeminiTTS(
        # model="gemini-2.5-flash-preview-tts",
        # voice_name="kore",  # Example Hindi voice
        # instructions="Speak in Hinglish or English and should sound like a human",
        # ),
        vad=silero.VAD.load(),
        preemptive_generation=True,
    )
    logger.info("[SESSION] AgentSession created successfully")

    logger.info("[SESSION] Starting session...")
    await session.start(
        room=ctx.room,
        agent=assistant,
        room_input_options=RoomInputOptions(
            noise_cancellation=noise_cancellation.BVCTelephony(), 
        ),
    )
    logger.info("[SESSION] Session started successfully")

    # Get participant information
    logger.info("[PARTICIPANT] Waiting for participant...")
    participant = await ctx.wait_for_participant()
    logger.info(f"[PARTICIPANT] Participant joined: {participant.identity}")
    
    user_name = participant.name or participant.identity
    
    # Get user email from participant metadata
    user_email = "user@example.com"  # default
    try:
        if hasattr(participant, 'metadata') and participant.metadata:
            metadata = json.loads(participant.metadata) if isinstance(participant.metadata, str) else participant.metadata
            user_email = metadata.get('email', 'user@example.com')
        logger.info(f"[USER EMAIL] From participant metadata: {user_email}")
    except Exception as e:
        logger.warning(f"[USER EMAIL] Could not get email from participant metadata: {e}")
    
    # Store email in assistant for later use
    assistant.user_email = user_email
    assistant.user_full_name = None
    
    started_at = _utcnow()
    logger.info(f"[SESSION] Session started at: {_utc_iso(started_at)}")
    logger.info(f"[USER INFO] Name: {user_name}, Email: {user_email}")

    # Shutdown hook to save session
    async def shutdown_hook(reason: str):
        logger.info("=" * 80)
        logger.info(f"[SHUTDOWN] Triggered with reason: {reason}")
        logger.info(f"[SHUTDOWN] Total tool calls made: {assistant.tool_call_count}")
        logger.info(f"[SHUTDOWN] KB searches made: {assistant.kb_search_count}")
        logger.info(f"[SHUTDOWN] Transcript log entries: {len(assistant.transcript_log)}")
        logger.info("=" * 80)
        save_session_to_mongo(ctx.room.name, user_name, started_at, assistant.transcript_log)

    ctx.add_shutdown_callback(shutdown_hook)

    if user_email != "user@example.com":
        email_name = user_email.split('@')[0]
        clean_name = email_name.replace('.', ' ').title()
        # greeting = f"Hello {clean_name}, I am Acmevoice from S kaant. How can I help you today"
        await session.say(f"Hello {clean_name}", allow_interruptions=False)
        await session.say("I am Acmevoice from S kaant", allow_interruptions=False)
        await session.say("How can I help you today", allow_interruptions=False)
    else:
        greeting = "Hello I am Acmevoice from S kaant, How can I help you today"
        await session.say(greeting, allow_interruptions=False)

    logger.info(f"[GREETING] Sending greeting: {greeting}")
    
    # await session.say(greeting, allow_interruptions=False)
    logger.info("[GREETING] Greeting sent successfully")

if __name__ == "__main__":
    room_name = os.getenv("ROOM_NAME", "mr-room")
    agent_identity = os.getenv("AGENT_IDENTITY", f"mr-{uuid.uuid4().hex[:8]}")
    
    logger.info("=" * 80)
    logger.info("[STARTUP] Application starting")
    logger.info(f"[STARTUP] Room name: {room_name}")
    logger.info(f"[STARTUP] Agent identity: {agent_identity}")
    logger.info("=" * 80)

    # Start Flask server in a separate thread
    flask_thread = threading.Thread(target=run_flask_server, daemon=True)
    flask_thread.start()
    logger.info("[STARTUP] Flask server thread started")

    # Run the LiveKit agent
    cli.run_app(
        WorkerOptions(
            entrypoint_fnc=entrypoint,
        )
    )
