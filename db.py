# db.py
import os
import datetime
from motor.motor_asyncio import AsyncIOMotorClient
from pymongo import MongoClient

# MongoDB connection URI (set this in your environment, e.g. "mongodb://localhost:27017")
MONGODB_URI = os.getenv("MONGODB_URI", "mongodb://localhost:27017")

# ---------------------- Async (Motor) client for Agent usage ----------------------
async_client = AsyncIOMotorClient(MONGODB_URI)
async_db = async_client["complaints_db"]
async_complaints = async_db["complaints"]

# ---------------------- Sync (PyMongo) client for Flask endpoint -------------------
sync_client = MongoClient(MONGODB_URI)
sync_db = sync_client["complaints_db"]
sync_complaints = sync_db["complaints"]

# Helper to convert a Motor/​PyMongo document's ObjectId + timestamp to JSON-serializable dict
def serialize_complaint(doc):
    return {
        "id": str(doc["_id"]),
        "description": doc["description"],
        "status": doc["status"],
        "timestamp": doc["timestamp"].isoformat()
    }
