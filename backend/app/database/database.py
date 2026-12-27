
import os
from dotenv import load_dotenv
from motor.motor_asyncio import AsyncIOMotorClient

# Load environment variables
load_dotenv()

# MongoDB Atlas connection URI
MONGO_URI = os.getenv("MONGO_URI")

# Database name
DATABASE_NAME = os.getenv("DATABASE_NAME", "guardia")

# Validate MongoDB URI
if not MONGO_URI:
    raise ValueError(
        "MONGO_URI environment variable is missing. "
        "Please configure it in Railway Variables."
    )

# MongoDB Client
client = AsyncIOMotorClient(
    MONGO_URI,
    serverSelectionTimeoutMS=10000,
    connectTimeoutMS=10000,
    retryWrites=True
)

# Database
database = client[DATABASE_NAME]

# Collections
users_collection = database["users"]

contacts_collection = database["contacts"]

locations_collection = database["locations"]

sos_collection = database["sos_alerts"]

camera_detections_collection = database[
    "camera_detections"
]


# Check MongoDB Connection
async def check_database_connection() -> bool:
    """
    Check whether MongoDB Atlas is reachable.
    """

    try:
        await client.admin.command("ping")

        print("MongoDB Atlas connected successfully!")

        return True

    except Exception as error:

        print(
            f"MongoDB connection failed: {error}"
        )

        return False


# Close MongoDB Connection
async def close_database_connection():
    """
    Close MongoDB client connection.
    """

    client.close()

    print("MongoDB connection closed.")
