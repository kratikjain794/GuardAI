
import os
from pathlib import Path
from datetime import datetime, timedelta, timezone

from dotenv import load_dotenv
from jose import JWTError, jwt
from passlib.context import CryptContext


# ==========================================
# ENVIRONMENT CONFIGURATION
# ==========================================

# Project backend directory
BASE_DIR = Path(__file__).resolve().parents[2]

# Load backend/.env for local development
ENV_FILE = BASE_DIR / ".env"

load_dotenv(dotenv_path=ENV_FILE)


# ==========================================
# JWT CONFIGURATION
# ==========================================

SECRET_KEY = os.getenv("SECRET_KEY")

if not SECRET_KEY:
    raise RuntimeError(
        "SECRET_KEY is missing. "
        "Please configure SECRET_KEY in your "
        "deployment environment variables or backend/.env"
    )

ALGORITHM = os.getenv("ALGORITHM", "HS256")

ACCESS_TOKEN_EXPIRE_MINUTES = int(
    os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "30")
)


# ==========================================
# PASSWORD HASHING CONFIGURATION
# ==========================================

password_context = CryptContext(
    schemes=["bcrypt"],
    deprecated="auto",
)


def hash_password(password: str) -> str:
    """
    Hash a plain-text password.
    """
    return password_context.hash(password)


def verify_password(
    plain_password: str,
    hashed_password: str,
) -> bool:
    """
    Verify password against stored hash.
    """
    return password_context.verify(
        plain_password,
        hashed_password,
    )


# ==========================================
# JWT TOKEN GENERATION
# ==========================================

def create_access_token(
    user_id: str,
    email: str,
) -> str:
    """
    Generate JWT access token.
    """

    expires_at = datetime.now(
        timezone.utc
    ) + timedelta(
        minutes=ACCESS_TOKEN_EXPIRE_MINUTES
    )

    payload = {
        "sub": str(user_id),
        "email": email,
        "exp": expires_at,
    }

    token = jwt.encode(
        payload,
        SECRET_KEY,
        algorithm=ALGORITHM,
    )

    return token


# ==========================================
# JWT TOKEN VALIDATION
# ==========================================

def decode_access_token(token: str):
    """
    Decode and validate JWT access token.
    """

    try:
        payload = jwt.decode(
            token,
            SECRET_KEY,
            algorithms=[ALGORITHM],
        )

        return payload

    except JWTError:
        return None
