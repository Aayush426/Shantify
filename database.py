from sqlmodel import SQLModel, Field, create_engine, Session, select
from typing import Optional
from datetime import datetime

DATABASE_URL = "sqlite:///./shantify.db"
engine = create_engine(DATABASE_URL, echo=False)


# ================================
# 1. CHAT HISTORY TABLE
# ================================
class ChatHistory(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    session_id: str
    sender: str
    text: str
    emotion: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)


# ================================
# 2. CREATE DATABASE
# ================================
def create_db():
    SQLModel.metadata.create_all(engine)


# ================================
# 3. SESSION PROVIDER
# ================================
def get_session():
    with Session(engine) as session:
        yield session


# ================================
# 4. SAVE A MESSAGE
# ================================
def save_message(session_id: str, sender: str, text: str, emotion: Optional[str]):
    with Session(engine) as session:
        msg = ChatHistory(
            session_id=session_id,
            sender=sender,
            text=text,
            emotion=emotion
        )
        session.add(msg)
        session.commit()


# ================================
# 5. LOAD LAST N MESSAGES
# ================================
def get_last_messages(session_id: str, limit: int = 15):
    with Session(engine) as session:
        stmt = (
            select(ChatHistory)
            .where(ChatHistory.session_id == session_id)
            .order_by(ChatHistory.timestamp.desc())
            .limit(limit)
        )
        rows = session.exec(stmt).all()

        # Reverse so oldest appears first
        rows = list(reversed(rows))

        history = ""
        for row in rows:
            history += f"{row.sender}: {row.text}\n"

        return history
