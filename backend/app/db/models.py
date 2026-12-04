"""SQLAlchemy 2.0 models: conversations and turns (portable between PostgreSQL and SQLite)."""

from datetime import datetime

from sqlalchemy import JSON, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class Conversation(Base):
    __tablename__ = "conversations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    session_id: Mapped[str] = mapped_column(String(64), index=True)
    title: Mapped[str] = mapped_column(String(200))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    turns: Mapped[list["Turn"]] = relationship(back_populates="conversation", order_by="Turn.id",
                                               cascade="all, delete-orphan")


class Turn(Base):
    __tablename__ = "turns"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    conversation_id: Mapped[str] = mapped_column(ForeignKey("conversations.id", ondelete="CASCADE"), index=True)
    question: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(40))
    markdown: Mapped[str] = mapped_column(Text, default="")
    answer: Mapped[dict] = mapped_column(JSON)
    # the Analyst's own history entry for answered turns (question, markdown, results); SQL NULL otherwise
    history_entry: Mapped[dict | None] = mapped_column(JSON(none_as_null=True), nullable=True)
    seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    tokens: Mapped[dict | None] = mapped_column(JSON(none_as_null=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    conversation: Mapped[Conversation] = relationship(back_populates="turns")
