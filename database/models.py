
from datetime import datetime, timezone

from sqlalchemy import (
    String,
    Text,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    JSON,
    UniqueConstraint
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from database.connection import Base


def utc_now():
    return datetime.now(timezone.utc)


class TenderDB(Base):
    __tablename__ = "tenders"

    id: Mapped[int] = mapped_column(
        Integer, primary_key=True
    )

    rfp_id: Mapped[str] = mapped_column(
        String(120), unique=True, index=True
    )

    title: Mapped[str] = mapped_column(String(500))
    organization: Mapped[str | None] = mapped_column(String(300))
    prospect: Mapped[str | None] = mapped_column(String(300))
    sector: Mapped[str | None] = mapped_column(String(200))
    country: Mapped[str | None] = mapped_column(String(100))

    publication_date: Mapped[datetime | None] = mapped_column(
        Date
    )
    deadline: Mapped[datetime | None] = mapped_column(Date)

    budget: Mapped[float | None] = mapped_column(Float)
    currency: Mapped[str | None] = mapped_column(String(10))

    description: Mapped[str] = mapped_column(Text, default="")
    raw_text: Mapped[str] = mapped_column(Text, default="")

    status: Mapped[str] = mapped_column(
        String(30), default="NEW"
    )

    filter_decision: Mapped[str | None] = mapped_column(
        String(30)
    )

    filter_reasons: Mapped[list] = mapped_column(
        JSON, default=list
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        onupdate=utc_now
    )

    requirements: Mapped[list["TenderRequirementDB"]] = relationship(
        back_populates="tender",
        cascade="all, delete-orphan"
    )

    sources: Mapped[list["TenderSourceDB"]] = relationship(
        back_populates="tender",
        cascade="all, delete-orphan"
    )

    events: Mapped[list["TenderProcessingEventDB"]] = relationship(
        back_populates="tender",
        cascade="all, delete-orphan"
    )


class TenderRequirementDB(Base):
    __tablename__ = "tender_requirements"

    id: Mapped[int] = mapped_column(
        Integer, primary_key=True
    )

    tender_id: Mapped[int] = mapped_column(
        ForeignKey("tenders.id", ondelete="CASCADE"),
        index=True
    )

    category: Mapped[str] = mapped_column(String(100))
    description: Mapped[str] = mapped_column(Text)
    importance: Mapped[str] = mapped_column(String(30))

    tender: Mapped["TenderDB"] = relationship(
        back_populates="requirements"
    )


class TenderSourceDB(Base):
    __tablename__ = "tender_sources"

    __table_args__ = (
        UniqueConstraint(
            "tender_id", "source_key",
            name="uq_tender_source_key"
        ),
    )

    id: Mapped[int] = mapped_column(
        Integer, primary_key=True
    )

    tender_id: Mapped[int] = mapped_column(
        ForeignKey("tenders.id", ondelete="CASCADE"),
        index=True
    )

    source_key: Mapped[str] = mapped_column(String(500))
    source: Mapped[str] = mapped_column(String(100))
    source_url: Mapped[str | None] = mapped_column(Text)
    source_file: Mapped[str | None] = mapped_column(Text)

    tender: Mapped["TenderDB"] = relationship(
        back_populates="sources"
    )


class TenderProcessingEventDB(Base):
    __tablename__ = "tender_processing_events"

    id: Mapped[int] = mapped_column(
        Integer, primary_key=True
    )

    tender_id: Mapped[int] = mapped_column(
        ForeignKey("tenders.id", ondelete="CASCADE"),
        index=True
    )

    event_type: Mapped[str] = mapped_column(String(100))
    details: Mapped[dict] = mapped_column(JSON, default=dict)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now
    )

    tender: Mapped["TenderDB"] = relationship(
        back_populates="events"
    )
