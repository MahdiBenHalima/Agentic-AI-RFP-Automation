
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from database.models import (
    TenderDB,
    TenderRequirementDB,
    TenderSourceDB,
    TenderProcessingEventDB
)
from schemas.tender import Tender
from preprocessing.filters import FilterResult


class TenderRepository:

    def __init__(self, session: Session):
        self.session = session

    def get_by_rfp_id(self, rfp_id: str):
        statement = (
            select(TenderDB)
            .where(TenderDB.rfp_id == rfp_id)
            .options(
                selectinload(TenderDB.requirements),
                selectinload(TenderDB.sources)
            )
        )

        return self.session.scalar(statement)

    def upsert(
        self,
        tender: Tender,
        filter_result: FilterResult | None = None
    ) -> TenderDB:

        db_tender = self.get_by_rfp_id(tender.rfp_id)
        is_new = db_tender is None

        if is_new:
            db_tender = TenderDB(rfp_id=tender.rfp_id)
            self.session.add(db_tender)

        db_tender.title = tender.title
        db_tender.organization = tender.organization
        db_tender.prospect = tender.prospect
        db_tender.sector = tender.sector
        db_tender.country = tender.country

        db_tender.publication_date = tender.publication_date
        db_tender.deadline = tender.deadline
        db_tender.budget = tender.budget
        db_tender.currency = tender.currency

        db_tender.description = tender.description
        db_tender.raw_text = tender.raw_text
        db_tender.status = tender.status.value

        if filter_result is not None:
            db_tender.filter_decision = filter_result.decision.value
            db_tender.filter_reasons = filter_result.reasons

        db_tender.requirements = [
            TenderRequirementDB(
                category=req.category,
                description=req.description,
                importance=req.importance
            )
            for req in tender.requirements
        ]

        self.session.flush()

        source_key = (
            tender.source_url
            or tender.source_file
            or f"{tender.source}:{tender.rfp_id}"
        )

        existing_source = next(
            (
                source for source in db_tender.sources
                if source.source_key == source_key
            ),
            None
        )

        if existing_source is None:
            db_tender.sources.append(
                TenderSourceDB(
                    source_key=source_key,
                    source=tender.source,
                    source_url=tender.source_url,
                    source_file=tender.source_file
                )
            )

        self.session.add(
            TenderProcessingEventDB(
                tender_id=db_tender.id,
                event_type=(
                    "TENDER_CREATED" if is_new
                    else "TENDER_UPDATED"
                ),
                details={
                    "rfp_id": tender.rfp_id,
                    "filter_decision": (
                        filter_result.decision.value
                        if filter_result else None
                    ),
                    "filter_reasons": (
                        filter_result.reasons
                        if filter_result else []
                    )
                }
            )
        )

        self.session.flush()

        return db_tender

    def list_all(self):
        return self.session.scalars(
            select(TenderDB).order_by(TenderDB.rfp_id)
        ).all()

    def list_accepted(self):
        return self.session.scalars(
            select(TenderDB)
            .where(TenderDB.filter_decision == "ACCEPTED")
            .order_by(TenderDB.rfp_id)
        ).all()
