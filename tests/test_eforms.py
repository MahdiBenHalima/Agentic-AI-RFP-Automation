from datetime import datetime
from document_processing.eforms_parser import parse_datetime_value, parse_eforms
from preprocessing.opportunity_gate import evaluate_opportunity, OpportunityDecision

def test_datetime_with_offset():
    value = parse_datetime_value(
        "2026-12-07+00:00",
        "17:00:59+00:00",
    )

    assert value == datetime.fromisoformat(
        "2026-12-07T17:00:59+00:00"
    )


def test_contract_notice(tmp_path):
    xml = """
    <ContractNotice>
        <PublicationDate>2026-11-11+01:00</PublicationDate>
        <ProcurementProjectLot>
            <ID>LOT-0001</ID>
            <ProcurementProject>
                <Name>Cybersecurity Services</Name>
                <MainCommodityClassification>
                    <ItemClassificationCode>72910000</ItemClassificationCode>
                </MainCommodityClassification>
            </ProcurementProject>
        </ProcurementProjectLot>
    </ContractNotice>
    """

    path = tmp_path / "notice.xml"
    path.write_text(xml, encoding="utf-8")

    notice = parse_eforms(
        path,
        "123456-2026",
    )

    assert len(notice.lots) == 1
    assert notice.lots[0].lot_id == "LOT-0001"
    assert notice.lots[0].cpv_codes == ["72910000"]

    result = evaluate_opportunity(notice)

    assert (
        result.decision
        == OpportunityDecision.POTENTIAL_OPPORTUNITY
    )


def test_contract_award(tmp_path):
    path = tmp_path / "award.xml"

    path.write_text(
        "<ContractAwardNotice/>",
        encoding="utf-8",
    )

    notice = parse_eforms(
        path,
        "123456-2026",
    )

    result = evaluate_opportunity(notice)

    assert (
        result.decision
        == OpportunityDecision.NOT_AN_OPPORTUNITY
    )

