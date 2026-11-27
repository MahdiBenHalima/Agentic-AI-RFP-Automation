"""Tender Intelligence — evidence-bound internal proposal drafts.

Run: python -m scripts.proposal_generation_agent --publication 123456-2099 --lot LOT-0001
Never creates a submission-authorized offer. No LLM is needed for deterministic baseline.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import TypedDict

ROOT = Path(__file__).resolve().parents[1]


def load(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f'Required file not found: {path}')
    result = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(result, dict):
        raise ValueError(f'Expected JSON object: {path}')
    return result


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False, suffix='.tmp') as f:
        tmp = Path(f.name)
        json.dump(obj, f, indent=2, ensure_ascii=False)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def norm(text: str) -> str:
    return ' '.join(str(text).split())


def select_requirements(report: dict, lot: str) -> tuple[list[dict], int]:
    selected, unassigned = [], 0
    for req in report.get('requirements', []):
        ids = req.get('lot_ids') or []
        if not ids:
            unassigned += 1
        if lot in ids:
            if req.get('citation_valid') is not True or not req.get('evidence_text') or not req.get('filename') or not req.get('page_number'):
                continue
            selected.append(req)
    return selected, unassigned


def match_for_lot(report: dict, lot: str) -> dict:
    for key in ('results', 'lots', 'lot_results'):
        value = report.get(key)
        if isinstance(value, list):
            for row in value:
                if isinstance(row, dict) and row.get('lot_id') == lot:
                    return row
    return {}


def source_inventory(base: Path) -> dict:
    paths = {
        'rfp': base / 'v4' / 'report.json',
        'coverage': base / 'v4' / 'coverage.json',
        'go_no_go': base / 'matching' / 'go_no_go_decisions.json',
        'matching': base / 'matching' / 'lot_scope_diagnostic.json',
        'audit': base / 'matching' / 'lot_scope_diagnostic_audited.json',
    }
    mandatory = ('rfp', 'go_no_go', 'matching', 'audit')
    for name in mandatory:
        if not paths[name].is_file():
            raise FileNotFoundError(f'{name}: {paths[name]}')
    return {name: {'path': str(path), 'sha256': sha(path), 'data': load(path)} for name, path in paths.items() if path.is_file()}


def build_plan(publication: str, lot: str, inputs: dict) -> dict:
    rfp = inputs['rfp']['data']
    go = match_for_lot(inputs['go_no_go']['data'], lot)
    if not go:
        raise ValueError(f'GO/NO-GO missing for {lot}: cannot create draft')
    matching = match_for_lot(inputs['matching']['data'], lot)
    audit = match_for_lot(inputs['audit']['data'], lot)
    requirements, unassigned = select_requirements(rfp, lot)
    blockers = []
    if not rfp.get('rfp_analysis_complete', False):
        blockers.append('RFP_NOT_VALIDATED')
    if not rfp.get('document_traversal_complete', False):
        blockers.append('RFP_TRAVERSAL_PARTIAL')
    if unassigned:
        blockers.append('UNASSIGNED_REQUIREMENTS')
    if go.get('decision') != 'GO' or go.get('decision_final') is not True:
        blockers.append('GO_NO_GO_NOT_FINAL_APPROVED')
    if audit.get('audit_blocked') is not False:
        blockers.append('AUDIT_NOT_CLEARED')
    if not requirements:
        blockers.append('NO_VERIFIED_LOT_REQUIREMENTS')
    # Exact quotes are lexically checked upstream, but semantic relevance is not certified.
    blockers.append('HUMAN_SEMANTIC_AND_LEGAL_REVIEW_REQUIRED')
    return {
        'schema_version': '1.0', 'publication_number': publication, 'lot_id': lot,
        'generated_at_utc': datetime.now(timezone.utc).isoformat(),
        'status': 'INTERNAL_DRAFT_NOT_FOR_SUBMISSION', 'submission_authorized': False,
        'blockers': list(dict.fromkeys(blockers)),
        'decision': go.get('decision'), 'matching_status': matching.get('status'),
        'audit_blocked': audit.get('audit_blocked'),
        'unresolved': go.get('unresolved', []),
        'rfp_total_chunks': rfp.get('total_chunks'),
        'rfp_processed_chunks': rfp.get('processed_chunks'),
        'rfp_quality_flags': rfp.get('quality_flags', []),
        'requirements': [{
            'description_fr': x['description_fr'], 'requirement_type': x.get('requirement_type', 'OTHER'),
            'mandatory': x.get('mandatory', 'UNKNOWN'), 'eliminatory': x.get('eliminatory', 'UNKNOWN'),
            'evidence_text': x['evidence_text'], 'filename': x['filename'],
            'page_number': x['page_number'], 'block_id': x.get('block_id'),
            'chunk_id': x.get('chunk_id'), 'lot_ids': x.get('lot_ids'),
        } for x in requirements],
        'source_sha256': {k: v['sha256'] for k, v in inputs.items()},
    }


def render_markdown(plan: dict) -> str:
    out = [
        '# Example Company — Proposition technique (BROUILLON INTERNE)',
        '', '**NE PAS SOUMETTRE — Document incomplet et non approuvé.**', '',
        f"**Publication :** {plan['publication_number']}  ",
        f"**Lot :** {plan['lot_id']}  ",
        f"**Décision :** {plan['decision']}  ",
        f"**Matching :** {plan['matching_status']}  ", '',
        '## 1. Objet et périmètre',
        'Cette version présente uniquement les exigences documentaires attribuées explicitement au lot et vérifiées textuellement. Aucun engagement commercial n’est proposé.', '',
        '## 2. Exigences identifiées',
    ]
    if not plan['requirements']:
        out.append('Aucune exigence citée et attribuée à ce lot n’est disponible dans les données partielles. À compléter après analyse documentaire.')
    for i, r in enumerate(plan['requirements'], 1):
        out += [f"### EX-{i:03d} — {r['requirement_type']}",
                r['description_fr'], '',
                f"**Source :** {r['filename']}, page {r['page_number']}, bloc `{r['block_id']}`.",
                f"**Citation originale :** « {r['evidence_text']} »", '',
                '**Réponse Example Company :** À confirmer par un responsable métier sur preuves internes vérifiées.', '']
    out += ['## 3. Moyens, références et engagements',
            'À compléter après vérification des compétences, références, ressources et habilitations réelles d’Example Company.', '',
            '## 4. Planning et livrables', 'À compléter et approuver.', '',
            '## 5. Offre financière', 'Aucun prix, coût, marge ou engagement financier n’a été généré.', '',
            '## 6. Contrôles bloquants']
    out.extend(f'- {x}' for x in plan['blockers'])
    out += ['', '## 7. Informations manquantes']
    out.extend(f'- {x}' for x in plan['unresolved'])
    out += ['', '## 8. Approbation',
            'Revue technique, commerciale, juridique et décision humaine requises avant toute utilisation externe.', '']
    return '\n'.join(out)


def export_docx(plan: dict, target: Path) -> None:
    from docx import Document
    from docx.shared import Cm, Pt
    doc = Document(); sec = doc.sections[0]
    sec.top_margin = Cm(2.3); sec.bottom_margin = Cm(2.3)
    normal = doc.styles['Normal']; normal.font.name = 'Calibri'; normal.font.size = Pt(10)
    for line in render_markdown(plan).splitlines():
        if line.startswith('### '): doc.add_heading(line[4:], level=3)
        elif line.startswith('## '): doc.add_heading(line[3:], level=2)
        elif line.startswith('# '): doc.add_heading(line[2:], level=1)
        elif line.startswith('- '): doc.add_paragraph(line[2:], style='List Bullet')
        elif line.strip(): doc.add_paragraph(line.replace('**', '').replace('`', ''))
    doc.save(target)


def export_pdf(plan: dict, target: Path) -> None:
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from xml.sax.saxutils import escape
    font_path = Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
    if not font_path.is_file():
        # On Windows use a commonly available Unicode font if installed.
        font_path = Path('C:/Windows/Fonts/arial.ttf')
    if not font_path.is_file():
        raise RuntimeError('Unicode TTF font unavailable; PDF export disabled to avoid corrupt accents')
    pdfmetrics.registerFont(TTFont('RFPUnicode', str(font_path)))
    styles = getSampleStyleSheet()
    for name in ('Normal', 'Heading1', 'Heading2', 'Heading3'):
        styles[name].fontName = 'RFPUnicode'
        styles[name].leading = max(styles[name].leading, 15)
    story = []
    for line in render_markdown(plan).splitlines():
        if not line.strip(): story.append(Spacer(1, 7)); continue
        if line.startswith('# '): style, line = styles['Heading1'], line[2:]
        elif line.startswith('## '): style, line = styles['Heading2'], line[3:]
        elif line.startswith('### '): style, line = styles['Heading3'], line[4:]
        else: style = styles['Normal']
        story.append(Paragraph(escape(line.replace('**', '').replace('`', '')), style))
    SimpleDocTemplate(str(target), pagesize=(595,842), leftMargin=45, rightMargin=45,
                      topMargin=50, bottomMargin=50, title='RFP - BROUILLON INTERNE').build(story)


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description='RFP evidence-bound internal proposal generator')
    parser.add_argument('--publication', required=True, type=str)
    parser.add_argument('--lot', required=True, type=str)
    parser.add_argument('--base', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--format', choices=['json','md','docx','pdf','all'], default='all')
    args = parser.parse_args(argv)
    if not re.fullmatch(r'\d{6}-\d{4}', args.publication): raise ValueError('Invalid publication')
    if not re.fullmatch(r'LOT-\d{4}', args.lot): raise ValueError('Invalid lot ID')
    base = args.base or ROOT / 'data' / 'agent_outputs' / args.publication
    inputs = source_inventory(base)
    plan = build_plan(args.publication, args.lot, inputs)
    dest = args.output or base / 'proposals' / args.lot
    dest.mkdir(parents=True, exist_ok=True)
    # The audit manifest is mandatory even if only a document format is requested.
    atomic_json(dest / 'proposal_manifest.json', plan)
    if args.format in ('md','all'): (dest / 'proposal_draft.md').write_text(render_markdown(plan), encoding='utf-8')
    if args.format in ('docx','all'): export_docx(plan, dest / 'proposal_draft.docx')
    if args.format in ('pdf','all'): export_pdf(plan, dest / 'proposal_draft.pdf')
    summary = {'output': str(dest), 'status': plan['status'], 'requirements': len(plan['requirements']),
               'blockers': plan['blockers'], 'submission_authorized': False}
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


if __name__ == '__main__':
    main()
