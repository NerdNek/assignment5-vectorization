"""Export the executed notebook's answers and output to a PDF write-up."""
from html import escape
from pathlib import Path
import re

import nbformat
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, CondPageBreak,
)

ROOT = Path(__file__).resolve().parent
NOTEBOOK = ROOT / 'Assignment5_Demo_Report.ipynb'
OUTPUT = ROOT / 'output' / 'pdf' / 'Assignment5_Report.pdf'


def inline(text):
    text = escape(text)
    text = re.sub(r'`([^`]+)`', r'<font name="Courier">\1</font>', text)
    return re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', text)


def main():
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    code_cells = [cell for cell in notebook.cells if cell.cell_type == 'code']
    if any(cell.execution_count is None for cell in code_cells):
        raise ValueError('Run all notebook cells before exporting the report')
    if any(output.output_type == 'error' for cell in code_cells for output in cell.outputs):
        raise ValueError('Fix notebook errors before exporting the report')

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle('Body', fontName='Helvetica', fontSize=10,
                              leading=14, spaceAfter=8))
    styles.add(ParagraphStyle('Result', fontName='Courier', fontSize=8,
                              leading=11, spaceAfter=7, wordWrap='CJK'))
    styles.add(ParagraphStyle('Cell', fontName='Helvetica', fontSize=8,
                              leading=11))
    styles.add(ParagraphStyle('Label', parent=styles['Body'], keepWithNext=True))
    story = []

    def markdown(text):
        lines = text.splitlines()
        index = 0
        while index < len(lines):
            line = lines[index].strip()
            if not line:
                index += 1
                continue
            if line.startswith('|'):
                rows = []
                while index < len(lines) and lines[index].strip().startswith('|'):
                    parts = [part.strip().replace('\\|', '|')
                             for part in lines[index].strip().strip('|').split('|')]
                    if not all(re.fullmatch(r':?-+:?', part) for part in parts):
                        rows.append([Paragraph(inline(part), styles['Cell']) for part in parts])
                    index += 1
                table = Table(rows, colWidths=[528 / len(rows[0])] * len(rows[0]),
                              repeatRows=1, hAlign='LEFT', splitByRow=0)
                table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#eeeeee')),
                    ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                    ('LINEBELOW', (0, 0), (-1, 0), 0.5, colors.grey),
                    ('LINEBELOW', (0, 1), (-1, -1), 0.2, colors.HexColor('#dddddd')),
                    ('LEFTPADDING', (0, 0), (-1, -1), 6),
                    ('RIGHTPADDING', (0, 0), (-1, -1), 6),
                    ('TOPPADDING', (0, 0), (-1, -1), 5),
                    ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
                ]))
                story.extend([table, Spacer(1, 10)])
                continue
            if line.startswith('#'):
                level = len(line) - len(line.lstrip('#'))
                heading = line.lstrip('#').strip()
                if heading.startswith('5. ChromaDB'):
                    story.append(CondPageBreak(300))
                style = styles[{1: 'Title', 2: 'Heading1', 3: 'Heading2'}.get(level, 'Heading3')]
                story.append(Paragraph(inline(heading), style))
            else:
                paragraph = [line]
                while index + 1 < len(lines) and lines[index + 1].strip() and not lines[index + 1].lstrip().startswith(('#', '|', '- ')):
                    index += 1
                    paragraph.append(lines[index].strip())
                style = styles['Label'] if line.startswith('**Query:') else styles['Body']
                story.append(Paragraph(inline(' '.join(paragraph)), style))
            index += 1

    for cell in notebook.cells:
        if cell.cell_type == 'markdown':
            text = cell.source.split('## Cleanup')[0]
            text = '\n'.join(line for line in text.splitlines()
                             if not line.startswith('To run in VS Code'))
            markdown(text)
        elif cell.cell_type == 'code':
            for output in cell.outputs:
                if output.output_type == 'stream':
                    if cell is code_cells[-1]:
                        continue
                    # Library warnings are not report results.
                    if output.name != 'stdout':
                        continue
                    for line in output.text.strip().splitlines():
                        story.append(Paragraph(escape(line), styles['Result']))
                elif 'text/markdown' in output.get('data', {}):
                    markdown(output.data['text/markdown'])

    def footer(canvas, document):
        canvas.saveState()
        canvas.setFont('Helvetica', 8)
        canvas.setFillColor(colors.grey)
        canvas.drawString(42, 27, 'CECS 429/529 | Assignment 5')
        canvas.drawRightString(570, 27, str(document.page))
        canvas.restoreState()

    document = SimpleDocTemplate(
        str(OUTPUT), pagesize=(8.5 * inch, 11 * inch),
        leftMargin=42, rightMargin=42, topMargin=38, bottomMargin=43,
        title='Assignment 5: Vectors and Vector Databases',
        author='',
    )
    document.build(story, onFirstPage=footer, onLaterPages=footer)
    print(OUTPUT)


if __name__ == '__main__':
    main()
