"""
Script Generador de Documentos Oficiales (DOCX y PDF)
Proyecto: Predicción de Siniestros Viales en Cusco (SIS070 - IA - UAC)
Genera informe_final.docx e informe_final.pdf a partir de informe_final.md
"""

import os
import re
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT

from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle


RUTA_MD = os.path.join(os.path.dirname(__file__), "informe_final.md")
RUTA_DOCX = os.path.join(os.path.dirname(__file__), "informe_final.docx")
RUTA_PDF = os.path.join(os.path.dirname(__file__), "informe_final.pdf")


def limpiar_texto(t: str) -> str:
    """Limpia caracteres de formato Markdown básico para texto plano."""
    t = re.sub(r"\*\*(.*?)\*\*", r"\1", t)
    t = re.sub(r"\*(.*?)\*", r"\1", t)
    t = re.sub(r"`(.*?)`", r"\1", t)
    t = re.sub(r"\$(.*?)\$", r"\1", t)
    return t.strip()


# ============================================================================
# 1. GENERACIÓN DE INFORME EN FORMATO WORD (.DOCX)
# ============================================================================

def generar_docx(lineas_md):
    doc = Document()

    # Configuración de márgenes estándar (1 pulgada)
    for section in doc.sections:
        section.top_margin = Inches(1.0)
        section.bottom_margin = Inches(1.0)
        section.left_margin = Inches(1.0)
        section.right_margin = Inches(1.0)

    # Estilos de encabezado
    estilo_normal = doc.styles['Normal']
    estilo_normal.font.name = 'Calibri'
    estilo_normal.font.size = Pt(11)
    estilo_normal.font.color.rgb = RGBColor(30, 41, 59)

    i = 0
    en_tabla = False
    filas_tabla = []

    while i < len(lineas_md):
        linea = lineas_md[i].rstrip()
        
        # Detección de tablas markdown
        if linea.startswith("|") and linea.endswith("|"):
            if not en_tabla:
                en_tabla = True
                filas_tabla = []
            if not re.match(r"^\|[\s\-:]+\|$", linea.replace(" ", "")):
                celdas = [c.strip() for c in linea.strip("|").split("|")]
                filas_tabla.append(celdas)
            i += 1
            continue
        elif en_tabla:
            # Procesar tabla acumulada
            if filas_tabla:
                num_cols = len(filas_tabla[0])
                tabla = doc.add_table(rows=len(filas_tabla), cols=num_cols)
                tabla.alignment = WD_TABLE_ALIGNMENT.CENTER
                tabla.style = 'Table Grid'
                for r_idx, fila in enumerate(filas_tabla):
                    for c_idx, val in enumerate(fila):
                        if c_idx < num_cols:
                            cell = tabla.cell(r_idx, c_idx)
                            cell.text = limpiar_texto(val)
                            p = cell.paragraphs[0]
                            p.paragraph_format.space_before = Pt(3)
                            p.paragraph_format.space_after = Pt(3)
                            if r_idx == 0:
                                for run in p.runs:
                                    run.font.bold = True
                doc.add_paragraph()  # Espacio post-tabla
            en_tabla = False
            filas_tabla = []

        # Títulos
        if linea.startswith("# "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(limpiar_texto(linea[2:]))
            run.font.size = Pt(18)
            run.font.bold = True
            run.font.color.rgb = RGBColor(30, 58, 138)  # Azul UAC
            p.paragraph_format.space_after = Pt(6)
        elif linea.startswith("## "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(limpiar_texto(linea[3:]))
            run.font.size = Pt(14)
            run.font.bold = True
            run.font.color.rgb = RGBColor(71, 85, 105)
            p.paragraph_format.space_after = Pt(12)
        elif linea.startswith("### "):
            p = doc.add_paragraph()
            run = p.add_run(limpiar_texto(linea[4:]))
            run.font.size = Pt(13)
            run.font.bold = True
            run.font.color.rgb = RGBColor(30, 58, 138)
            p.paragraph_format.space_before = Pt(12)
            p.paragraph_format.space_after = Pt(4)
        elif linea.startswith("#### "):
            p = doc.add_paragraph()
            run = p.add_run(limpiar_texto(linea[5:]))
            run.font.size = Pt(11.5)
            run.font.bold = True
            run.font.color.rgb = RGBColor(51, 65, 85)
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(2)
        elif linea.startswith("* ") or linea.startswith("- "):
            p = doc.add_paragraph(style='List Bullet')
            texto_item = limpiar_texto(linea[2:])
            p.add_run(texto_item)
            p.paragraph_format.space_after = Pt(2)
        elif re.match(r"^\d+\.\s", linea):
            p = doc.add_paragraph(style='List Number')
            texto_item = limpiar_texto(re.sub(r"^\d+\.\s", "", linea))
            p.add_run(texto_item)
            p.paragraph_format.space_after = Pt(2)
        elif linea.startswith("---"):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(6)
        elif linea.strip():
            p = doc.add_paragraph()
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.line_spacing = 1.15
            p.add_run(limpiar_texto(linea))

        i += 1

    doc.save(RUTA_DOCX)
    print(f"Documento DOCX generado exitosamente: {RUTA_DOCX}")


# ============================================================================
# 2. GENERACIÓN DE INFORME EN FORMATO PDF
# ============================================================================

def generar_pdf(lineas_md):
    doc = SimpleDocTemplate(
        RUTA_PDF,
        pagesize=letter,
        rightMargin=54, leftMargin=54,
        topMargin=54, bottomMargin=54
    )

    estilos = getSampleStyleSheet()

    estilo_titulo = ParagraphStyle(
        'DocTitulo',
        parent=estilos['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=18,
        leading=22,
        textColor=colors.HexColor('#1e3a8a'),
        alignment=1,
        spaceAfter=6
    )

    estilo_subtitulo = ParagraphStyle(
        'DocSubTitulo',
        parent=estilos['Heading2'],
        fontName='Helvetica-Bold',
        fontSize=13,
        leading=16,
        textColor=colors.HexColor('#475569'),
        alignment=1,
        spaceAfter=12
    )

    estilo_h2 = ParagraphStyle(
        'DocH2',
        parent=estilos['Heading2'],
        fontName='Helvetica-Bold',
        fontSize=12,
        leading=16,
        textColor=colors.HexColor('#1e3a8a'),
        spaceBefore=12,
        spaceAfter=4
    )

    estilo_body = ParagraphStyle(
        'DocBody',
        parent=estilos['BodyText'],
        fontName='Helvetica',
        fontSize=9.5,
        leading=13.5,
        textColor=colors.HexColor('#1e293b'),
        spaceAfter=6
    )

    estilo_bullet = ParagraphStyle(
        'DocBullet',
        parent=estilo_body,
        leftIndent=15,
        firstLineIndent=-10,
        spaceAfter=3
    )

    story = []
    i = 0
    en_tabla = False
    filas_tabla = []

    while i < len(lineas_md):
        linea = lineas_md[i].rstrip()

        # Tablas
        if linea.startswith("|") and linea.endswith("|"):
            if not en_tabla:
                en_tabla = True
                filas_tabla = []
            if not re.match(r"^\|[\s\-:]+\|$", linea.replace(" ", "")):
                celdas = [c.strip() for c in linea.strip("|").split("|")]
                filas_tabla.append(celdas)
            i += 1
            continue
        elif en_tabla:
            if filas_tabla:
                data_pdf = []
                for r_idx, r in enumerate(filas_tabla):
                    fila_pars = []
                    for c in r:
                        txt = limpiar_texto(c)
                        par_style = ParagraphStyle(
                            'TableTxt',
                            fontName='Helvetica-Bold' if r_idx == 0 else 'Helvetica',
                            fontSize=8,
                            leading=10,
                            textColor=colors.HexColor('#ffffff' if r_idx == 0 else '#1e293b')
                        )
                        fila_pars.append(Paragraph(txt, par_style))
                    data_pdf.append(fila_pars)

                tabla_pdf = Table(data_pdf, colWidths=[180, 80, 80, 75, 75])
                tabla_pdf.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1e3a8a')),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                    ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                    ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                    ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
                    ('TOPPADDING', (0, 0), (-1, -1), 4),
                    ('LEFTPADDING', (0, 0), (-1, -1), 4),
                    ('RIGHTPADDING', (0, 0), (-1, -1), 4),
                    ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#cbd5e1')),
                    ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.HexColor('#f8fafc'), colors.white])
                ]))
                story.append(tabla_pdf)
                story.append(Spacer(1, 8))
            en_tabla = False
            filas_tabla = []

        if linea.startswith("# "):
            story.append(Paragraph(limpiar_texto(linea[2:]), estilo_titulo))
        elif linea.startswith("## "):
            story.append(Paragraph(limpiar_texto(linea[3:]), estilo_subtitulo))
            story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor('#cbd5e1'), spaceAfter=8))
        elif linea.startswith("### "):
            story.append(Paragraph(limpiar_texto(linea[4:]), estilo_h2))
        elif linea.startswith("#### "):
            story.append(Paragraph(limpiar_texto(linea[5:]), estilo_h2))
        elif linea.startswith("* ") or linea.startswith("- "):
            story.append(Paragraph(f"&bull; {limpiar_texto(linea[2:])}", estilo_bullet))
        elif re.match(r"^\d+\.\s", linea):
            story.append(Paragraph(limpiar_texto(linea), estilo_bullet))
        elif linea.startswith("---"):
            story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor('#e2e8f0'), spaceAfter=6, spaceBefore=6))
        elif linea.strip():
            story.append(Paragraph(limpiar_texto(linea), estilo_body))

        i += 1

    doc.build(story)
    print(f"Documento PDF generado exitosamente: {RUTA_PDF}")


def main():
    if not os.path.exists(RUTA_MD):
        print(f"Error: no existe {RUTA_MD}")
        return

    with open(RUTA_MD, "r", encoding="utf-8") as f:
        lineas_md = f.readlines()

    print("Iniciando compilación de informe_final.docx...")
    generar_docx(lineas_md)

    print("Iniciando compilación de informe_final.pdf...")
    generar_pdf(lineas_md)


if __name__ == "__main__":
    main()
