from io import BytesIO
from pathlib import Path

def extract_text(data: bytes, filename: str) -> str:
    ext = Path(filename).suffix.lower()
    if ext == ".txt":
        for encoding in ("utf-8-sig", "utf-16", "latin-1"):
            try:
                return data.decode(encoding)
            except UnicodeDecodeError:
                pass
        raise ValueError("Could not decode TXT file.")
    if ext == ".pdf":
        try:
            import pymupdf as fitz
        except ImportError as exc:
            raise RuntimeError("Install PyMuPDF: pip install pymupdf") from exc
        doc = fitz.open(stream=data, filetype="pdf")
        return "\n\n".join(page.get_text("text") for page in doc)
    if ext == ".docx":
        try:
            from docx import Document
        except ImportError as exc:
            raise RuntimeError("Install python-docx: pip install python-docx") from exc
        doc = Document(BytesIO(data))
        parts = [p.text for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                parts.append(" | ".join(cell.text.strip() for cell in row.cells))
        return "\n\n".join(parts)
    raise ValueError("Supported formats: PDF, DOCX and TXT.")
