import io
import re
from pathlib import Path
from bs4 import BeautifulSoup
from docx import Document
import fitz
import pytesseract
from PIL import Image
from langchain_text_splitters import RecursiveCharacterTextSplitter

from common.schemas import DocumentPage, DocumentChunk


def clean_text(raw_text: str) -> str:
    if not raw_text:
        return ""
    # 1. Normalize Windows/old-Mac line endings to \n
    text = raw_text.replace("\r\n", "\r").replace("\r", "\n")
    # 2. Remove invisible characters (null bytes, zero-width spaces, soft hyphens, BOM)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u00ad\u200b-\u200f\ufeff]", "", text)
    # 3. Fix hyphenated line breaks (e.g., "exam-\nple" -> "example")
    text = re.sub(r"([A-Za-z])-\s*\n\s*([A-Za-z])", r"\1\2", text)
    # 4. Collapse multiple spaces/tabs on the same line into a single space
    text = re.sub(r"[ \t]+", " ", text)
    # 5. Clean spaces around newlines and collapse 3+ newlines into a clean paragraph break (\n\n)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def ocr_pdf_page(pdf_path: Path | str, page_num: int = 0) -> str:
    """Renders a single 0-indexed PDF page at 300 DPI and extracts text via Tesseract."""
    # Open the pdf
    with fitz.open(pdf_path) as doc:
        if page_num < 0 or page_num >= len(doc):
            raise IndexError(f"page_num {page_num} out of range for PDF with {len(doc)} pages")
        # Load the single target page (0-based index)
        page = doc.load_page(page_num)
        # Render the page to a Pixmap at 300 DPI for clear OCR results
        pix = page.get_pixmap(dpi=300)
        image = Image.open(io.BytesIO(pix.tobytes("png")))
        # Run Tesseract OCR on the rendered image
        text = pytesseract.image_to_string(image, lang="eng")
    return text

def load_file(file_path: Path | str, enable_ocr: bool = True) -> list[DocumentPage]:
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")
    ext = path.suffix.lower()
    file_name = path.name
    pages: list[DocumentPage] = []
    if ext == ".pdf":
        with fitz.open(file_path) as doc:
            for page_idx in range(len(doc)):
                page = doc.load_page(page_idx)
                native_text = clean_text(doc.load_page(page_idx).get_text("text"))
                if len(native_text) < 40 and enable_ocr and len(page.get_images()) > 0:
                    text = clean_text(ocr_pdf_page(file_path, page_idx))
                    is_ocr = True
                else:
                    text = native_text
                    is_ocr = False
                pages.append(
                    DocumentPage(
                        file_name=file_name,
                        file_type="pdf",
                        page_number=page_idx + 1,
                        text=text,
                        is_ocr=is_ocr,
                    )
                )
    elif ext == ".docx":
        doc = Document(str(path))
        blocks = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(c.text.strip() for c in row.cells if c.text.strip())
                if row_text:
                    blocks.append(row_text)
        current_blocks: list[str] = []
        current_word_count = 0
        page_num = 1
        for block in blocks:
            block_words = len(block.split())
            if current_blocks and current_word_count + block_words > 450:
                pages.append(
                    DocumentPage(
                        file_name=file_name,
                        file_type="docx",
                        page_number=page_num,
                        text=clean_text("\n\n".join(current_blocks)),
                        is_ocr=False,
                    )
                )
                page_num += 1
                current_blocks = []
                current_word_count = 0
            current_blocks.append(block)
            current_word_count += block_words
        if current_blocks:
            pages.append(
                DocumentPage(
                    file_name=file_name,
                    file_type="docx",
                    page_number=page_num,
                    text=clean_text("\n\n".join(current_blocks)),
                    is_ocr=False,
                )
            )
    elif ext == ".txt":
        raw = path.read_text(encoding="utf-8", errors="ignore")
        for idx, start in enumerate(range(0, len(raw), 3000), start=1):
            cleaned = clean_text(raw[start: start + 3000])
            if cleaned:
                pages.append(
                    DocumentPage(
                        file_name=file_name,
                        file_type="txt",
                        page_number=idx,
                        text=cleaned,
                        is_ocr=False,
                    )
                )
    elif ext in {".html", ".htm"}:
        raw_html = path.read_text(encoding="utf-8", errors="ignore")
        soup = BeautifulSoup(raw_html, "html.parser")
        for tag in soup(["script", "style", "nav", "header", "footer", "aside", "noscript"]):
            tag.decompose()
        visible_text = soup.get_text(separator="\n")
        for idx, start in enumerate(range(0, len(visible_text), 3000), start=1):
            cleaned = clean_text(visible_text[start: start + 3000])
            if cleaned:
                pages.append(
                    DocumentPage(
                        file_name=file_name,
                        file_type="html",
                        page_number=idx,
                        text=cleaned,
                        is_ocr=False,
                    )
                )
    return pages

def chunk_pages(pages: list[DocumentPage], chunk_size: int, chunk_overlap: int) -> list[DocumentChunk]:
    if chunk_size <= 0 or chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("Require chunk_size > 0 and 0 <= chunk_overlap < chunk_size.")
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap, separators=["\n\n", "\n", ". ", " ", ""])
    chunks: list[DocumentChunk] = []
    for doc in pages:
        if not doc.text.strip():
            continue
        pieces = splitter.split_text(doc.text)
        for idx, piece in enumerate(pieces):
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc.file_name}_p{doc.page_number}_c{idx}",
                    file_name=doc.file_name,
                    page_number=doc.page_number,
                    chunk_index=idx,
                    text=piece,
                )
            )
    return chunks