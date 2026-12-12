"""BookRip OCR Plugin for Thule Local AI CLI.

Provides an AI-callable tool (`bookrip_ocr`) that halts AI text generation and
extracts text from book pages, images, or PDFs using configurable non-AI OCR
engines, AI Vision OCR engines, or a 3-stage Hybrid pipeline:
  1. Regular (non-AI) OCR extracts initial text fast and locally.
  2. A tiny LLM scans the regular OCR output to pinpoint likely OCR mistakes.
  3. An AI Vision OCR model re-reads the page image to repair those flagged mistakes.
"""

from __future__ import annotations

import asyncio
import base64
import importlib.util
import json
import mimetypes
import re
import shlex
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx

PLUGIN_META = {
    "name": "BookRip OCR",
    "slug": "bookrip",
    "version": "1.0.1",
    "author": "Thule Team",
    "description": (
        "Halts AI text generation to extract text from images or PDFs using configurable "
        "non-AI OCR, AI Vision OCR, or Hybrid mode (regular OCR + tiny model mistake finder + AI OCR repair)."
    ),
    "tags": ["ocr", "books", "pdf", "vision", "documents"],
    "dependencies": ["tesseract (optional)", "pdftoppm (optional)"],
}

NON_AI_ENGINES = [
    "tesseract",
    "rapidocr",
    "easyocr",
    "paddleocr",
    "surya",
    "ocrmypdf",
    "pdftotext",
]

AI_OCR_ENGINES = [
    "openai_vision",
    "ollama_vision",
    "deepseek_ocr",
    "olmocr",
    "mistral_ocr",
    "claude_vision",
    "gemini_vision",
]

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp", ".gif"}

_JOB_HISTORY: List[Dict[str, Any]] = []
_TAB_CURSOR: int = 0


def _natural_sort_key(p: Path) -> List[Any]:
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", p.name)]


def _parse_page_spec(pages_spec: str, total_pages: int) -> List[int]:
    """Parse '1-3,5' into sorted 1-based page numbers within [1, total_pages]."""
    raw = (pages_spec or "").strip().lower()
    if not raw or raw == "all":
        return list(range(1, total_pages + 1))
    chosen: set[int] = set()
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            try:
                lo = max(1, int(lo_s.strip()))
                hi = min(total_pages, int(hi_s.strip()))
                for n in range(lo, hi + 1):
                    chosen.add(n)
            except ValueError:
                pass
        else:
            try:
                n = int(part)
                if 1 <= n <= total_pages:
                    chosen.add(n)
            except ValueError:
                pass
    return sorted(chosen) if chosen else list(range(1, total_pages + 1))


def _detect_local_engines() -> Dict[str, bool]:
    return {
        "tesseract": bool(shutil.which("tesseract")),
        "pdftotext": bool(shutil.which("pdftotext")),
        "pdftoppm": bool(shutil.which("pdftoppm")),
        "ocrmypdf": bool(shutil.which("ocrmypdf")),
        "surya": bool(shutil.which("surya_ocr")),
        "rapidocr": importlib.util.find_spec("rapidocr_onnxruntime") is not None,
        "easyocr": importlib.util.find_spec("easyocr") is not None,
        "paddleocr": importlib.util.find_spec("paddleocr") is not None,
    }


def _image_to_data_url(img_path: Path) -> str:
    mime = mimetypes.guess_type(str(img_path))[0] or "image/png"
    b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _rasterize_pdf(pdf_path: Path, dpi: int, pages_spec: str, tmp_dir: Path) -> List[Tuple[int, Path]]:
    """Convert PDF pages to PNG images using pdftoppm, pypdfium2, PyMuPDF (fitz), or pdf2image."""
    if shutil.which("pdftoppm"):
        prefix = tmp_dir / "page"
        cmd = ["pdftoppm", "-png", "-r", str(max(72, min(600, dpi))), str(pdf_path), str(prefix)]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if proc.returncode != 0:
            raise RuntimeError(f"pdftoppm failed: {proc.stderr.strip() or proc.stdout.strip()}")
        imgs = sorted(tmp_dir.glob("page-*.png"), key=_natural_sort_key)
        selected = set(_parse_page_spec(pages_spec, len(imgs)))
        return [(i, p) for i, p in enumerate(imgs, 1) if i in selected]

    try:
        import pypdfium2 as pdfium  # type: ignore

        doc = pdfium.PdfDocument(str(pdf_path))
        total = len(doc)
        chosen = _parse_page_spec(pages_spec, total)
        out: List[Tuple[int, Path]] = []
        scale = max(1.0, dpi / 72.0)
        for pno in chosen:
            page = doc[pno - 1]
            bitmap = page.render(scale=scale)
            pil_img = bitmap.to_pil()
            out_p = tmp_dir / f"page-{pno:04d}.png"
            pil_img.save(str(out_p))
            out.append((pno, out_p))
        return out
    except ImportError:
        pass

    try:
        import fitz  # type: ignore

        doc = fitz.open(str(pdf_path))
        total = len(doc)
        chosen = _parse_page_spec(pages_spec, total)
        out = []
        mat = fitz.Matrix(dpi / 72.0, dpi / 72.0)
        for pno in chosen:
            pix = doc[pno - 1].get_pixmap(matrix=mat)
            out_p = tmp_dir / f"page-{pno:04d}.png"
            pix.save(str(out_p))
            out.append((pno, out_p))
        return out
    except ImportError:
        pass

    raise RuntimeError(
        "Cannot rasterize PDF: install 'poppler-utils' (pdftoppm), 'pypdfium2', or 'pymupdf' (fitz)."
    )


def _run_non_ai_ocr_on_image(img_path: Path, engine: str, lang: str = "eng") -> str:
    """Run a configured traditional / non-AI OCR engine on a single image."""
    eng = (engine or "tesseract").strip().lower()

    if eng == "tesseract":
        if not shutil.which("tesseract"):
            raise RuntimeError("Tesseract binary not found on PATH. Install 'tesseract-ocr'.")
        cmd = ["tesseract", str(img_path), "stdout", "-l", lang or "eng"]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if proc.returncode != 0:
            raise RuntimeError(f"tesseract failed: {proc.stderr.strip()}")
        return proc.stdout.strip()

    if eng == "rapidocr":
        try:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore
        except ImportError as exc:
            raise RuntimeError("rapidocr_onnxruntime is not installed. Run: pip install rapidocr-onnxruntime") from exc
        ocr = RapidOCR()
        result, _ = ocr(str(img_path))
        if not result:
            return ""
        return "\n".join(str(item[1]) for item in result if len(item) >= 2).strip()

    if eng == "easyocr":
        try:
            import easyocr  # type: ignore
        except ImportError as exc:
            raise RuntimeError("easyocr is not installed. Run: pip install easyocr") from exc
        langs = [x.strip() for x in re.split(r"[+,]", lang or "en") if x.strip()]
        # Map 3-letter tesseract codes like 'eng' to easyocr 'en'
        code_map = {"eng": "en", "fra": "fr", "deu": "de", "spa": "es", "ita": "it", "por": "pt"}
        langs = [code_map.get(c.lower(), c.lower()) for c in langs] or ["en"]
        reader = easyocr.Reader(langs, gpu=False)
        lines = reader.readtext(str(img_path), detail=0, paragraph=True)
        return "\n".join(str(x) for x in lines).strip()

    if eng == "paddleocr":
        try:
            from paddleocr import PaddleOCR  # type: ignore
        except ImportError as exc:
            raise RuntimeError("paddleocr is not installed. Run: pip install paddleocr") from exc
        ocr = PaddleOCR(use_angle_cls=True, lang="en" if (lang or "eng").startswith("en") else lang, show_log=False)
        res = ocr.ocr(str(img_path), cls=True)
        lines: List[str] = []
        for page_blocks in res or []:
            for blk in page_blocks or []:
                if isinstance(blk, (list, tuple)) and len(blk) >= 2 and isinstance(blk[1], (list, tuple)):
                    lines.append(str(blk[1][0]))
        return "\n".join(lines).strip()

    if eng == "surya":
        if not shutil.which("surya_ocr"):
            raise RuntimeError("surya_ocr CLI not found on PATH. Run: pip install surya-ocr")
        with tempfile.TemporaryDirectory(prefix="bookrip_surya_") as out_d:
            proc = subprocess.run(
                ["surya_ocr", str(img_path), "--output_dir", out_d],
                capture_output=True,
                text=True,
                timeout=240,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"surya_ocr failed: {proc.stderr.strip()}")
            for jf in Path(out_d).rglob("results.json"):
                data = json.loads(jf.read_text(encoding="utf-8"))
                out_lines: List[str] = []
                for pages in data.values():
                    for p in pages:
                        for tl in p.get("text_lines", []):
                            if tl.get("text"):
                                out_lines.append(str(tl["text"]))
                return "\n".join(out_lines).strip()
        return ""

    raise RuntimeError(f"Unsupported non-AI image OCR engine '{eng}'. Choose from: {', '.join(NON_AI_ENGINES)}")


def _run_pdftotext(pdf_path: Path, pages_spec: str) -> List[Tuple[int, str]]:
    if not shutil.which("pdftotext"):
        raise RuntimeError("pdftotext not found on PATH. Install 'poppler-utils'.")
    proc = subprocess.run(["pdftotext", "-layout", str(pdf_path), "-"], capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        raise RuntimeError(f"pdftotext failed: {proc.stderr.strip()}")
    raw_pages = proc.stdout.split("\x0c")
    if raw_pages and not raw_pages[-1].strip():
        raw_pages = raw_pages[:-1]
    chosen = set(_parse_page_spec(pages_spec, max(1, len(raw_pages))))
    return [(i, txt.strip()) for i, txt in enumerate(raw_pages, 1) if i in chosen]


def _run_ocrmypdf_sidecar(pdf_path: Path, lang: str, pages_spec: str) -> List[Tuple[int, str]]:
    if not shutil.which("ocrmypdf"):
        raise RuntimeError("ocrmypdf not found on PATH. Install 'ocrmypdf'.")
    with tempfile.TemporaryDirectory(prefix="bookrip_ocrmypdf_") as td:
        out_pdf = Path(td) / "out.pdf"
        sidecar = Path(td) / "sidecar.txt"
        cmd = ["ocrmypdf", "--skip-text", "-l", lang or "eng", "--sidecar", str(sidecar), str(pdf_path), str(out_pdf)]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if proc.returncode != 0 and not sidecar.is_file():
            raise RuntimeError(f"ocrmypdf failed: {proc.stderr.strip()}")
        raw_pages = sidecar.read_text(encoding="utf-8", errors="replace").split("\x0c")
        if raw_pages and not raw_pages[-1].strip():
            raw_pages = raw_pages[:-1]
        chosen = set(_parse_page_spec(pages_spec, max(1, len(raw_pages))))
        return [(i, txt.strip()) for i, txt in enumerate(raw_pages, 1) if i in chosen]


def _heuristic_mistake_check(ocr_text: str) -> Dict[str, Any]:
    """Deterministic fallback OCR mistake detector when the tiny LLM is unreachable."""
    lines = ocr_text.splitlines()
    mistakes: List[Dict[str, Any]] = []
    if not ocr_text.strip():
        return {
            "has_mistakes": True,
            "source": "heuristic",
            "mistakes": [{"line_start": 1, "line_end": 1, "snippet": "(empty output)", "reason": "Regular OCR returned empty text."}],
        }
    for idx, line in enumerate(lines, 1):
        s = line.strip()
        if not s:
            continue
        reasons: List[str] = []
        if "\ufffd" in s:
            reasons.append("Unicode replacement glyph detected")
        weird_chars = sum(1 for ch in s if ch in "|~`^\\{}[]<>@#$%*_=+")
        if len(s) >= 8 and (weird_chars / len(s)) > 0.18:
            reasons.append("High ratio of non-prose symbol noise")
        if re.search(r"[A-Za-z][01|][A-Za-z]", s):
            reasons.append("Possible digit/pipe substitution inside word")
        if re.search(r"[^\x00-\x7F]{3,}", s) and re.search(r"[A-Za-z]{3,}", s):
            reasons.append("Mixed garbled non-ASCII sequence inside Latin text")
        if reasons:
            mistakes.append(
                {
                    "line_start": idx,
                    "line_end": idx,
                    "snippet": s[:120],
                    "reason": "; ".join(reasons),
                }
            )
    return {"has_mistakes": bool(mistakes), "source": "heuristic", "mistakes": mistakes}


async def _find_ocr_mistakes_with_tiny_model(api: Any, ocr_text: str, page_num: int) -> Dict[str, Any]:
    """Stage 2 of Hybrid Pipeline: use a tiny model to identify likely OCR mistakes."""
    if not ocr_text.strip():
        return {
            "has_mistakes": True,
            "source": "tiny_model",
            "mistakes": [{"line_start": 1, "line_end": 1, "snippet": "(empty)", "reason": "No text extracted by regular OCR"}],
        }

    numbered = "\n".join(f"{i:>3}: {ln}" for i, ln in enumerate(ocr_text.splitlines(), 1))
    tiny_model = str(api.get_config("tiny_checker_model", "qwen2.5:1.5b") or "").strip()
    tiny_url = str(api.get_config("tiny_checker_base_url", "") or "").strip()
    tiny_key = str(api.get_config("tiny_checker_api_key", "") or "").strip()

    prompt = (
        f"You are a fast OCR quality auditor reviewing page {page_num} produced by a non-AI OCR tool.\n"
        "Inspect the numbered lines below and identify ONLY genuine likely OCR mistakes: garbled characters, "
        "nonsensical words (e.g. 'tlie', 'rn' for 'm', '1' for 'l'), broken equations/tables, missing spaces, "
        "or corrupted punctuation. Do NOT rewrite the text or flag normal prose.\n\n"
        "Respond with STRICT JSON only (no markdown fences):\n"
        '{"has_mistakes": true/false, "mistakes": [{"line_start": 1, "line_end": 1, "snippet": "...", "reason": "..."}]}\n\n'
        f"--- OCR TEXT (PAGE {page_num}) ---\n{numbered[:12000]}"
    )

    try:
        raw = await api.call_llm(
            messages=[
                {"role": "system", "content": "Output strict JSON only. Be concise and accurate."},
                {"role": "user", "content": prompt},
            ],
            model=tiny_model or None,
            base_url=tiny_url or None,
            api_key=tiny_key or None,
            temperature=0.0,
            max_tokens=1024,
            timeout=60.0,
        )
        cleaned = raw.strip()
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        m_obj = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        parsed = json.loads(m_obj.group(0) if m_obj else cleaned)
        mistakes = parsed.get("mistakes") if isinstance(parsed.get("mistakes"), list) else []
        has_m = bool(parsed.get("has_mistakes")) or bool(mistakes)
        return {
            "has_mistakes": has_m,
            "source": f"tiny_model:{tiny_model or 'default'}",
            "mistakes": mistakes,
        }
    except Exception as exc:
        fb = _heuristic_mistake_check(ocr_text)
        fb["tiny_model_error"] = str(exc)
        return fb


async def _run_ai_ocr_on_image(
    api: Any,
    img_path: Path,
    page_num: int,
    ai_engine: str,
    draft_text: Optional[str] = None,
    flagged_mistakes: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """Run configured AI Vision OCR engine on a page image (full transcription or targeted mistake repair)."""
    eng = (ai_engine or "openai_vision").strip().lower()
    model = str(api.get_config("ai_ocr_model", "") or "").strip()
    base_url = str(api.get_config("ai_ocr_base_url", "") or "").strip()
    api_key = str(api.get_config("ai_ocr_api_key", "") or "").strip()
    data_url = _image_to_data_url(img_path)

    # Dedicated Mistral OCR REST API support
    if eng == "mistral_ocr":
        ep = api.get_endpoint_config()
        eff_key = api_key or ep.get("api_key", "")
        eff_url = (base_url or "https://api.mistral.ai/v1").rstrip("/")
        eff_model = model or "mistral-ocr-latest"
        ocr_url = eff_url if eff_url.endswith("/ocr") else f"{eff_url}/ocr"
        headers = {"Content-Type": "application/json"}
        if eff_key:
            headers["Authorization"] = f"Bearer {eff_key}"
        payload = {
            "model": eff_model,
            "document": {"type": "image_url", "image_url": data_url},
        }
        async with httpx.AsyncClient(timeout=120.0) as client:
            resp = await client.post(ocr_url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
            pages = data.get("pages") or []
            return "\n\n".join(str(p.get("markdown") or p.get("text") or "") for p in pages).strip()

    if draft_text is not None and flagged_mistakes:
        issues_summary = "\n".join(
            f"- Lines {m.get('line_start', '?')}-{m.get('line_end', '?')}: {m.get('snippet', '')!r} ({m.get('reason', 'OCR error')})"
            for m in flagged_mistakes[:25]
        )
        instruction = (
            f"You are performing high-accuracy AI OCR repair on page {page_num}.\n"
            "A fast non-AI OCR engine produced the draft text below, and a quality checker flagged the following "
            "possible OCR mistakes:\n"
            f"{issues_summary}\n\n"
            "Inspect the attached page image carefully and return the COMPLETE corrected text of this page in clean Markdown. "
            "Fix every OCR mistake against the image while preserving accurate text, paragraph structure, headings, and punctuation. "
            "Output ONLY the transcribed page text with no commentary.\n\n"
            f"--- REGULAR OCR DRAFT ---\n{draft_text}"
        )
    else:
        instruction = (
            f"Perform verbatim, high-accuracy OCR transcription of page {page_num} from the attached image. "
            "Preserve headings, paragraphs, footnotes, tables, and punctuation faithfully in clean Markdown. "
            "Output ONLY the transcribed text with no preamble or commentary."
        )

    provider_override: Optional[str] = None
    default_model: Optional[str] = None
    if eng == "ollama_vision":
        provider_override = "ollama_native"
        default_model = "qwen2.5vl:7b"
    elif eng == "claude_vision":
        provider_override = "anthropic"
        default_model = "claude-3-5-sonnet-latest"
    elif eng == "deepseek_ocr":
        default_model = "deepseek-ai/DeepSeek-OCR"
    elif eng == "olmocr":
        default_model = "allenai/olmOCR-7B-0225-preview"
    elif eng == "gemini_vision":
        default_model = "gemini-2.5-flash"

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": instruction},
                {"type": "image_url", "image_url": {"url": data_url}},
            ],
        }
    ]

    return await api.call_llm(
        messages=messages,
        model=model or default_model or None,
        provider=provider_override,
        base_url=base_url or None,
        api_key=api_key or None,
        temperature=0.0,
        max_tokens=4096,
        timeout=180.0,
    )


class _BookRipSpinner:
    """Compatible animated spinner + progress bar wrapper: uses api.spinner() when available,
    or falls back directly to api.cli._start_thinking_spinner() on already-running Thule sessions."""

    def __init__(self, api: Any, verb: str, label: str, progress: Optional[float] = 0.0) -> None:
        self._api = api
        self._verb = verb
        self._label = label
        self._progress = progress
        self._inner_ctx: Any = None
        self._inner_handle: Any = None
        self._fallback_sid: Optional[int] = None

    async def __aenter__(self) -> "_BookRipSpinner":
        if hasattr(self._api, "spinner") and callable(self._api.spinner):
            try:
                self._inner_ctx = self._api.spinner(
                    verb=self._verb,
                    label=self._label,
                    progress=self._progress,
                    progress_detail=self._label,
                )
            except TypeError:
                self._inner_ctx = self._api.spinner(verb=self._verb, label=self._label)
            self._inner_handle = await self._inner_ctx.__aenter__()
            return self
        cli = getattr(self._api, "cli", None)
        if cli is not None and hasattr(cli, "_start_thinking_spinner"):
            try:
                self._fallback_sid = cli._start_thinking_spinner(label=self._label, verb=self._verb)
            except Exception:
                self._fallback_sid = None
        return self

    def update(
        self,
        *,
        verb: Optional[str] = None,
        label: Optional[str] = None,
        progress: Optional[float] = None,
        progress_detail: Optional[str] = None,
    ) -> None:
        if self._inner_handle is not None:
            try:
                self._inner_handle.update(
                    verb=verb,
                    label=label,
                    progress=progress,
                    progress_detail=progress_detail if progress_detail is not None else label,
                )
            except TypeError:
                self._inner_handle.update(verb=verb, label=label)
            return
        cli = getattr(self._api, "cli", None)
        if self._fallback_sid is not None and cli is not None:
            try:
                for entry in getattr(cli, "_active_spinners", []):
                    if entry.get("id") == self._fallback_sid:
                        if verb is not None:
                            entry["verb"] = verb
                        if label is not None:
                            entry["label"] = label
                        if progress is not None:
                            entry["progress"] = progress
                        if progress_detail is not None or label is not None:
                            entry["progress_detail"] = progress_detail if progress_detail is not None else (label or "")
                        break
                if hasattr(cli, "_render_active_spinners"):
                    cli._render_active_spinners()
            except Exception:
                pass

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._inner_ctx is not None:
            await self._inner_ctx.__aexit__(exc_type, exc, tb)
            self._inner_ctx = None
            self._inner_handle = None
            return
        cli = getattr(self._api, "cli", None)
        if self._fallback_sid is not None and cli is not None and hasattr(cli, "_stop_thinking_spinner"):
            try:
                await cli._stop_thinking_spinner(self._fallback_sid)
            except Exception:
                pass
            self._fallback_sid = None


async def execute_bookrip(args: Dict[str, Any], api: Any) -> Dict[str, Any]:
    """Core BookRip execution pipeline shared by the AI tool, /bookrip command, and workflow step."""
    t0 = time.time()
    raw_input = str(args.get("input_path") or args.get("path") or "").strip()
    if not raw_input:
        raise ValueError("input_path is required (path to an image, PDF, or folder of book page images).")

    target = Path(raw_input).expanduser()
    if not target.is_absolute():
        target = (api.cwd / target).resolve()
    if not target.exists():
        raise FileNotFoundError(f"Input path not found: {target}")

    pages_spec = str(args.get("pages") or "all").strip()
    ocr_mode = str(args.get("ocr_mode") or api.get_config("ocr_mode", "non_ai") or "non_ai").strip().lower()
    hybrid_toggle = args.get("hybrid_verify")
    if hybrid_toggle is None:
        hybrid_toggle = bool(api.get_config("hybrid_verify_enabled", False))
    else:
        hybrid_toggle = bool(hybrid_toggle)

    # Effective mode: hybrid toggle upgrades non_ai -> hybrid
    effective_mode = "hybrid" if (ocr_mode == "hybrid" or (ocr_mode == "non_ai" and hybrid_toggle)) else ocr_mode
    non_ai_engine = str(args.get("non_ai_engine") or api.get_config("non_ai_engine", "tesseract") or "tesseract").strip().lower()
    non_ai_lang = str(api.get_config("non_ai_language", "eng") or "eng").strip()
    ai_ocr_engine = str(args.get("ai_ocr_engine") or api.get_config("ai_ocr_engine", "openai_vision") or "openai_vision").strip().lower()
    pdf_dpi = int(api.get_config("pdf_dpi", 200) or 200)

    tiny_model_lbl = str(api.get_config("tiny_checker_model", "qwen2.5:1.5b") or "tiny-model").strip()
    api.emit_chat(
        f"[dim]⟳ [BookRip] Starting OCR · mode={effective_mode} · non_ai={non_ai_engine} · ai={ai_ocr_engine} · input={target.name}[/]"
    )

    page_results: List[Dict[str, Any]] = []

    async with _BookRipSpinner(api, "BookRip OCR", f"{effective_mode} · {target.name}", progress=0.0) as sp:
        with tempfile.TemporaryDirectory(prefix="bookrip_pages_") as tmp_s:
            tmp_dir = Path(tmp_s)

            # Direct PDF text/sidecar shortcuts when not needing page images
            if target.is_file() and target.suffix.lower() == ".pdf" and effective_mode == "non_ai" and non_ai_engine in ("pdftotext", "ocrmypdf"):
                sp.update(verb="BookRip Extracting PDF", label=f"{non_ai_engine} · {target.name}", progress=0.20)
                api.emit_chat(f"[dim]⟳ [BookRip] Extracting PDF text via {non_ai_engine}...[/]")
                extracted = await asyncio.to_thread(
                    _run_pdftotext if non_ai_engine == "pdftotext" else _run_ocrmypdf_sidecar,
                    *((target, pages_spec) if non_ai_engine == "pdftotext" else (target, non_ai_lang, pages_spec)),
                )
                for pno, txt in extracted:
                    page_results.append(
                        {
                            "page": pno,
                            "text": txt,
                            "engine": non_ai_engine,
                            "mistakes_flagged": 0,
                            "ai_repaired": False,
                            "checker_source": "",
                        }
                    )
                sp.update(verb="BookRip OCR", label=f"{len(page_results)} page(s) done", progress=1.0)
                api.emit_chat(f"[green]✓[/] [dim][BookRip] Extracted {len(page_results)} page(s) via {non_ai_engine}.[/]")
            else:
                # Build list of (page_num, image_path)
                page_images: List[Tuple[int, Path]] = []
                base_prog = 0.0
                if target.is_dir():
                    sp.update(verb="BookRip Scanning Folder", label=target.name, progress=0.05)
                    imgs = sorted(
                        (p for p in target.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS),
                        key=_natural_sort_key,
                    )
                    if not imgs:
                        raise ValueError(f"No supported page images found in directory: {target}")
                    chosen = set(_parse_page_spec(pages_spec, len(imgs)))
                    page_images = [(i, p) for i, p in enumerate(imgs, 1) if i in chosen]
                    base_prog = 0.05
                elif target.suffix.lower() == ".pdf":
                    sp.update(verb="BookRip Rasterizing PDF", label=f"{target.name} @ {pdf_dpi} DPI", progress=0.05)
                    api.emit_chat(f"[dim]⟳ [BookRip] Rasterizing PDF pages at {pdf_dpi} DPI...[/]")
                    page_images = await asyncio.to_thread(_rasterize_pdf, target, pdf_dpi, pages_spec, tmp_dir)
                    base_prog = 0.15
                    sp.update(verb="BookRip OCR", label=f"rendered {len(page_images)} page(s)", progress=base_prog)
                    api.emit_chat(f"[green]✓[/] [dim][BookRip] Rendered {len(page_images)} page image(s).[/]")
                elif target.suffix.lower() in IMAGE_EXTS:
                    page_images = [(1, target)]
                else:
                    raise ValueError(f"Unsupported file type '{target.suffix}'. Expected PDF, image, or directory.")

                total_pages = max(1, len(page_images))
                span = 1.0 - base_prog
                for p_idx, (pno, img_path) in enumerate(page_images, 1):
                    pg_tag = f"page {pno} ({p_idx}/{total_pages})"
                    if effective_mode == "ai":
                        sp.update(
                            verb="BookRip AI OCR",
                            label=f"{pg_tag} · {ai_ocr_engine}",
                            progress=base_prog + span * ((p_idx - 1 + 0.15) / total_pages),
                        )
                        api.emit_chat(f"[dim]⟳ [BookRip] Page {pno} ({p_idx}/{total_pages}): running AI OCR ({ai_ocr_engine})...[/]")
                        txt = await _run_ai_ocr_on_image(api, img_path, pno, ai_ocr_engine)
                        sp.update(
                            verb="BookRip AI OCR",
                            label=f"{pg_tag} done",
                            progress=base_prog + span * (p_idx / total_pages),
                        )
                        api.emit_chat(f"[green]✓[/] [dim][BookRip] Page {pno} transcribed via {ai_ocr_engine} ({len(txt)} chars).[/]")
                        page_results.append(
                            {
                                "page": pno,
                                "text": txt,
                                "engine": ai_ocr_engine,
                                "mistakes_flagged": 0,
                                "ai_repaired": True,
                                "checker_source": "",
                            }
                        )
                    elif effective_mode == "non_ai":
                        img_eng = "tesseract" if non_ai_engine in ("pdftotext", "ocrmypdf") else non_ai_engine
                        sp.update(
                            verb="BookRip Regular OCR",
                            label=f"{pg_tag} · {img_eng}",
                            progress=base_prog + span * ((p_idx - 1 + 0.15) / total_pages),
                        )
                        api.emit_chat(f"[dim]⟳ [BookRip] Page {pno} ({p_idx}/{total_pages}): running regular OCR ({img_eng})...[/]")
                        txt = await asyncio.to_thread(_run_non_ai_ocr_on_image, img_path, img_eng, non_ai_lang)
                        sp.update(
                            verb="BookRip Regular OCR",
                            label=f"{pg_tag} done",
                            progress=base_prog + span * (p_idx / total_pages),
                        )
                        api.emit_chat(f"[green]✓[/] [dim][BookRip] Page {pno} extracted via {img_eng} ({len(txt)} chars).[/]")
                        page_results.append(
                            {
                                "page": pno,
                                "text": txt,
                                "engine": img_eng,
                                "mistakes_flagged": 0,
                                "ai_repaired": False,
                                "checker_source": "",
                            }
                        )
                    else:
                        # HYBRID PIPELINE: Regular OCR -> Tiny Model Mistake Finder -> AI OCR Repair
                        img_eng = "tesseract" if non_ai_engine in ("pdftotext", "ocrmypdf") else non_ai_engine
                        sp.update(
                            verb="BookRip [1/3] Regular OCR",
                            label=f"{pg_tag} · {img_eng}",
                            progress=base_prog + span * ((p_idx - 1 + 0.15) / total_pages),
                        )
                        api.emit_chat(f"[dim]⟳ [BookRip] Page {pno} ({p_idx}/{total_pages}): [1/3] regular OCR ({img_eng})...[/]")
                        draft = await asyncio.to_thread(_run_non_ai_ocr_on_image, img_path, img_eng, non_ai_lang)

                        sp.update(
                            verb="BookRip [2/3] Checking OCR",
                            label=f"{pg_tag} · {tiny_model_lbl}",
                            progress=base_prog + span * ((p_idx - 1 + 0.50) / total_pages),
                        )
                        api.emit_chat(f"[dim]⟳ [BookRip] Page {pno} ({p_idx}/{total_pages}): [2/3] scanning for mistakes with tiny model ({tiny_model_lbl})...[/]")
                        audit = await _find_ocr_mistakes_with_tiny_model(api, draft, pno)
                        mistakes = audit.get("mistakes") or []
                        checker_src = str(audit.get("source") or "tiny_model")

                        final_txt = draft
                        ai_repaired = False
                        if audit.get("has_mistakes") and mistakes:
                            sp.update(
                                verb="BookRip [3/3] AI OCR Repair",
                                label=f"{pg_tag} · {len(mistakes)} issue(s) · {ai_ocr_engine}",
                                progress=base_prog + span * ((p_idx - 1 + 0.80) / total_pages),
                            )
                            api.emit_chat(
                                f"[yellow]⚠[/] [dim][BookRip] Page {pno} ({p_idx}/{total_pages}): [3/3] {len(mistakes)} possible mistake(s) flagged ({checker_src}) — repairing with AI OCR ({ai_ocr_engine})...[/]"
                            )
                            try:
                                final_txt = await _run_ai_ocr_on_image(
                                    api,
                                    img_path,
                                    pno,
                                    ai_ocr_engine,
                                    draft_text=draft,
                                    flagged_mistakes=mistakes,
                                )
                                ai_repaired = True
                                api.emit_chat(f"[green]✦[/] [dim][BookRip] Page {pno} repaired via {ai_ocr_engine}.[/]")
                            except Exception as ai_exc:
                                api.emit_chat(f"[yellow]⚠ [BookRip] Page {pno}: AI OCR repair failed ({ai_exc}); keeping regular OCR draft.[/]")
                        else:
                            api.emit_chat(f"[green]✓[/] [dim][BookRip] Page {pno}: no OCR mistakes detected ({checker_src}) — skipped AI OCR.[/]")

                        sp.update(
                            verb="BookRip OCR",
                            label=f"{pg_tag} done",
                            progress=base_prog + span * (p_idx / total_pages),
                        )
                        page_results.append(
                            {
                                "page": pno,
                                "text": final_txt,
                                "engine": f"{img_eng} + {checker_src} -> {ai_ocr_engine}" if ai_repaired else f"{img_eng} (verified clean)",
                                "mistakes_flagged": len(mistakes),
                                "ai_repaired": ai_repaired,
                                "checker_source": checker_src,
                                "mistakes": mistakes,
                            }
                        )

    elapsed = round(time.time() - t0, 2)
    total_flagged = sum(p["mistakes_flagged"] for p in page_results)
    repaired_pages = sum(1 for p in page_results if p["ai_repaired"])

    body_sections: List[str] = []
    for pr in page_results:
        if len(page_results) > 1:
            body_sections.append(f"## Page {pr['page']}\n\n{pr['text']}")
        else:
            body_sections.append(pr["text"])
    extracted_text = "\n\n---\n\n".join(body_sections).strip()

    saved_path_str = ""
    out_arg = str(args.get("output_path") or "").strip()
    if out_arg:
        out_p = Path(out_arg).expanduser()
        if not out_p.is_absolute():
            out_p = (api.cwd / out_p).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(extracted_text + "\n", encoding="utf-8")
        saved_path_str = str(out_p)

    header_lines = [
        f"# BookRip OCR Output — `{target.name}`",
        "",
        f"- **Mode:** `{effective_mode}`"
        + (f" (Hybrid verify: ON)" if effective_mode == "hybrid" else ""),
        f"- **Pages Processed:** {len(page_results)} ({elapsed}s)",
    ]
    if effective_mode == "hybrid":
        header_lines.append(f"- **Tiny Model Audit:** {total_flagged} possible mistake(s) flagged; {repaired_pages}/{len(page_results)} page(s) repaired via `{ai_ocr_engine}`")
    else:
        header_lines.append(f"- **Engine:** `{ai_ocr_engine if effective_mode == 'ai' else non_ai_engine}`")
    if saved_path_str:
        header_lines.append(f"- **Saved To:** `{saved_path_str}`")
    header_lines.extend(["", "---", "", extracted_text or "_(No text extracted)_"])

    markdown_report = "\n".join(header_lines)

    job_summary = {
        "input": str(target),
        "mode": effective_mode,
        "pages": len(page_results),
        "flagged": total_flagged,
        "repaired": repaired_pages,
        "elapsed": elapsed,
        "saved_to": saved_path_str,
        "chars": len(extracted_text),
    }
    _JOB_HISTORY.insert(0, job_summary)
    del _JOB_HISTORY[20:]

    # Persist latest extracted clean text so downstream plugins (e.g. text_translate) can consume it automatically
    try:
        handoff_path = api.data_dir / "last_output.json"
        handoff_payload = {
            "text": extracted_text,
            "source": str(target),
            "source_name": target.name,
            "mode": effective_mode,
            "pages": len(page_results),
            "saved_to": saved_path_str,
            "timestamp": time.time(),
        }
        handoff_path.write_text(json.dumps(handoff_payload, indent=2), encoding="utf-8")
    except Exception:
        pass

    return {
        "report": markdown_report,
        "text": extracted_text,
        "summary": job_summary,
        "pages": page_results,
    }


def register(api: Any) -> None:
    # ------------------------------------------------------------------
    # 1. Configurable Settings (editable in Settings -> Plugin Store -> Configure Plugins)
    # ------------------------------------------------------------------
    api.register_setting(
        "ocr_mode",
        "OCR Pipeline Mode",
        setting_type="select",
        default="non_ai",
        options=["non_ai", "ai", "hybrid"],
        description="Primary OCR strategy: 'non_ai' (fast local OCR), 'ai' (direct AI Vision OCR), or 'hybrid' (regular OCR -> tiny model mistake finder -> AI OCR repair).",
    )
    api.register_setting(
        "hybrid_verify_enabled",
        "Hybrid Verify (Regular OCR -> Tiny Model -> AI OCR)",
        setting_type="bool",
        default=False,
        description="Toggle ON to run regular non-AI OCR first, scan for possible mistakes with a tiny model, and automatically repair flagged mistakes using AI OCR.",
    )
    api.register_setting(
        "non_ai_engine",
        "Regular (Non-AI) OCR Engine",
        setting_type="select",
        default="tesseract",
        options=NON_AI_ENGINES,
        description="Traditional / local non-AI OCR engine used in 'non_ai' and Stage 1 of 'hybrid' mode.",
    )
    api.register_setting(
        "non_ai_language",
        "Regular OCR Language",
        setting_type="str",
        default="eng",
        description="Language code(s) for regular OCR (e.g. 'eng', 'eng+deu', 'fra').",
    )
    api.register_setting(
        "ai_ocr_engine",
        "AI Vision OCR Engine",
        setting_type="select",
        default="openai_vision",
        options=AI_OCR_ENGINES,
        description="AI Vision OCR backend used in 'ai' mode and Stage 3 repair of 'hybrid' mode.",
    )
    api.register_setting(
        "ai_ocr_model",
        "AI OCR Vision Model",
        setting_type="model",
        default="",
        description="Select the AI Vision OCR model from the live models list (e.g. 'ollama:qwen2.5vl:7b', 'strata:...', 'gemini:gemini-2.5-flash'). Leave blank to inherit Thule's active model.",
        base_url_key="ai_ocr_base_url",
        api_key_key="ai_ocr_api_key",
    )
    api.register_setting(
        "ai_ocr_base_url",
        "AI OCR Base URL",
        setting_type="str",
        default="",
        description="Optional OpenAI-compatible / Ollama / Mistral base URL for AI OCR. Leave blank to inherit Thule's active endpoint.",
    )
    api.register_setting(
        "ai_ocr_api_key",
        "AI OCR API Key",
        setting_type="secret",
        default="",
        description="Optional API key for AI OCR endpoint (masked). Leave blank to inherit Thule's configured API key.",
    )
    api.register_setting(
        "tiny_checker_model",
        "Tiny Mistake-Finder Model",
        setting_type="model",
        default="qwen2.5:1.5b",
        description="Select a small fast LLM from the live models list to inspect regular OCR output and pinpoint likely OCR mistakes before invoking AI OCR.",
        base_url_key="tiny_checker_base_url",
        api_key_key="tiny_checker_api_key",
    )
    api.register_setting(
        "tiny_checker_base_url",
        "Tiny Model Base URL",
        setting_type="str",
        default="",
        description="Optional base URL for the tiny mistake-finder model. Leave blank to inherit Thule's active endpoint.",
    )
    api.register_setting(
        "tiny_checker_api_key",
        "Tiny Model API Key",
        setting_type="secret",
        default="",
        description="Optional API key for the tiny mistake-finder model (masked).",
    )
    api.register_setting(
        "pdf_dpi",
        "PDF Rasterization DPI",
        setting_type="int",
        default=200,
        min_val=72,
        max_val=600,
        description="Resolution (DPI) used when rendering PDF pages to images for OCR (150-300 recommended).",
    )
    api.register_setting(
        "output_dir",
        "Default Output Directory",
        setting_type="str",
        default="bookrip_output",
        description="Default folder for ripped book output files when saving via /bookrip.",
    )
    api.register_setting(
        "halt_ai_generation",
        "Halt AI Generation After OCR",
        setting_type="bool",
        default=True,
        description="When ON, calling the bookrip_ocr tool immediately halts further LLM text generation and outputs the OCR result directly.",
    )

    # ------------------------------------------------------------------
    # 2. AI Tool: bookrip_ocr (halts AI text generation upon execution)
    # ------------------------------------------------------------------
    async def bookrip_ocr_tool(args: Dict[str, Any], plugin_api: Any) -> Any:
        res = await execute_bookrip(args, plugin_api)
        should_halt = bool(plugin_api.get_config("halt_ai_generation", True))
        return plugin_api.tool_result(
            output=res["report"],
            halt_generation=should_halt,
            display=res["report"],
            metadata={"bookrip_summary": res["summary"]},
        )

    api.register_tool(
        name="bookrip_ocr",
        description=(
            "Rip/extract text from book pages, scanned images, or PDFs using BookRip's configured OCR pipeline "
            "(non-AI OCR, AI Vision OCR, or Hybrid regular OCR + tiny model mistake detection + AI OCR repair). "
            "Halts AI text generation immediately after outputting the extracted text so the model does not rewrite or waste tokens."
        ),
        parameters={
            "type": "object",
            "properties": {
                "input_path": {
                    "type": "string",
                    "description": "Path to a scanned image, PDF file, or directory of page images.",
                },
                "pages": {
                    "type": "string",
                    "description": "Optional page range for PDFs/folders, e.g. '1-5', '1,3,7', or 'all'.",
                },
                "output_path": {
                    "type": "string",
                    "description": "Optional file path to save the extracted Markdown/text.",
                },
                "ocr_mode": {
                    "type": "string",
                    "enum": ["non_ai", "ai", "hybrid"],
                    "description": "Optional override of configured OCR mode.",
                },
                "non_ai_engine": {
                    "type": "string",
                    "enum": NON_AI_ENGINES,
                    "description": "Optional override of regular (non-AI) OCR engine.",
                },
                "ai_ocr_engine": {
                    "type": "string",
                    "enum": AI_OCR_ENGINES,
                    "description": "Optional override of AI Vision OCR engine.",
                },
                "hybrid_verify": {
                    "type": "boolean",
                    "description": "Optional override to enable/disable regular OCR + tiny model mistake check + AI OCR repair.",
                },
            },
            "required": ["input_path"],
        },
        handler=bookrip_ocr_tool,
        halts_generation=True,
    )

    # ------------------------------------------------------------------
    # 3. Slash Command: /bookrip
    # ------------------------------------------------------------------
    async def bookrip_cmd(arg_str: str, plugin_api: Any) -> str:
        tokens = shlex.split(arg_str) if arg_str.strip() else []
        if not tokens or tokens[0].lower() == "status":
            cfg = plugin_api.get_all_config()
            detected = _detect_local_engines()
            det_lines = ", ".join(f"{k}={'OK' if v else 'missing'}" for k, v in detected.items())
            return (
                f"[bold]BookRip OCR Status[/]\n"
                f"  Mode:           {cfg['ocr_mode']} (Hybrid Verify Toggle: {'ON' if cfg['hybrid_verify_enabled'] else 'OFF'})\n"
                f"  Non-AI Engine:  {cfg['non_ai_engine']} (lang={cfg['non_ai_language']})\n"
                f"  Tiny Checker:   {cfg['tiny_checker_model']}\n"
                f"  AI OCR Engine:  {cfg['ai_ocr_engine']} (model={cfg['ai_ocr_model'] or 'active'})\n"
                f"  Halt AI Gen:    {'ON' if cfg['halt_ai_generation'] else 'OFF'}\n"
                f"  Local Engines:  {det_lines}\n"
                f"[dim]Usage: /bookrip <path> [--hybrid] [--ai] [--engine <name>] [--pages 1-5] [--out file.md] | /bookrip hybrid on|off[/]"
            )

        if tokens[0].lower() == "hybrid":
            cur = bool(plugin_api.get_config("hybrid_verify_enabled", False))
            if len(tokens) >= 2:
                nv = tokens[1].lower() in ("on", "true", "1", "yes", "enable")
            else:
                nv = not cur
            plugin_api.set_config("hybrid_verify_enabled", nv)
            return f"BookRip Hybrid Verify (Regular OCR -> Tiny Model -> AI OCR) set to: {'ON' if nv else 'OFF'}"

        run_args: Dict[str, Any] = {"input_path": tokens[0]}
        i = 1
        while i < len(tokens):
            tok = tokens[i]
            if tok == "--hybrid":
                run_args["hybrid_verify"] = True
            elif tok == "--no-hybrid":
                run_args["hybrid_verify"] = False
            elif tok == "--ai":
                run_args["ocr_mode"] = "ai"
            elif tok == "--non-ai":
                run_args["ocr_mode"] = "non_ai"
            elif tok == "--engine" and i + 1 < len(tokens):
                i += 1
                run_args["non_ai_engine"] = tokens[i]
            elif tok == "--ai-engine" and i + 1 < len(tokens):
                i += 1
                run_args["ai_ocr_engine"] = tokens[i]
            elif tok == "--pages" and i + 1 < len(tokens):
                i += 1
                run_args["pages"] = tokens[i]
            elif tok == "--out" and i + 1 < len(tokens):
                i += 1
                run_args["output_path"] = tokens[i]
            i += 1

        res = await execute_bookrip(run_args, plugin_api)
        return res["report"]

    api.register_command(
        "bookrip",
        "Run BookRip OCR on an image/PDF/folder or toggle hybrid verification",
        bookrip_cmd,
        args_hint="<path|status|hybrid on|off> [--hybrid] [--pages 1-5] [--out file.md]",
    )

    # ------------------------------------------------------------------
    # 4. Custom Workflow Step Type: 'bookrip_ocr'
    # ------------------------------------------------------------------
    async def bookrip_workflow_step(step: Any, wf_ctx: Any, plugin_api: Any) -> Any:
        step_cfg = dict(getattr(step, "config", None) or {})
        input_path = wf_ctx.render_template(str(step_cfg.get("input_path") or wf_ctx.goal)).strip()
        run_args = {**step_cfg, "input_path": input_path}
        res = await execute_bookrip(run_args, plugin_api)
        return plugin_api.workflow_step_result(
            output=res["text"],
            status="pass",
            state_updates={
                "bookrip_text": res["text"],
                "bookrip_pages": res["summary"]["pages"],
                "bookrip_flagged": res["summary"]["flagged"],
                "bookrip_repaired": res["summary"]["repaired"],
            },
        )

    api.register_workflow_step_type(
        "bookrip_ocr",
        bookrip_workflow_step,
        description="Deterministic OCR extraction step using BookRip's configured non-AI, AI, or Hybrid pipeline.",
    )

    # ------------------------------------------------------------------
    # 5. Interactive TUI Tab: 'bookrip'
    # ------------------------------------------------------------------
    def render_bookrip_tab(cli: Any, plugin_api: Any) -> Dict[str, Any]:
        global _TAB_CURSOR
        cfg = plugin_api.get_all_config()
        detected = _detect_local_engines()
        sections = [
            ("Pipeline Config", "HYBRID" if cfg["hybrid_verify_enabled"] or cfg["ocr_mode"] == "hybrid" else cfg["ocr_mode"].upper()),
            ("Local Engines", f"{sum(1 for v in detected.values() if v)}/{len(detected)} ready"),
            ("Recent Rip Jobs", f"{len(_JOB_HISTORY)} runs"),
        ]
        _TAB_CURSOR = _TAB_CURSOR % len(sections)
        left_rows = [(lbl, i == _TAB_CURSOR, bdg) for i, (lbl, bdg) in enumerate(sections)]
        c = cli.colors

        if _TAB_CURSOR == 0:
            hyb = bool(cfg["hybrid_verify_enabled"]) or cfg["ocr_mode"] == "hybrid"
            right_blocks: List[Any] = [
                f"[bold {c['grad_start']}]BookRip OCR Pipeline[/]",
                f"[dim]Configure in Settings -> Plugin Store -> Configure Plugins -> BookRip OCR, or use hotkeys below.[/]",
                "",
                f"[bold]OCR Mode:[/]               [{c['grad_end']}]{cfg['ocr_mode']}[/]",
                f"[bold]Hybrid Verify Toggle:[/]   [{c['ok'] if hyb else 'dim'}]{'ON (Regular OCR -> Tiny Model -> AI OCR)' if hyb else 'OFF'}[/]",
                f"[bold]Non-AI OCR Engine:[/]      {cfg['non_ai_engine']} [dim](lang: {cfg['non_ai_language']})[/]",
                f"[bold]Tiny Checker Model:[/]     {cfg['tiny_checker_model']}",
                f"[bold]AI Vision OCR Engine:[/]   {cfg['ai_ocr_engine']} [dim](model: {cfg['ai_ocr_model'] or 'inherit active'})[/]",
                f"[bold]Halt AI Generation:[/]     [{c['ok'] if cfg['halt_ai_generation'] else c['warn']}]{'ON' if cfg['halt_ai_generation'] else 'OFF'}[/]",
                f"[bold]PDF Raster DPI:[/]         {cfg['pdf_dpi']}",
            ]
        elif _TAB_CURSOR == 1:
            right_blocks = [
                f"[bold {c['grad_start']}]Detected Local OCR Engines[/]",
                "",
            ]
            for ename, ok in detected.items():
                st = f"[bold {c['ok']}]AVAILABLE[/]" if ok else "[dim]not installed[/]"
                right_blocks.append(f"  • [bold]{ename:<12}[/] {st}")
        else:
            right_blocks = [f"[bold {c['grad_start']}]Recent BookRip Jobs[/]", ""]
            if not _JOB_HISTORY:
                right_blocks.append("[dim]No OCR jobs run in this session yet. Try /bookrip <path> or ask the AI to rip a book.[/]")
            else:
                for j in _JOB_HISTORY[:10]:
                    right_blocks.append(
                        f"  • [bold]{Path(j['input']).name}[/] [{j['mode']}] — {j['pages']}p, {j['chars']} chars, {j['flagged']} flagged, {j['repaired']} AI-fixed ({j['elapsed']}s)"
                    )

        return {
            "subtitle": f"mode={cfg['ocr_mode']} · hybrid={'ON' if cfg['hybrid_verify_enabled'] else 'OFF'}",
            "left_rows": left_rows,
            "right_blocks": right_blocks,
            "keycaps": [
                ("↑/↓", "nav"),
                ("h", "hybrid"),
                ("m", "mode"),
                ("e", "non-AI"),
                ("a", "AI eng"),
                ("v", "vision model"),
                ("c", "checker model"),
                ("t", "halt"),
            ],
        }

    def on_bookrip_key(key: str, cli: Any, plugin_api: Any) -> str:
        global _TAB_CURSOR
        if key.startswith("MOUSE_ROW:"):
            try:
                _TAB_CURSOR = int(key.split(":", 1)[1]) % 3
            except ValueError:
                pass
            return ""
        if key == "UP":
            _TAB_CURSOR = (_TAB_CURSOR - 1) % 3
        elif key == "DOWN":
            _TAB_CURSOR = (_TAB_CURSOR + 1) % 3
        elif key in ("h", "H"):
            nv = not bool(plugin_api.get_config("hybrid_verify_enabled", False))
            plugin_api.set_config("hybrid_verify_enabled", nv)
            return f"Hybrid Verify: {'ON' if nv else 'OFF'}"
        elif key in ("m", "M"):
            modes = ["non_ai", "ai", "hybrid"]
            cur = str(plugin_api.get_config("ocr_mode", "non_ai"))
            nv = modes[(modes.index(cur) + 1) % len(modes)] if cur in modes else "non_ai"
            plugin_api.set_config("ocr_mode", nv)
            return f"OCR Mode: {nv}"
        elif key in ("e", "E"):
            cur = str(plugin_api.get_config("non_ai_engine", "tesseract"))
            nv = NON_AI_ENGINES[(NON_AI_ENGINES.index(cur) + 1) % len(NON_AI_ENGINES)] if cur in NON_AI_ENGINES else "tesseract"
            plugin_api.set_config("non_ai_engine", nv)
            return f"Non-AI Engine: {nv}"
        elif key in ("a", "A"):
            cur = str(plugin_api.get_config("ai_ocr_engine", "openai_vision"))
            nv = AI_OCR_ENGINES[(AI_OCR_ENGINES.index(cur) + 1) % len(AI_OCR_ENGINES)] if cur in AI_OCR_ENGINES else "openai_vision"
            plugin_api.set_config("ai_ocr_engine", nv)
            return f"AI OCR Engine: {nv}"
        elif key in ("v", "V"):
            cur = str(plugin_api.get_config("ai_ocr_model", "") or "")
            picked = plugin_api.pick_model(
                f"Select AI OCR Vision Model (current: {cur or 'inherit active'}):",
                current_value=cur,
                base_url=str(plugin_api.get_config("ai_ocr_base_url", "") or ""),
                api_key=str(plugin_api.get_config("ai_ocr_api_key", "") or ""),
                allow_inherit=True,
            )
            if picked is not None:
                plugin_api.set_config("ai_ocr_model", picked)
                return f"AI OCR Vision Model: {picked or '(inherit active)'}"
        elif key in ("c", "C"):
            cur = str(plugin_api.get_config("tiny_checker_model", "qwen2.5:1.5b") or "")
            picked = plugin_api.pick_model(
                f"Select Tiny Mistake-Finder Model (current: {cur or 'inherit active'}):",
                current_value=cur,
                base_url=str(plugin_api.get_config("tiny_checker_base_url", "") or ""),
                api_key=str(plugin_api.get_config("tiny_checker_api_key", "") or ""),
                allow_inherit=True,
            )
            if picked is not None:
                plugin_api.set_config("tiny_checker_model", picked)
                return f"Tiny Mistake-Finder Model: {picked or '(inherit active)'}"
        elif key in ("t", "T"):
            nv = not bool(plugin_api.get_config("halt_ai_generation", True))
            plugin_api.set_config("halt_ai_generation", nv)
            return f"Halt AI Generation: {'ON' if nv else 'OFF'}"
        return ""

    api.register_tab("bookrip", "BookRip", render_bookrip_tab, on_key=on_bookrip_key, priority=50)
