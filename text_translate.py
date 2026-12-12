"""Text Translate Plugin for Thule Local AI CLI.

Designed to run right after BookRip (or on the latest conversation text) to
translate extracted text into any target language. The AI tool (`translate_text`)
accepts ONLY a single `output_language` parameter and automatically picks up
BookRip's latest ripped text or the latest text in context.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PLUGIN_META = {
    "name": "Text Translate",
    "slug": "text_translate",
    "version": "1.0.0",
    "author": "Thule Team",
    "description": (
        "Translates BookRip OCR output (or recent conversation text) into any target language. "
        "Tool takes only output_language and supports live model selection, chunked book translation, and workflow chaining."
    ),
    "tags": ["translate", "language", "bookrip", "ocr"],
}


class _TranslateSpinner:
    """Compatible animated spinner + progress bar wrapper using api.spinner() or direct CLI fallback."""

    def __init__(self, api: Any, verb: str, label: str, progress: Optional[float] = 0.0) -> None:
        self._api = api
        self._verb = verb
        self._label = label
        self._progress = progress
        self._inner_ctx: Any = None
        self._inner_handle: Any = None
        self._fallback_sid: Optional[int] = None

    async def __aenter__(self) -> "_TranslateSpinner":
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


def _strip_bookrip_header(text: str) -> str:
    """If text is a BookRip Markdown report, return only the extracted body after the first '---'."""
    s = (text or "").strip()
    if s.startswith("# BookRip OCR Output") and "\n---\n" in s:
        return s.split("\n---\n", 1)[1].strip()
    return s


def _load_bookrip_handoff(api: Any) -> Optional[Dict[str, Any]]:
    """Read latest extracted text saved by BookRip into Plugins/_data/bookrip/last_output.json."""
    try:
        handoff_path = api.data_dir.parent / "bookrip" / "last_output.json"
        if handoff_path.is_file():
            data = json.loads(handoff_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and str(data.get("text") or "").strip():
                return data
    except Exception:
        pass
    return None


def _resolve_source_text(api: Any, cli: Any = None, explicit_text: Optional[str] = None) -> Tuple[str, str]:
    """Locate the text to translate automatically. Returns (source_text, source_label)."""
    if explicit_text and str(explicit_text).strip():
        return _strip_bookrip_header(str(explicit_text)), "workflow/explicit"

    eff_cli = cli if cli is not None else getattr(api, "cli", None)
    handoff = _load_bookrip_handoff(api)

    # Check conversation history to see if BookRip output or another message is most recent
    msgs = list(getattr(eff_cli, "messages", []) or []) if eff_cli is not None else []
    # Walk backwards skipping the current assistant tool-call turn and system prompt
    latest_non_empty_content = ""
    latest_role = ""
    found_bookrip_in_convo = False
    for m in reversed(msgs):
        role = m.get("role", "")
        if role == "system":
            continue
        content = m.get("content")
        if isinstance(content, list):
            txt = "\n".join(str(b.get("text", "")) for b in content if isinstance(b, dict) and b.get("type") == "text").strip()
        else:
            txt = str(content or "").strip()
        if not txt:
            continue
        # Skip the assistant message that is merely invoking translate_text
        if role == "assistant" and m.get("tool_calls") and not txt:
            continue
        if txt.startswith("# BookRip OCR Output"):
            found_bookrip_in_convo = True
            if not latest_non_empty_content:
                latest_non_empty_content = _strip_bookrip_header(txt)
                latest_role = "BookRip OCR"
            break
        if role in ("assistant", "tool") and not latest_non_empty_content:
            latest_non_empty_content = txt
            latest_role = f"last {role} message"
            break

    # Prefer BookRip's clean handoff text if BookRip ran (either in convo or via /bookrip)
    if handoff and (found_bookrip_in_convo or not latest_non_empty_content):
        src_name = str(handoff.get("source_name") or Path(str(handoff.get("source") or "bookrip")).name)
        return str(handoff["text"]).strip(), f"BookRip ({src_name})"

    if latest_non_empty_content:
        return latest_non_empty_content, latest_role

    # Last fallback: check if the user pasted multi-line/quoted text in their latest user message
    for m in reversed(msgs):
        if m.get("role") == "user":
            content = m.get("content")
            if isinstance(content, list):
                txt = "\n".join(str(b.get("text", "")) for b in content if isinstance(b, dict) and b.get("type") == "text").strip()
            else:
                txt = str(content or "").strip()
            if txt:
                return txt, "user message"

    raise ValueError(
        "No source text found to translate. Run BookRip OCR first (e.g. bookrip_ocr or /bookrip <path>) "
        "or provide text in the conversation before calling translate_text."
    )


def _split_text_into_chunks(text: str, max_chars: int) -> List[str]:
    """Split text cleanly along page breaks ('---') and paragraph boundaries without exceeding max_chars."""
    cap = max(500, int(max_chars or 6000))
    if len(text) <= cap:
        return [text]

    # Split primarily on page breaks or double newlines
    blocks = re.split(r"(\n\n---\n\n|\n\n)", text)
    chunks: List[str] = []
    cur: List[str] = []
    cur_len = 0

    for blk in blocks:
        if not blk:
            continue
        blen = len(blk)
        if cur and (cur_len + blen) > cap:
            chunk_str = "".join(cur).strip()
            if chunk_str:
                chunks.append(chunk_str)
            cur = []
            cur_len = 0
        if blen > cap:
            # Oversized single paragraph: split on line boundaries
            lines = blk.splitlines(keepends=True)
            for ln in lines:
                if cur and (cur_len + len(ln)) > cap:
                    chunk_str = "".join(cur).strip()
                    if chunk_str:
                        chunks.append(chunk_str)
                    cur = []
                    cur_len = 0
                cur.append(ln)
                cur_len += len(ln)
        else:
            cur.append(blk)
            cur_len += blen

    if cur:
        chunk_str = "".join(cur).strip()
        if chunk_str:
            chunks.append(chunk_str)
    return chunks or [text]


async def execute_translate(
    output_language: str,
    api: Any,
    cli: Any = None,
    explicit_text: Optional[str] = None,
) -> Dict[str, Any]:
    """Translate the resolved source text into output_language with animated spinner progress."""
    t0 = time.time()
    lang = (output_language or "").strip()
    if not lang:
        raise ValueError("output_language is required (e.g. 'Spanish', 'Japanese', 'French').")

    source_text, source_label = _resolve_source_text(api, cli=cli, explicit_text=explicit_text)
    model = str(api.get_config("translation_model", "") or "").strip()
    base_url = str(api.get_config("translation_base_url", "") or "").strip()
    api_key = str(api.get_config("translation_api_key", "") or "").strip()
    preserve_fmt = bool(api.get_config("preserve_formatting", True))
    chunk_size = int(api.get_config("chunk_size", 6000) or 6000)
    save_translation = bool(api.get_config("save_translation", False))
    output_dir = str(api.get_config("output_dir", "bookrip_output") or "bookrip_output").strip()

    chunks = _split_text_into_chunks(source_text, chunk_size)
    model_lbl = model or "active model"

    api.emit_chat(
        f"[dim]⟳ [TextTranslate] Translating {source_label} ({len(source_text):,} chars, {len(chunks)} chunk(s)) -> {lang} ({model_lbl})[/]"
    )

    fmt_rule = (
        "Preserve all Markdown headings, page headers (e.g. '## Page N'), dividers ('---'), lists, line breaks, and paragraph structure faithfully."
        if preserve_fmt
        else "Produce clean, natural translated prose."
    )
    system_msg = (
        f"You are an expert literary and technical translator translating text into {lang}. "
        f"{fmt_rule} "
        "Translate faithfully and completely without omitting, summarizing, or adding commentary. "
        "Output ONLY the translated text."
    )

    translated_chunks: List[str] = []
    total_chunks = max(1, len(chunks))
    async with _TranslateSpinner(api, f"Translating to {lang}", f"chunk 1/{total_chunks} · {model_lbl}", progress=0.0) as sp:
        for idx, chunk in enumerate(chunks, 1):
            sp.update(
                verb=f"Translating to {lang}",
                label=f"chunk {idx}/{total_chunks} · {model_lbl}",
                progress=(idx - 0.85) / total_chunks,
            )
            if total_chunks > 1:
                api.emit_chat(f"[dim]⟳ [TextTranslate] Translating chunk {idx}/{total_chunks} into {lang}...[/]")
            out_chunk = await api.call_llm(
                messages=[
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": f"Translate the following text into {lang}:\n\n{chunk}"},
                ],
                model=model or None,
                base_url=base_url or None,
                api_key=api_key or None,
                temperature=0.1,
                max_tokens=4096,
                timeout=180.0,
            )
            translated_chunks.append(out_chunk.strip())
            sp.update(
                verb=f"Translating to {lang}",
                label=f"chunk {idx}/{total_chunks} done · {model_lbl}",
                progress=idx / total_chunks,
            )
            if total_chunks > 1:
                api.emit_chat(f"[green]✓[/] [dim][TextTranslate] Completed chunk {idx}/{total_chunks}.[/]")

    translated_text = "\n\n".join(translated_chunks).strip()
    elapsed = round(time.time() - t0, 2)

    saved_path_str = ""
    if save_translation:
        safe_lang = re.sub(r"[^a-zA-Z0-9_-]+", "_", lang).strip("_").lower() or "translated"
        handoff = _load_bookrip_handoff(api)
        stem = Path(str((handoff or {}).get("source_name") or "translation")).stem
        out_folder = Path(output_dir).expanduser()
        if not out_folder.is_absolute():
            out_folder = (api.cwd / out_folder).resolve()
        out_folder.mkdir(parents=True, exist_ok=True)
        out_file = out_folder / f"{stem}_{safe_lang}.md"
        out_file.write_text(translated_text + "\n", encoding="utf-8")
        saved_path_str = str(out_file)

    # Save last translation handoff as well
    try:
        (api.data_dir / "last_translation.json").write_text(
            json.dumps(
                {
                    "language": lang,
                    "source": source_label,
                    "text": translated_text,
                    "saved_to": saved_path_str,
                    "timestamp": time.time(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    except Exception:
        pass

    api.emit_chat(f"[green]✓[/] [dim][TextTranslate] Finished translating into {lang} ({len(translated_text):,} chars in {elapsed}s).[/]")

    header_lines = [
        f"# Translated Text — {lang}",
        "",
        f"- **Source:** `{source_label}`",
        f"- **Model:** `{model_lbl}`",
        f"- **Chunks:** {len(chunks)} ({elapsed}s)",
    ]
    if saved_path_str:
        header_lines.append(f"- **Saved To:** `{saved_path_str}`")
    header_lines.extend(["", "---", "", translated_text or "_(Empty translation)_"])

    return {
        "report": "\n".join(header_lines),
        "text": translated_text,
        "language": lang,
        "source": source_label,
        "chunks": len(chunks),
        "elapsed": elapsed,
        "saved_to": saved_path_str,
    }


def register(api: Any) -> None:
    # ------------------------------------------------------------------
    # 1. Configurable Settings (Settings -> Plugin Store -> Configure Plugins)
    # ------------------------------------------------------------------
    api.register_setting(
        "translation_model",
        "Translation Model",
        setting_type="model",
        default="",
        description="Select the LLM used for text translation from the live models list. Leave blank to inherit Thule's active model.",
        base_url_key="translation_base_url",
        api_key_key="translation_api_key",
    )
    api.register_setting(
        "translation_base_url",
        "Translation Base URL",
        setting_type="str",
        default="",
        description="Optional custom OpenAI-compatible base URL for translation. Leave blank to inherit.",
    )
    api.register_setting(
        "translation_api_key",
        "Translation API Key",
        setting_type="secret",
        default="",
        description="Optional API key for the translation endpoint (masked).",
    )
    api.register_setting(
        "preserve_formatting",
        "Preserve Markdown & Page Formatting",
        setting_type="bool",
        default=True,
        description="Keep headings, page dividers, lists, and paragraph breaks intact when translating BookRip output.",
    )
    api.register_setting(
        "chunk_size",
        "Chunk Size (chars)",
        setting_type="int",
        default=6000,
        min_val=500,
        max_val=32000,
        description="Maximum characters per translation request when translating multi-page BookRip rips.",
    )
    api.register_setting(
        "save_translation",
        "Auto-Save Translation to File",
        setting_type="bool",
        default=False,
        description="Automatically save translated Markdown to Output Directory as <source>_<language>.md.",
    )
    api.register_setting(
        "output_dir",
        "Output Directory",
        setting_type="str",
        default="bookrip_output",
        description="Folder where translated files are saved when Auto-Save Translation is ON.",
    )
    api.register_setting(
        "halt_ai_generation",
        "Halt AI Generation After Translating",
        setting_type="bool",
        default=True,
        description="When ON, calling translate_text immediately outputs the translation and halts follow-up AI text generation.",
    )

    # ------------------------------------------------------------------
    # 2. AI Tool: translate_text (ONLY output_language parameter)
    # ------------------------------------------------------------------
    async def translate_text_tool(args: Dict[str, Any], plugin_api: Any, cli: Any) -> Any:
        out_lang = str(args.get("output_language") or "").strip()
        res = await execute_translate(out_lang, plugin_api, cli=cli)
        should_halt = bool(plugin_api.get_config("halt_ai_generation", True))
        return plugin_api.tool_result(
            output=res["report"],
            halt_generation=should_halt,
            display=res["report"],
            metadata={
                "output_language": res["language"],
                "source": res["source"],
                "chunks": res["chunks"],
            },
        )

    api.register_tool(
        name="translate_text",
        description=(
            "Translate the latest BookRip OCR output (or most recent text in the conversation) "
            "into the specified output language. Use this right after bookrip_ocr when the user asks to translate."
        ),
        parameters={
            "type": "object",
            "properties": {
                "output_language": {
                    "type": "string",
                    "description": "Target language to translate the text into (e.g. 'English', 'Spanish', 'Japanese', 'French', 'German').",
                }
            },
            "required": ["output_language"],
        },
        handler=translate_text_tool,
        halts_generation=True,
    )

    # ------------------------------------------------------------------
    # 3. Slash Command: /translate <output_language>
    # ------------------------------------------------------------------
    async def translate_cmd(arg_str: str, plugin_api: Any, cli: Any) -> str:
        lang = arg_str.strip()
        if not lang:
            cfg = plugin_api.get_all_config()
            return (
                "[bold]Text Translate[/]\n"
                f"  Model:        {cfg['translation_model'] or '(inherit active)'}\n"
                f"  Chunk Size:   {cfg['chunk_size']} chars\n"
                f"  Auto-Save:    {'ON -> ' + str(cfg['output_dir']) if cfg['save_translation'] else 'OFF'}\n"
                f"  Halt AI Gen:  {'ON' if cfg['halt_ai_generation'] else 'OFF'}\n"
                "[dim]Usage: /translate <output_language>  (translates latest BookRip output or last message)[/]"
            )
        res = await execute_translate(lang, plugin_api, cli=cli)
        return res["report"]

    api.register_command(
        "translate",
        "Translate latest BookRip output (or recent text) into a target language",
        translate_cmd,
        args_hint="<output_language>",
    )

    # ------------------------------------------------------------------
    # 4. Custom Workflow Step Type: 'text_translate' + Bundled Workflow
    # ------------------------------------------------------------------
    async def translate_workflow_step(step: Any, wf_ctx: Any, plugin_api: Any) -> Any:
        step_cfg = dict(getattr(step, "config", None) or {})
        out_lang = wf_ctx.render_template(
            str(step_cfg.get("output_language") or wf_ctx.state.get("output_language") or "English")
        ).strip()
        src_txt = str(wf_ctx.state.get("bookrip_text") or wf_ctx.prev_output or "").strip()
        res = await execute_translate(out_lang, plugin_api, cli=wf_ctx.cli, explicit_text=src_txt)
        return plugin_api.workflow_step_result(
            output=res["text"],
            status="pass",
            state_updates={
                "translated_text": res["text"],
                "translated_language": res["language"],
                "translated_saved_to": res["saved_to"],
            },
        )

    api.register_workflow_step_type(
        "text_translate",
        translate_workflow_step,
        description="Translates BookRip output (wf_ctx.state['bookrip_text']) or previous step output to output_language.",
    )

    api.register_workflow(
        {
            "name": "bookrip-and-translate",
            "description": "Rip pages with BookRip OCR, then translate the extracted text into English (override output_language in config/state).",
            "steps": [
                {
                    "id": "rip",
                    "step_type": "bookrip_ocr",
                    "instruction": "{{goal}}",
                },
                {
                    "id": "translate",
                    "step_type": "text_translate",
                    "config": {"output_language": "English"},
                    "instruction": "Translate extracted BookRip text",
                },
            ],
        }
    )
