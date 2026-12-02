# Teny Web

FastAPI serves the local design tools at `127.0.0.1:8000`. Version `0.1.0` comes from `configs/app.yaml`.

The page has overview, contrast, history, color, and Teny Chat. Contrast ratios, the 1.4.11 pass/fail line, and color harmonies are calculated by `tools/contrast/` and `tools/color/`. The browser sends the form and displays the JSON. It does not contain the WCAG formula. Chat behavior is in `docs/CHAT.md`.

## Routes

- `GET /` — the page.
- `GET /health` — process status. With the shipped `configs/app.yaml` the model is `disabled`.
- `POST /api/contrast` — one WCAG 2.2 check. A successful check is written to `storage/checks/`.
- `GET /api/contrast` — saved checks, newest first, plus records that could not be opened.
- `GET /api/contrast/{check_id}` — one saved check, read from disk again.
- `GET /api/contrast/{check_id}/export?format=json|html` — one saved check as a download. `json` is schema `teny-contrast-export-1`. `html` is a single file with no scripts and no remote assets. Any other format is refused.
- `DELETE /api/contrast/{check_id}` — removes that check only when the JSON body is `{"confirm": true}`.
- `POST /api/color` — RGB, HSL, and the fixed harmonies for one HEX color. This preview is not stored.
- `POST /api/palettes` — the same calculation, then a saved palette under `storage/palettes/`.
- `GET /api/palettes` and `GET /api/palettes/{palette_id}` — saved palettes.
- `DELETE /api/palettes/{palette_id}` — the same confirmation rule as a contrast check.
- `GET /api/teny/status` — language state. The shipped config returns `model_not_trained` and does not load a checkpoint.
- `POST /api/teny/chat` — one dialog. Without trained weights the status is 409 and the body is `{"error":"model_not_trained","message":"..."}`. There is no `reply` field.

Accepted contrast fields are `foreground`, `background`, `text_size`, `point_size`, and `bold`. The color and palette routes accept `hex`. Unknown fields are refused. Those JSON bodies must be objects of at most 4096 bytes. The chat body may be up to 64 KB and is not stored in the corpus.

Errors use `{"error": "<reason>", "message": "<russian sentence>"}`. The message does not include the traceback, a filesystem path, or the rejected user string. Empty, non-JSON, and oversized bodies are refused. A missing check is 404. A check that fails its hash or recalculation is 409. A delete without `confirm: true` is 400 and does not remove the file. Unexpected exceptions stay in `logs/teny.log` as `{"error":"internal_error"}`.

If port 8000 is already taken, `run_web.py` exits with code 1 and the sentence «Порт 8000 уже занят.» It does not print a traceback. `TENY_PORT` selects another port. `TENY_RELOAD=1` turns on the Uvicorn reloader; it is off by default because on Windows the reloader sends Ctrl+C to the whole console.

## What is not in the page

Image import, a project list, and model training are not implemented. The chat section is present and does not answer while the weights are absent. The contrast module does not read a font file: large text is the explicit choice in the form, or 18pt, or 14pt bold through the API. Criterion 1.4.11 is the same contrast ratio compared with 3:1. It is not a separate measurement of a UI component screenshot.
