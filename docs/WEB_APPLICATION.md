# Teny Web

FastAPI serves the browser UI locally.

Current scope: responsive starter interface, static CSS/JavaScript and `/health` endpoint. No chat generation until an inference service is implemented and connected.

Next stages:
1. Implement model loading and inference in `core/inference/`.
2. Add request/response schemas in `api/schemas/`.
3. Add a chat route in `api/routes/`.
4. Connect the browser composer to that route.
5. Define local conversation storage.
6. Consider public deployment only after authentication, rate limits, privacy and security are designed.
