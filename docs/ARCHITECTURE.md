# Teny architecture

Keep the neural model, deterministic design tools, API and browser UI as separate layers.

Exact calculations such as WCAG contrast belong in `tools/contrast/`, not in LLM guesses. Vision is a separate future subsystem. Do not describe the text model as image-capable until a vision encoder and evaluation pipeline exist.
