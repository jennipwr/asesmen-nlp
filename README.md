# ProBisa Flask bootstrap (7C-1)
Copy these files into nlp/, alongside pipeline/ (unchanged Marco source).
Copy .env.example to .env only if .env does not exist. Configure credentials locally.
Run python app.py and GET http://127.0.0.1:5000/health.
Health checks import and configuration presence only; no LLM requests.
Adapter exposes four Python operations. HTTP extraction, generation, grading, review and persistent jobs are intentionally not exposed yet: Laravel mapping and private evidence persistence must be implemented first.
