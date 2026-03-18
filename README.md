# LiteLLM proxy (OpenShift Lightspeed)

**Purpose:** Let **OpenShift Lightspeed** use LLM APIs it would not trust or allow directly (custom URLs, self-hosted models, or providers outside your cluster policy).

This repo runs a small **OpenAI-compatible** HTTP proxy (LiteLLM + FastAPI). Point Lightspeed at this proxy’s base URL instead of the raw LLM endpoint.

**Run locally:** `docker compose up` (set `GEMINI_API_KEY` / `.env` as needed). Deploy with `k8s-deployment.yaml` if you run on Kubernetes/OpenShift.

**Note:** You still control which backend the proxy calls via env/config. Treat the proxy as your controlled boundary between Lightspeed and untrusted LLMs.
