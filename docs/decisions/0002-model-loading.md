# 0002: Load models at startup, before the port opens

- **Status:** Accepted
- **Date:** 2026-12-06

## Context

`multilingual-e5-large` is 2.2 GB. Measured on an RTX 5070 Ti:

| Start | Time |
|---|---|
| First run: download, then load | 49 s (depends on the network) |
| New process, loading from the local cache with the network off | 9.7 s (importing PyTorch 6.8 s, loading 2.3 s, warm-up 0.55 s) |

The first encode after loading pays one-off GPU set-up costs (0.5–0.9 s). Later encodes
of a short text take about 0.01 s.

uvicorn opens its port only after FastAPI's startup step (`lifespan`) has finished.
Downloading at startup makes it slow, and makes it fail whenever the Hugging Face Hub is
unreachable. Google's Cloud Run guidance calls downloading models from the internet at
startup "typically poor and unpredictable".

## Decision

1. **Every registry model is loaded once, in `lifespan`, before the port opens**, followed
   by one warm-up encode. No request can arrive before the models are ready.
2. **The GPU is used if there is one, otherwise the CPU.** fp16 on GPU, which halves
   memory and speeds up inference; fp32 on CPU, where fp16 is usually slower. Measured in
   0008: fp16 is 3.4× faster on the GPU and 3.6× slower on the CPU, with the same vectors.
3. **Weights are downloaded ahead of time, not at startup.** The registry pins each model
   to a commit. In production the weights are baked into the container image and the
   server runs with `HF_HUB_OFFLINE=1`, so it never downloads. Locally, the first start
   downloads the model into the Hugging Face cache.
4. **One health endpoint, `GET /health`.** It can only answer once loading is done, so it
   serves as startup, liveness and readiness probe. A separate readiness endpoint would
   always give the same answer.

## Alternatives considered

- **Load in the background, open the port at once, and return `503` from `/health/ready` until loaded:** worth it when startup takes minutes. With the model on disk it takes about 10 s, so it would add a thread and a status flag for nothing.
- **Download at startup in production:** slow, and fails when the Hub is down.

## Consequences

- The platform must give the service about 10 s to start before probing it (a Kubernetes
  `startupProbe`, or Cloud Run's startup probe).
- A failed load (missing weights, out of GPU memory) stops the process, so the platform
  restarts it and the failure is visible.

## References

- [FastAPI: lifespan events](https://fastapi.tiangolo.com/advanced/events/)
- [Cloud Run: best practices for AI inference with GPUs](https://docs.cloud.google.com/run/docs/configuring/services/gpu-best-practices)
- [huggingface_hub: `HF_HUB_OFFLINE`](https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables)
- [Kubernetes: liveness, readiness and startup probes](https://kubernetes.io/docs/tasks/configure-pod-container/configure-liveness-readiness-startup-probes/)
