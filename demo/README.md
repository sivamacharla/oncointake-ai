# Public demo

One container that runs the whole demo on a free host with 512 MB of memory.

- **What is inside:** The API and the web app behind nginx, with Qdrant embedded in the API process.
- **Model:** **No language model runs**, and the sentence-transformer and cross-encoder models do not fit into 512 MB. Search uses the project's hashing embedder without a reranker, so it is weaker than the results on the Evaluation tab, which were measured with the full models.
- **Data:** synthetic. Nothing is stored; every restart begins with the same data.
- **Switched off:** Uploads, corrections and evaluation runs. nginx refuses these requests before they reach the API, and limits how often a visitor can call it.

```bash
docker build -f demo/Dockerfile -t oncointake-demo .
docker run --rm -p 8080:8080 --memory 512m --cpus 0.1 oncointake-demo      # http://localhost:8080
python demo/smoke.py http://localhost:8080
```

`/version.json` shows the commit that is running.

## Deploy

`render.yaml` describes the service. In the Render dashboard, choose **New > Blueprint**, select this repository and
apply. The free plan sleeps after 15 minutes without visitors, and the next visit then takes a minute or two to load.
After a deploy, run the **demo** workflow on GitHub with the public address to check it from outside.
