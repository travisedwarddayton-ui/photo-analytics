# Triggering Google Photos Takeout

## 1. Request the export

1. Open https://takeout.google.com/
2. Click **Deselect all**
3. Scroll to **Google Photos** and check it
4. Click **All photo albums included** → leave everything selected → **OK**
5. Click **Next step**
6. Settings to use:
   - **Destination**: "Send download link via email" (simplest) or "Add to Drive"
   - **Frequency**: "Export once"
   - **File type & size**: `.tgz`, **50 GB** chunks (max size — fewer files to handle)
7. Click **Create export**

For a 250k+ library expect Google to take **hours to days** to prepare the archive
and to produce **10–40 .tgz files** depending on file sizes.

## 2. Land files on disk

Drop every `.tgz` into:
```
/mnt/projects/dev/photo-analytics/takeout/raw/
```

The pipeline unpacks them into `takeout/extracted/` on first run and writes a
`.<archive>.done` marker so re-runs are idempotent.

## 3. Run the pipeline

Before running the heavy ingestion, stop the vLLM service so the 4090 is free
(burst mode — see the architecture notes for the 2nd-card story).

```bash
# 1. Pause Qwen3-Coder vLLM so the GPU is free
sudo systemctl stop vllm   # or whatever the service name is

# 2. Init tables (idempotent)
cd /mnt/projects/dev/photo-analytics
uv run python scripts/run_ingest.py init

# 3. Smoke test on 200 photos first
uv run python scripts/run_ingest.py ingest --limit 200

# 4. Full run
uv run python scripts/run_ingest.py ingest

# 5. Cluster faces + trips after ingestion
uv run python scripts/run_ingest.py cluster

# 6. Resume vLLM
sudo systemctl start vllm
```

## 4. Query

```python
from photo_analytics.query import search, who_with, photos_of, trips, people, label_person

# semantic search via SigLIP text tower
search("dog at the beach at sunset", limit=20)

# detected trips
trips()

# detected people (unlabeled until you label them)
people()

# label a cluster
label_person("abc123...", "Mom")

# who appears with X most often
who_with("abc123...")

# photos of X since some date
from datetime import datetime
photos_of("abc123...", since=datetime(2024, 1, 1))
```
