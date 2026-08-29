from __future__ import annotations

import typer
from rich import print

from photo_analytics.clustering.faces import cluster_faces
from photo_analytics.clustering.trips import cluster_trips
from photo_analytics.graph import run_full_ingest
from photo_analytics.lancedb_io import ensure_all_tables
from photo_analytics.query import stats

app = typer.Typer(help="Google Photos analytics pipeline")


@app.command()
def init():
    ensure_all_tables()
    print("[green]Tables ensured on GCS LanceDB[/green]")
    print(stats())


@app.command()
def ingest(limit: int = typer.Option(None, help="Cap number of photos (for testing)"),
           chunk: int = typer.Option(256, help="Chunk size")):
    result = run_full_ingest(limit=limit, chunk_size=chunk)
    print(result)


@app.command()
def cluster():
    print("Clustering faces...")
    print(cluster_faces())
    print("Clustering trips...")
    print(cluster_trips())


@app.command()
def status():
    print(stats())


if __name__ == "__main__":
    app()
