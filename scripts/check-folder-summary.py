"""Exercise authenticated Folder Summary and RAG with disposable synthetic documents.

Run via ``uv run --env-file .env python scripts/check-folder-summary.py`` while the local
web and API servers run. Add --url https://your-site.vercel.app for a deployed site.
Credentials stay in this process; output is PASS/FAIL only.
Only this run's UUID-named test documents and derived summaries are removed afterwards.
"""

from __future__ import annotations

import argparse
import os
import time
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlparse
from uuid import uuid4

import httpx

WEB = "http://localhost:3000"
API = "http://127.0.0.1:8000"


def wait_for(condition: Any) -> None:
    """Wait for Pinecone's eventual consistency without exposing provider details."""
    deadline = time.monotonic() + 45
    while not condition():
        if time.monotonic() > deadline:
            raise RuntimeError("consistency-timeout")
        time.sleep(1)


def post(client: httpx.Client, path: str, body: dict[str, Any]) -> dict[str, Any]:
    """Send only through the session-protected Next forwarding route."""
    for attempt in range(3):
        response = client.post(f"{WEB}/api/backend/{path}", json=body)
        if (
            response.status_code == 409
            and "still saving" in response.json().get("detail", "")
            and attempt < 2
        ):
            time.sleep(2)
            continue
        if (
            path == "folder-summary/step"
            and response.status_code in (422, 502, 503, 504)
            and attempt == 0
        ):
            time.sleep(2)
            continue
        response.raise_for_status()
        return response.json()
    raise AssertionError("retry-exhausted")


def run() -> bool:
    """Create a tiny folder, generate and inspect a summary, exercise RAG, then clean up."""
    run_id = uuid4().hex[:12]
    folder = f"Folder Summary Check {run_id}"
    fixtures = [
        (
            "strategy",
            "Strategy.txt",
            [
                "Orion Logistics prioritizes warehouse automation using a two-by-two value-versus-complexity matrix. "
                "High-value low-complexity projects are quick wins. High-value high-complexity projects require pilots. "
                "The company evaluates value through cost savings, service quality and worker safety. "
                "Implementation complexity depends on integration needs, training and process redesign.",
                "Orion's resource-based view identifies routing data and warehouse expertise as distinctive capabilities. "
                "The VRIO framework tests whether resources are valuable, rare, hard to imitate and supported by organization. "
                "The matrix prioritizes projects while VRIO explains which projects could sustain an advantage.",
            ],
        ),
        (
            "finance",
            "Finance/Investment.txt",
            [
                "Orion Logistics evaluates warehouse automation investments using net present value. "
                "NPV discounts expected future cash flows and subtracts the initial investment. "
                "Sensitivity analysis tests demand, labor savings and implementation delays. "
                "Its pilots reduce uncertainty before the company commits capital to high-complexity projects.",
            ],
        ),
        (
            "case",
            "Cases/Operations.txt",
            [
                "In the Orion Logistics case, a picking-robot pilot reduced errors but required employee training. "
                "The operations team used process mapping to identify bottlenecks before purchasing equipment. "
                "Worker feedback improved the rollout. The pilot linked strategic prioritization, financial analysis "
                "and organizational change: a positive NPV alone did not guarantee successful adoption.",
            ],
        ),
    ]
    doc_ids = [f"summarycheck_{run_id}_{name}" for name, _, _ in fixtures]
    ok = False
    original_documents: dict[str, dict[str, Any]] = {}
    created_ids: list[str] = []
    client = httpx.Client(timeout=180, follow_redirects=False)
    try:
        # Unauthenticated callers cannot generate summaries or bypass Next via Python.
        unauth = client.post(f"{WEB}/api/backend/folder-summary/start", json={"folder": folder})
        assert unauth.status_code in (401, 302, 303, 307)
        direct = client.post(f"{API}/folder-summary/start", json={"folder": folder})
        assert direct.status_code == 401
        print("PASS unauthenticated summary requests rejected")
        csrf = client.get(f"{WEB}/api/auth/csrf").json()["csrfToken"]
        login = client.post(
            f"{WEB}/api/auth/callback/credentials",
            data={
                "csrfToken": csrf,
                "password": os.environ.get("AUTH_PASSWORD", ""),
                "callbackUrl": WEB,
                "json": "true",
            },
            headers={"X-Auth-Return-Redirect": "1"},
        )
        assert login.status_code == 200
        assert client.get(f"{WEB}/api/auth/session").json().get("user")
        print("PASS existing sign-in and session")
        original_documents = {
            doc["id"]: doc for doc in client.get(f"{WEB}/api/backend/documents").json()["documents"]
        }
        assert not set(doc_ids).intersection(original_documents)
        for doc_id, (_, filename, texts) in zip(doc_ids, fixtures, strict=True):
            created_ids.append(doc_id)
            stored = post(
                client,
                "embed-batch",
                {
                    "document_id": doc_id,
                    "filename": f"{folder}/{filename}",
                    "uploaded_at": datetime.now(timezone.utc).isoformat(),
                    "total_chunks": len(texts),
                    "chunks": [{"text": text, "chunk_index": i} for i, text in enumerate(texts)],
                },
            )
            assert stored["upserted"] == len(texts)
        wait_for(
            lambda: set(doc_ids).issubset(
                {
                    doc["id"]
                    for doc in client.get(f"{WEB}/api/backend/documents").json()["documents"]
                }
            )
        )
        print("PASS synthetic document ingestion")
        progress = post(client, "folder-summary/start", {"folder": folder})
        assert progress["documents"] == 3 and progress["passages"] == 4
        for _ in range(progress["total"] + 20):
            if progress["summary"]:
                break
            time.sleep(2)
            progress = post(client, "folder-summary/step", {"job_id": progress["job_id"]})
        assert progress["summary"]
        print("PASS full-folder summary generated with real model")
        assert [section["title"] for section in progress["summary"]["sections"]] == [
            "Key Concepts",
            "Frameworks",
            "Business Cases",
            "Main Takeaways",
        ]
        items = [item for section in progress["summary"]["sections"] for item in section["items"]]
        used_docs = {ref.rsplit("_chunk_", 1)[0] for item in items for ref in item["citations"]}
        assert used_docs == set(doc_ids)
        first_item = items[0]
        sources = post(
            client,
            "folder-summary/citations",
            {
                "job_id": progress["job_id"],
                "item_id": first_item["id"],
            },
        )["sources"]
        assert sources and all(source["filename"].startswith(folder + "/") for source in sources)
        print("PASS summary coverage and original source citations")
        cached = post(client, "folder-summary/start", {"folder": folder})
        assert cached["summary"] == progress["summary"]
        print("PASS saved summary reused")
        answer = post(
            client,
            "chat",
            {
                "message": "What matrix does Orion Logistics use to prioritize warehouse automation?",
                "document_ids": doc_ids,
            },
        )
        assert answer["sources"] and all(s["document_id"] in doc_ids for s in answer["sources"])
        assert "value" in answer["answer"].lower() and "complexity" in answer["answer"].lower()
        print("PASS existing RAG retrieves documents and returns a cited answer")
        # Regeneration refreshes synthesis without recomputing completed summaries.
        reset = post(client, "folder-summary/start", {"folder": folder, "regenerate": True})
        assert reset["summary"] is None
        regenerated = post(client, "folder-summary/step", {"job_id": reset["job_id"]})
        assert regenerated["summary"]
        print("PASS regeneration reuses summaries and refreshes synthesis")
        ok = True
    except Exception as exc:
        print(f"FAIL folder summary/RAG check: {type(exc).__name__}")
    finally:
        try:
            for doc_id in created_ids:
                response = client.delete(f"{WEB}/api/backend/documents/{doc_id}")
                response.raise_for_status()
            if created_ids:
                wait_for(
                    lambda: (
                        not set(created_ids).intersection(
                            {
                                doc["id"]
                                for doc in client.get(f"{WEB}/api/backend/documents").json()[
                                    "documents"
                                ]
                            }
                        )
                    )
                )
                print("PASS disposable test documents and derived summaries removed")
            current_documents = (
                {
                    doc["id"]: doc
                    for doc in client.get(f"{WEB}/api/backend/documents").json()["documents"]
                }
                if original_documents
                else {}
            )
            assert all(
                current_documents.get(doc_id) == doc for doc_id, doc in original_documents.items()
            )
            print("PASS pre-existing documents unchanged")
        except Exception as exc:
            print(f"FAIL test cleanup: {type(exc).__name__}")
            ok = False
        finally:
            client.close()
    return ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=WEB, help="The local or production website to verify")
    args = parser.parse_args()
    target = urlparse(args.url)
    if (
        target.username
        or target.password
        or target.query
        or target.fragment
        or target.path not in ("", "/")
        or not target.hostname
        or (
            target.scheme != "https"
            and not (target.scheme == "http" and target.hostname in ("localhost", "127.0.0.1"))
        )
    ):
        parser.error("Use an HTTPS website address, or http://localhost:3000 for local testing.")
    WEB = args.url.rstrip("/")
    API = (
        "http://127.0.0.1:8000"
        if target.hostname in ("localhost", "127.0.0.1")
        else f"{WEB}/backend"
    )
    raise SystemExit(0 if run() else 1)
