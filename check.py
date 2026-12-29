"""End-to-end verification and sample query runner for Highwatch AI RAG."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

from api.main import app, store
from search.store import VectorStore

SAMPLE_QUESTIONS = [
    "What is our refund policy?",
    "What are our company policies on compliance?",
    "How many earned leaves does an intern get?",
    "What is the hotel limit for grade G7 in a Tier 2 city?",
    "What should I do if I lose my laptop?",
    "What is the annual learning budget?",
    "What is our stock option policy?",
]


def main() -> None:
    sample_root = Path("nimbus_sample_data/drive_upload")
    assert sample_root.exists(), f"Missing {sample_root}"

    # Use an isolated temp copy so we can also verify incremental sync (edit + rename + delete)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        work_drive = tmp_dir / "drive"
        shutil.copytree(sample_root, work_drive)

        # Point store to clean temp index for deterministic check
        import api.main as api_main

        api_main.store = VectorStore(tmp_dir / "index")
        client = TestClient(app)

        # 1. Initial sync
        r1 = client.post("/sync-drive", json={"local_dir": str(work_drive)})
        assert r1.status_code == 200, r1.text
        sync1 = r1.json()
        print("SYNC 1:", json.dumps(sync1, indent=2))
        assert sync1["added"] > 0 and sync1["total_chunks"] > 0

        # 2. Idempotent re-sync (0 changes)
        r2 = client.post("/sync-drive", json={"local_dir": str(work_drive)})
        assert r2.status_code == 200, r2.text
        sync2 = r2.json()
        assert sync2["added"] == 0 and sync2["updated"] == 0 and sync2["deleted"] == 0
        print("SYNC 2 (idempotent):", json.dumps(sync2))

        # 3. Sample queries
        print("\n=== SAMPLE QUERIES & OUTPUTS ===")
        results = []
        for q in SAMPLE_QUESTIONS:
            resp = client.post("/ask", json={"query": q})
            assert resp.status_code == 200, resp.text
            payload = resp.json()
            assert "answer" in payload and "sources" in payload
            results.append({"query": q, **payload})
            print(f"\nQ: {q}\nA: {payload['answer']}\nSources: {payload['sources']}")

        # 4. Incremental sync: edit Refund_Policy.pdf, rename IT_Security_SOP.txt, delete Leave_Policy.docx
        shutil.copy2("nimbus_sample_data/sync_changes/Refund_Policy.pdf", work_drive / "Policies/Refund_Policy.pdf")
        (work_drive / "SOPs/IT_Security_SOP.txt").rename(work_drive / "SOPs/SOP-SEC-014.txt")
        (work_drive / "HR/Leave_Policy.docx").unlink()

        r3 = client.post("/sync-drive", json={"local_dir": str(work_drive)})
        assert r3.status_code == 200, r3.text
        sync3 = r3.json()
        print("\nSYNC 3 (edit + rename + delete):", json.dumps(sync3, indent=2))
        assert sync3["updated"] >= 1 and sync3["deleted"] >= 1

        # Verify updated refund policy reflects the new version
        r_upd = client.post("/ask", json={"query": "What is our refund policy?"})
        assert r_upd.status_code == 200, r_upd.text
        print("\nUPDATED REFUND POLICY:", json.dumps(r_upd.json(), indent=2))

        # Restore module store
        api_main.store = store
        print("\nALL CHECKS PASSED.")


if __name__ == "__main__":
    main()
