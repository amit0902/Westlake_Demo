from functools import wraps
from pathlib import Path
from datetime import datetime, timezone
import json
import uuid
import sqlite3
import os
import re
import threading

from flask import Flask, render_template, render_template_string, request, redirect, url_for, session, flash, jsonify
from werkzeug.utils import secure_filename

from services.visual_inspection_service import inspect_image, inspect_video
from app.agents.knowledge_agents import KnowledgeAgent
from app.agents.investigation_report import InvestigationReportingAgent
from app.agents.maintenance_action import MaintenanceActionAgent

PROJECT_ROOT = Path(__file__).resolve().parent
app = Flask(__name__)
app.secret_key = "replace-this-with-a-secure-random-secret"

# Demo credentials only; replace with persistent users and password hashing.
ROLE_PASSWORDS = {"user": "user", "admin": "admin"}
INSPECTION_OUTPUT_DIR = PROJECT_ROOT / "static" / "inspection_results"
INCIDENT_DIR = INSPECTION_OUTPUT_DIR / "incident"

# SQLite database path. Override with MAIP_DB_PATH if required.
DATABASE_DIR = PROJECT_ROOT / "database"
DATABASE_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = Path(os.environ.get("MAIP_DB_PATH", DATABASE_DIR / "Westlake.db")).resolve()
INSPECTION_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
INCIDENT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}
VIDEO_EXTENSIONS = {"mp4", "avi", "mov", "mkv"}
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024


def get_db_connection():
    """Return a SQLite connection to the configured Westlake database."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), timeout=20)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 20000")
    return conn


def initialize_database():
    """Create the incident table if missing and add portal workflow columns safely."""
    with get_db_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS incident_repository (
                incident_id TEXT PRIMARY KEY,
                inspection_id TEXT NOT NULL,
                created_at_utc TEXT NOT NULL,
                asset_id TEXT,
                defect_type TEXT NOT NULL,
                input_type TEXT NOT NULL,
                source_filename TEXT NOT NULL,
                detection_count INTEGER NOT NULL DEFAULT 0,
                confidence_threshold REAL NOT NULL,
                original_media_path TEXT NOT NULL,
                annotated_media_path TEXT NOT NULL,
                detections_json TEXT NOT NULL DEFAULT '[]',
                video_summary_json TEXT,
                inspection_status TEXT NOT NULL DEFAULT 'pending_review',
                investigation_status TEXT NOT NULL DEFAULT 'not_started',
                created_by TEXT,
                operator_decision TEXT,
                operator_reviewed_by TEXT,
                operator_submitted_at_utc TEXT,
                operator_review_comments TEXT,
                admin_reviewed_by TEXT,
                admin_reviewed_at_utc TEXT,
                admin_review_comments TEXT,
                admin_decision TEXT
            )
        """)
        existing = {row["name"] for row in conn.execute(
            "PRAGMA table_info(incident_repository)"
        ).fetchall()}
        additions = {
            "operator_decision": "TEXT",
            "operator_reviewed_by": "TEXT",
            "operator_submitted_at_utc": "TEXT",
            "operator_review_comments": "TEXT",
            "admin_reviewed_by": "TEXT",
            "admin_reviewed_at_utc": "TEXT",
            "admin_review_comments": "TEXT",
            "admin_decision": "TEXT",
        }
        for column, sql_type in additions.items():
            if column not in existing:
                conn.execute(
                    f"ALTER TABLE incident_repository ADD COLUMN {column} {sql_type}"
                )
        conn.execute("""
            CREATE TABLE IF NOT EXISTS maintenance_stage_results (
                incident_id TEXT NOT NULL,
                investigation_id TEXT NOT NULL,
                stage_no INTEGER NOT NULL CHECK(stage_no BETWEEN 1 AND 5),
                response_json TEXT,
                response_text TEXT,
                response_status TEXT NOT NULL DEFAULT 'generated'
                    CHECK(response_status IN ('generated','edited','failed')),
                model_name TEXT,
                prompt_version TEXT,
                generated_at_utc TEXT NOT NULL,
                updated_at_utc TEXT NOT NULL,
                updated_by TEXT,
                PRIMARY KEY (incident_id, investigation_id, stage_no),
                FOREIGN KEY (incident_id) REFERENCES incident_repository(incident_id),
                FOREIGN KEY (investigation_id) REFERENCES investigation_analysis(investigation_id)
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_maintenance_stage_results_lookup
            ON maintenance_stage_results(incident_id, investigation_id)
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS maintenance_review_stage (
                incident_id TEXT NOT NULL,
                investigation_id TEXT NOT NULL,
                stage_no INTEGER NOT NULL CHECK(stage_no BETWEEN 1 AND 5),
                accepted_by TEXT NOT NULL,
                accepted_at_utc TEXT NOT NULL,
                PRIMARY KEY (incident_id, investigation_id, stage_no),
                FOREIGN KEY (incident_id) REFERENCES incident_repository(incident_id),
                FOREIGN KEY (investigation_id) REFERENCES investigation_analysis(investigation_id)
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_incident_repository_admin_queue
            ON incident_repository(inspection_status, operator_submitted_at_utc)
        """)


def insert_incident_db(metadata):
    """Persist an incident row while retaining its JSON evidence sidecar."""
    evidence = metadata.get("evidence", {})
    detections = metadata.get("detections", [])
    video_summary = metadata.get("video_summary")
    with get_db_connection() as conn:
        conn.execute("""
            INSERT INTO incident_repository (
                incident_id, inspection_id, created_at_utc, asset_id,
                defect_type, input_type, source_filename, detection_count,
                confidence_threshold, original_media_path, annotated_media_path,
                detections_json, video_summary_json, inspection_status,
                investigation_status, created_by
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            metadata["incident_id"], metadata["inspection_id"],
            metadata["created_at_utc"], metadata.get("asset_id"),
            metadata["defect_type"], metadata["input_type"],
            metadata["source_filename"], metadata["detection_count"],
            metadata["confidence_threshold"], evidence.get("original_media", ""),
            evidence.get("annotated_media", ""),
            json.dumps(detections, ensure_ascii=False),
            json.dumps(video_summary, ensure_ascii=False) if video_summary is not None else None,
            metadata["inspection_status"], metadata["investigation_status"],
            metadata.get("created_by"),
        ))


# Initialize schema at application startup.
initialize_database()

INVESTIGATION_AGENT_NAMES = [
    "Inspection / Vision Evidence Agent",
    "Knowledge Agent",
    "Root Cause Agent",
    "Maintenance History Agent",
    "Troubleshooting Guide Agent",
    "Equipment Manual Agent",
    "Investigation Reporting Agent",
]


def _safe_project_media_path(stored_path):
    """Resolve DB media paths safely; never accept paths outside this project."""
    if not stored_path:
        return None
    candidate = Path(stored_path)
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    try:
        resolved = candidate.resolve()
        resolved.relative_to(PROJECT_ROOT.resolve())
    except (OSError, ValueError):
        return None
    return resolved


def execute_vision_evidence_agent(incident_id, investigation_id, agent_run_id):
    """Inspect stored media technically and assemble traceable visual evidence.

    This agent does not infer root cause. Defect detections are read from the
    approved inspection output; OpenCV supplies media/frame quality evidence.
    """
    started = datetime.now(timezone.utc)
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("Vision Evidence Agent requires opencv-python and numpy") from exc

    with get_db_connection() as conn:
        run = conn.execute("SELECT * FROM investigation_agent_runs WHERE agent_run_id=?", (agent_run_id,)).fetchone()
        incident_row = conn.execute("SELECT * FROM incident_repository WHERE incident_id=?", (incident_id,)).fetchone()
        if not run or not incident_row:
            raise ValueError("Agent run or incident record was not found")
        conn.execute("UPDATE investigation_agent_runs SET agent_status='running', started_at_utc=?, error_message=NULL WHERE agent_run_id=?",
                     (started.isoformat(), agent_run_id))
        conn.execute("UPDATE investigation_analysis SET investigation_status='running', active_agent=?, workflow_progress=10, started_at_utc=COALESCE(started_at_utc,?) WHERE investigation_id=?",
                     ("Inspection / Vision Evidence Agent", started.isoformat(), investigation_id))

    incident = dict(incident_row)
    try:
        detections = json.loads(incident.get("detections_json") or "[]")
        if not isinstance(detections, list): detections = []
    except (TypeError, json.JSONDecodeError):
        detections = []

    media = {}
    for role, field in (("original", "original_media_path"), ("annotated", "annotated_media_path")):
        stored = incident.get(field) or ""
        resolved = _safe_project_media_path(stored)
        media[role] = {"stored_path": stored, "resolved": str(resolved.relative_to(PROJECT_ROOT)) if resolved else None,
                       "available": bool(resolved and resolved.is_file()),
                       "size_bytes": resolved.stat().st_size if resolved and resolved.is_file() else None}

    original = _safe_project_media_path(incident.get("original_media_path"))
    technical = {"input_type": incident.get("input_type"), "width": None, "height": None,
                 "duration_seconds": None, "fps": None, "sampled_frames": [], "image_quality": None}
    warnings = []
    if not original or not original.is_file():
        warnings.append("Original media missing or path outside project root; visual inspection unavailable.")
    elif incident.get("input_type") == "image":
        image = cv2.imread(str(original))
        if image is None:
            warnings.append("Original image could not be decoded by OpenCV.")
        else:
            h, w = image.shape[:2]
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            technical.update({"width": int(w), "height": int(h),
                "image_quality": {"mean_brightness": round(float(gray.mean()), 2),
                                 "contrast_stddev": round(float(gray.std()), 2),
                                 "laplacian_variance_blur_indicator": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2)}})
    elif incident.get("input_type") == "video":
        cap = cv2.VideoCapture(str(original))
        if not cap.isOpened():
            warnings.append("Original video could not be opened by OpenCV.")
        else:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            duration = total / fps if fps > 0 else None
            technical.update({"width": w, "height": h, "fps": round(fps, 3), "frame_count": total,
                             "duration_seconds": round(duration, 3) if duration is not None else None})
            sample_count = min(5, total) if total > 0 else 0
            indexes = sorted(set(int(i * (total - 1) / max(sample_count - 1, 1)) for i in range(sample_count)))
            for frame_idx in indexes:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ok, frame = cap.read()
                if not ok: continue
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                technical["sampled_frames"].append({"frame_index": frame_idx,
                    "timestamp_seconds": round(frame_idx / fps, 3) if fps > 0 else None,
                    "mean_brightness": round(float(gray.mean()), 2),
                    "contrast_stddev": round(float(gray.std()), 2),
                    "laplacian_variance_blur_indicator": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2)})
            cap.release()
            if not technical["sampled_frames"]: warnings.append("No decodable video frames sampled.")
    else:
        warnings.append(f"Unsupported media type: {incident.get('input_type')}")

    detection_evidence = []
    for i, item in enumerate(detections, 1):
        detection_evidence.append({"evidence_id": f"{incident_id}-DET-{i:03d}", "index": i,
            "label": item.get("class_name") or item.get("label") or item.get("class") if isinstance(item, dict) else None,
            "confidence": item.get("confidence", item.get("score")) if isinstance(item, dict) else None,
            "bbox": item.get("bbox", item.get("box")) if isinstance(item, dict) else None,
            "raw_detection": item})

    package = {"agent": "Inspection / Vision Evidence Agent", "schema_version": "1.1",
        "incident_id": incident_id, "investigation_id": investigation_id,
        "incident_context": {k: incident.get(k) for k in ("inspection_id", "asset_id", "defect_type", "input_type", "source_filename", "detection_count", "confidence_threshold", "admin_decision")},
        "media": media, "technical_visual_analysis": technical,
        "detector_summary": {"defect_type": incident.get("defect_type"), "confidence": confidence_from_detections(incident.get("detections_json"))},
        "inspection_model_detections": detection_evidence,
        "assessment": {"original_media_available": media["original"]["available"],
                       "technical_decode_success": not any("could not" in x.lower() or "missing" in x.lower() for x in warnings),
                       "warnings": warnings,
                       "scope_note": "Technical image/frame quality and approved detector evidence only; no independent semantic defect confirmation or root-cause inference."},
        "summary": f"Evidence package contains {len(detection_evidence)} recorded detector result(s); {len(technical['sampled_frames'])} video frame(s) sampled.",
        "created_at_utc": datetime.now(timezone.utc).isoformat()}

    completed = datetime.now(timezone.utc)
    status = "completed" if media["original"]["available"] and not warnings else "completed_with_warnings"
    duration_ms = int((completed-started).total_seconds()*1000)
    with get_db_connection() as conn:
        conn.execute("""UPDATE investigation_agent_runs SET agent_status=?, input_json=?, output_json=?, evidence_refs_json=?, completed_at_utc=?, duration_ms=?, error_message=? WHERE agent_run_id=?""",
            ("completed", json.dumps({"incident_id": incident_id}, ensure_ascii=False), json.dumps(package, ensure_ascii=False),
             json.dumps([v for v in media.values() if v["available"]], ensure_ascii=False), completed.isoformat(), duration_ms,
             "; ".join(warnings) or None, agent_run_id))
        conn.execute("""UPDATE investigation_analysis SET investigation_findings=?, evidence_traceability_json=?, workflow_progress=20, active_agent='Knowledge Agent', investigation_status='running' WHERE investigation_id=?""",
            (package["summary"] + (" Warnings: " + "; ".join(warnings) if warnings else ""),
             json.dumps({"media":media,"detections":detection_evidence,"technical_visual_analysis":technical}, ensure_ascii=False), investigation_id))
    return package



def execute_knowledge_agent_stage(incident_id, investigation_id):
    """Run four Knowledge specialists and persist each result for Reporting Agent.

    Specialist output is stored in its own investigation_agent_runs row. The
    investigation_analysis row receives stage-level aggregates/references only.
    """
    started = datetime.now(timezone.utc)
    specialist_names = {
        "root_cause": "Root Cause Agent",
        "maintenance_history": "Maintenance History Agent",
        "troubleshooting_guide": "Troubleshooting Guide Agent",
        "equipment_manual": "Equipment Manual Agent",
    }
    with get_db_connection() as conn:
        incident_row = conn.execute(
            "SELECT * FROM incident_repository WHERE incident_id=?", (incident_id,)
        ).fetchone()
        if not incident_row:
            raise ValueError(f"Incident not found: {incident_id}")
        incident = dict(incident_row)
        runs = {
            row["agent_name"]: dict(row)
            for row in conn.execute(
                "SELECT * FROM investigation_agent_runs WHERE investigation_id=?",
                (investigation_id,),
            ).fetchall()
        }
        knowledge_run = runs.get("Knowledge Agent")
        if not knowledge_run:
            raise ValueError("Knowledge Agent run row was not created")
        for name in specialist_names.values():
            if name not in runs:
                raise ValueError(f"Specialist run row missing: {name}")
        vision_run = runs.get("Inspection / Vision Evidence Agent")
        vision_output = {}
        if vision_run and vision_run.get("output_json"):
            try:
                vision_output = json.loads(vision_run["output_json"])
            except (TypeError, json.JSONDecodeError):
                vision_output = {"parse_warning": "Vision Evidence output_json was invalid JSON"}
        try:
            history_rows = [dict(row) for row in conn.execute(
                "SELECT * FROM maintenance_history WHERE asset_id=? ORDER BY event_date DESC LIMIT 40",
                (incident.get("asset_id"),),
            ).fetchall()] if incident.get("asset_id") else []
        except sqlite3.OperationalError as exc:
            history_rows = []
            history_error = str(exc)
        else:
            history_error = None
        conn.execute(
            "UPDATE investigation_agent_runs SET agent_status='running', started_at_utc=?, error_message=NULL WHERE agent_run_id=?",
            (started.isoformat(), knowledge_run["agent_run_id"]),
        )
        conn.execute(
            "UPDATE investigation_analysis SET investigation_status='knowledge_retrieval', active_agent='Knowledge Agent', workflow_progress=25 WHERE investigation_id=?",
            (investigation_id,),
        )

    # Current project archive contains no indexed manual/SOP corpus. Explicitly
    # pass empty source sets so specialist prompts cannot imply retrieval occurred.
    context = {
        "incident": {
            key: incident.get(key) for key in (
                "incident_id", "inspection_id", "asset_id", "defect_type", "input_type",
                "source_filename", "detection_count", "confidence_threshold",
                "inspection_status", "admin_decision", "admin_reviewed_by",
                "admin_reviewed_at_utc",
            )
        },
        "vision_evidence_agent_output": vision_output,
        "maintenance_history_records": history_rows,
        "maintenance_history_data_origin_note": "Rows retain their data_origin; SYNTHETIC_DEMO must not be represented as verified plant history.",
        "maintenance_history_query_warning": history_error,
        "knowledge_sources": {
            "troubleshooting_guides_and_sops": [],
            "equipment_manuals": [],
            "availability_note": "No retrieval corpus/index for manuals, guides, or SOPs was found in this project archive.",
        },
    }
    agent = KnowledgeAgent()
    results = {}
    specialist_run_refs = {}
    for key, agent_name in specialist_names.items():
        run = runs[agent_name]
        specialist_run_refs[key] = run["agent_run_id"]
        run_started = datetime.now(timezone.utc)
        with get_db_connection() as conn:
            conn.execute(
                "UPDATE investigation_agent_runs SET agent_status='running', started_at_utc=?, input_json=?, error_message=NULL WHERE agent_run_id=?",
                (run_started.isoformat(), json.dumps(context, ensure_ascii=False, default=str), run["agent_run_id"]),
            )
        try:
            result = agent.run_specialist(key, context, investigation_id, incident_id)
            if not isinstance(result, dict):
                raise TypeError(f"Specialist {key} returned non-dict result: {type(result).__name__}")
        except Exception as exc:
            app.logger.exception("Knowledge specialist %s failed for investigation %s", key, investigation_id)
            result = {
                "agent_name": agent_name,
                "specialist_key": key,
                "execution_status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
                "response": None,
            }
        results[key] = result
        completed = datetime.now(timezone.utc)
        response = result.get("response") or {}
        evidence_refs = response.get("source_references", []) if isinstance(response, dict) else []
        if not isinstance(evidence_refs, list):
            evidence_refs = []
        with get_db_connection() as conn:
            conn.execute("""UPDATE investigation_agent_runs
                SET agent_status=?, output_json=?, evidence_refs_json=?, completed_at_utc=?,
                    duration_ms=?, error_message=?
                WHERE agent_run_id=?""",
                (
                    "completed" if result.get("execution_status") == "completed" else "failed",
                    json.dumps(result, ensure_ascii=False, default=str),
                    json.dumps(evidence_refs, ensure_ascii=False),
                    completed.isoformat(),
                    int((completed-run_started).total_seconds()*1000),
                    result.get("error"),
                    run["agent_run_id"],
                ),
            )

    succeeded = [key for key, result in results.items() if result.get("execution_status") == "completed"]
    failed = [key for key, result in results.items() if result.get("execution_status") != "completed"]
    aggregate = {
        "stage": "Knowledge Agent",
        "schema_version": "1.0",
        "incident_id": incident_id,
        "investigation_id": investigation_id,
        "execution_status": "completed_with_partial_failures" if failed else "completed",
        "specialist_run_ids": specialist_run_refs,
        "specialists": {
            key: {
                "agent_name": result.get("agent_name"),
                "execution_status": result.get("execution_status"),
                "error": result.get("error"),
                "response_status": (result.get("response") or {}).get("status"),
            } for key, result in results.items()
        },
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    root_response = (results.get("root_cause") or {}).get("response") or {}
    trouble_response = (results.get("troubleshooting_guide") or {}).get("response") or {}
    maintenance_response = (results.get("maintenance_history") or {}).get("response") or {}
    manual_response = (results.get("equipment_manual") or {}).get("response") or {}
    probable_causes = root_response.get("possible_causes", [])
    recommended_actions = trouble_response.get("potential_corrective_actions", [])
    findings = (
        f"Knowledge stage completed: {len(succeeded)}/4 specialists succeeded; "
        f"{len(failed)} failed. Maintenance records supplied: {len(history_rows)}. "
        "Manual/SOP retrieval corpus was not available in this project build."
    )
    completed = datetime.now(timezone.utc)
    with get_db_connection() as conn:
        parent_status = "completed" if not failed else ("failed" if not succeeded else "completed_with_warnings")
        conn.execute("""UPDATE investigation_agent_runs SET agent_status=?,
            input_json=?, output_json=?, evidence_refs_json=?, completed_at_utc=?,
            duration_ms=?, error_message=? WHERE agent_run_id=?""",
            (parent_status,
             json.dumps({"incident_id": incident_id, "specialist_keys": list(results)}, ensure_ascii=False),
             json.dumps(aggregate, ensure_ascii=False),
             json.dumps(list(specialist_run_refs.values()), ensure_ascii=False),
             completed.isoformat(), int((completed-started).total_seconds()*1000),
             (f"Specialist failures: {', '.join(failed)}" if failed else None),
             knowledge_run["agent_run_id"]),
        )
        conn.execute("""UPDATE investigation_analysis SET
            investigation_status='running', active_agent='Investigation Reporting Agent',
            workflow_progress=65, investigation_findings=?, probable_causes_json=?,
            recommended_actions_json=?, evidence_traceability_json=?
            WHERE investigation_id=?""",
            (findings, json.dumps(probable_causes, ensure_ascii=False),
             json.dumps(recommended_actions, ensure_ascii=False),
             json.dumps({"knowledge_agent": aggregate,
                        "specialist_outputs": specialist_run_refs,
                        "maintenance_history_status": maintenance_response.get("status"),
                        "equipment_manual_status": manual_response.get("status")}, ensure_ascii=False),
             investigation_id),
        )
    return aggregate



def _run_id_for(investigation_id, agent_name):
    with get_db_connection() as conn:
        row = conn.execute("SELECT agent_run_id, agent_status, output_json FROM investigation_agent_runs WHERE investigation_id=? AND agent_name=?",
                           (investigation_id, agent_name)).fetchone()
    return dict(row) if row else None


def execute_reporting_stage(incident_id, investigation_id):
    """Generate and persist the Stage 3 Maintenance Action Plan."""
    report_name = "Investigation Reporting Agent"
    report_run = _run_id_for(investigation_id, report_name)

    if not report_run:
        raise ValueError("Investigation Reporting Agent run row is missing")

    # Idempotency: reuse a successful persisted Stage 3 result.
    if (
        report_run["agent_status"] in ("completed", "completed_with_warnings")
        and report_run.get("output_json")
    ):
        return json.loads(report_run["output_json"])

    started = datetime.now(timezone.utc)

    with get_db_connection() as conn:
        conn.execute("""
            UPDATE investigation_agent_runs
            SET agent_status='running',
                started_at_utc=?,
                error_message=NULL
            WHERE agent_run_id=?
        """, (started.isoformat(), report_run["agent_run_id"]))

        conn.execute("""
            UPDATE investigation_analysis
            SET active_agent=?,
                workflow_progress=80,
                investigation_status='report_generation'
            WHERE investigation_id=?
        """, (report_name, investigation_id))

        rows = conn.execute("""
            SELECT agent_run_id, agent_name, agent_status,
                   input_json, output_json, evidence_refs_json,
                   error_message
            FROM investigation_agent_runs
            WHERE investigation_id=?
              AND agent_name != ?
        """, (investigation_id, report_name)).fetchall()

    # Preserve every upstream run's status, output, error, and provenance.
    upstream_outputs = {}
    for row in rows:
        try:
            parsed_output = json.loads(row["output_json"]) if row["output_json"] else None
        except (TypeError, json.JSONDecodeError):
            parsed_output = {"parse_error": "Persisted output_json is invalid JSON"}

        try:
            evidence_refs = json.loads(row["evidence_refs_json"]) if row["evidence_refs_json"] else []
        except (TypeError, json.JSONDecodeError):
            evidence_refs = []

        upstream_outputs[row["agent_name"]] = {
            "agent_run_id": row["agent_run_id"],
            "status": row["agent_status"],
            "output": parsed_output,
            "evidence_refs": evidence_refs,
            "error": row["error_message"],
        }

    input_payload = {
        "incident_id": incident_id,
        "investigation_id": investigation_id,
        "upstream_agent_outputs": upstream_outputs,
    }

    try:
        reporting_agent = InvestigationReportingAgent()
        report = reporting_agent.generate(
            incident_id=incident_id,
            investigation_id=investigation_id,
            upstream_agent_outputs=upstream_outputs,
        )

        finished = datetime.now(timezone.utc)
        upstream_statuses = [item["status"] for item in upstream_outputs.values()]
        has_upstream_failures = any(
            status not in ("completed", "completed_with_warnings")
            for status in upstream_statuses
        )
        report_status = "completed_with_warnings" if has_upstream_failures else "completed"
        error_message = (
            "Maintenance Action Plan generated with incomplete upstream results."
            if has_upstream_failures else None
        )

        with get_db_connection() as conn:
            conn.execute("""
                UPDATE investigation_agent_runs
                SET agent_status=?,
                    input_json=?,
                    output_json=?,
                    evidence_refs_json=?,
                    completed_at_utc=?,
                    duration_ms=?,
                    error_message=?
                WHERE agent_run_id=?
            """, (
                report_status,
                json.dumps(input_payload, ensure_ascii=False, default=str),
                json.dumps(report, ensure_ascii=False, default=str),
                json.dumps(
                    [item["agent_run_id"] for item in upstream_outputs.values()],
                    ensure_ascii=False,
                ),
                finished.isoformat(),
                int((finished - started).total_seconds() * 1000),
                error_message,
                report_run["agent_run_id"],
            ))

            conn.execute("""
                UPDATE investigation_analysis
                SET investigation_status='pending_human_review',
                    active_agent='Human Review',
                    workflow_progress=100,
                    completed_at_utc=?,
                    investigation_findings=?,
                    probable_causes_json=?,
                    recommended_actions_json=?,
                    evidence_traceability_json=?
                WHERE investigation_id=?
            """, (
                finished.isoformat(),
                json.dumps(report.get("findings", []), ensure_ascii=False, default=str),
                json.dumps(report.get("probable_causes", []), ensure_ascii=False, default=str),
                json.dumps(report.get("maintenance_action_plan", []), ensure_ascii=False, default=str),
                json.dumps(report.get("evidence_traceability", []), ensure_ascii=False, default=str),
                investigation_id,
            ))

            conn.execute("""
                UPDATE incident_repository
                SET investigation_status='pending_human_review'
                WHERE incident_id=?
            """, (incident_id,))

        return report

    except Exception as exc:
        finished = datetime.now(timezone.utc)
        with get_db_connection() as conn:
            conn.execute("""
                UPDATE investigation_agent_runs
                SET agent_status='failed',
                    input_json=?,
                    completed_at_utc=?,
                    duration_ms=?,
                    error_message=?
                WHERE agent_run_id=?
            """, (
                json.dumps(input_payload, ensure_ascii=False, default=str),
                finished.isoformat(),
                int((finished - started).total_seconds() * 1000),
                f"{type(exc).__name__}: {exc}",
                report_run["agent_run_id"],
            ))
        raise


def execute_investigation_workflow(incident_id, investigation_id):
    """Resume workflow from persisted run statuses; completed stages are not rerun."""
    try:
        vision = _run_id_for(investigation_id, "Inspection / Vision Evidence Agent")
        if not vision:
            raise ValueError("Vision Evidence Agent run row is missing")
        if vision["agent_status"] != "completed" or not vision.get("output_json"):
            execute_vision_evidence_agent(incident_id, investigation_id, vision["agent_run_id"])
        knowledge = _run_id_for(investigation_id, "Knowledge Agent")
        if not knowledge:
            raise ValueError("Knowledge Agent run row is missing")
        if knowledge["agent_status"] not in ("completed", "completed_with_warnings") or not knowledge.get("output_json"):
            execute_knowledge_agent_stage(incident_id, investigation_id)
        execute_reporting_stage(incident_id, investigation_id)
    except Exception as exc:
        app.logger.exception("Investigation workflow failed: incident=%s investigation=%s", incident_id, investigation_id)
        now = datetime.now(timezone.utc).isoformat()
        # Preserve already-persisted agent outputs; record failure on the currently active run.
        with get_db_connection() as conn:
            active = conn.execute("SELECT agent_run_id FROM investigation_agent_runs WHERE investigation_id=? AND agent_status='running' ORDER BY started_at_utc DESC LIMIT 1", (investigation_id,)).fetchone()
            if active:
                conn.execute("UPDATE investigation_agent_runs SET agent_status='failed', error_message=?, completed_at_utc=? WHERE agent_run_id=?",
                             (f"{type(exc).__name__}: {exc}", now, active["agent_run_id"]))
            conn.execute("UPDATE investigation_analysis SET investigation_status='failed', active_agent='Workflow Error', completed_at_utc=? WHERE investigation_id=?",
                         (now, investigation_id))
            conn.execute("UPDATE incident_repository SET investigation_status='failed' WHERE incident_id=?", (incident_id,))
        raise

# Process-local guard prevents duplicate workers for the same investigation in this
# Flask process. For multi-worker deployments, replace this with a durable queue
# (Celery/RQ/Cloud Tasks) and a DB-backed lease.
_WORKFLOW_LOCK = threading.Lock()
_ACTIVE_INVESTIGATIONS = set()


def _run_investigation_background(incident_id, investigation_id):
    with _WORKFLOW_LOCK:
        if investigation_id in _ACTIVE_INVESTIGATIONS:
            return
        _ACTIVE_INVESTIGATIONS.add(investigation_id)
    try:
        app.logger.info("Background investigation started: %s / %s", incident_id, investigation_id)
        execute_investigation_workflow(incident_id, investigation_id)
        app.logger.info("Background investigation finished: %s / %s", incident_id, investigation_id)
    except Exception:
        app.logger.exception("Background investigation failed: %s / %s", incident_id, investigation_id)
    finally:
        with _WORKFLOW_LOCK:
            _ACTIVE_INVESTIGATIONS.discard(investigation_id)


def start_investigation_background(incident_id, investigation_id):
    with _WORKFLOW_LOCK:
        if investigation_id in _ACTIVE_INVESTIGATIONS:
            return False
        _ACTIVE_INVESTIGATIONS.add(investigation_id)
    # Worker owns the registry reservation; release in its finally block.
    def worker():
        try:
            app.logger.info("Background investigation started: %s / %s", incident_id, investigation_id)
            execute_investigation_workflow(incident_id, investigation_id)
            app.logger.info("Background investigation finished: %s / %s", incident_id, investigation_id)
        except Exception:
            app.logger.exception("Background investigation failed: %s / %s", incident_id, investigation_id)
        finally:
            with _WORKFLOW_LOCK:
                _ACTIVE_INVESTIGATIONS.discard(investigation_id)
    threading.Thread(target=worker, name=f"investigation-{investigation_id}", daemon=True).start()
    return True


def enqueue_investigation_for_incident(incident_id, approved_by):
    """Idempotently create an investigation and its 7 agent-run rows after Admin approval."""
    now = datetime.now(timezone.utc).isoformat()
    with get_db_connection() as conn:
        incident = conn.execute("SELECT * FROM incident_repository WHERE incident_id=?", (incident_id,)).fetchone()
        if not incident:
            raise ValueError("Incident not found")
        existing = conn.execute("SELECT investigation_id FROM investigation_analysis WHERE incident_id=? ORDER BY revision_no DESC LIMIT 1", (incident_id,)).fetchone()
        if existing:
            return existing["investigation_id"], False
        investigation_id = "INV-" + uuid.uuid4().hex[:12].upper()
        conn.execute("""INSERT INTO investigation_analysis
            (investigation_id, incident_id, revision_no, investigation_status, active_agent,
             workflow_progress, defect_summary, created_at_utc)
            VALUES (?, ?, 1, 'queued', 'Investigation Orchestration Agent', 0, ?, ?)""",
            (investigation_id, incident_id, incident["defect_type"], now))
        for agent_name in INVESTIGATION_AGENT_NAMES:
            conn.execute("""INSERT INTO investigation_agent_runs
                (agent_run_id, investigation_id, agent_name, agent_status, input_json)
                VALUES (?, ?, ?, 'queued', ?)""",
                ("RUN-" + uuid.uuid4().hex[:12].upper(), investigation_id, agent_name,
                 json.dumps({"incident_id": incident_id, "approved_by": approved_by})))
        conn.execute("UPDATE incident_repository SET investigation_status='queued' WHERE incident_id=?", (incident_id,))
    return investigation_id, True


def allowed_file(filename, extensions):
    return bool(filename) and "." in filename and filename.rsplit(".", 1)[1].lower() in extensions


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if "username" not in session:
            return redirect(url_for("login"))
        return view(*args, **kwargs)
    return wrapped


def render_inspection_page(**kwargs):
    return render_template(
        "visual_inspection.html",
        username=session.get("username"),
        role=session.get("role"),
        **kwargs,
    )



def summarize_detection_outputs(detections):
    """Return most frequent detector label and maximum confidence."""
    if not isinstance(detections, list):
        detections = []
    valid = [d for d in detections if isinstance(d, dict)]
    labels = [str(d.get("label") or d.get("class_name") or d.get("class") or "").strip() for d in valid]
    labels = [x for x in labels if x]
    counts = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    defect_type = max(counts, key=lambda x: (counts[x], -labels.index(x))) if counts else "Unknown"
    scores = []
    for d in valid:
        try:
            raw = d.get("confidence", d.get("score"))
            if raw is not None: scores.append(float(raw))
        except (TypeError, ValueError): pass
    return defect_type, max(scores) if scores else None

def create_incident_record(
    *,
    inspection_id,
    input_type,
    original_filename,
    source_path,
    annotated_path,
    confidence,
    result,
    incident_id=None,
):
    """Persist metadata for evidence already stored under static/inspection_results/incident."""
    detection_count = (
        int(result.get("count", 0))
        if input_type == "image"
        else int(result.get("detection_count", 0))
    )
    if detection_count <= 0:
        return None

    timestamp = datetime.now(timezone.utc)
    incident_id = incident_id or (
        f"INC-{timestamp.strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8].upper()}"
    )
    original_copy = Path(source_path)
    annotated_copy = Path(annotated_path)
    if not original_copy.is_file():
        raise FileNotFoundError(f"Original evidence file not found: {original_copy}")
    if not annotated_copy.is_file():
        raise FileNotFoundError(f"Annotated evidence file not found: {annotated_copy}")

    metadata = {
        "schema_version": "1.0",
        "incident_id": incident_id,
        "inspection_id": inspection_id,
        "created_at_utc": timestamp.isoformat(),
        "incident_type": "visual_defect",
        "defect_type": summarize_detection_outputs(result.get("detections", []))[0],
        "input_type": input_type,
        "source_filename": original_filename,
        "confidence_threshold": float(confidence),
        "detection_count": detection_count,
        "model_confidence": summarize_detection_outputs(result.get("detections", []))[1],
        "inspection_status": "pending_review",
        "investigation_status": "not_started",
        "evidence": {
            "original_media": str(original_copy.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "annotated_media": str(annotated_copy.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        },
        "detections": result.get("detections", []) if input_type == "image" else [],
        "video_summary": (
            {
                "total_frames": result.get("total_frames", 0),
                "frames_with_cracks": result.get("frames_with_cracks", 0),
                "frame_detections": result.get("frame_detections", []),
            }
            if input_type == "video"
            else None
        ),
        "created_by": session.get("username"),
    }

    # SQLite is the authoritative incident metadata store; no metadata.json sidecar.
    insert_incident_db(metadata)
    return metadata


@app.route("/", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        role = request.form.get("role", "")
        password = request.form.get("password", "")
        if username and role in ROLE_PASSWORDS and password == ROLE_PASSWORDS[role]:
            session.clear()
            session["username"] = username
            session["role"] = role
            return redirect(url_for("dashboard"))
        flash("Invalid username, account type, or password. Please try again.", "error")
    return render_template("login.html")


@app.route("/dashboard")
@login_required
def dashboard():
    with get_db_connection() as conn:
        total_incidents = conn.execute(
            "SELECT COUNT(*) FROM incident_repository"
        ).fetchone()[0]
        total_detections = conn.execute(
            "SELECT COALESCE(SUM(detection_count), 0) FROM incident_repository"
        ).fetchone()[0]
        pending_reviews = conn.execute("""
            SELECT COUNT(*) FROM incident_repository
            WHERE inspection_status = 'pending_review'
        """).fetchone()[0]
        approved_incidents = conn.execute("""
            SELECT COUNT(*) FROM incident_repository
            WHERE inspection_status IN ('approved', 'finalized')
        """).fetchone()[0]
        revision_incidents = conn.execute("""
            SELECT COUNT(*) FROM incident_repository
            WHERE inspection_status IN ('revision_required', 'operator_revision_required')
        """).fetchone()[0]
        recent_rows = conn.execute("""
            SELECT incident_id, asset_id, input_type, defect_type,
                   detection_count, created_at_utc, inspection_status,
                   investigation_status, source_filename
            FROM incident_repository
            ORDER BY created_at_utc DESC
            LIMIT 8
        """).fetchall()
        priority_rows = conn.execute("""
            SELECT incident_id, asset_id, defect_type, detection_count,
                   created_at_utc, investigation_status, inspection_status
            FROM incident_repository
            WHERE detection_count > 0
              AND inspection_status NOT IN ('approved', 'finalized')
            ORDER BY detection_count DESC, created_at_utc DESC
            LIMIT 5
        """).fetchall()

    recent_inspections = [dict(row) for row in recent_rows]
    priority_findings = [dict(row) for row in priority_rows]
    return render_template(
        "dashboard.html",
        username=session["username"],
        role=session["role"],
        total_inspections=total_incidents,
        abnormalities_detected=total_detections,
        ai_investigations=pending_reviews,
        maintenance_actions=revision_incidents,
        approved_incidents=approved_incidents,
        pending_reviews=pending_reviews,
        recent_inspections=recent_inspections,
        priority_findings=priority_findings,
    )




@app.route("/inspections")
@login_required
def all_inspections():
    """List all stored inspection records with links to their evidence."""
    with get_db_connection() as conn:
        rows = conn.execute("""
            SELECT incident_id, asset_id, input_type, defect_type, detection_count,
                   created_at_utc, inspection_status, investigation_status, source_filename
            FROM incident_repository
            ORDER BY created_at_utc DESC
        """).fetchall()
    return render_template(
        "inspections.html", username=session.get("username"),
        role=session.get("role"), inspections=[dict(row) for row in rows]
    )


@app.route("/inspection/<incident_id>")
@login_required
def inspection_details(incident_id):
    """Display original and annotated evidence for an incident to authenticated users."""
    # Strictly constrain IDs before using them to resolve any filesystem paths.
    if not re.fullmatch(r"INC-[A-Za-z0-9T]+-[A-Fa-f0-9]+", incident_id):
        flash("Invalid inspection reference.", "error")
        return redirect(url_for("dashboard"))

    row = get_incident_row(incident_id)
    if row is None:
        flash("Inspection record was not found in Westlake.db.", "warning")
        return redirect(url_for("dashboard"))

    item = dict(row)
    static_root = (PROJECT_ROOT / "static").resolve()

    def safe_media_url(stored_path):
        """Return a static URL only for an existing file contained under static/."""
        if not stored_path:
            return None
        raw = Path(str(stored_path))
        # Database paths are expected to be project-relative, e.g. static/... .
        candidate = raw if raw.is_absolute() else (PROJECT_ROOT / raw)
        try:
            resolved = candidate.resolve(strict=True)
            resolved.relative_to(static_root)
        except (OSError, RuntimeError, ValueError):
            return None
        if not resolved.is_file():
            return None
        relative_to_static = resolved.relative_to(static_root).as_posix()
        return url_for("static", filename=relative_to_static)

    item["original_url"] = safe_media_url(item.get("original_media_path"))
    item["annotated_url"] = safe_media_url(item.get("annotated_media_path"))
    try:
        item["detections"] = json.loads(item.get("detections_json") or "[]")
    except (TypeError, json.JSONDecodeError):
        item["detections"] = []
    try:
        item["video_summary"] = json.loads(item.get("video_summary_json")) if item.get("video_summary_json") else None
    except (TypeError, json.JSONDecodeError):
        item["video_summary"] = None

    return render_template(
        "inspection_details.html",
        username=session.get("username"),
        role=session.get("role"),
        item=item,
    )


@app.route("/asset-portfolio")
@login_required
def asset_portfolio():
    if session.get("role") != "admin":
        flash("Asset Portfolio is accessible to Admin accounts only.", "warning")
        return redirect(url_for("dashboard"))
    return "Asset Portfolio module is under development."


@app.route("/visual-inspection", methods=["GET", "POST"])
@login_required
def visual_inspection():
    if request.method == "GET":
        return render_inspection_page()

    # Handle the Human-in-the-Loop submission before validating an upload.
    # Review POSTs contain decision fields, not a new inspection_file.
    if request.form.get("review_action") == "submit_human_review":
        incident_id = request.form.get("incident_id", "").strip()
        decision = request.form.get("user_decision", "").strip().upper()
        corrected_label = request.form.get("corrected_label", "").strip()
        reason = request.form.get("user_reason", "").strip()

        if not incident_id or not re.fullmatch(r"INC-[A-Za-z0-9T]+-[A-F0-9]+", incident_id):
            flash("Invalid incident reference. Please reopen the inspection result and try again.", "error")
            return redirect(url_for("visual_inspection"))

        if decision not in {"ACCEPT", "OVERRIDE", "REJECT"}:
            flash("Select Accept, Override, or Reject before submitting.", "error")
            return redirect(url_for("visual_inspection"))

        if decision == "OVERRIDE" and not corrected_label:
            flash("Enter the corrected defect classification for Override.", "error")
            return redirect(url_for("visual_inspection"))

        if decision in {"OVERRIDE", "REJECT"} and not reason:
            flash("Reasoning is required for Override and Reject.", "error")
            return redirect(url_for("visual_inspection"))

        row = get_incident_row(incident_id)
        if row is None:
            flash("Incident was not found in Westlake.db. Please run the inspection again.", "error")
            return redirect(url_for("visual_inspection"))

        if row["inspection_status"] not in {"pending_review", "revision_required", "operator_revision_required"}:
            flash("This incident is no longer awaiting operator review.", "warning")
            return redirect(url_for("visual_inspection"))

        submitted_at = datetime.now(timezone.utc).isoformat()
        operator_payload = {
            "decision": decision,
            "corrected_label": corrected_label if decision == "OVERRIDE" else None,
            "reason": reason,
            "submitted_by": session.get("username"),
            "submitted_at": submitted_at,
        }
        with get_db_connection() as conn:
            conn.execute("""
                UPDATE incident_repository
                SET operator_decision = ?,
                    operator_reviewed_by = ?,
                    operator_submitted_at_utc = ?,
                    operator_review_comments = ?,
                    inspection_status = 'pending_review'
                WHERE incident_id = ?
            """, (
                decision, session.get("username"), submitted_at,
                reason, incident_id
            ))

        flash(f"Incident {incident_id} submitted successfully for Administrator review.", "success")
        return redirect(url_for("visual_inspection"))

    uploaded_file = request.files.get("inspection_file")
    input_type = request.form.get("input_type", "image").strip().lower()
    if input_type not in {"image", "video"}:
        flash("Invalid inspection input type.", "error")
        return redirect(url_for("visual_inspection"))

    # HTML slider posts 5..95 percent; YOLO expects 0.05..0.95.
    try:
        confidence_percent = float(request.form.get("confidence", 5))
    except (TypeError, ValueError):
        confidence_percent = 5.0
    confidence_percent = max(5.0, min(confidence_percent, 95.0))
    confidence = confidence_percent / 100.0

    if not uploaded_file or not uploaded_file.filename:
        flash("Please upload an image or video.", "error")
        return redirect(url_for("visual_inspection"))

    original_filename = secure_filename(uploaded_file.filename)
    extensions = IMAGE_EXTENSIONS if input_type == "image" else VIDEO_EXTENSIONS
    if not allowed_file(original_filename, extensions):
        flash("Unsupported file format for the selected inspection type.", "error")
        return redirect(url_for("visual_inspection"))

    inspection_id = uuid.uuid4().hex
    incident_id = (
        f"INC-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-"
        f"{uuid.uuid4().hex[:8].upper()}"
    )
    incident_evidence_dir = INCIDENT_DIR / incident_id
    original_dir = incident_evidence_dir / "original"
    annotated_dir = incident_evidence_dir / "annotated"
    original_dir.mkdir(parents=True, exist_ok=False)
    annotated_dir.mkdir(parents=True, exist_ok=False)

    extension = original_filename.rsplit(".",  1)[1].lower()
    input_path = original_dir / f"original.{extension}"
    uploaded_file.save(input_path)

    output_extension = "jpg" if input_type == "image" else "mp4"
    output_path = annotated_dir / f"annotated.{output_extension}"

    try:
        result = (
            inspect_image(input_path, output_path, confidence)
            if input_type == "image"
            else inspect_video(input_path, output_path, confidence)
        )

        incident = create_incident_record(
            inspection_id=inspection_id,
            input_type=input_type,
            original_filename=original_filename,
            source_path=input_path,
            annotated_path=output_path,
            confidence=confidence,
            result=result,
            incident_id=incident_id,
        )

        annotated_url = url_for(
            "static",
            filename=output_path.relative_to(PROJECT_ROOT / "static").as_posix(),
        )
        return render_inspection_page(
            result=result,
            input_type=input_type,
            annotated_url=annotated_url,
            original_filename=original_filename,
            confidence=confidence,
            incident_created=incident is not None,
            incident=incident,
        )
    except Exception as exc:
        app.logger.exception("Visual inspection failed")
        flash(f"Inspection failed: {exc}", "error")
        return redirect(url_for("visual_inspection"))




def is_admin():
    return session.get("role", "").lower() in {"admin", "administrator"}


def confidence_from_detections(detections_json):
    try:
        detections = json.loads(detections_json or "[]")
    except (TypeError, json.JSONDecodeError):
        detections = []
    values = []
    for detection in detections if isinstance(detections, list) else []:
        if not isinstance(detection, dict):
            continue
        raw = detection.get("confidence", detection.get("score"))
        try:
            if raw is not None:
                values.append(float(raw))
        except (TypeError, ValueError):
            continue
    return max(values) if values else None


def row_to_admin_assessment(row):
    return {
        "incident_id": row["incident_id"],
        "asset_id": row["asset_id"] or "—",
        "model_label": (row["defect_type"] or "unknown").title(),
        "model_confidence": confidence_from_detections(row["detections_json"]),
        "operator_decision": row["operator_decision"] or "Not submitted",
        "operator": row["operator_reviewed_by"] or "—",
        "submitted_at": row["operator_submitted_at_utc"] or row["created_at_utc"] or "—",
        "status": row["inspection_status"],
    }


def get_incident_row(incident_id):
    with get_db_connection() as conn:
        return conn.execute(
            "SELECT * FROM incident_repository WHERE incident_id = ?",
            (incident_id,)
        ).fetchone()


@app.route("/admin/investigation-progress")
@login_required
def admin_investigation_progress():
    """Admin-only live snapshot of investigation and individual agent run states."""
    if not is_admin():
        return jsonify({"error": "administrator access required"}), 403
    with get_db_connection() as conn:
        rows = conn.execute("""
            SELECT ia.investigation_id, ia.incident_id, ia.revision_no,
                   ia.investigation_status, ia.active_agent, ia.workflow_progress,
                   ia.started_at_utc, ia.completed_at_utc, ia.created_at_utc,
                   ir.asset_id, ir.defect_type
            FROM investigation_analysis ia
            LEFT JOIN incident_repository ir ON ir.incident_id=ia.incident_id
            ORDER BY ia.created_at_utc DESC LIMIT 30
        """).fetchall()
        cards = []
        for row in rows:
            item = dict(row)
            item["agent_runs"] = [dict(run) for run in conn.execute("""
                SELECT agent_name, agent_status, started_at_utc, completed_at_utc,
                       duration_ms, retry_count, error_message
                FROM investigation_agent_runs WHERE investigation_id=? ORDER BY rowid
            """, (item["investigation_id"],)).fetchall()]
            cards.append(item)
    return jsonify({"investigations": cards, "server_time_utc": datetime.now(timezone.utc).isoformat()})


@app.route("/admin-portal")
@login_required
def admin_portal():
    if not is_admin():
        flash("Administrator Portal is accessible to Admin accounts only.", "warning")
        return redirect(url_for("dashboard"))

    with get_db_connection() as conn:
        rows = conn.execute("""
            SELECT *
            FROM incident_repository
            WHERE inspection_status IN ('pending_review', 'approved', 'revision_required')
            ORDER BY COALESCE(operator_submitted_at_utc, created_at_utc) DESC
        """).fetchall()
        pending_count = conn.execute("""
            SELECT COUNT(*) FROM incident_repository
            WHERE inspection_status = 'pending_review'
        """).fetchone()[0]
        approved_count = conn.execute("""
            SELECT COUNT(*) FROM incident_repository
            WHERE inspection_status IN ('approved', 'finalized')
        """).fetchone()[0]
        revision_count = conn.execute("""
            SELECT COUNT(*) FROM incident_repository
            WHERE inspection_status IN ('revision_required', 'operator_revision_required')
        """).fetchone()[0]

    assessments = [row_to_admin_assessment(row) for row in rows]
    return render_template(
        "admin_portal.html",
        username=session.get("username"),
        role=session.get("role"),
        assessments=assessments,
        pending_count=pending_count,
        approved_count=approved_count,
        revision_count=revision_count,
    )


@app.route("/admin-review/<incident_id>", methods=["GET", "POST"])
@login_required
def admin_review_assessment(incident_id):
    if not is_admin():
        flash("Assessment review is restricted to Admin accounts.", "warning")
        return redirect(url_for("dashboard"))

    row = get_incident_row(incident_id)
    if row is None:
        flash("Incident assessment was not found in Westlake.db.", "error")
        return redirect(url_for("admin_portal"))

    item = dict(row)
    item["detections"] = json.loads(item.get("detections_json") or "[]")
    item["video_summary"] = (
        json.loads(item["video_summary_json"])
        if item.get("video_summary_json") else None
    )
    item["evidence"] = {
        "original_media": item.get("original_media_path"),
        "annotated_media": item.get("annotated_media_path"),
    }

    if request.method == "POST":
        decision = request.form.get("admin_decision", "").strip().lower()
        comments = request.form.get("admin_comments", "").strip()
        if decision not in {"approve", "decline"}:
            flash("Choose Approve or Return for Revision.", "error")
            return redirect(url_for("admin_review_assessment", incident_id=incident_id))
        if decision == "decline" and not comments:
            flash("Comments are required when returning an assessment for revision.", "error")
            return redirect(url_for("admin_review_assessment", incident_id=incident_id))

        now = datetime.now(timezone.utc).isoformat()
        new_status = "approved" if decision == "approve" else "revision_required"
        with get_db_connection() as conn:
            conn.execute("""
                UPDATE incident_repository
                SET inspection_status = ?,
                    admin_decision = ?,
                    admin_reviewed_by = ?,
                    admin_reviewed_at_utc = ?,
                    admin_review_comments = ?
                WHERE incident_id = ?
            """, (
                new_status, decision.upper(), session.get("username"),
                now, comments, incident_id
            ))
        if decision == "approve":
            try:
                investigation_id, created = enqueue_investigation_for_incident(
                    incident_id, session.get("username")
                )
                # Kick off/resume asynchronously so the administrator is not held
                # on the request while agents execute. Persisted run states remain
                # authoritative and are polled by the portal.
                start_investigation_background(incident_id, investigation_id)
            except Exception:
                app.logger.exception("Could not queue/run initial investigation for %s", incident_id)
                flash("Assessment approved, but investigation initialization encountered an error. Check server logs.", "warning")

        flash(
            "Assessment approved and finalized."
            if decision == "approve"
            else "Assessment returned to operator for revision.",
            "success",
        )
        return redirect(url_for("admin_portal"))

    original_path = item.get("original_media_path") or ""
    annotated_path = item.get("annotated_media_path") or ""
    original_url = (
        url_for("static", filename=original_path.replace("static/", "", 1))
        if original_path.startswith("static/") else None
    )
    annotated_url = (
        url_for("static", filename=annotated_path.replace("static/", "", 1))
        if annotated_path.startswith("static/") else None
    )

    return render_template_string("""
    <!doctype html><html lang="en"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>MAIP | Assessment Review</title>
    <link rel="stylesheet" href="{{ url_for('static', filename='css/dashboard.css') }}">
    <style>
      .review-wrap{max-width:1100px;margin:36px auto;padding:0 24px}
      .review-card{background:#fff;border:1px solid #e7e9ed;border-radius:12px;padding:24px;margin:20px 0}
      .evidence-grid{display:grid;grid-template-columns:1fr 1fr;gap:20px}
      .evidence-grid img,.evidence-grid video{width:100%;max-height:480px;object-fit:contain;background:#111;border-radius:8px}
      label{display:block;font-weight:600;margin:14px 0 8px}
      textarea{width:100%;min-height:110px;padding:12px;border:1px solid #dfe2e7;border-radius:8px}
      .decision-buttons{display:flex;gap:12px;margin-top:16px;flex-wrap:wrap}
      .decision-buttons button{padding:12px 20px;border:0;border-radius:7px;cursor:pointer;font-weight:600}
      .approve{background:#247448;color:white}.decline{background:#d92d2d;color:white}
      @media(max-width:760px){.evidence-grid{grid-template-columns:1fr}}
    </style></head><body class="dashboard-page">
    <main class="review-wrap">
      <a href="{{ url_for('admin_portal') }}">← Back to Administrator Portal</a>
      <h1>Assessment Review</h1><p>Incident: <strong>{{ item.incident_id }}</strong></p>
      <section class="review-card"><h3>Incident details</h3>
        <p><b>Asset:</b> {{ item.asset_id or '—' }}</p>
        <p><b>Defect:</b> {{ item.defect_type|default('Crack')|title }}</p>
        <p><b>Detection count:</b> {{ item.detection_count|default(0) }}</p>
        <p><b>Threshold:</b> {{ item.confidence_threshold|default('—') }}</p>
        <p><b>Operator:</b> {{ item.operator_reviewed_by or '—' }}</p>
        <p><b>Operator decision:</b> {{ item.operator_decision or '—' }}</p>
        <p><b>Operator comments:</b> {{ item.operator_review_comments or '—' }}</p>
        <p><b>Current workflow status:</b> {{ item.inspection_status|replace('_',' ')|title }}</p>
      </section>
      <section class="review-card"><h3>Evidence</h3><div class="evidence-grid">
        <div><h4>Original media</h4>
          {% if original_url %}{% if item.input_type == 'video' %}<video controls src="{{ original_url }}"></video>{% else %}<img src="{{ original_url }}" alt="Original evidence">{% endif %}{% else %}<p>Evidence path unavailable for web preview.</p>{% endif %}
        </div>
        <div><h4>Annotated model output</h4>
          {% if annotated_url %}{% if item.input_type == 'video' %}<video controls src="{{ annotated_url }}"></video>{% else %}<img src="{{ annotated_url }}" alt="Annotated model output">{% endif %}{% else %}<p>Annotated evidence unavailable for web preview.</p>{% endif %}
        </div>
      </div></section>
      <section class="review-card"><h3>Administrator decision</h3>
        <form method="post">
          <label for="admin_comments">Review comments (required for return)</label>
          <textarea id="admin_comments" name="admin_comments" placeholder="Document rationale or requested operator corrections"></textarea>
          <div class="decision-buttons">
            <button class="approve" type="submit" name="admin_decision" value="approve">Approve &amp; Finalize</button>
            <button class="decline" type="submit" name="admin_decision" value="decline">Return for Revision</button>
          </div>
        </form>
      </section>
    </main></body></html>
    """, item=item, original_url=original_url, annotated_url=annotated_url)


@app.route("/ai-investigation")
@login_required
def ai_investigation():
    with get_db_connection() as conn:
        rows = conn.execute("""SELECT ia.*, ir.asset_id, ir.defect_type, ir.detection_count, ir.detections_json,
                    ir.created_at_utc AS incident_created_at
            FROM investigation_analysis ia
            JOIN incident_repository ir ON ir.incident_id=ia.incident_id
            ORDER BY ia.created_at_utc DESC""").fetchall()
        investigations = []
        for row in rows:
            item = dict(row)
            item["model_confidence"] = confidence_from_detections(item.get("detections_json"))
            item["agent_runs"] = [dict(x) for x in conn.execute(
                "SELECT * FROM investigation_agent_runs WHERE investigation_id=? ORDER BY rowid",
                (item["investigation_id"],)).fetchall()]
            try:
                item["report"] = json.loads(item.get("report_json") or "{}")
            except json.JSONDecodeError:
                item["report"] = {}
            investigations.append(item)
    summary = {
        "total": len(investigations),
        "running": sum(x["investigation_status"] in {"running", "vision_analysis", "knowledge_retrieval", "knowledge_synthesis", "report_generation"} for x in investigations),
        "review": sum(x["investigation_status"] == "pending_human_review" for x in investigations),
        "decided": sum(x["investigation_status"] in {"accepted", "overridden", "rejected"} for x in investigations),
    }
    return render_template("ai_investigation.html", investigations=investigations,
                          summary=summary, username=session.get("username"), role=session.get("role"))


@app.route("/maintenance-actions")
@login_required
def maintenance_actions():
    incident_id = request.args.get("incident_id")
    investigation_id = request.args.get("investigation_id")
    if not incident_id and not investigation_id:
        with get_db_connection() as conn:
            rows = conn.execute("""
                SELECT ir.incident_id, ir.asset_id, ir.defect_type, ir.created_at_utc,
                       ia.investigation_id, ia.investigation_status, ia.revision_no,
                       (SELECT COUNT(*) FROM maintenance_stage_results s
                        WHERE s.incident_id=ir.incident_id AND s.investigation_id=ia.investigation_id) AS generated_stages,
                       (SELECT COUNT(*) FROM maintenance_review_stage r
                        WHERE r.incident_id=ir.incident_id AND r.investigation_id=ia.investigation_id) AS accepted_stages
                FROM incident_repository ir
                LEFT JOIN investigation_analysis ia ON ia.investigation_id=(
                    SELECT x.investigation_id FROM investigation_analysis x
                    WHERE x.incident_id=ir.incident_id
                    ORDER BY x.revision_no DESC, x.created_at_utc DESC LIMIT 1)
                ORDER BY ir.created_at_utc DESC
            """).fetchall()
        incidents=[dict(r) for r in rows]
        return render_template("maintenance_action.html", incidents=incidents,
            incident_list_mode=True, report={}, maintenance_plan={}, incident={},
            incident_id=None, investigation_id=None, stage_results={}, accepted_stages=[], error=None)

    try:
        with get_db_connection() as conn:
            if investigation_id:
                row = conn.execute("""
                    SELECT ia.*, ir.asset_id, ir.defect_type, ir.input_type, ir.source_filename,
                           ir.detection_count, ir.detections_json, ir.original_media_path,
                           ir.annotated_media_path, ir.created_at_utc AS incident_created_at
                    FROM investigation_analysis ia
                    JOIN incident_repository ir ON ir.incident_id=ia.incident_id
                    WHERE ia.investigation_id=? AND (? IS NULL OR ia.incident_id=?)
                    LIMIT 1
                """, (investigation_id, incident_id, incident_id)).fetchone()
            else:
                row = conn.execute("""
                    SELECT ia.*, ir.asset_id, ir.defect_type, ir.input_type, ir.source_filename,
                           ir.detection_count, ir.detections_json, ir.original_media_path,
                           ir.annotated_media_path, ir.created_at_utc AS incident_created_at
                    FROM investigation_analysis ia
                    JOIN incident_repository ir ON ir.incident_id=ia.incident_id
                    WHERE ia.incident_id=?
                    ORDER BY ia.revision_no DESC
                    LIMIT 1
                """, (incident_id,)).fetchone()

            if not row:
                return render_template("maintenance_action.html", report={}, maintenance_plan={},
                    incident={}, incident_id=incident_id, investigation_id=investigation_id,
                    stage_results={}, accepted_stages=[],
                    error="No investigation record was found for this incident."), 404

            item = dict(row)
            incident_id, investigation_id = item["incident_id"], item["investigation_id"]
            try:
                report = json.loads(item.get("report_json") or "{}")
                if not isinstance(report, dict): report = {}
            except (TypeError, json.JSONDecodeError):
                report = {}
            incident = {k: item.get(k) for k in (
                "incident_id","asset_id","defect_type","input_type","source_filename",
                "detection_count","detections_json","original_media_path","annotated_media_path",
                "incident_created_at")}
            result_rows = conn.execute("""
                SELECT stage_no,response_json,response_text,response_status,model_name,
                       prompt_version,generated_at_utc,updated_at_utc,updated_by
                FROM maintenance_stage_results WHERE incident_id=? AND investigation_id=?
            """, (incident_id, investigation_id)).fetchall()
            stage_results = {}
            for rr in result_rows:
                data = dict(rr)
                try: data["response"] = json.loads(data.pop("response_json") or "{}")
                except (TypeError,json.JSONDecodeError): data["response"] = {}
                stage_results[str(data["stage_no"])] = data
            accepted_stages = [r["stage_no"] for r in conn.execute("""
                SELECT stage_no FROM maintenance_review_stage
                WHERE incident_id=? AND investigation_id=? ORDER BY stage_no
            """, (incident_id, investigation_id)).fetchall()]

        with get_db_connection() as conn:
            rows=conn.execute("""
                SELECT ir.incident_id,ir.asset_id,ir.defect_type,ir.created_at_utc,
                       ia.investigation_id,ia.investigation_status,ia.revision_no,
                       (SELECT COUNT(*) FROM maintenance_stage_results s WHERE s.incident_id=ir.incident_id AND s.investigation_id=ia.investigation_id) generated_stages,
                       (SELECT COUNT(*) FROM maintenance_review_stage r WHERE r.incident_id=ir.incident_id AND r.investigation_id=ia.investigation_id) accepted_stages
                FROM incident_repository ir
                LEFT JOIN investigation_analysis ia ON ia.investigation_id=(
                    SELECT x.investigation_id FROM investigation_analysis x WHERE x.incident_id=ir.incident_id
                    ORDER BY x.revision_no DESC,x.created_at_utc DESC LIMIT 1)
                ORDER BY ir.created_at_utc DESC
            """).fetchall()
        incidents=[dict(r) for r in rows]
        return render_template("maintenance_action.html", report=report, maintenance_plan=report,
            incident=incident, incident_id=incident_id, investigation_id=investigation_id,
            stage_results=stage_results, accepted_stages=accepted_stages,
            incidents=incidents, incident_list_mode=False, error=None)
    except Exception:
        app.logger.exception("Failed to load Maintenance Actions")
        return render_template("maintenance_action.html", report={}, maintenance_plan={}, incident={},
            incident_id=incident_id, investigation_id=investigation_id,
            stage_results={}, accepted_stages=[], error="Unable to load the maintenance action plan."), 500


@app.post("/maintenance-actions/generate-stage")
@login_required
def maintenance_generate_stage():
    payload = request.get_json(silent=True) or {}
    incident_id = str(payload.get("incident_id", "")).strip()
    investigation_id = str(payload.get("investigation_id", "")).strip()
    try:
        stage_no = int(payload.get("stage_no"))
    except (TypeError, ValueError):
        return jsonify({"error":"stage_no must be 1..5"}), 400
    if not incident_id or not investigation_id or stage_no not in range(1,6):
        return jsonify({"error":"incident_id, investigation_id and stage_no 1..5 are required"}), 400

    try:
        with get_db_connection() as conn:
            inv = conn.execute("""
                SELECT ia.*, ir.asset_id,ir.defect_type,ir.input_type,ir.source_filename,
                       ir.detection_count,ir.detections_json,ir.created_at_utc
                FROM investigation_analysis ia JOIN incident_repository ir ON ir.incident_id=ia.incident_id
                WHERE ia.incident_id=? AND ia.investigation_id=?
            """, (incident_id,investigation_id)).fetchone()
            if not inv:
                return jsonify({"error":"Incident/investigation pair was not found"}),404
            if stage_no > 1:
                prior = conn.execute("""SELECT 1 FROM maintenance_review_stage
                    WHERE incident_id=? AND investigation_id=? AND stage_no=?""",
                    (incident_id,investigation_id,stage_no-1)).fetchone()
                if not prior:
                    return jsonify({"error":f"Accept stage {stage_no-1} before generating this stage"}),409
            row=dict(inv)
            try: report=json.loads(row.get("report_json") or "{}")
            except (TypeError,json.JSONDecodeError): report={}
            accepted = [x["stage_no"] for x in conn.execute("""
                SELECT stage_no FROM maintenance_review_stage
                WHERE incident_id=? AND investigation_id=? ORDER BY stage_no
            """,(incident_id,investigation_id)).fetchall()]
            previous = {}
            for x in conn.execute("""
                SELECT stage_no,response_json FROM maintenance_stage_results
                WHERE incident_id=? AND investigation_id=? AND stage_no<?
                ORDER BY stage_no
            """,(incident_id,investigation_id,stage_no)).fetchall():
                try: previous[str(x["stage_no"])]=json.loads(x["response_json"] or "{}")
                except json.JSONDecodeError: previous[str(x["stage_no"])]={}
            context={
                "incident": {k:row.get(k) for k in ("incident_id","asset_id","defect_type","input_type",
                    "source_filename","detection_count","detections_json","created_at_utc")},
                "investigation_report": report,
                "accepted_stage_numbers": accepted,
                "prior_stage_responses": previous,
                "stage_number":stage_no,
            }

        result, raw_text = MaintenanceActionAgent().generate(stage_no,context)
        now=datetime.now(timezone.utc).isoformat()
        with get_db_connection() as conn:
            conn.execute("""
                INSERT INTO maintenance_stage_results
                (incident_id,investigation_id,stage_no,response_json,response_text,response_status,
                 model_name,prompt_version,generated_at_utc,updated_at_utc,updated_by)
                VALUES (?,?,?,?,?,'generated',?,?,?,?,?)
                ON CONFLICT(incident_id,investigation_id,stage_no) DO UPDATE SET
                  response_json=excluded.response_json,response_text=excluded.response_text,
                  response_status='generated',model_name=excluded.model_name,
                  prompt_version=excluded.prompt_version,updated_at_utc=excluded.updated_at_utc,
                  updated_by=excluded.updated_by
            """,(incident_id,investigation_id,stage_no,json.dumps(result,ensure_ascii=False),
                 raw_text,os.getenv("MAIP_MAINTENANCE_MODEL","openai/gpt-oss-120b"),
                 "maintenance-stage-v1",now,now,session.get("username","unknown")))
        return jsonify({"ok":True,"stage_no":stage_no,"response":result,"generated_at_utc":now})
    except Exception as exc:
        app.logger.exception("Maintenance stage %s generation failed",stage_no)
        return jsonify({"error":str(exc) if app.debug else "Stage generation failed. Check server logs."}),500


@app.post("/maintenance-actions/stage-decision")
@login_required
def maintenance_stage_decision():
    payload=request.get_json(silent=True) or {}
    incident_id=str(payload.get("incident_id","")).strip()
    investigation_id=str(payload.get("investigation_id","")).strip()
    try: stage_no=int(payload.get("stage_no"))
    except (TypeError,ValueError): return jsonify({"error":"stage_no must be 1..5"}),400
    if not incident_id or not investigation_id or stage_no not in range(1,6):
        return jsonify({"error":"incident_id, investigation_id and stage_no 1..5 are required"}),400
    now=datetime.now(timezone.utc).isoformat()
    with get_db_connection() as conn:
        valid=conn.execute("""SELECT 1 FROM investigation_analysis
            WHERE incident_id=? AND investigation_id=?""",(incident_id,investigation_id)).fetchone()
        if not valid: return jsonify({"error":"Incident/investigation pair not found"}),404
        generated=conn.execute("""SELECT 1 FROM maintenance_stage_results
            WHERE incident_id=? AND investigation_id=? AND stage_no=?""",
            (incident_id,investigation_id,stage_no)).fetchone()
        if not generated: return jsonify({"error":"Generate the stage response before accepting it"}),409
        if stage_no>1:
            prior=conn.execute("""SELECT 1 FROM maintenance_review_stage
                WHERE incident_id=? AND investigation_id=? AND stage_no=?""",
                (incident_id,investigation_id,stage_no-1)).fetchone()
            if not prior: return jsonify({"error":f"Accept stage {stage_no-1} first"}),409
        conn.execute("""INSERT INTO maintenance_review_stage
            (incident_id,investigation_id,stage_no,accepted_by,accepted_at_utc)
            VALUES (?,?,?,?,?) ON CONFLICT(incident_id,investigation_id,stage_no)
            DO UPDATE SET accepted_by=excluded.accepted_by,accepted_at_utc=excluded.accepted_at_utc""",
            (incident_id,investigation_id,stage_no,session.get("username","unknown"),now))
        accepted=[r["stage_no"] for r in conn.execute("""SELECT stage_no FROM maintenance_review_stage
            WHERE incident_id=? AND investigation_id=? ORDER BY stage_no""",(incident_id,investigation_id)).fetchall()]
    return jsonify({"ok":True,"accepted_stages":accepted})


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


if __name__ == "__main__":
    app.run(debug=True)
