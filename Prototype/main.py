"""Small, auditable API prototype for complaint intake and human review.

Model predictions are stored as immutable screening events. They do not set a
case disposition, replace a reviewer label, or automatically discard a report.
"""
from __future__ import annotations

import secrets
import sqlite3
import sys
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from pwdlib import PasswordHash
from starlette.middleware.sessions import SessionMiddleware


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MODEL_PATH = ROOT / "experiments" / "model_v1.joblib"
STATIC_PATH = Path(__file__).resolve().parent / "static"
DB = Path(__import__("os").environ.get("BARANGAY_DB", Path(__import__("tempfile").gettempdir()) / "barangay-prototype.sqlite3"))
PASSWORDS = PasswordHash.recommended()


def _load_model_bundle():
    if not MODEL_PATH.is_file():
        return None
    bundle = joblib.load(MODEL_PATH)
    if not isinstance(bundle, dict) or "pipeline" not in bundle:
        raise RuntimeError(f"Unexpected model bundle format at {MODEL_PATH}")
    if bundle.get("auto_discard") is not False or bundle.get("human_authority") is not True:
        raise RuntimeError("Model bundle must preserve human authority and disable auto-discard")
    return bundle


MODEL_BUNDLE = _load_model_bundle()


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def connect():
    path = Path(DB)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(path), timeout=20)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        yield connection
        connection.commit()
    except BaseException:
        connection.rollback()
        raise
    finally:
        connection.close()


def initialize() -> None:
    with connect() as db:
        db.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY,
                username TEXT NOT NULL UNIQUE,
                password TEXT NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('resident','admin')),
                created TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS complaints (
                id INTEGER PRIMARY KEY,
                owner_id INTEGER NOT NULL REFERENCES users(id),
                disposition TEXT NOT NULL DEFAULT 'Submitted',
                case_status TEXT DEFAULT 'Submitted',
                revision INTEGER NOT NULL DEFAULT 0,
                created TEXT NOT NULL,
                updated TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS versions (
                id INTEGER PRIMARY KEY,
                complaint_id INTEGER NOT NULL REFERENCES complaints(id),
                revision INTEGER NOT NULL,
                description TEXT NOT NULL,
                location TEXT,
                ongoing TEXT NOT NULL,
                created TEXT NOT NULL,
                UNIQUE(complaint_id, revision)
            );
            CREATE TRIGGER IF NOT EXISTS versions_no_update
            BEFORE UPDATE ON versions BEGIN SELECT RAISE(ABORT, 'versions are append-only'); END;
            CREATE TRIGGER IF NOT EXISTS versions_no_delete
            BEFORE DELETE ON versions BEGIN SELECT RAISE(ABORT, 'versions are append-only'); END;
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY,
                complaint_id INTEGER NOT NULL REFERENCES complaints(id),
                version_id INTEGER NOT NULL REFERENCES versions(id),
                model_name TEXT NOT NULL,
                model_version TEXT NOT NULL,
                predicted_label TEXT NOT NULL CHECK(predicted_label IN ('Valid','Suspicious','Spam')),
                margin REAL,
                routed_for_human_review INTEGER NOT NULL,
                auto_discard INTEGER NOT NULL DEFAULT 0 CHECK(auto_discard = 0),
                created TEXT NOT NULL
            );
            CREATE TRIGGER IF NOT EXISTS predictions_no_update
            BEFORE UPDATE ON predictions BEGIN SELECT RAISE(ABORT, 'predictions are immutable'); END;
            CREATE TRIGGER IF NOT EXISTS predictions_no_delete
            BEFORE DELETE ON predictions BEGIN SELECT RAISE(ABORT, 'predictions are immutable'); END;
            CREATE TABLE IF NOT EXISTS reviews (
                id INTEGER PRIMARY KEY,
                complaint_id INTEGER NOT NULL REFERENCES complaints(id),
                version_id INTEGER NOT NULL REFERENCES versions(id),
                reviewer_id INTEGER NOT NULL REFERENCES users(id),
                label TEXT NOT NULL CHECK(label IN ('Valid','Suspicious','Spam')),
                reason TEXT NOT NULL,
                permitted_for_training INTEGER NOT NULL DEFAULT 0,
                created TEXT NOT NULL
            );
            CREATE TRIGGER IF NOT EXISTS reviews_no_update
            BEFORE UPDATE ON reviews BEGIN SELECT RAISE(ABORT, 'reviews are immutable'); END;
            CREATE TRIGGER IF NOT EXISTS reviews_no_delete
            BEFORE DELETE ON reviews BEGIN SELECT RAISE(ABORT, 'reviews are immutable'); END;
            CREATE TABLE IF NOT EXISTS case_events (
                id INTEGER PRIMARY KEY,
                complaint_id INTEGER NOT NULL REFERENCES complaints(id),
                actor_id INTEGER NOT NULL REFERENCES users(id),
                action TEXT NOT NULL,
                reason TEXT,
                revision INTEGER NOT NULL,
                created TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS model_registry (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                model_version TEXT NOT NULL,
                artifact_path TEXT NOT NULL,
                active INTEGER NOT NULL DEFAULT 0,
                created TEXT NOT NULL,
                UNIQUE(name, model_version)
            );
            """
        )
        if MODEL_BUNDLE is not None:
            db.execute(
                "INSERT OR IGNORE INTO model_registry(id,name,model_version,artifact_path,active,created) VALUES(1,?,?,?,?,?)",
                (
                    MODEL_BUNDLE.get("model_name", "TF-IDF + LinearSVC"),
                    str(MODEL_BUNDLE.get("model_version", "v1")),
                    str(MODEL_PATH),
                    1,
                    now(),
                ),
            )


def _predict(text: str) -> dict:
    if MODEL_BUNDLE is None:
        raise HTTPException(status_code=503, detail="The trained model bundle is unavailable")
    pipeline = MODEL_BUNDLE["pipeline"]
    predicted = str(pipeline.predict([text])[0])
    raw_scores = np.asarray(pipeline.decision_function([text]), dtype=float)
    scores = raw_scores.reshape(-1)
    if scores.size >= 2:
        ordered = np.sort(scores)
        margin = float(ordered[-1] - ordered[-2])
    elif scores.size == 1:
        margin = float(abs(scores[0]))
    else:
        margin = None
    tau = float(MODEL_BUNDLE.get("provisional_oof_tau", 1.0))
    routed = predicted == "Suspicious" or (margin is not None and margin <= tau)
    return {
        "predicted_label": predicted,
        "display_label": "Needs Human Review" if routed else predicted,
        "margin": margin,
        "routed_for_human_review": bool(routed),
        "tau": tau,
        "tau_is_probability_calibrated": bool(MODEL_BUNDLE.get("tau_is_probability_calibrated", False)),
        "auto_discard": False,
        "model_name": str(MODEL_BUNDLE.get("model_name", "TF-IDF + LinearSVC")),
        "model_version": str(MODEL_BUNDLE.get("model_version", "v1")),
    }


@asynccontextmanager
async def lifespan(_: FastAPI):
    initialize()
    yield


app = FastAPI(title="Barangay Complaint Intake Prototype", version="1.0", lifespan=lifespan)
app.add_middleware(
    SessionMiddleware,
    secret_key=__import__("os").environ.get("BARANGAY_SESSION_SECRET", secrets.token_urlsafe(32)),
    same_site="lax",
    https_only=False,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://testserver", "http://localhost:8000", "http://127.0.0.1:8000"],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-CSRF-Token"],
)
if STATIC_PATH.is_dir():
    app.mount("/static", StaticFiles(directory=STATIC_PATH), name="static")


class Credentials(BaseModel):
    username: str = Field(min_length=3, max_length=64, pattern=r"^[A-Za-z0-9_.-]+$")
    password: str = Field(min_length=12, max_length=256)


class ComplaintInput(BaseModel):
    description: str = Field(min_length=1, max_length=10000)
    location: str | None = Field(default=None, max_length=500)
    ongoing: Literal["Yes", "No"] = "No"


class ReviewInput(BaseModel):
    label: Literal["Valid", "Suspicious", "Spam"]
    reason: str = Field(min_length=1, max_length=2000)
    permitted: bool = False
    revision: int = Field(ge=0)


class ActionInput(BaseModel):
    action: Literal["clarify", "accept", "reject", "ongoing", "resolved"]
    reason: str | None = Field(default=None, max_length=2000)
    revision: int = Field(ge=0)


class RespondInput(BaseModel):
    description: str = Field(min_length=1, max_length=10000)
    location: str | None = Field(default=None, max_length=500)
    ongoing: Literal["Yes", "No"] = "No"
    revision: int = Field(ge=0)


class TrainInput(BaseModel):
    review_ids: list[int] = Field(default_factory=list, max_length=5000)
    acknowledge: bool = False


class ActivateInput(BaseModel):
    acknowledge: bool = False


def _origin_is_same(request: Request) -> bool:
    origin = request.headers.get("origin")
    if not origin:
        return False
    parsed = urlsplit(origin)
    base = urlsplit(str(request.base_url))
    return parsed.scheme == base.scheme and parsed.netloc == base.netloc


def _check_origin_if_sent(request: Request) -> None:
    if request.headers.get("origin") and not _origin_is_same(request):
        raise HTTPException(status_code=403, detail="Cross-origin request rejected")


def _current_user(request: Request) -> dict:
    user_id = request.session.get("user_id")
    if not user_id:
        raise HTTPException(status_code=401, detail="Authentication required")
    with connect() as db:
        row = db.execute("SELECT id,username,role FROM users WHERE id=?", (user_id,)).fetchone()
    if row is None:
        request.session.clear()
        raise HTTPException(status_code=401, detail="Session is no longer valid")
    return dict(row)


def _admin(request: Request) -> dict:
    user = _current_user(request)
    if user["role"] != "admin":
        raise HTTPException(status_code=403, detail="Administrator access required")
    return user


def _csrf(request: Request) -> dict:
    user = _current_user(request)
    if not _origin_is_same(request):
        raise HTTPException(status_code=403, detail="A same-origin request is required")
    expected = request.session.get("csrf")
    supplied = request.headers.get("x-csrf-token")
    if not expected or not supplied or not secrets.compare_digest(str(expected), supplied):
        raise HTTPException(status_code=403, detail="Invalid CSRF token")
    return user


def _csrf_admin(request: Request) -> dict:
    user = _csrf(request)
    if user["role"] != "admin":
        raise HTTPException(status_code=403, detail="Administrator access required")
    return user


def _complaint_for_user(complaint_id: int, user: dict) -> sqlite3.Row:
    with connect() as db:
        row = db.execute("SELECT * FROM complaints WHERE id=?", (complaint_id,)).fetchone()
    if row is None or (user["role"] != "admin" and row["owner_id"] != user["id"]):
        raise HTTPException(status_code=404, detail="Complaint not found")
    return row


def _check_revision(row: sqlite3.Row, expected: int) -> None:
    if int(row["revision"]) != expected:
        raise HTTPException(status_code=409, detail="Complaint changed; reload before updating")


def _add_event(db: sqlite3.Connection, complaint_id: int, actor_id: int, action: str, reason: str | None, revision: int) -> None:
    db.execute(
        "INSERT INTO case_events(complaint_id,actor_id,action,reason,revision,created) VALUES(?,?,?,?,?,?)",
        (complaint_id, actor_id, action, reason, revision, now()),
    )


@app.get("/")
def index():
    index_path = STATIC_PATH / "index.html"
    if not index_path.is_file():
        raise HTTPException(status_code=404, detail="Prototype interface is unavailable")
    return FileResponse(index_path)


@app.post("/api/register", status_code=201)
def register(body: Credentials, request: Request):
    _check_origin_if_sent(request)
    with connect() as db:
        try:
            cursor = db.execute(
                "INSERT INTO users(username,password,role,created) VALUES(?,?,'resident',?)",
                (body.username, PASSWORDS.hash(body.password), now()),
            )
        except sqlite3.IntegrityError:
            raise HTTPException(status_code=409, detail="Username is already registered")
    return {"id": cursor.lastrowid, "username": body.username, "role": "resident"}


def _login(body: Credentials, request: Request, required_role: str | None):
    _check_origin_if_sent(request)
    with connect() as db:
        row = db.execute("SELECT * FROM users WHERE username=?", (body.username,)).fetchone()
    if row is None or not PASSWORDS.verify(body.password, row["password"]):
        raise HTTPException(status_code=401, detail="Invalid username or password")
    if required_role and row["role"] != required_role:
        raise HTTPException(status_code=401, detail="Invalid username or password")
    request.session.clear()
    csrf_token = secrets.token_urlsafe(32)
    request.session.update({"user_id": int(row["id"]), "csrf": csrf_token})
    return {"id": int(row["id"]), "username": row["username"], "role": row["role"], "csrf": csrf_token}


@app.post("/api/login")
def login(body: Credentials, request: Request):
    return _login(body, request, "resident")


@app.post("/api/admin/login")
def admin_login(body: Credentials, request: Request):
    return _login(body, request, "admin")


@app.post("/api/complaints", status_code=201)
def submit_complaint(body: ComplaintInput, request: Request):
    user = _csrf(request)
    if user["role"] != "resident":
        raise HTTPException(status_code=403, detail="Resident account required for intake")
    prediction = _predict(body.description)
    stamp = now()
    with connect() as db:
        cursor = db.execute(
            "INSERT INTO complaints(owner_id,disposition,case_status,revision,created,updated) VALUES(?,'Submitted','Submitted',0,?,?)",
            (user["id"], stamp, stamp),
        )
        complaint_id = int(cursor.lastrowid)
        version_cursor = db.execute(
            "INSERT INTO versions(complaint_id,revision,description,location,ongoing,created) VALUES(?,0,?,?,?,?)",
            (complaint_id, body.description, body.location, body.ongoing, stamp),
        )
        db.execute(
            "INSERT INTO predictions(complaint_id,version_id,model_name,model_version,predicted_label,margin,routed_for_human_review,auto_discard,created) VALUES(?,?,?,?,?,?,?,?,?)",
            (
                complaint_id,
                int(version_cursor.lastrowid),
                prediction["model_name"],
                prediction["model_version"],
                prediction["predicted_label"],
                prediction["margin"],
                int(prediction["routed_for_human_review"]),
                0,
                stamp,
            ),
        )
        _add_event(db, complaint_id, user["id"], "submitted", None, 0)
    return {"id": complaint_id, "revision": 0, "model_prediction": prediction, "auto_discard": False}


@app.get("/api/complaints")
def list_complaints(request: Request):
    user = _current_user(request)
    with connect() as db:
        if user["role"] == "admin":
            rows = db.execute("SELECT * FROM complaints ORDER BY id DESC").fetchall()
        else:
            rows = db.execute("SELECT * FROM complaints WHERE owner_id=? ORDER BY id DESC", (user["id"],)).fetchall()
    return {"complaints": [dict(row) for row in rows]}


@app.get("/api/complaints/{complaint_id}")
def complaint_detail(complaint_id: int, request: Request):
    user = _current_user(request)
    complaint = _complaint_for_user(complaint_id, user)
    with connect() as db:
        versions = db.execute(
            "SELECT id,revision,description,location,ongoing,created FROM versions WHERE complaint_id=? ORDER BY revision",
            (complaint_id,),
        ).fetchall()
        predictions = db.execute(
            "SELECT id,version_id,model_name,model_version,predicted_label AS label,margin,routed_for_human_review,auto_discard,created FROM predictions WHERE complaint_id=? ORDER BY id",
            (complaint_id,),
        ).fetchall()
        if user["role"] == "admin":
            reviews = db.execute(
                "SELECT id,version_id,reviewer_id,label,reason,permitted_for_training,created FROM reviews WHERE complaint_id=? ORDER BY id",
                (complaint_id,),
            ).fetchall()
            events = db.execute(
                "SELECT id,actor_id,action,reason,revision,created FROM case_events WHERE complaint_id=? ORDER BY id",
                (complaint_id,),
            ).fetchall()
        else:
            reviews = []
            events = []
    return {
        "complaint": dict(complaint),
        "versions": [dict(row) for row in versions],
        "model_predictions": [dict(row) for row in predictions],
        "reviews": [dict(row) for row in reviews],
        "events": [dict(row) for row in events],
    }


@app.post("/api/complaints/{complaint_id}/review")
def review_complaint(complaint_id: int, body: ReviewInput, request: Request):
    reviewer = _csrf_admin(request)
    complaint = _complaint_for_user(complaint_id, reviewer)
    _check_revision(complaint, body.revision)
    stamp = now()
    with connect() as db:
        latest = db.execute(
            "SELECT * FROM versions WHERE complaint_id=? ORDER BY revision DESC LIMIT 1", (complaint_id,)
        ).fetchone()
        if latest is None:
            raise HTTPException(status_code=409, detail="Complaint has no narrative version")
        cursor = db.execute(
            "INSERT INTO reviews(complaint_id,version_id,reviewer_id,label,reason,permitted_for_training,created) VALUES(?,?,?,?,?,?,?)",
            (complaint_id, latest["id"], reviewer["id"], body.label, body.reason.strip(), int(body.permitted), stamp),
        )
        new_revision = body.revision + 1
        db.execute("UPDATE complaints SET revision=?,updated=? WHERE id=?", (new_revision, stamp, complaint_id))
        _add_event(db, complaint_id, reviewer["id"], "reviewed", body.reason.strip(), new_revision)
    return {"id": int(cursor.lastrowid), "reviewer_label": body.label, "revision": new_revision}


@app.post("/api/complaints/{complaint_id}/action")
def complaint_action(complaint_id: int, body: ActionInput, request: Request):
    actor = _csrf_admin(request)
    complaint = _complaint_for_user(complaint_id, actor)
    _check_revision(complaint, body.revision)
    if body.action in {"clarify", "reject", "ongoing", "resolved"} and not (body.reason or "").strip():
        raise HTTPException(status_code=422, detail="A reason is required for this action")
    stamp = now()
    with connect() as db:
        latest = db.execute(
            "SELECT * FROM versions WHERE complaint_id=? ORDER BY revision DESC LIMIT 1", (complaint_id,)
        ).fetchone()
        if latest is None:
            raise HTTPException(status_code=409, detail="Complaint has no narrative version")
        if body.action in {"clarify", "accept", "reject"}:
            verified = db.execute(
                "SELECT id FROM reviews WHERE complaint_id=? AND version_id=? ORDER BY id DESC LIMIT 1",
                (complaint_id, latest["id"]),
            ).fetchone()
            if verified is None:
                raise HTTPException(status_code=409, detail="A reviewer must verify the current narrative first")
        old_status = complaint["case_status"]
        if body.action == "clarify":
            new_status, disposition = "Under Review", "Under review"
        elif body.action == "accept":
            new_status, disposition = "Under Review", "Under review"
        elif body.action == "reject":
            new_status, disposition = None, "Rejected"
        elif body.action == "ongoing":
            if old_status != "Under Review":
                raise HTTPException(status_code=409, detail="A case must be under review before work starts")
            new_status, disposition = "In Progress", "In progress"
        else:
            if old_status != "In Progress":
                raise HTTPException(status_code=409, detail="A case must be in progress before it can be resolved")
            new_status, disposition = "Resolved", "Resolved"
        new_revision = body.revision + 1
        db.execute(
            "UPDATE complaints SET disposition=?,case_status=?,revision=?,updated=? WHERE id=?",
            (disposition, new_status, new_revision, stamp, complaint_id),
        )
        _add_event(db, complaint_id, actor["id"], body.action, body.reason, new_revision)
    return {"action": body.action, "case_status": new_status, "revision": new_revision}


@app.post("/api/complaints/{complaint_id}/respond")
def respond_to_clarification(complaint_id: int, body: RespondInput, request: Request):
    resident = _csrf(request)
    complaint = _complaint_for_user(complaint_id, resident)
    if resident["role"] != "resident":
        raise HTTPException(status_code=403, detail="Resident account required")
    _check_revision(complaint, body.revision)
    if complaint["case_status"] != "Under Review":
        raise HTTPException(status_code=409, detail="The case is not awaiting a clarification response")
    with connect() as db:
        last_event = db.execute(
            "SELECT action FROM case_events WHERE complaint_id=? ORDER BY id DESC LIMIT 1", (complaint_id,)
        ).fetchone()
        if last_event is None or last_event["action"] != "clarify":
            raise HTTPException(status_code=409, detail="A staff clarification request is required")
        last_version = db.execute(
            "SELECT COALESCE(MAX(revision),-1) AS revision FROM versions WHERE complaint_id=?", (complaint_id,)
        ).fetchone()["revision"]
        new_revision = body.revision + 1
        db.execute(
            "INSERT INTO versions(complaint_id,revision,description,location,ongoing,created) VALUES(?,?,?,?,?,?)",
            (complaint_id, int(last_version) + 1, body.description, body.location, body.ongoing, now()),
        )
        db.execute("UPDATE complaints SET revision=?,updated=? WHERE id=?", (new_revision, now(), complaint_id))
        _add_event(db, complaint_id, resident["id"], "responded", None, new_revision)
    return {"revision": new_revision, "case_status": "Under Review"}


@app.get("/api/models")
def models_overview(request: Request):
    _admin(request)
    with connect() as db:
        models = db.execute("SELECT * FROM model_registry ORDER BY id").fetchall()
        feedback = db.execute(
            "SELECT id,complaint_id,version_id,reviewer_id,label,reason,created FROM reviews WHERE permitted_for_training=1 ORDER BY id"
        ).fetchall()
    return {"models": [dict(row) for row in models], "feedback": [dict(row) for row in feedback]}


@app.post("/api/models/train")
def train_model(body: TrainInput, request: Request):
    _csrf_admin(request)
    if not body.review_ids or len(set(body.review_ids)) != len(body.review_ids):
        raise HTTPException(status_code=409, detail="Select distinct, eligible verified review records")
    placeholders = ",".join("?" for _ in body.review_ids)
    with connect() as db:
        rows = db.execute(
            f"SELECT id,permitted_for_training FROM reviews WHERE id IN ({placeholders})",
            tuple(body.review_ids),
        ).fetchall()
    if len(rows) != len(body.review_ids) or any(not row["permitted_for_training"] for row in rows):
        raise HTTPException(status_code=409, detail="Unknown or ineligible feedback record")
    raise HTTPException(status_code=409, detail="Retraining requires a separate offline evaluation and model approval")


@app.post("/api/models/{model_id}/activate")
def activate_model(model_id: int, body: ActivateInput, request: Request):
    _csrf_admin(request)
    if not body.acknowledge:
        raise HTTPException(status_code=422, detail="Explicit model approval acknowledgement is required")
    with connect() as db:
        exists = db.execute("SELECT id FROM model_registry WHERE id=?", (model_id,)).fetchone()
    if exists is None:
        raise HTTPException(status_code=409, detail="No evaluated candidate model is available")
    raise HTTPException(status_code=409, detail="The frozen v1 model cannot be replaced without offline evaluation")
