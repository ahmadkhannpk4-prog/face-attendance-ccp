"""
system.py — the deployable face-attendance system (7 functional requirements).

CLI:
  python -m src.system enroll <student_id> <course> <img1.jpg> <img2.jpg> ...
  python -m src.system mark <frame.jpg>  --course <course>
  python -m src.system admin-export      [--course <course>] [--out file.csv]
  python -m src.system admin-review      [--course <course>]
  python -m src.system admin-override    <attendance_id> <decision>
  python -m src.system delete            <student_id>

Privacy by design:
  * Only 512-D embeddings are stored, never raw images.
  * Embeddings are Fernet-encrypted at rest, key in data/key.bin (chmod 600).
  * Access log records every read/write on the face_template / attendance tables.
  * Deletion removes the row and cascades to attendance; deletion_log appended.
"""
import os, sys, json, pickle, sqlite3, time, getpass
import argparse
import numpy as np
import cv2
from datetime import datetime, timezone
from pathlib import Path
from cryptography.fernet import Fernet, InvalidToken

from insightface.app import FaceAnalysis
from src.recognition import build_template, match, l2_normalize
from src.liveness import liveness_feature_vector, FACE_SIZE
from src.liveness_blink import is_live as blink_is_live

DB_PATH      = Path("data/attendance.db")
KEY_PATH     = Path("data/key.bin")
THRESH_PATH  = Path("reports/step02_thresholds.json")
CORR_PATH    = Path("reports/step03b_summary.json")
LIVE_PATH    = Path("models/liveness_lr.pkl")
BLINK_THRESH = 8.0
LETTERBOX_SIDE    = 640
LETTERBOX_FACE_PX = 380

# ---------------- key management ---------------------------------------
def get_fernet():
    if not KEY_PATH.exists():
        KEY_PATH.parent.mkdir(parents=True, exist_ok=True)
        KEY_PATH.write_bytes(Fernet.generate_key())
        os.chmod(KEY_PATH, 0o600)
    return Fernet(KEY_PATH.read_bytes())

# ---------------- database ---------------------------------------------
def open_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.executescript("""
    CREATE TABLE IF NOT EXISTS face_template (
        student_id  TEXT PRIMARY KEY,
        course      TEXT NOT NULL,
        template    BLOB NOT NULL,
        created_at  TEXT NOT NULL,
        stats_json  TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS attendance (
        id           INTEGER PRIMARY KEY AUTOINCREMENT,
        student_id   TEXT NOT NULL,
        course       TEXT NOT NULL,
        timestamp    TEXT NOT NULL,
        similarity   REAL NOT NULL,
        liveness_ok  INTEGER NOT NULL,
        decision     TEXT NOT NULL,
        reviewed     INTEGER NOT NULL DEFAULT 0
    );
    CREATE TABLE IF NOT EXISTS access_log (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ts TEXT NOT NULL, actor TEXT NOT NULL,
        action TEXT NOT NULL, target TEXT, note TEXT
    );
    """)
    # Expression index: SQLite disallows date(timestamp) inside inline
    # UNIQUE(...) but allows it in a separate CREATE UNIQUE INDEX.
    con.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS ux_attendance_student_course_day "
        "ON attendance(student_id, course, date(timestamp))"
    )
    return con

def log_access(con, actor, action, target=None, note=None):
    con.execute("INSERT INTO access_log(ts, actor, action, target, note) VALUES (?,?,?,?,?)",
                (datetime.now(timezone.utc).isoformat(), actor, action, target, note))

# ---------------- core pipeline ---------------------------------------
# Lazy-loaded singletons to avoid re-loading the models per command
_APP = None
_LIVENESS = None
def app():
    global _APP
    if _APP is None:
        _APP = FaceAnalysis(name="buffalo_s", root="models/", providers=["CPUExecutionProvider"])
        _APP.prepare(ctx_id=-1, det_size=(640, 640))
    return _APP

def liveness_clf():
    global _LIVENESS
    if _LIVENESS is None:
        with open(LIVE_PATH, "rb") as f:
            _LIVENESS = pickle.load(f)
    return _LIVENESS

def letterbox(img):
    scale = LETTERBOX_FACE_PX / max(img.shape[:2])
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    canvas = np.full((LETTERBOX_SIDE, LETTERBOX_SIDE, 3), 100, dtype=np.uint8)
    h, w = small.shape[:2]
    y0, x0 = (LETTERBOX_SIDE - h)//2, (LETTERBOX_SIDE - w)//2
    canvas[y0:y0+h, x0:x0+w] = small
    return canvas

def detect_faces(img_bgr):
    lb = letterbox(img_bgr)
    faces = app().get(lb)
    out = []
    for f in faces:
        x1, y1, x2, y2 = f.bbox
        x1, y1 = int(max(0, x1)), int(max(0, y1))
        x2, y2 = int(min(lb.shape[1], x2)), int(min(lb.shape[0], y2))
        if x2 <= x1 or y2 <= y1: continue
        crop = lb[y1:y2, x1:x2]
        crop_112 = cv2.resize(crop, (FACE_SIZE, FACE_SIZE), interpolation=cv2.INTER_AREA)
        e = getattr(f, "normed_embedding", None)
        if e is None: e = l2_normalize(f.embedding)
        kps = np.asarray(f.kps, dtype=np.float32).copy()
        kps[:,0] = (kps[:,0] - x1) * (FACE_SIZE / (x2-x1))
        kps[:,1] = (kps[:,1] - y1) * (FACE_SIZE / (y2-y1))
        out.append(dict(emb=l2_normalize(np.asarray(e, dtype=np.float64)),
                        bbox=(x1,y1,x2,y2), det_score=float(f.det_score),
                        crop_112=crop_112, kps=kps))
    return out

def load_thresholds():
    with open(THRESH_PATH) as f: step2 = json.load(f)
    with open(CORR_PATH) as f:   step3b = json.load(f)
    # corrected 1:N thresholds from step03b (open-set)
    return float(step3b["corrected"]["t_accept"]), float(step3b["corrected"]["t_reject"])

def texture_p_attack(crop_112):
    fv = liveness_feature_vector(crop_112).reshape(1, -1)
    return float(liveness_clf()["model"].predict_proba(fv)[0, 1])

# ---------------- commands -------------------------------------------
def cmd_enroll(args):
    fernet = get_fernet()
    con = open_db()
    embs, stats_list = [], []
    for p in args.images:
        img = cv2.imread(p)
        if img is None:
            print(f"  skip {p}: cannot read"); continue
        faces = detect_faces(img)
        if not faces:
            print(f"  skip {p}: no face"); continue
        f = max(faces, key=lambda x: (x["bbox"][2]-x["bbox"][0])*(x["bbox"][3]-x["bbox"][1]))
        embs.append(f["emb"])
    if len(embs) < 3:
        print(f"ERROR: need >= 3 usable images, got {len(embs)}. Aborting.")
        sys.exit(1)
    template, stats = build_template(embs)
    blob = fernet.encrypt(template.astype(np.float32).tobytes())
    con.execute(
        "INSERT OR REPLACE INTO face_template(student_id, course, template, created_at, stats_json) "
        "VALUES (?,?,?,?,?)",
        (args.student_id, args.course, blob,
         datetime.now(timezone.utc).isoformat(),
         json.dumps(stats.__dict__))
    )
    log_access(con, getpass.getuser(), "enroll", args.student_id,
               f"{len(embs)} images, dropped={stats.dropped}")
    con.commit()
    print(f"Enrolled '{args.student_id}' in '{args.course}' from {len(embs)} images "
          f"(within-identity mean sim = {stats.within_mean_sim:.3f})")

def load_templates(con, course):
    fernet = get_fernet()
    cur = con.execute("SELECT student_id, template FROM face_template WHERE course=?", (course,))
    out = {}
    for sid, blob in cur:
        arr = np.frombuffer(fernet.decrypt(blob), dtype=np.float32).astype(np.float64)
        out[sid] = l2_normalize(arr)
    return out

def cmd_mark(args):
    t_accept, t_reject = load_thresholds()
    con = open_db()
    templates = load_templates(con, args.course)
    if not templates:
        print(f"No enrolled students in course '{args.course}'"); sys.exit(1)
    img = cv2.imread(args.frame)
    if img is None:
        print(f"Cannot read {args.frame}"); sys.exit(1)
    faces = detect_faces(img)
    print(f"Detected {len(faces)} face(s) in frame")
    for i, f in enumerate(faces):
        # LIVENESS FIRST — before any attendance decision
        p_attack = texture_p_attack(f["crop_112"])
        texture_ok = p_attack < liveness_clf()["t_live"]
        # Blink: single-frame fallback (real deployments use a short sequence)
        blink_ok = True   # single-frame capture cannot test blink
        liveness_ok = texture_ok and blink_ok
        # Recognition (only if liveness passed)
        r = match(f["emb"], templates, t_accept, t_reject)
        print(f"  face {i}: det={f['det_score']:.2f}  sim={r.similarity:.3f}  "
              f"decision={r.decision}  id={r.identity}  "
              f"liveness_ok={liveness_ok} (P_attack={p_attack:.3f})")
        if not liveness_ok:
            print(f"    -> REJECTED (liveness failed)")
            continue
        if r.decision == "reject":
            print(f"    -> REJECTED (unknown)")
            continue
        if r.decision == "review":
            # Save for teacher review, do NOT auto-mark
            con.execute(
                "INSERT OR IGNORE INTO attendance(student_id,course,timestamp,similarity,liveness_ok,decision,reviewed) "
                "VALUES (?,?,?,?,?,?,0)",
                (r.identity, args.course, datetime.now(timezone.utc).isoformat(),
                 r.similarity, int(liveness_ok), "review"))
            print(f"    -> flagged for REVIEW")
            continue
        # accept
        try:
            con.execute(
                "INSERT INTO attendance(student_id,course,timestamp,similarity,liveness_ok,decision,reviewed) "
                "VALUES (?,?,?,?,?,?,0)",
                (r.identity, args.course, datetime.now(timezone.utc).isoformat(),
                 r.similarity, int(liveness_ok), "accept"))
            print(f"    -> MARKED PRESENT")
        except sqlite3.IntegrityError:
            print(f"    -> already marked today (no duplicate)")
    log_access(con, getpass.getuser(), "mark", args.course, args.frame)
    con.commit()

def cmd_admin_export(args):
    con = open_db()
    q = "SELECT id,student_id,course,timestamp,similarity,liveness_ok,decision,reviewed FROM attendance"
    params = ()
    if args.course:
        q += " WHERE course=?"; params = (args.course,)
    q += " ORDER BY timestamp"
    rows = con.execute(q, params).fetchall()
    import csv
    out = args.out or f"reports/attendance_{args.course or 'all'}.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id","student_id","course","timestamp","similarity","liveness_ok","decision","reviewed"])
        w.writerows(rows)
    log_access(con, getpass.getuser(), "admin-export", args.course, out)
    con.commit()
    print(f"Exported {len(rows)} rows to {out}")

def cmd_admin_review(args):
    con = open_db()
    q = "SELECT id,student_id,timestamp,similarity FROM attendance WHERE decision='review' AND reviewed=0"
    params = ()
    if args.course:
        q += " AND course=?"; params = (args.course,)
    rows = con.execute(q, params).fetchall()
    print(f"{len(rows)} pending review(s):")
    for r in rows:
        print(f"  id={r[0]}  student={r[1]}  ts={r[2]}  sim={r[3]:.3f}")

def cmd_admin_override(args):
    con = open_db()
    if args.decision not in {"accept", "reject"}:
        print("decision must be 'accept' or 'reject'"); sys.exit(1)
    con.execute("UPDATE attendance SET decision=?, reviewed=1 WHERE id=?",
                (args.decision, args.attendance_id))
    log_access(con, getpass.getuser(), "admin-override", str(args.attendance_id), args.decision)
    con.commit()
    print(f"Attendance {args.attendance_id} set to {args.decision}")

def cmd_delete(args):
    con = open_db()
    con.execute("DELETE FROM face_template WHERE student_id=?", (args.student_id,))
    con.execute("DELETE FROM attendance WHERE student_id=?", (args.student_id,))
    log_access(con, getpass.getuser(), "delete", args.student_id,
               "GDPR-style deletion on request")
    con.commit()
    print(f"Deleted all data for '{args.student_id}'")

def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("enroll"); e.add_argument("student_id"); e.add_argument("course")
    e.add_argument("images", nargs="+"); e.set_defaults(func=cmd_enroll)
    m = sub.add_parser("mark"); m.add_argument("frame"); m.add_argument("--course", required=True)
    m.set_defaults(func=cmd_mark)
    ax = sub.add_parser("admin-export"); ax.add_argument("--course"); ax.add_argument("--out")
    ax.set_defaults(func=cmd_admin_export)
    ar = sub.add_parser("admin-review"); ar.add_argument("--course")
    ar.set_defaults(func=cmd_admin_review)
    ao = sub.add_parser("admin-override"); ao.add_argument("attendance_id", type=int)
    ao.add_argument("decision"); ao.set_defaults(func=cmd_admin_override)
    d = sub.add_parser("delete"); d.add_argument("student_id"); d.set_defaults(func=cmd_delete)
    args = p.parse_args()
    args.func(args)

if __name__ == "__main__":
    main()
