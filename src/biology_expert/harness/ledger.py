"""Transactional scene state. SQLite is authoritative; JSON files are projections."""
import json
import sqlite3
from pathlib import Path
from filelock import FileLock

from ..state import digest
from ..workflows.artifacts import save

REVIEW_SCHEMA = """CREATE TABLE IF NOT EXISTS reviews(scene_id TEXT,storyboard_scene_sha256 TEXT,video_sha256 TEXT,review_stage TEXT,verdict TEXT,
 payload_json TEXT,ingested_at INTEGER,PRIMARY KEY(scene_id,storyboard_scene_sha256,video_sha256,review_stage));"""

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS scenes(
 scene_id TEXT PRIMARY KEY, storyboard_scene_sha256 TEXT NOT NULL, contract TEXT NOT NULL,
 status TEXT NOT NULL, active_candidate_id TEXT, approved_candidate_id TEXT, best_candidate_id TEXT,
 draft TEXT NOT NULL DEFAULT '{{}}', sprites TEXT NOT NULL DEFAULT '{{}}', reason TEXT, updated_at INTEGER);
CREATE TABLE IF NOT EXISTS candidates(
 candidate_id TEXT PRIMARY KEY, scene_id TEXT, storyboard_scene_sha256 TEXT, candidate_fingerprint TEXT,
 attempt_dir TEXT, video_path TEXT, video_sha256 TEXT, l0_passed INTEGER, l0_report_json TEXT,
 l1_verdict TEXT, l1_report_json TEXT, created_at INTEGER);
CREATE TABLE IF NOT EXISTS cut_repairs(
 scene_id TEXT, fingerprint TEXT, feedback TEXT NOT NULL, resolved INTEGER NOT NULL DEFAULT 0,
 PRIMARY KEY(scene_id,fingerprint));
{REVIEW_SCHEMA}
CREATE TABLE IF NOT EXISTS contract_reconciliations(
 scene_id TEXT PRIMARY KEY, storyboard_scene_sha256 TEXT NOT NULL, result_json TEXT);
CREATE TABLE IF NOT EXISTS tool_invocations(idempotency_key TEXT PRIMARY KEY,status TEXT,
 result_json TEXT,created_at INTEGER);
"""


class Ledger:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = FileLock(self.root / ".harness.lock")
        self.db = sqlite3.connect(self.root / "harness_state.sqlite")
        self.db.row_factory = sqlite3.Row
        with self.lock:
            self.db.executescript(SCHEMA)
            if "storyboard_scene_sha256" not in {r["name"] for r in self.db.execute("PRAGMA table_info(reviews)")}:
                with self.db:
                    self.db.execute("BEGIN")
                    self.db.execute("ALTER TABLE reviews RENAME TO legacy_reviews")
                    self.db.execute(REVIEW_SCHEMA)
                    self.db.execute("""INSERT OR IGNORE INTO reviews
                        SELECT r.scene_id,c.storyboard_scene_sha256,r.video_sha256,r.review_stage,
                               r.verdict,r.payload_json,r.ingested_at FROM legacy_reviews r JOIN candidates c
                        ON c.scene_id=r.scene_id AND c.video_sha256=r.video_sha256
                        AND c.l1_verdict=r.verdict AND c.l1_report_json=r.payload_json""")
                    self.db.execute("DROP TABLE legacy_reviews")

    def scene(self, sid):
        row = self.db.execute("SELECT * FROM scenes WHERE scene_id=?", (sid,)).fetchone()
        if row is None:
            raise KeyError(sid)
        return dict(row)

    def sync(self, scene):
        sid, sha = scene["scene_id"], digest(scene)
        with self.lock, self.db:
            self.db.execute("""INSERT INTO scenes(scene_id,storyboard_scene_sha256,contract,status,updated_at)
                VALUES(?,?,?,'NEEDS_PRODUCE',unixepoch()) ON CONFLICT(scene_id) DO UPDATE SET
                storyboard_scene_sha256=excluded.storyboard_scene_sha256,contract=excluded.contract,
                status='NEEDS_PRODUCE',active_candidate_id=NULL,approved_candidate_id=NULL,
                best_candidate_id=NULL,draft='{}',sprites='{}',reason=NULL,updated_at=unixepoch()
                WHERE scenes.storyboard_scene_sha256<>excluded.storyboard_scene_sha256""",(sid,sha,json.dumps(scene)))

    def reconciliation(self, sid):
        row = self.db.execute("SELECT * FROM contract_reconciliations WHERE scene_id=?", (sid,)).fetchone()
        return dict(row) if row else None

    def recent_l1_blockers(self, sid, contract_sha):
        rows = list(self.db.execute("""SELECT l0_passed,l1_verdict,video_sha256,l1_report_json FROM candidates
            WHERE scene_id=? AND storyboard_scene_sha256=? ORDER BY rowid DESC LIMIT 2""", (sid,contract_sha)))
        if len(rows) != 2 or any(not row["l0_passed"] or row["l1_verdict"] != "REVISE" for row in rows):
            return []
        if rows[0]["video_sha256"] == rows[1]["video_sha256"]:
            return []
        return [[finding for finding in json.loads(row["l1_report_json"]).get("findings", [])
                 if isinstance(finding, dict) and finding.get("blocking") is True] for row in reversed(rows)]

    def candidate(self, sid):
        row = self.db.execute("""SELECT c.* FROM candidates c JOIN scenes s
            ON c.candidate_id=s.active_candidate_id WHERE s.scene_id=?""",(sid,)).fetchone()
        return dict(row) if row else {}

    def rejected(self,sid):
        return [r[0] for r in self.db.execute("""SELECT DISTINCT candidate_fingerprint FROM candidates
            WHERE scene_id=? AND (l0_passed=0 OR l1_verdict='REVISE') UNION SELECT fingerprint FROM cut_repairs WHERE scene_id=?""",(sid,sid))]

    def rejected_cut_video_sha256(self, sid):
        # Older checkpoints recorded the rejected fingerprint only.
        rows = self.db.execute("""SELECT DISTINCT
            coalesce(json_extract(r.feedback,'$.rejected_video_sha256'), c.video_sha256)
            FROM cut_repairs r LEFT JOIN candidates c ON
                json_extract(r.feedback,'$.rejected_video_sha256') IS NULL
                AND c.scene_id=r.scene_id AND c.candidate_fingerprint=r.fingerprint
            WHERE r.scene_id=?""", (sid,))
        return {row[0] for row in rows if row[0] is not None}

    def cut_feedback(self,sid):
        row=self.db.execute("SELECT feedback FROM cut_repairs WHERE scene_id=? AND resolved=0 ORDER BY rowid DESC LIMIT 1",(sid,)).fetchone()
        if row is None:
            return None
        return json.loads(row[0]) | {"rejected_cut_video_sha256":sorted(self.rejected_cut_video_sha256(sid))}

    def reopen_cut(self,sid,feedback,limit):
        with self.lock,self.db:
            rounds=self.db.execute("SELECT count(*) FROM cut_repairs").fetchone()[0]
            scene=self.scene(sid)
            candidate=self.candidate(sid)
            if (rounds>=limit or scene["status"]!="APPROVED" or not candidate
                    or candidate["candidate_id"]!=scene["approved_candidate_id"]
                    or candidate["video_sha256"] in self.rejected_cut_video_sha256(sid)):
                return False
            inserted=self.db.execute("INSERT OR IGNORE INTO cut_repairs(scene_id,fingerprint,feedback) VALUES(?,?,?)",
                                     (sid,candidate["candidate_fingerprint"],json.dumps(feedback))).rowcount
            if inserted:
                self.db.execute("UPDATE scenes SET status='REVISE',approved_candidate_id=NULL,active_candidate_id=NULL WHERE scene_id=?",(sid,))
            return bool(inserted)

    def is_rejected_fingerprint(self,sid,fingerprint):
        return fingerprint in self.rejected(sid)

    def bind(self,sid,fingerprint,video,report,*,video_sha256=None):
        sha = video_sha256 if video_sha256 is not None else digest(video)
        scene = self.scene(sid)
        cid = digest([sid,scene["storyboard_scene_sha256"],fingerprint,sha])
        passed = report.get("passed") is True
        self.db.execute("""INSERT OR IGNORE INTO candidates VALUES(?,?,?,?,?,?,?,?,?,NULL,NULL,unixepoch())""",
                        (cid,sid,scene["storyboard_scene_sha256"],fingerprint,str(video.parent),
                         str(video),sha,passed,json.dumps(report)))
        self.db.execute("""UPDATE scenes SET active_candidate_id=?,approved_candidate_id=NULL,
            best_candidate_id=CASE WHEN ? OR best_candidate_id IS NULL THEN ? ELSE best_candidate_id END,
            status=?,updated_at=unixepoch() WHERE scene_id=?""",
            (cid,passed,cid,"RENDERED_L0_PASS" if passed else "REVISE",sid))
        return cid

    def snapshot(self,event):
        from ..workflows.artifacts import load
        path = self.root/"checkpoint.json"
        save(path, load(path,{}) | {"harness_scenes": {r["scene_id"]:dict(r) for r in self.db.execute(
            "SELECT scene_id,status,active_candidate_id,approved_candidate_id,best_candidate_id,reason FROM scenes")}})
        with (self.root/"trajectory.jsonl").open("a") as output:
            print(json.dumps(event),file=output)
