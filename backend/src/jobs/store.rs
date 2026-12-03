//! SQLite persistence for async jobs. All timestamps are Unix milliseconds.

use std::sync::{Mutex, MutexGuard};

use rusqlite::{params, Connection, OptionalExtension};

pub type StoreResult<T> = Result<T, rusqlite::Error>;

/// Task status values stored in `job_tasks.status`.
pub mod status {
    pub const QUEUED: &str = "queued";
    pub const RUNNING: &str = "running";
    pub const COMPLETED: &str = "completed";
    pub const FAILED: &str = "failed";
    pub const CANCELLED: &str = "cancelled";
    pub const EXPIRED: &str = "expired";
    /// Completed, but the result has left the output area.
    pub const EVICTED: &str = "evicted";
}

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS jobs (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    id TEXT NOT NULL UNIQUE,
    user_id TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    deadline_at INTEGER NOT NULL,
    metadata TEXT,
    input_sha TEXT,
    input_name TEXT,
    input_bytes INTEGER NOT NULL DEFAULT 0,
    finished_at INTEGER
);
CREATE INDEX IF NOT EXISTS jobs_user_seq ON jobs(user_id, seq);
CREATE INDEX IF NOT EXISTS jobs_finished ON jobs(finished_at);
CREATE TABLE IF NOT EXISTS job_tasks (
    job_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    position INTEGER NOT NULL,
    kind TEXT NOT NULL,
    selector TEXT NOT NULL,
    request TEXT NOT NULL,
    status TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    next_attempt_at INTEGER NOT NULL,
    error TEXT,
    result_bytes INTEGER,
    completed_at INTEGER,
    PRIMARY KEY (job_id, task_id)
);
CREATE INDEX IF NOT EXISTS job_tasks_pending ON job_tasks(status, next_attempt_at);
CREATE INDEX IF NOT EXISTS job_tasks_results ON job_tasks(completed_at)
    WHERE result_bytes IS NOT NULL;
CREATE TABLE IF NOT EXISTS job_sessions (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    token_hash TEXT NOT NULL UNIQUE,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL,
    last_seq INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS job_events (
    session_id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    created_at INTEGER NOT NULL,
    kind TEXT NOT NULL,
    job_id TEXT NOT NULL,
    task_id TEXT,
    data TEXT,
    PRIMARY KEY (session_id, seq)
);
CREATE INDEX IF NOT EXISTS job_events_created ON job_events(created_at);
";

/// Event kinds appended to a session's log.
pub mod event {
    pub const TASK_COMPLETED: &str = "task_completed";
    pub const TASK_FAILED: &str = "task_failed";
    pub const TASK_EXPIRED: &str = "task_expired";
    pub const JOB_FINISHED: &str = "job_finished";
    pub const RESULT_EVICTED: &str = "result_evicted";
    pub const JOB_DELETED: &str = "job_deleted";
}

/// Overall job status from its task statuses.
pub fn job_status_of(statuses: &[&str]) -> &'static str {
    let has = |s: &str| statuses.contains(&s);
    if has(status::RUNNING) {
        return "running";
    }
    if has(status::QUEUED) {
        return "queued";
    }
    let ok = statuses
        .iter()
        .filter(|s| **s == status::COMPLETED || **s == status::EVICTED)
        .count();
    if ok == statuses.len() {
        "completed"
    } else if ok > 0 {
        "partially_failed"
    } else if statuses.iter().all(|s| *s == status::EXPIRED) {
        "expired"
    } else if statuses.iter().all(|s| *s == status::CANCELLED) {
        "cancelled"
    } else {
        "failed"
    }
}

/// Append an event to the job's session, if it has one. Runs inside the
/// caller's transaction so state and event change together.
fn append_event(
    conn: &Connection,
    job_id: &str,
    kind: &str,
    task_id: Option<&str>,
    data: Option<&serde_json::Value>,
    now: i64,
) -> StoreResult<()> {
    let session: Option<String> = conn
        .query_row(
            "SELECT session_id FROM jobs WHERE id = ?1",
            params![job_id],
            |r| r.get(0),
        )
        .optional()?
        .flatten();
    let Some(session) = session else {
        return Ok(());
    };
    let seq: i64 = conn.query_row(
        "UPDATE job_sessions SET last_seq = last_seq + 1, updated_at = ?2 WHERE id = ?1
         RETURNING last_seq",
        params![session, now],
        |r| r.get(0),
    )?;
    conn.execute(
        "INSERT INTO job_events (session_id, seq, created_at, kind, job_id, task_id, data)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
        params![
            session,
            seq,
            now,
            kind,
            job_id,
            task_id,
            data.map(|d| d.to_string())
        ],
    )?;
    Ok(())
}

fn task_statuses(conn: &Connection, job_id: &str) -> StoreResult<Vec<String>> {
    let mut stmt = conn.prepare("SELECT status FROM job_tasks WHERE job_id = ?1")?;
    let rows = stmt.query_map(params![job_id], |r| r.get(0))?;
    rows.collect()
}

#[derive(Debug, Clone)]
pub struct JobRow {
    pub seq: i64,
    pub id: String,
    pub user_id: String,
    pub created_at: i64,
    pub deadline_at: i64,
    pub metadata: Option<String>,
    pub input_sha: Option<String>,
    pub input_name: Option<String>,
    pub input_bytes: i64,
    pub finished_at: Option<i64>,
    pub session_id: Option<String>,
}

#[derive(Debug, Clone)]
pub struct NewSession {
    pub id: String,
    pub token_hash: String,
}

#[derive(Debug, Clone)]
pub struct SessionRow {
    pub id: String,
    pub user_id: String,
    pub created_at: i64,
    pub last_seq: i64,
}

#[derive(Debug, Clone)]
pub struct EventRow {
    pub seq: i64,
    pub created_at: i64,
    pub kind: String,
    pub job_id: String,
    pub task_id: Option<String>,
    pub data: Option<String>,
}

#[derive(Debug, Clone)]
pub struct TaskRow {
    pub job_id: String,
    pub task_id: String,
    pub kind: String,
    pub status: String,
    pub attempts: u32,
    pub error: Option<String>,
    pub result_bytes: Option<i64>,
    pub completed_at: Option<i64>,
}

#[derive(Debug, Clone)]
pub struct NewTask {
    pub task_id: String,
    pub kind: String,
    pub selector: String,
    pub request: String,
}

/// A task taken for execution, with what the executor needs to run it.
#[derive(Debug, Clone)]
pub struct ClaimedTask {
    pub job_id: String,
    pub task_id: String,
    pub kind: String,
    pub selector: String,
    pub request: String,
    pub attempts: u32,
    pub user_id: String,
    pub deadline_at: i64,
    pub input_sha: Option<String>,
    pub input_name: Option<String>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Usage {
    pub user_queued_bytes: u64,
    pub user_queued_tasks: u64,
    pub input_bytes: u64,
}

pub struct JobStore {
    conn: Mutex<Connection>,
}

const JOB_COLUMNS: &str = "seq, id, user_id, created_at, deadline_at, metadata, input_sha, \
     input_name, input_bytes, finished_at, session_id";

fn job_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<JobRow> {
    Ok(JobRow {
        seq: row.get(0)?,
        id: row.get(1)?,
        user_id: row.get(2)?,
        created_at: row.get(3)?,
        deadline_at: row.get(4)?,
        metadata: row.get(5)?,
        input_sha: row.get(6)?,
        input_name: row.get(7)?,
        input_bytes: row.get(8)?,
        finished_at: row.get(9)?,
        session_id: row.get(10)?,
    })
}

const TASK_COLUMNS: &str =
    "job_id, task_id, kind, status, attempts, error, result_bytes, completed_at";

fn task_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<TaskRow> {
    Ok(TaskRow {
        job_id: row.get(0)?,
        task_id: row.get(1)?,
        kind: row.get(2)?,
        status: row.get(3)?,
        attempts: row.get(4)?,
        error: row.get(5)?,
        result_bytes: row.get(6)?,
        completed_at: row.get(7)?,
    })
}

fn session_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<SessionRow> {
    Ok(SessionRow {
        id: r.get(0)?,
        user_id: r.get(1)?,
        created_at: r.get(2)?,
        last_seq: r.get(3)?,
    })
}

/// Pending means some task may still run.
const PENDING: &str = "status IN ('queued', 'running')";

impl JobStore {
    /// Open (creating if needed) and return tasks interrupted by a restart to
    /// the queue: execution is at-least-once.
    pub fn open(path: &str) -> StoreResult<Self> {
        let conn = Connection::open(path)?;
        conn.busy_timeout(std::time::Duration::from_secs(5))?;
        if path != ":memory:" {
            conn.pragma_update(None, "journal_mode", "WAL")?;
            conn.pragma_update(None, "synchronous", "NORMAL")?;
        }
        conn.execute_batch(SCHEMA)?;
        // Jobs created before sessions existed have no session column.
        let has_session: bool = conn.query_row(
            "SELECT EXISTS (SELECT 1 FROM pragma_table_info('jobs') WHERE name = 'session_id')",
            [],
            |r| r.get(0),
        )?;
        if !has_session {
            conn.execute_batch("ALTER TABLE jobs ADD COLUMN session_id TEXT")?;
        }
        conn.execute_batch("CREATE INDEX IF NOT EXISTS jobs_session ON jobs(session_id, seq)")?;
        let recovered = conn.execute(
            "UPDATE job_tasks SET status = 'queued' WHERE status = 'running'",
            [],
        )?;
        if recovered > 0 {
            tracing::info!(recovered, "Requeued job tasks interrupted by restart");
        }
        Ok(Self {
            conn: Mutex::new(conn),
        })
    }

    fn lock(&self) -> MutexGuard<'_, Connection> {
        self.conn.lock().unwrap_or_else(|p| p.into_inner())
    }

    pub fn usage(&self, user_id: &str) -> StoreResult<Usage> {
        let conn = self.lock();
        let (user_queued_bytes, user_queued_tasks): (i64, i64) = conn.query_row(
            &format!(
                "SELECT
                    COALESCE((SELECT SUM(input_bytes) FROM jobs j WHERE j.user_id = ?1
                        AND EXISTS (SELECT 1 FROM job_tasks t WHERE t.job_id = j.id AND t.{PENDING})), 0),
                    (SELECT COUNT(*) FROM job_tasks t JOIN jobs j ON j.id = t.job_id
                        WHERE j.user_id = ?1 AND t.{PENDING})"
            ),
            params![user_id],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )?;
        let input_bytes: i64 = conn.query_row(
            &format!(
                "SELECT COALESCE(SUM(b), 0) FROM (
                    SELECT MAX(input_bytes) AS b FROM jobs j
                    WHERE input_sha IS NOT NULL
                      AND EXISTS (SELECT 1 FROM job_tasks t WHERE t.job_id = j.id AND t.{PENDING})
                    GROUP BY input_sha)"
            ),
            [],
            |r| r.get(0),
        )?;
        Ok(Usage {
            user_queued_bytes: user_queued_bytes as u64,
            user_queued_tasks: user_queued_tasks as u64,
            input_bytes: input_bytes as u64,
        })
    }

    /// Insert a job, creating its session first when `new_session` is given.
    pub fn insert_job(
        &self,
        job: &JobRow,
        tasks: &[NewTask],
        new_session: Option<&NewSession>,
    ) -> StoreResult<()> {
        let mut conn = self.lock();
        let tx = conn.transaction()?;
        if let Some(session) = new_session {
            tx.execute(
                "INSERT INTO job_sessions (id, user_id, token_hash, created_at, updated_at)
                 VALUES (?1, ?2, ?3, ?4, ?4)",
                params![session.id, job.user_id, session.token_hash, job.created_at],
            )?;
        }
        tx.execute(
            "INSERT INTO jobs (id, user_id, created_at, deadline_at, metadata, input_sha,
                input_name, input_bytes, session_id)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            params![
                job.id,
                job.user_id,
                job.created_at,
                job.deadline_at,
                job.metadata,
                job.input_sha,
                job.input_name,
                job.input_bytes,
                job.session_id
            ],
        )?;
        for (position, task) in tasks.iter().enumerate() {
            tx.execute(
                "INSERT INTO job_tasks (job_id, task_id, position, kind, selector, request,
                    status, next_attempt_at) VALUES (?1, ?2, ?3, ?4, ?5, ?6, 'queued', ?7)",
                params![
                    job.id,
                    task.task_id,
                    position as i64,
                    task.kind,
                    task.selector,
                    task.request,
                    job.created_at
                ],
            )?;
        }
        tx.commit()
    }

    /// Take up to `limit` runnable tasks: round-robin across users, each
    /// user's tasks earliest deadline first, so one user's backlog cannot
    /// hold back everyone else.
    pub fn claim(&self, limit: usize, now: i64) -> StoreResult<Vec<ClaimedTask>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let mut conn = self.lock();
        let tx = conn.transaction()?;
        let claimed = {
            let mut stmt = tx.prepare(
                "SELECT job_id, task_id, kind, selector, request, attempts,
                        user_id, deadline_at, input_sha, input_name
                 FROM (
                    SELECT t.job_id, t.task_id, t.kind, t.selector, t.request, t.attempts,
                           j.user_id, j.deadline_at, j.input_sha, j.input_name,
                           j.seq, t.position,
                           ROW_NUMBER() OVER (PARTITION BY j.user_id
                               ORDER BY j.deadline_at, j.seq, t.position) AS turn
                    FROM job_tasks t JOIN jobs j ON j.id = t.job_id
                    WHERE t.status = 'queued' AND t.next_attempt_at <= ?1)
                 ORDER BY turn, deadline_at, seq, position
                 LIMIT ?2",
            )?;
            let rows = stmt.query_map(params![now, limit as i64], |r| {
                Ok(ClaimedTask {
                    job_id: r.get(0)?,
                    task_id: r.get(1)?,
                    kind: r.get(2)?,
                    selector: r.get(3)?,
                    request: r.get(4)?,
                    attempts: r.get::<_, u32>(5)? + 1,
                    user_id: r.get(6)?,
                    deadline_at: r.get(7)?,
                    input_sha: r.get(8)?,
                    input_name: r.get(9)?,
                })
            })?;
            rows.collect::<StoreResult<Vec<_>>>()?
        };
        for task in &claimed {
            tx.execute(
                "UPDATE job_tasks SET status = 'running', attempts = ?3
                 WHERE job_id = ?1 AND task_id = ?2",
                params![task.job_id, task.task_id, task.attempts],
            )?;
        }
        tx.commit()?;
        Ok(claimed)
    }

    /// Record a result. Returns false if the task no longer exists or is no
    /// longer running (job deleted meanwhile); the caller then drops the file.
    pub fn complete(
        &self,
        job_id: &str,
        task_id: &str,
        result_bytes: i64,
        now: i64,
    ) -> StoreResult<bool> {
        let mut conn = self.lock();
        let tx = conn.transaction()?;
        let changed = tx.execute(
            "UPDATE job_tasks SET status = 'completed', result_bytes = ?3, completed_at = ?4,
                error = NULL
             WHERE job_id = ?1 AND task_id = ?2 AND status = 'running'",
            params![job_id, task_id, result_bytes, now],
        )?;
        if changed == 1 {
            append_event(&tx, job_id, event::TASK_COMPLETED, Some(task_id), None, now)?;
        }
        tx.commit()?;
        Ok(changed == 1)
    }

    pub fn retry_later(
        &self,
        job_id: &str,
        task_id: &str,
        next_attempt_at: i64,
        error: &str,
        now: i64,
    ) -> StoreResult<()> {
        let mut conn = self.lock();
        let tx = conn.transaction()?;
        let changed = tx.execute(
            "UPDATE job_tasks SET status = 'queued', next_attempt_at = ?3, error = ?4
             WHERE job_id = ?1 AND task_id = ?2 AND status = 'running'",
            params![job_id, task_id, next_attempt_at, error],
        )?;
        if changed == 1 {
            let data = serde_json::json!({"error": error, "will_retry": true});
            append_event(
                &tx,
                job_id,
                event::TASK_FAILED,
                Some(task_id),
                Some(&data),
                now,
            )?;
        }
        tx.commit()
    }

    pub fn fail(&self, job_id: &str, task_id: &str, error: &str, now: i64) -> StoreResult<()> {
        let mut conn = self.lock();
        let tx = conn.transaction()?;
        let changed = tx.execute(
            "UPDATE job_tasks SET status = 'failed', error = ?3, completed_at = ?4
             WHERE job_id = ?1 AND task_id = ?2 AND status = 'running'",
            params![job_id, task_id, error, now],
        )?;
        if changed == 1 {
            let data = serde_json::json!({"error": error, "will_retry": false});
            append_event(
                &tx,
                job_id,
                event::TASK_FAILED,
                Some(task_id),
                Some(&data),
                now,
            )?;
        }
        tx.commit()
    }

    /// Mark the job finished when nothing is pending. Returns the job's input
    /// hash when this call finished it, so the caller can release the input.
    pub fn finish_if_done(&self, job_id: &str, now: i64) -> StoreResult<Option<Option<String>>> {
        let mut conn = self.lock();
        let conn = conn.transaction()?;
        let changed = conn.execute(
            &format!(
                "UPDATE jobs SET finished_at = ?2 WHERE id = ?1 AND finished_at IS NULL
                 AND NOT EXISTS (SELECT 1 FROM job_tasks t WHERE t.job_id = jobs.id AND t.{PENDING})"
            ),
            params![job_id, now],
        )?;
        if changed == 0 {
            return Ok(None);
        }
        let sha = conn
            .query_row(
                "SELECT input_sha FROM jobs WHERE id = ?1",
                params![job_id],
                |r| r.get(0),
            )
            .optional()?
            .flatten();
        let statuses = task_statuses(&conn, job_id)?;
        let statuses: Vec<&str> = statuses.iter().map(String::as_str).collect();
        let data = serde_json::json!({"status": job_status_of(&statuses)});
        append_event(&conn, job_id, event::JOB_FINISHED, None, Some(&data), now)?;
        conn.commit()?;
        Ok(Some(sha))
    }

    /// Whether any job with pending tasks still needs this input.
    pub fn input_in_use(&self, sha: &str) -> StoreResult<bool> {
        self.lock().query_row(
            &format!(
                "SELECT EXISTS (SELECT 1 FROM jobs j WHERE j.input_sha = ?1 AND EXISTS
                    (SELECT 1 FROM job_tasks t WHERE t.job_id = j.id AND t.{PENDING}))"
            ),
            params![sha],
            |r| r.get(0),
        )
    }

    pub fn get(&self, job_id: &str) -> StoreResult<Option<(JobRow, Vec<TaskRow>)>> {
        let conn = self.lock();
        let job = conn
            .query_row(
                &format!("SELECT {JOB_COLUMNS} FROM jobs WHERE id = ?1"),
                params![job_id],
                job_row,
            )
            .optional()?;
        let Some(job) = job else {
            return Ok(None);
        };
        let mut stmt = conn.prepare(&format!(
            "SELECT {TASK_COLUMNS} FROM job_tasks WHERE job_id = ?1 ORDER BY position"
        ))?;
        let tasks = stmt
            .query_map(params![job_id], task_row)?
            .collect::<StoreResult<Vec<_>>>()?;
        Ok(Some((job, tasks)))
    }

    /// A user's jobs after `after_seq`, oldest first.
    pub fn list(
        &self,
        user_id: &str,
        after_seq: i64,
        limit: usize,
    ) -> StoreResult<Vec<(JobRow, Vec<TaskRow>)>> {
        let conn = self.lock();
        let jobs = {
            let mut stmt = conn.prepare(&format!(
                "SELECT {JOB_COLUMNS} FROM jobs WHERE user_id = ?1 AND seq > ?2
                 ORDER BY seq LIMIT ?3"
            ))?;
            let rows = stmt.query_map(params![user_id, after_seq, limit as i64], job_row)?;
            rows.collect::<StoreResult<Vec<_>>>()?
        };
        let mut stmt = conn.prepare(&format!(
            "SELECT {TASK_COLUMNS} FROM job_tasks WHERE job_id = ?1 ORDER BY position"
        ))?;
        jobs.into_iter()
            .map(|job| {
                let tasks = stmt
                    .query_map(params![job.id], task_row)?
                    .collect::<StoreResult<Vec<_>>>()?;
                Ok((job, tasks))
            })
            .collect()
    }

    /// Delete a job and its tasks. Returns the input hash, or `None` if the
    /// job did not exist.
    pub fn delete(&self, job_id: &str, now: i64) -> StoreResult<Option<Option<String>>> {
        let mut conn = self.lock();
        let tx = conn.transaction()?;
        append_event(&tx, job_id, event::JOB_DELETED, None, None, now)?;
        let sha = tx
            .query_row(
                "SELECT input_sha FROM jobs WHERE id = ?1",
                params![job_id],
                |r| r.get::<_, Option<String>>(0),
            )
            .optional()?;
        if sha.is_some() {
            tx.execute("DELETE FROM job_tasks WHERE job_id = ?1", params![job_id])?;
            tx.execute("DELETE FROM jobs WHERE id = ?1", params![job_id])?;
        }
        tx.commit()?;
        Ok(sha)
    }

    /// Expire tasks still queued for jobs created before `created_before`.
    /// Returns the affected job IDs.
    pub fn expire(&self, created_before: i64, now: i64) -> StoreResult<Vec<String>> {
        let mut conn = self.lock();
        let tx = conn.transaction()?;
        let mut stmt = tx.prepare(
            "SELECT t.job_id, t.task_id FROM job_tasks t JOIN jobs j ON j.id = t.job_id
             WHERE t.status = 'queued' AND j.created_at < ?1",
        )?;
        let expired = stmt
            .query_map(params![created_before], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<StoreResult<Vec<(String, String)>>>()?;
        drop(stmt);
        let mut ids: Vec<String> = Vec::new();
        for (job_id, task_id) in &expired {
            append_event(&tx, job_id, event::TASK_EXPIRED, Some(task_id), None, now)?;
            if !ids.contains(job_id) {
                ids.push(job_id.clone());
            }
        }
        tx.execute(
            "UPDATE job_tasks SET status = 'expired', completed_at = ?2,
                error = 'not started before the queue age limit'
             WHERE status = 'queued' AND job_id IN
                (SELECT id FROM jobs WHERE created_at < ?1)",
            params![created_before, now],
        )?;
        tx.commit()?;
        Ok(ids)
    }

    /// Results to evict: everything completed before `completed_before`, then
    /// oldest first until the total fits in `reserve_bytes`. Marks them
    /// evicted and returns `(job_id, task_id)` so the caller deletes the
    /// files, plus the bytes still stored.
    pub fn evict(
        &self,
        reserve_bytes: u64,
        completed_before: i64,
        now: i64,
    ) -> StoreResult<(Vec<(String, String)>, u64)> {
        let mut conn = self.lock();
        let tx = conn.transaction()?;
        let (victims, kept) = {
            let mut stmt = tx.prepare(
                "SELECT job_id, task_id, result_bytes, completed_at FROM job_tasks
                 WHERE result_bytes IS NOT NULL ORDER BY completed_at DESC",
            )?;
            let rows = stmt.query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, i64>(2)?,
                    r.get::<_, i64>(3)?,
                ))
            })?;
            // Newest first: keep results while they fit and are young enough.
            let mut kept: u64 = 0;
            let mut victims = Vec::new();
            for row in rows {
                let (job_id, task_id, bytes, completed_at) = row?;
                let bytes = bytes.max(0) as u64;
                if completed_at >= completed_before && kept + bytes <= reserve_bytes {
                    kept += bytes;
                } else {
                    victims.push((job_id, task_id));
                }
            }
            (victims, kept)
        };
        for (job_id, task_id) in &victims {
            tx.execute(
                "UPDATE job_tasks SET status = 'evicted', result_bytes = NULL
                 WHERE job_id = ?1 AND task_id = ?2",
                params![job_id, task_id],
            )?;
            append_event(&tx, job_id, event::RESULT_EVICTED, Some(task_id), None, now)?;
        }
        tx.commit()?;
        Ok((victims, kept))
    }

    /// Delete jobs finished before `finished_before`. Returns their IDs.
    pub fn purge_finished(&self, finished_before: i64) -> StoreResult<Vec<String>> {
        let mut conn = self.lock();
        let tx = conn.transaction()?;
        let ids = {
            let mut stmt = tx.prepare("SELECT id FROM jobs WHERE finished_at < ?1")?;
            let rows = stmt.query_map(params![finished_before], |r| r.get(0))?;
            rows.collect::<StoreResult<Vec<String>>>()?
        };
        for id in &ids {
            tx.execute("DELETE FROM job_tasks WHERE job_id = ?1", params![id])?;
            tx.execute("DELETE FROM jobs WHERE id = ?1", params![id])?;
        }
        // Events age out with results; sessions go once idle and empty.
        tx.execute(
            "DELETE FROM job_events WHERE created_at < ?1",
            params![finished_before],
        )?;
        tx.execute(
            "DELETE FROM job_sessions WHERE updated_at < ?1
             AND NOT EXISTS (SELECT 1 FROM jobs WHERE jobs.session_id = job_sessions.id)",
            params![finished_before],
        )?;
        tx.commit()?;
        Ok(ids)
    }

    pub fn session_by_token(&self, token_hash: &str) -> StoreResult<Option<SessionRow>> {
        self.lock()
            .query_row(
                "SELECT id, user_id, created_at, last_seq FROM job_sessions WHERE token_hash = ?1",
                params![token_hash],
                session_row,
            )
            .optional()
    }

    pub fn session(&self, session_id: &str) -> StoreResult<Option<SessionRow>> {
        self.lock()
            .query_row(
                "SELECT id, user_id, created_at, last_seq FROM job_sessions WHERE id = ?1",
                params![session_id],
                session_row,
            )
            .optional()
    }

    pub fn events(
        &self,
        session_id: &str,
        after_seq: i64,
        limit: usize,
    ) -> StoreResult<Vec<EventRow>> {
        let conn = self.lock();
        let mut stmt = conn.prepare(
            "SELECT seq, created_at, kind, job_id, task_id, data FROM job_events
             WHERE session_id = ?1 AND seq > ?2 ORDER BY seq LIMIT ?3",
        )?;
        let rows = stmt.query_map(params![session_id, after_seq, limit as i64], |r| {
            Ok(EventRow {
                seq: r.get(0)?,
                created_at: r.get(1)?,
                kind: r.get(2)?,
                job_id: r.get(3)?,
                task_id: r.get(4)?,
                data: r.get(5)?,
            })
        })?;
        rows.collect()
    }

    /// Job count and task counts by status for a session.
    pub fn session_counts(
        &self,
        session_id: &str,
    ) -> StoreResult<(u64, std::collections::BTreeMap<String, u64>)> {
        let conn = self.lock();
        let jobs: i64 = conn.query_row(
            "SELECT COUNT(*) FROM jobs WHERE session_id = ?1",
            params![session_id],
            |r| r.get(0),
        )?;
        let mut stmt = conn.prepare(
            "SELECT t.status, COUNT(*) FROM job_tasks t JOIN jobs j ON j.id = t.job_id
             WHERE j.session_id = ?1 GROUP BY t.status",
        )?;
        let rows = stmt.query_map(params![session_id], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)? as u64))
        })?;
        Ok((jobs as u64, rows.collect::<StoreResult<_>>()?))
    }

    pub fn session_job_ids(&self, session_id: &str) -> StoreResult<Vec<String>> {
        let conn = self.lock();
        let mut stmt = conn.prepare("SELECT id FROM jobs WHERE session_id = ?1 ORDER BY seq")?;
        let rows = stmt.query_map(params![session_id], |r| r.get(0))?;
        rows.collect()
    }

    /// Delete a session and its events. Its jobs must be deleted first.
    pub fn delete_session(&self, session_id: &str) -> StoreResult<()> {
        let mut conn = self.lock();
        let tx = conn.transaction()?;
        tx.execute(
            "DELETE FROM job_events WHERE session_id = ?1",
            params![session_id],
        )?;
        tx.execute(
            "DELETE FROM job_sessions WHERE id = ?1",
            params![session_id],
        )?;
        tx.commit()
    }

    /// Totals for the admin view: tasks by status, stored result bytes,
    /// pending input bytes.
    pub fn totals(&self) -> StoreResult<(std::collections::BTreeMap<String, u64>, u64, u64)> {
        let conn = self.lock();
        let mut stmt = conn.prepare("SELECT status, COUNT(*) FROM job_tasks GROUP BY status")?;
        let by_status = stmt
            .query_map([], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)? as u64))
            })?
            .collect::<StoreResult<_>>()?;
        let output: i64 = conn.query_row(
            "SELECT COALESCE(SUM(result_bytes), 0) FROM job_tasks",
            [],
            |r| r.get(0),
        )?;
        let input: i64 = conn.query_row(
            &format!(
                "SELECT COALESCE(SUM(b), 0) FROM (
                    SELECT MAX(input_bytes) AS b FROM jobs j
                    WHERE input_sha IS NOT NULL
                      AND EXISTS (SELECT 1 FROM job_tasks t WHERE t.job_id = j.id AND t.{PENDING})
                    GROUP BY input_sha)"
            ),
            [],
            |r| r.get(0),
        )?;
        Ok((by_status, output as u64, input as u64))
    }

    /// Inputs still needed by pending jobs.
    pub fn inputs_in_use(&self) -> StoreResult<std::collections::HashSet<String>> {
        let conn = self.lock();
        let mut stmt = conn.prepare(&format!(
            "SELECT DISTINCT input_sha FROM jobs j WHERE input_sha IS NOT NULL AND EXISTS
                (SELECT 1 FROM job_tasks t WHERE t.job_id = j.id AND t.{PENDING})"
        ))?;
        let rows = stmt.query_map([], |r| r.get(0))?;
        rows.collect()
    }

    /// Results that should exist on disk, as `(job_id, task_id)`.
    pub fn stored_results(&self) -> StoreResult<std::collections::HashSet<(String, String)>> {
        let conn = self.lock();
        let mut stmt =
            conn.prepare("SELECT job_id, task_id FROM job_tasks WHERE result_bytes IS NOT NULL")?;
        let rows = stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?;
        rows.collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn job(id: &str, user: &str, created_at: i64, sha: Option<&str>, bytes: i64) -> JobRow {
        JobRow {
            seq: 0,
            id: id.into(),
            user_id: user.into(),
            created_at,
            deadline_at: created_at + 1000,
            metadata: None,
            input_sha: sha.map(Into::into),
            input_name: sha.map(|_| "f.png".into()),
            input_bytes: bytes,
            finished_at: None,
            session_id: None,
        }
    }

    fn tasks(ids: &[&str]) -> Vec<NewTask> {
        ids.iter()
            .map(|id| NewTask {
                task_id: (*id).into(),
                kind: "ocr".into(),
                selector: "capability:ocr".into(),
                request: "{}".into(),
            })
            .collect()
    }

    #[test]
    fn claim_complete_and_finish() {
        let store = JobStore::open(":memory:").unwrap();
        store
            .insert_job(
                &job("j1", "u", 0, Some("abc"), 10),
                &tasks(&["a", "b"]),
                None,
            )
            .unwrap();
        let claimed = store.claim(10, 0).unwrap();
        assert_eq!(claimed.len(), 2);
        assert_eq!(claimed[0].attempts, 1);
        assert!(store.claim(10, 0).unwrap().is_empty());

        assert!(store.complete("j1", "a", 5, 1).unwrap());
        assert_eq!(store.finish_if_done("j1", 1).unwrap(), None);
        assert!(store.input_in_use("abc").unwrap());
        store.fail("j1", "b", "boom", 2).unwrap();
        assert_eq!(
            store.finish_if_done("j1", 2).unwrap(),
            Some(Some("abc".into()))
        );
        assert!(!store.input_in_use("abc").unwrap());
        let (row, t) = store.get("j1").unwrap().unwrap();
        assert_eq!(row.finished_at, Some(2));
        assert_eq!(t[0].status, status::COMPLETED);
        assert_eq!(t[1].status, status::FAILED);
        assert_eq!(t[1].error.as_deref(), Some("boom"));
    }

    #[test]
    fn retry_waits_for_next_attempt() {
        let store = JobStore::open(":memory:").unwrap();
        store
            .insert_job(&job("j1", "u", 0, None, 0), &tasks(&["a"]), None)
            .unwrap();
        store.claim(1, 0).unwrap();
        store.retry_later("j1", "a", 100, "busy", 0).unwrap();
        assert!(store.claim(1, 99).unwrap().is_empty());
        let again = store.claim(1, 100).unwrap();
        assert_eq!(again[0].attempts, 2);
    }

    #[test]
    fn usage_counts_pending_work_and_dedupes_inputs() {
        let store = JobStore::open(":memory:").unwrap();
        store
            .insert_job(
                &job("j1", "u", 0, Some("s"), 100),
                &tasks(&["a", "b"]),
                None,
            )
            .unwrap();
        store
            .insert_job(&job("j2", "u", 1, Some("s"), 100), &tasks(&["a"]), None)
            .unwrap();
        store
            .insert_job(&job("j3", "v", 2, Some("t"), 50), &tasks(&["a"]), None)
            .unwrap();
        let usage = store.usage("u").unwrap();
        assert_eq!(usage.user_queued_tasks, 3);
        assert_eq!(usage.user_queued_bytes, 200);
        assert_eq!(usage.input_bytes, 150);
    }

    #[test]
    fn deleted_job_rejects_late_results() {
        let store = JobStore::open(":memory:").unwrap();
        store
            .insert_job(&job("j1", "u", 0, Some("s"), 1), &tasks(&["a"]), None)
            .unwrap();
        store.claim(1, 0).unwrap();
        assert_eq!(store.delete("j1", 0).unwrap(), Some(Some("s".into())));
        assert!(!store.complete("j1", "a", 5, 1).unwrap());
        assert_eq!(store.delete("j1", 0).unwrap(), None);
    }

    #[test]
    fn eviction_by_size_and_age() {
        let store = JobStore::open(":memory:").unwrap();
        store
            .insert_job(&job("j1", "u", 0, None, 0), &tasks(&["a", "b", "c"]), None)
            .unwrap();
        store.claim(3, 0).unwrap();
        store.complete("j1", "a", 40, 10).unwrap();
        store.complete("j1", "b", 40, 20).unwrap();
        store.complete("j1", "c", 40, 30).unwrap();
        // 120 bytes stored, 100 reserved: the oldest goes.
        assert_eq!(
            store.evict(100, 0, 0).unwrap(),
            (vec![("j1".to_string(), "a".to_string())], 80)
        );
        // Age: everything completed before 25 goes.
        assert_eq!(
            store.evict(1000, 25, 0).unwrap(),
            (vec![("j1".to_string(), "b".to_string())], 40)
        );
        let (_, t) = store.get("j1").unwrap().unwrap();
        let statuses: Vec<_> = t.iter().map(|t| t.status.as_str()).collect();
        assert_eq!(statuses, ["evicted", "evicted", "completed"]);
        assert_eq!(store.stored_results().unwrap().len(), 1);
    }

    #[test]
    fn expire_and_purge() {
        let store = JobStore::open(":memory:").unwrap();
        store
            .insert_job(&job("old", "u", 0, Some("s"), 1), &tasks(&["a"]), None)
            .unwrap();
        store
            .insert_job(&job("new", "u", 100, None, 0), &tasks(&["a"]), None)
            .unwrap();
        assert_eq!(store.expire(50, 60).unwrap(), vec!["old".to_string()]);
        assert_eq!(
            store.finish_if_done("old", 60).unwrap(),
            Some(Some("s".into()))
        );
        assert!(store.purge_finished(50).unwrap().is_empty());
        assert_eq!(store.purge_finished(61).unwrap(), vec!["old".to_string()]);
        assert!(store.get("old").unwrap().is_none());
        assert!(store.get("new").unwrap().is_some());
    }

    #[test]
    fn restart_requeues_running_tasks() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("jobs.db");
        let path = path.to_str().unwrap();
        {
            let store = JobStore::open(path).unwrap();
            store
                .insert_job(&job("j1", "u", 0, None, 0), &tasks(&["a"]), None)
                .unwrap();
            assert_eq!(store.claim(1, 0).unwrap().len(), 1);
        }
        let store = JobStore::open(path).unwrap();
        let again = store.claim(1, 0).unwrap();
        assert_eq!(again.len(), 1);
        assert_eq!(again[0].attempts, 2);
    }

    fn with_session(mut row: JobRow, session: &str) -> JobRow {
        row.session_id = Some(session.into());
        row
    }

    fn session(id: &str) -> NewSession {
        NewSession {
            id: id.into(),
            token_hash: format!("hash-{id}"),
        }
    }

    #[test]
    fn state_changes_append_session_events_in_order() {
        let store = JobStore::open(":memory:").unwrap();
        store
            .insert_job(
                &with_session(job("j1", "u", 0, None, 0), "s1"),
                &tasks(&["a", "b"]),
                Some(&session("s1")),
            )
            .unwrap();
        store.claim(2, 0).unwrap();
        store.complete("j1", "a", 5, 10).unwrap();
        store.fail("j1", "b", "boom", 11).unwrap();
        store.finish_if_done("j1", 12).unwrap();

        let events = store.events("s1", 0, 100).unwrap();
        let kinds: Vec<_> = events.iter().map(|e| (e.seq, e.kind.as_str())).collect();
        assert_eq!(
            kinds,
            [
                (1, "task_completed"),
                (2, "task_failed"),
                (3, "job_finished")
            ]
        );
        assert_eq!(events[1].task_id.as_deref(), Some("b"));
        assert!(events[1]
            .data
            .as_deref()
            .unwrap()
            .contains("\"will_retry\":false"));
        assert!(events[2]
            .data
            .as_deref()
            .unwrap()
            .contains("partially_failed"));
        assert_eq!(store.events("s1", 2, 100).unwrap().len(), 1);

        let found = store.session_by_token("hash-s1").unwrap().unwrap();
        assert_eq!((found.id.as_str(), found.last_seq), ("s1", 3));
        let (jobs, counts) = store.session_counts("s1").unwrap();
        assert_eq!(jobs, 1);
        assert_eq!(counts.get("completed"), Some(&1));
        assert_eq!(counts.get("failed"), Some(&1));
    }

    #[test]
    fn eviction_expiry_and_delete_are_reported_as_events() {
        let store = JobStore::open(":memory:").unwrap();
        store
            .insert_job(
                &with_session(job("j1", "u", 0, None, 0), "s1"),
                &tasks(&["a"]),
                Some(&session("s1")),
            )
            .unwrap();
        store
            .insert_job(
                &with_session(job("j2", "u", 0, None, 0), "s1"),
                &tasks(&["a"]),
                None,
            )
            .unwrap();
        store.claim(1, 0).unwrap();
        store.complete("j1", "a", 50, 5).unwrap();
        store.evict(10, 0, 6).unwrap();
        store.expire(1, 7).unwrap();
        store.delete("j1", 8).unwrap();
        let kinds: Vec<_> = store
            .events("s1", 0, 100)
            .unwrap()
            .into_iter()
            .map(|e| (e.kind, e.job_id))
            .collect();
        assert_eq!(
            kinds,
            [
                ("task_completed".to_string(), "j1".to_string()),
                ("result_evicted".to_string(), "j1".to_string()),
                ("task_expired".to_string(), "j2".to_string()),
                ("job_deleted".to_string(), "j1".to_string()),
            ]
        );
    }

    #[test]
    fn claim_takes_turns_between_users() {
        let store = JobStore::open(":memory:").unwrap();
        for (i, id) in ["u1", "u2", "u3"].iter().enumerate() {
            store
                .insert_job(&job(id, "heavy", i as i64, None, 0), &tasks(&["a"]), None)
                .unwrap();
        }
        // Light user's job has the latest deadline but still gets a turn.
        store
            .insert_job(&job("v1", "light", 100, None, 0), &tasks(&["a"]), None)
            .unwrap();
        let claimed: Vec<_> = store
            .claim(2, 1000)
            .unwrap()
            .into_iter()
            .map(|t| t.job_id)
            .collect();
        assert_eq!(claimed, ["u1", "v1"]);
    }

    #[test]
    fn opens_a_store_created_before_sessions() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("jobs.db");
        {
            let conn = Connection::open(&path).unwrap();
            conn.execute_batch(
                "CREATE TABLE jobs (seq INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT NOT NULL UNIQUE,
                    user_id TEXT NOT NULL, created_at INTEGER NOT NULL, deadline_at INTEGER NOT NULL,
                    metadata TEXT, input_sha TEXT, input_name TEXT,
                    input_bytes INTEGER NOT NULL DEFAULT 0, finished_at INTEGER);
                 INSERT INTO jobs (id, user_id, created_at, deadline_at) VALUES ('old', 'u', 0, 1);",
            )
            .unwrap();
        }
        let store = JobStore::open(path.to_str().unwrap()).unwrap();
        let (old, _) = store.get("old").unwrap().unwrap();
        assert_eq!(old.session_id, None);
        store
            .insert_job(
                &with_session(job("new", "u", 1, None, 0), "s1"),
                &tasks(&["a"]),
                Some(&session("s1")),
            )
            .unwrap();
        assert_eq!(
            store.get("new").unwrap().unwrap().0.session_id.as_deref(),
            Some("s1")
        );
    }

    #[test]
    fn purge_drops_old_events_and_empty_sessions() {
        let store = JobStore::open(":memory:").unwrap();
        store
            .insert_job(
                &with_session(job("j1", "u", 0, None, 0), "s1"),
                &tasks(&["a"]),
                Some(&session("s1")),
            )
            .unwrap();
        store.claim(1, 0).unwrap();
        store.fail("j1", "a", "x", 1).unwrap();
        store.finish_if_done("j1", 2).unwrap();
        assert_eq!(store.purge_finished(100).unwrap(), vec!["j1".to_string()]);
        assert!(store.events("s1", 0, 10).unwrap().is_empty());
        assert!(store.session("s1").unwrap().is_none());
    }
}
