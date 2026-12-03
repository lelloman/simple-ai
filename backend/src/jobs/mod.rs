//! Async jobs (`/v1/jobs`): one optional input file plus a list of tasks over
//! it, run later and grouped by model through the deferred queue.
//!
//! - Inputs live in `input_dir`, content-addressed, until no pending task needs
//!   them. They are bounded by quotas (429/503), never evicted.
//! - Results live in `output_dir/<job>/<task>.json`, a FIFO bounded by
//!   `output_reserve_bytes` and `output_max_age_secs`.
//! - Jobs and tasks are rows in a SQLite store; execution is at-least-once.

pub mod executor;
pub mod store;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use serde::Serialize;
use sha2::{Digest, Sha256};
use tokio::sync::Notify;

use crate::config::JobsConfig;
use store::{event, status, JobRow, JobStore, NewSession, NewTask, SessionRow, TaskRow};

pub use store::ClaimedTask;

/// Task types accepted in a job spec.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TaskKind {
    Ocr,
    Embeddings,
    ChatCompletions,
    Translations,
    Summaries,
    Classifications,
    Extractions,
    AudioEmbeddings,
    ImageEmbeddings,
    Faces,
}

impl TaskKind {
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "ocr" => Some(Self::Ocr),
            "embeddings" => Some(Self::Embeddings),
            "chat.completions" => Some(Self::ChatCompletions),
            "translations" => Some(Self::Translations),
            "summaries" => Some(Self::Summaries),
            "classifications" => Some(Self::Classifications),
            "extractions" => Some(Self::Extractions),
            "audio.embeddings" => Some(Self::AudioEmbeddings),
            "image.embeddings" => Some(Self::ImageEmbeddings),
            "faces" => Some(Self::Faces),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ocr => "ocr",
            Self::Embeddings => "embeddings",
            Self::ChatCompletions => "chat.completions",
            Self::Translations => "translations",
            Self::Summaries => "summaries",
            Self::Classifications => "classifications",
            Self::Extractions => "extractions",
            Self::AudioEmbeddings => "audio.embeddings",
            Self::ImageEmbeddings => "image.embeddings",
            Self::Faces => "faces",
        }
    }

    /// Endpoint recorded in the audit log for this task type.
    pub fn audit_path(self) -> &'static str {
        match self {
            Self::Ocr => "/v1/ocr",
            Self::Embeddings => "/v1/embeddings",
            Self::ChatCompletions => "/v1/chat/completions",
            Self::Translations => "/v1/translations",
            Self::Summaries => "/v1/summaries",
            Self::Classifications => "/v1/classifications",
            Self::Extractions => "/v1/extractions",
            Self::AudioEmbeddings => "/v1/audio/embeddings",
            Self::ImageEmbeddings => crate::routes::vision::IMAGE_EMBEDDINGS_PATH,
            Self::Faces => crate::routes::vision::FACES_PATH,
        }
    }

    /// Every type, for error messages and docs.
    pub const ALL: [TaskKind; 10] = [
        Self::Ocr,
        Self::Embeddings,
        Self::ChatCompletions,
        Self::Translations,
        Self::Summaries,
        Self::Classifications,
        Self::Extractions,
        Self::AudioEmbeddings,
        Self::ImageEmbeddings,
        Self::Faces,
    ];

    /// Whether the task reads the job's input file.
    pub fn needs_input(self) -> bool {
        matches!(
            self,
            Self::Ocr | Self::AudioEmbeddings | Self::ImageEmbeddings | Self::Faces
        )
    }
}

/// A validated job, ready to store.
pub struct Submission {
    pub user_id: String,
    pub deadline_secs: Option<u64>,
    pub metadata: Option<serde_json::Value>,
    pub input: Option<(String, Vec<u8>)>,
    pub tasks: Vec<NewTask>,
    /// The session to add the job to; `None` creates one.
    pub session: Option<SessionRow>,
}

/// A stored job; `session_token` is set only when the job created its session.
pub struct Submitted {
    pub job: JobView,
    pub session_token: Option<String>,
}

/// Session tokens are bearer secrets: only their SHA-256 is stored.
pub fn hash_token(token: &str) -> String {
    hex::encode(Sha256::digest(token.as_bytes()))
}

fn new_token() -> String {
    use rand::RngCore;
    let mut bytes = [0u8; 32];
    rand::rngs::OsRng.fill_bytes(&mut bytes);
    format!("sat_{}", hex::encode(bytes))
}

#[derive(Debug, thiserror::Error)]
pub enum SubmitError {
    #[error("{0}")]
    Invalid(String),
    #[error("too much pending work for this user; retry later")]
    UserQuota { retry_after_secs: u64 },
    #[error("the job input area is full; retry later")]
    InputAreaFull { retry_after_secs: u64 },
    #[error("job store error: {0}")]
    Internal(String),
}

impl From<rusqlite::Error> for SubmitError {
    fn from(error: rusqlite::Error) -> Self {
        Self::Internal(error.to_string())
    }
}

impl From<std::io::Error> for SubmitError {
    fn from(error: std::io::Error) -> Self {
        Self::Internal(error.to_string())
    }
}

#[derive(Debug, Serialize)]
pub struct JobView {
    pub id: String,
    pub object: &'static str,
    pub status: &'static str,
    pub created_at: String,
    pub deadline_at: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finished_at: Option<String>,
    pub deadline_missed: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    pub tasks: Vec<TaskView>,
    /// Position for `GET /v1/jobs?after=`.
    pub cursor: i64,
}

#[derive(Debug, Serialize)]
pub struct TaskView {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub status: String,
    pub attempts: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completed_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<serde_json::Value>,
}

pub fn now_ms() -> i64 {
    chrono::Utc::now().timestamp_millis()
}

fn rfc3339(ms: i64) -> String {
    chrono::DateTime::from_timestamp_millis(ms)
        .unwrap_or_default()
        .to_rfc3339_opts(chrono::SecondsFormat::Millis, true)
}

/// Overall job status from its tasks.
fn job_status(tasks: &[TaskRow]) -> &'static str {
    let statuses: Vec<&str> = tasks.iter().map(|t| t.status.as_str()).collect();
    store::job_status_of(&statuses)
}

#[derive(Debug, Serialize)]
pub struct SessionView {
    pub id: String,
    pub object: &'static str,
    pub created_at: String,
    /// Sequence number of the newest event.
    pub last_seq: i64,
    pub jobs: u64,
    /// Task counts by status.
    pub tasks: std::collections::BTreeMap<String, u64>,
}

/// One entry of a session's event log.
#[derive(Debug, Serialize)]
pub struct EventView {
    pub seq: i64,
    #[serde(rename = "type")]
    pub kind: String,
    pub created_at: String,
    pub job_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub task_id: Option<String>,
    /// The job's metadata, on `task_completed`, so a consumer needs no lookup.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<serde_json::Value>,
    /// On `task_completed` when the result is still stored and no larger than
    /// `inline_result_bytes`; otherwise fetch the job.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<serde_json::Value>,
    /// Event-specific fields: `error` and `will_retry` on `task_failed`,
    /// `status` on `job_finished`.
    #[serde(flatten)]
    pub data: serde_json::Map<String, serde_json::Value>,
}

#[derive(Debug, Serialize)]
pub struct JobsOverview {
    pub tasks: std::collections::BTreeMap<String, u64>,
    pub output_bytes: u64,
    pub output_reserve_bytes: u64,
    pub input_bytes: u64,
    pub input_max_bytes: u64,
}

pub fn valid_task_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"_.-".contains(&c))
        && id != "."
        && id != ".."
}

pub struct JobService {
    config: JobsConfig,
    store: JobStore,
    input_dir: PathBuf,
    output_dir: PathBuf,
    /// Serializes input writes against input deletion, so a file shared by a
    /// new job is never removed between "already exists" and the job's insert.
    inputs: tokio::sync::Mutex<()>,
    /// Approximate bytes in the output area; exact after each eviction pass.
    output_bytes: AtomicU64,
    notify: Notify,
    /// Bumped whenever session events may have been appended.
    events: tokio::sync::watch::Sender<u64>,
}

impl JobService {
    pub fn open(config: JobsConfig) -> Result<Self, SubmitError> {
        let input_dir = PathBuf::from(&config.input_dir);
        let output_dir = PathBuf::from(&config.output_dir);
        std::fs::create_dir_all(&input_dir)?;
        std::fs::create_dir_all(&output_dir)?;
        if let Some(parent) = Path::new(&config.database_path).parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let store = JobStore::open(&config.database_path)?;
        Ok(Self {
            config,
            store,
            input_dir,
            output_dir,
            inputs: tokio::sync::Mutex::new(()),
            output_bytes: AtomicU64::new(u64::MAX),
            notify: Notify::new(),
            events: tokio::sync::watch::channel(0).0,
        })
    }

    pub fn config(&self) -> &JobsConfig {
        &self.config
    }

    pub fn store(&self) -> &JobStore {
        &self.store
    }

    pub fn notifier(&self) -> &Notify {
        &self.notify
    }

    /// Changes whenever new session events may exist.
    pub fn subscribe_events(&self) -> tokio::sync::watch::Receiver<u64> {
        self.events.subscribe()
    }

    fn events_changed(&self) {
        self.events.send_modify(|n| *n = n.wrapping_add(1));
    }

    fn input_path(&self, sha: &str) -> PathBuf {
        self.input_dir.join(sha)
    }

    fn result_path(&self, job_id: &str, task_id: &str) -> PathBuf {
        self.output_dir.join(job_id).join(format!("{task_id}.json"))
    }

    pub async fn submit(&self, submission: Submission) -> Result<Submitted, SubmitError> {
        let Submission {
            user_id,
            deadline_secs,
            metadata,
            input,
            tasks,
            session,
        } = submission;
        if session.as_ref().is_some_and(|s| s.user_id != user_id) {
            return Err(SubmitError::Invalid(
                "the session belongs to another user".into(),
            ));
        }
        if tasks.is_empty() {
            return Err(SubmitError::Invalid("a job needs at least one task".into()));
        }
        if tasks.len() > self.config.max_tasks_per_job {
            return Err(SubmitError::Invalid(format!(
                "a job may have at most {} tasks",
                self.config.max_tasks_per_job
            )));
        }
        let deadline_secs = deadline_secs.unwrap_or(self.config.default_deadline_secs);
        if deadline_secs == 0 || deadline_secs > self.config.max_deadline_secs {
            return Err(SubmitError::Invalid(format!(
                "deadline_secs must be between 1 and {}",
                self.config.max_deadline_secs
            )));
        }
        let input_bytes = input.as_ref().map_or(0, |(_, bytes)| bytes.len() as u64);
        if input_bytes > self.config.max_job_bytes {
            return Err(SubmitError::Invalid(format!(
                "input exceeds {} bytes",
                self.config.max_job_bytes
            )));
        }

        let _inputs = self.inputs.lock().await;
        let usage = self.store.usage(&user_id)?;
        if usage.user_queued_tasks + tasks.len() as u64 > self.config.user_max_queued_tasks
            || usage.user_queued_bytes + input_bytes > self.config.user_max_queued_bytes
        {
            return Err(SubmitError::UserQuota {
                retry_after_secs: 60,
            });
        }
        let sha = input
            .as_ref()
            .map(|(_, bytes)| hex::encode(Sha256::digest(bytes)));
        let path = sha.as_deref().map(|sha| self.input_path(sha));
        let new_file = path.as_ref().is_some_and(|p| !p.exists());
        if new_file && usage.input_bytes + input_bytes > self.config.input_max_bytes {
            return Err(SubmitError::InputAreaFull {
                retry_after_secs: 300,
            });
        }
        if let (Some(path), Some((_, bytes)), true) = (&path, &input, new_file) {
            let tmp = path.with_extension(format!("tmp-{}", uuid::Uuid::new_v4().simple()));
            tokio::fs::write(&tmp, bytes).await?;
            tokio::fs::rename(&tmp, path).await?;
        }

        let created_at = now_ms();
        let (session_id, new_session, session_token) = match session {
            Some(session) => (session.id, None, None),
            None => {
                let token = new_token();
                let id = format!("ses_{}", uuid::Uuid::new_v4().simple());
                let new = NewSession {
                    id: id.clone(),
                    token_hash: hash_token(&token),
                };
                (id, Some(new), Some(token))
            }
        };
        let row = JobRow {
            seq: 0,
            id: format!("job_{}", uuid::Uuid::new_v4().simple()),
            user_id,
            created_at,
            deadline_at: created_at + (deadline_secs as i64) * 1000,
            metadata: metadata.map(|m| m.to_string()),
            input_sha: sha,
            input_name: input.map(|(name, _)| name),
            input_bytes: input_bytes as i64,
            finished_at: None,
            session_id: Some(session_id),
        };
        if let Err(error) = self.store.insert_job(&row, &tasks, new_session.as_ref()) {
            if let (Some(path), true) = (&path, new_file) {
                let _ = tokio::fs::remove_file(path).await;
            }
            return Err(error.into());
        }
        drop(_inputs);
        self.notify.notify_one();
        tracing::info!(job_id = %row.id, tasks = tasks.len(), input_bytes, "Job queued");
        let job = self
            .view(&row.id, false)
            .await?
            .ok_or_else(|| SubmitError::Internal("job vanished after insert".into()))?;
        Ok(Submitted { job, session_token })
    }

    /// The session a token grants access to.
    pub fn session_for_token(&self, token: &str) -> Result<Option<SessionRow>, SubmitError> {
        Ok(self.store.session_by_token(&hash_token(token))?)
    }

    pub fn session(&self, session_id: &str) -> Result<Option<SessionRow>, SubmitError> {
        Ok(self.store.session(session_id)?)
    }

    pub fn session_view(&self, session: &SessionRow) -> Result<SessionView, SubmitError> {
        let (jobs, tasks) = self.store.session_counts(&session.id)?;
        let last_seq = self
            .store
            .session(&session.id)?
            .map_or(session.last_seq, |s| s.last_seq);
        Ok(SessionView {
            id: session.id.clone(),
            object: "session",
            created_at: rfc3339(session.created_at),
            last_seq,
            jobs,
            tasks,
        })
    }

    /// Events after `after`, oldest first, with small results inlined.
    pub async fn events(
        &self,
        session_id: &str,
        after: i64,
        limit: usize,
    ) -> Result<Vec<EventView>, SubmitError> {
        let rows = self.store.events(session_id, after, limit)?;
        let mut metadata_cache: std::collections::HashMap<String, Option<serde_json::Value>> =
            Default::default();
        let mut views = Vec::with_capacity(rows.len());
        for row in rows {
            let mut metadata = None;
            let mut result = None;
            if row.kind == event::TASK_COMPLETED {
                if !metadata_cache.contains_key(&row.job_id) {
                    let found = self.store.get(&row.job_id)?.and_then(|(job, _)| {
                        job.metadata
                            .as_deref()
                            .and_then(|m| serde_json::from_str(m).ok())
                    });
                    metadata_cache.insert(row.job_id.clone(), found);
                }
                metadata = metadata_cache[&row.job_id].clone();
                if let Some(task_id) = &row.task_id {
                    let path = self.result_path(&row.job_id, task_id);
                    let small = tokio::fs::metadata(&path)
                        .await
                        .is_ok_and(|m| m.len() <= self.config.inline_result_bytes);
                    if small {
                        result = tokio::fs::read(&path)
                            .await
                            .ok()
                            .and_then(|bytes| serde_json::from_slice(&bytes).ok());
                    }
                }
            }
            let data = row
                .data
                .as_deref()
                .and_then(|d| serde_json::from_str::<serde_json::Value>(d).ok())
                .and_then(|v| v.as_object().cloned())
                .unwrap_or_default();
            views.push(EventView {
                seq: row.seq,
                kind: row.kind,
                created_at: rfc3339(row.created_at),
                job_id: row.job_id,
                task_id: row.task_id,
                metadata,
                result,
                data,
            });
        }
        Ok(views)
    }

    /// Cancel and delete every job in the session, then the session.
    pub async fn delete_session(&self, session: &SessionRow) -> Result<usize, SubmitError> {
        let jobs = self.store.session_job_ids(&session.id)?;
        for job_id in &jobs {
            self.delete(&session.user_id, job_id).await?;
        }
        self.store.delete_session(&session.id)?;
        self.events_changed();
        tracing::info!(session_id = %session.id, jobs = jobs.len(), "Job session deleted");
        Ok(jobs.len())
    }

    /// The job if it belongs to `session_id`.
    pub async fn get_in_session(
        &self,
        session_id: &str,
        job_id: &str,
    ) -> Result<Option<JobView>, SubmitError> {
        match self.store.get(job_id)? {
            Some((job, _)) if job.session_id.as_deref() == Some(session_id) => {
                self.view(job_id, true).await
            }
            _ => Ok(None),
        }
    }

    /// Record a failed attempt: retry at `retry_at`, or fail for good.
    pub async fn record_failure(
        &self,
        task: &ClaimedTask,
        error: &str,
        retry_at: Option<i64>,
    ) -> Result<(), SubmitError> {
        match retry_at {
            Some(at) => self
                .store
                .retry_later(&task.job_id, &task.task_id, at, error, now_ms())?,
            None => self
                .store
                .fail(&task.job_id, &task.task_id, error, now_ms())?,
        }
        self.events_changed();
        self.finish_if_done(&task.job_id).await
    }

    pub fn overview(&self) -> Result<JobsOverview, SubmitError> {
        let (tasks, output_bytes, input_bytes) = self.store.totals()?;
        Ok(JobsOverview {
            tasks,
            output_bytes,
            output_reserve_bytes: self.config.output_reserve_bytes,
            input_bytes,
            input_max_bytes: self.config.input_max_bytes,
        })
    }

    /// The job if it exists and belongs to `user_id`.
    pub async fn get(
        &self,
        user_id: &str,
        job_id: &str,
        with_results: bool,
    ) -> Result<Option<JobView>, SubmitError> {
        match self.store.get(job_id)? {
            Some((job, _)) if job.user_id == user_id => self.view(job_id, with_results).await,
            _ => Ok(None),
        }
    }

    pub fn list(
        &self,
        user_id: &str,
        after: i64,
        limit: usize,
    ) -> Result<Vec<JobView>, SubmitError> {
        Ok(self
            .store
            .list(user_id, after, limit)?
            .into_iter()
            .map(|(job, tasks)| build_view(job, tasks, Vec::new()))
            .collect())
    }

    async fn view(&self, job_id: &str, with_results: bool) -> Result<Option<JobView>, SubmitError> {
        let Some((job, tasks)) = self.store.get(job_id)? else {
            return Ok(None);
        };
        let mut results = Vec::with_capacity(tasks.len());
        for task in &tasks {
            let result = if with_results && task.result_bytes.is_some() {
                match tokio::fs::read(self.result_path(job_id, &task.task_id)).await {
                    Ok(bytes) => serde_json::from_slice(&bytes).ok(),
                    Err(error) => {
                        tracing::warn!(job_id, task_id = %task.task_id, %error, "Job result unreadable");
                        None
                    }
                }
            } else {
                None
            };
            results.push(result);
        }
        Ok(Some(build_view(job, tasks, results)))
    }

    /// Cancel pending tasks and delete the job with its results. Running tasks
    /// finish but their results are discarded.
    pub async fn delete(&self, user_id: &str, job_id: &str) -> Result<bool, SubmitError> {
        match self.store.get(job_id)? {
            Some((job, _)) if job.user_id == user_id => {}
            _ => return Ok(false),
        }
        let _inputs = self.inputs.lock().await;
        let Some(sha) = self.store.delete(job_id, now_ms())? else {
            return Ok(false);
        };
        self.events_changed();
        if let Some(sha) = sha {
            self.release_input_locked(&sha).await;
        }
        drop(_inputs);
        let _ = tokio::fs::remove_dir_all(self.output_dir.join(job_id)).await;
        self.output_bytes.store(u64::MAX, Ordering::Relaxed);
        tracing::info!(job_id, "Job deleted");
        Ok(true)
    }

    pub async fn read_input(&self, sha: &str) -> std::io::Result<Vec<u8>> {
        tokio::fs::read(self.input_path(sha)).await
    }

    /// Store a task's result and evict older results if the area is over its
    /// reservation.
    pub async fn store_result(&self, task: &ClaimedTask, result: &[u8]) -> Result<(), SubmitError> {
        let path = self.result_path(&task.job_id, &task.task_id);
        if let Some(parent) = path.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }
        tokio::fs::write(&path, result).await?;
        if !self
            .store
            .complete(&task.job_id, &task.task_id, result.len() as i64, now_ms())?
        {
            self.events_changed();
            // The job was deleted while the task ran.
            let _ = tokio::fs::remove_file(&path).await;
            let _ = tokio::fs::remove_dir(path.parent().unwrap_or(&self.output_dir)).await;
            return Ok(());
        }
        self.events_changed();
        let total = self
            .output_bytes
            .load(Ordering::Relaxed)
            .saturating_add(result.len() as u64);
        self.output_bytes.store(total, Ordering::Relaxed);
        if total > self.config.output_reserve_bytes {
            self.evict().await?;
        }
        self.finish_if_done(&task.job_id).await
    }

    pub async fn finish_if_done(&self, job_id: &str) -> Result<(), SubmitError> {
        if let Some(sha) = self.store.finish_if_done(job_id, now_ms())? {
            self.events_changed();
            if let Some(sha) = sha {
                let _inputs = self.inputs.lock().await;
                self.release_input_locked(&sha).await;
            }
        }
        Ok(())
    }

    async fn release_input_locked(&self, sha: &str) {
        match self.store.input_in_use(sha) {
            Ok(false) => {
                if let Err(error) = tokio::fs::remove_file(self.input_path(sha)).await {
                    if error.kind() != std::io::ErrorKind::NotFound {
                        tracing::warn!(sha, %error, "Cannot delete job input");
                    }
                }
            }
            Ok(true) => {}
            Err(error) => tracing::warn!(sha, %error, "Cannot check job input use"),
        }
    }

    /// Evict results by age, and by size down to 90% of the reservation so
    /// the next results do not each trigger another pass. Returns how many
    /// were removed.
    async fn evict(&self) -> Result<usize, SubmitError> {
        let completed_before = now_ms() - (self.config.output_max_age_secs as i64) * 1000;
        let target = self.config.output_reserve_bytes / 10 * 9;
        let (victims, kept) = self.store.evict(target, completed_before, now_ms())?;
        if !victims.is_empty() {
            self.events_changed();
        }
        for (job_id, task_id) in &victims {
            let _ = tokio::fs::remove_file(self.result_path(job_id, task_id)).await;
        }
        self.output_bytes.store(kept, Ordering::Relaxed);
        if !victims.is_empty() {
            tracing::info!(
                evicted = victims.len(),
                kept_bytes = kept,
                "Evicted job results"
            );
        }
        Ok(victims.len())
    }

    /// Periodic upkeep: expire stale queued tasks, evict and purge old
    /// results and jobs.
    pub async fn maintain(&self) -> Result<(), SubmitError> {
        let now = now_ms();
        let expired = self
            .store
            .expire(now - (self.config.max_queue_age_secs as i64) * 1000, now)?;
        if !expired.is_empty() {
            self.events_changed();
        }
        for job_id in &expired {
            self.finish_if_done(job_id).await?;
        }
        self.evict().await?;
        let purged = self
            .store
            .purge_finished(now - (self.config.output_max_age_secs as i64) * 1000)?;
        for job_id in &purged {
            let _ = tokio::fs::remove_dir_all(self.output_dir.join(job_id)).await;
        }
        if !expired.is_empty() || !purged.is_empty() {
            tracing::info!(
                expired = expired.len(),
                purged = purged.len(),
                "Job maintenance"
            );
        }
        Ok(())
    }

    /// Remove files no row refers to (left by a crash between a file write
    /// and its row update). Only files older than `min_age` are touched, so a
    /// submission in progress is never affected.
    pub async fn sweep_orphans(&self, min_age: Duration) -> Result<(), SubmitError> {
        let _inputs = self.inputs.lock().await;
        let in_use = self.store.inputs_in_use()?;
        let stored = self.store.stored_results()?;
        let old = |path: &Path| {
            std::fs::metadata(path)
                .and_then(|m| m.modified())
                .ok()
                .and_then(|t| t.elapsed().ok())
                .is_some_and(|age| age >= min_age)
        };
        let mut removed = 0usize;
        for entry in std::fs::read_dir(&self.input_dir)?.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if !in_use.contains(&name) && old(&entry.path()) {
                let _ = std::fs::remove_file(entry.path());
                removed += 1;
            }
        }
        for job_dir in std::fs::read_dir(&self.output_dir)?.flatten() {
            let job_id = job_dir.file_name().to_string_lossy().into_owned();
            let Ok(files) = std::fs::read_dir(job_dir.path()) else {
                continue;
            };
            for file in files.flatten() {
                let name = file.file_name().to_string_lossy().into_owned();
                let task_id = name.strip_suffix(".json").unwrap_or(&name).to_string();
                if !stored.contains(&(job_id.clone(), task_id)) && old(&file.path()) {
                    let _ = std::fs::remove_file(file.path());
                    removed += 1;
                }
            }
            let _ = std::fs::remove_dir(job_dir.path());
        }
        if removed > 0 {
            tracing::info!(removed, "Removed orphaned job files");
        }
        Ok(())
    }
}

fn build_view(
    job: JobRow,
    tasks: Vec<TaskRow>,
    results: Vec<Option<serde_json::Value>>,
) -> JobView {
    let now = now_ms();
    let pending = tasks
        .iter()
        .any(|t| t.status == status::QUEUED || t.status == status::RUNNING);
    let deadline_missed = (pending && now > job.deadline_at)
        || tasks
            .iter()
            .any(|t| t.completed_at.is_some_and(|at| at > job.deadline_at));
    let status = job_status(&tasks);
    let mut results = results.into_iter();
    JobView {
        status,
        created_at: rfc3339(job.created_at),
        deadline_at: rfc3339(job.deadline_at),
        finished_at: job.finished_at.map(rfc3339),
        deadline_missed,
        metadata: job
            .metadata
            .as_deref()
            .and_then(|m| serde_json::from_str(m).ok()),
        session_id: job.session_id,
        tasks: tasks
            .into_iter()
            .map(|t| TaskView {
                id: t.task_id,
                kind: t.kind,
                status: t.status,
                attempts: t.attempts,
                error: t.error,
                completed_at: t.completed_at.map(rfc3339),
                result: results.next().flatten(),
            })
            .collect(),
        cursor: job.seq,
        id: job.id,
        object: "job",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn service(dir: &Path, tweak: impl FnOnce(&mut JobsConfig)) -> JobService {
        let mut config = JobsConfig {
            enabled: true,
            database_path: dir.join("jobs.db").to_string_lossy().into_owned(),
            input_dir: dir.join("in").to_string_lossy().into_owned(),
            output_dir: dir.join("out").to_string_lossy().into_owned(),
            ..JobsConfig::default()
        };
        tweak(&mut config);
        JobService::open(config).unwrap()
    }

    fn submission(user: &str, input: Option<&[u8]>, task_ids: &[&str]) -> Submission {
        Submission {
            user_id: user.into(),
            deadline_secs: None,
            metadata: Some(serde_json::json!({"file": 7})),
            input: input.map(|b| ("photo.png".to_string(), b.to_vec())),
            tasks: task_ids
                .iter()
                .map(|id| NewTask {
                    task_id: (*id).into(),
                    kind: "ocr".into(),
                    selector: "capability:ocr".into(),
                    request: "{}".into(),
                })
                .collect(),
            session: None,
        }
    }

    fn input_files(dir: &Path) -> usize {
        std::fs::read_dir(dir.join("in")).unwrap().count()
    }

    #[tokio::test]
    async fn submit_stores_input_once_and_releases_it_when_done() {
        let dir = tempfile::tempdir().unwrap();
        let jobs = service(dir.path(), |_| {});
        let a = jobs
            .submit(submission("u", Some(b"img"), &["ocr", "embed"]))
            .await
            .unwrap()
            .job;
        let b = jobs
            .submit(submission("u", Some(b"img"), &["ocr"]))
            .await
            .unwrap()
            .job;
        assert_eq!(a.status, "queued");
        assert_eq!(a.metadata, Some(serde_json::json!({"file": 7})));
        assert_eq!(input_files(dir.path()), 1);

        let claimed = jobs.store().claim(10, now_ms()).unwrap();
        assert_eq!(claimed.len(), 3);
        let sha = claimed[0].input_sha.clone().unwrap();
        assert_eq!(jobs.read_input(&sha).await.unwrap(), b"img");
        for task in &claimed {
            jobs.store_result(task, br#"{"text":"hi"}"#).await.unwrap();
            if task.job_id == a.id {
                // Job b still needs the shared input.
                assert_eq!(input_files(dir.path()), 1);
            }
        }
        assert_eq!(input_files(dir.path()), 0);

        let view = jobs.get("u", &a.id, true).await.unwrap().unwrap();
        assert_eq!(view.status, "completed");
        assert!(view.finished_at.is_some());
        assert_eq!(
            view.tasks[0].result,
            Some(serde_json::json!({"text": "hi"}))
        );
        assert!(jobs.get("other", &b.id, true).await.unwrap().is_none());
    }

    #[tokio::test]
    async fn quotas_reject_with_retry_after() {
        let dir = tempfile::tempdir().unwrap();
        let jobs = service(dir.path(), |c| {
            c.user_max_queued_tasks = 2;
            c.input_max_bytes = 5;
        });
        jobs.submit(submission("u", None, &["a", "b"]))
            .await
            .unwrap();
        assert!(matches!(
            jobs.submit(submission("u", None, &["c"])).await,
            Err(SubmitError::UserQuota { .. })
        ));
        // Another user is unaffected by u's quota, but not by the input cap.
        assert!(matches!(
            jobs.submit(submission("v", Some(b"too big"), &["a"])).await,
            Err(SubmitError::InputAreaFull { .. })
        ));
        jobs.submit(submission("v", Some(b"ok"), &["a"]))
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn invalid_submissions_are_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let jobs = service(dir.path(), |c| c.max_job_bytes = 3);
        assert!(matches!(
            jobs.submit(submission("u", None, &[])).await,
            Err(SubmitError::Invalid(_))
        ));
        assert!(matches!(
            jobs.submit(submission("u", Some(b"1234"), &["a"])).await,
            Err(SubmitError::Invalid(_))
        ));
        let mut late = submission("u", None, &["a"]);
        late.deadline_secs = Some(10 * 24 * 3600);
        assert!(matches!(
            jobs.submit(late).await,
            Err(SubmitError::Invalid(_))
        ));
    }

    #[tokio::test]
    async fn results_beyond_reservation_are_evicted_oldest_first() {
        let dir = tempfile::tempdir().unwrap();
        let jobs = service(dir.path(), |c| c.output_reserve_bytes = 25);
        let job = jobs
            .submit(submission("u", None, &["a", "b", "c"]))
            .await
            .unwrap()
            .job;
        let claimed = jobs.store().claim(10, now_ms()).unwrap();
        for (i, task) in claimed.iter().enumerate() {
            jobs.store_result(task, format!("{{\"n\":{i}, \"pad\":0}}").as_bytes())
                .await
                .unwrap();
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        let view = jobs.get("u", &job.id, true).await.unwrap().unwrap();
        let statuses: Vec<_> = view.tasks.iter().map(|t| t.status.as_str()).collect();
        assert_eq!(statuses, ["evicted", "evicted", "completed"]);
        assert_eq!(view.status, "completed");
        assert!(view.tasks[0].result.is_none());
        assert!(view.tasks[2].result.is_some());
        assert!(!dir.path().join("out").join(&job.id).join("a.json").exists());
    }

    #[tokio::test]
    async fn delete_discards_late_results_and_input() {
        let dir = tempfile::tempdir().unwrap();
        let jobs = service(dir.path(), |_| {});
        let job = jobs
            .submit(submission("u", Some(b"img"), &["a"]))
            .await
            .unwrap()
            .job;
        let claimed = jobs.store().claim(10, now_ms()).unwrap();
        assert!(!jobs.delete("other", &job.id).await.unwrap());
        assert!(jobs.delete("u", &job.id).await.unwrap());
        assert_eq!(input_files(dir.path()), 0);
        jobs.store_result(&claimed[0], b"{}").await.unwrap();
        assert!(!dir.path().join("out").join(&job.id).exists());
        assert!(jobs.get("u", &job.id, false).await.unwrap().is_none());
    }

    #[tokio::test]
    async fn orphan_sweep_keeps_live_files() {
        let dir = tempfile::tempdir().unwrap();
        let jobs = service(dir.path(), |_| {});
        jobs.submit(submission("u", Some(b"live"), &["a"]))
            .await
            .unwrap();
        std::fs::write(dir.path().join("in").join("deadbeef"), b"x").unwrap();
        std::fs::create_dir_all(dir.path().join("out").join("job_gone")).unwrap();
        std::fs::write(
            dir.path().join("out").join("job_gone").join("a.json"),
            b"{}",
        )
        .unwrap();
        jobs.sweep_orphans(Duration::ZERO).await.unwrap();
        assert_eq!(input_files(dir.path()), 1);
        assert!(!dir.path().join("out").join("job_gone").exists());
    }

    #[test]
    fn job_status_from_tasks() {
        let t = |s: &str| TaskRow {
            job_id: "j".into(),
            task_id: "t".into(),
            kind: "ocr".into(),
            status: s.into(),
            attempts: 0,
            error: None,
            result_bytes: None,
            completed_at: None,
        };
        assert_eq!(job_status(&[t("completed"), t("running")]), "running");
        assert_eq!(job_status(&[t("completed"), t("queued")]), "queued");
        assert_eq!(job_status(&[t("completed"), t("evicted")]), "completed");
        assert_eq!(
            job_status(&[t("completed"), t("failed")]),
            "partially_failed"
        );
        assert_eq!(job_status(&[t("expired"), t("expired")]), "expired");
        assert_eq!(job_status(&[t("failed"), t("expired")]), "failed");
    }

    #[test]
    fn task_ids() {
        assert!(valid_task_id("ocr"));
        assert!(valid_task_id("embed-1.v2"));
        assert!(!valid_task_id(""));
        assert!(!valid_task_id(".."));
        assert!(!valid_task_id("a/b"));
        assert!(!valid_task_id(&"x".repeat(65)));
    }
}
