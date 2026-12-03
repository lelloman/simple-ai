//! Runs queued job tasks: claims up to `max_running` at a time, lets each wait
//! in the deferred queue until its model is cheap to run, executes it through
//! the same scheduler/router calls the HTTP routes use, and records the result.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use simple_ai_common::{ChatCompletionRequest, OcrOptions};
use tokio::sync::Notify;

use super::{now_ms, ClaimedTask, JobService, TaskKind};
use crate::gateway::{ModelRequest, RouterError, SchedulerError};
use crate::models::request::{Request, Response};
use crate::routes::embeddings::EmbeddingRequest;
use crate::AppState;

const IDLE_POLL: Duration = Duration::from_secs(1);
const MAINTENANCE_INTERVAL: Duration = Duration::from_secs(60);
const ORPHAN_SWEEP_INTERVAL: Duration = Duration::from_secs(3600);
/// Files younger than this are never treated as orphans.
const ORPHAN_MIN_AGE: Duration = Duration::from_secs(3600);
const RETRY_BASE: Duration = Duration::from_secs(30);
const RETRY_MAX: Duration = Duration::from_secs(600);
/// Recorded as the request's source in the audit log.
pub const AUDIT_SOURCE: &str = "simple-ai-jobs";

#[derive(Debug)]
pub struct TaskFailure {
    pub message: String,
    pub retryable: bool,
}

impl TaskFailure {
    fn permanent(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            retryable: false,
        }
    }

    fn transient(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            retryable: true,
        }
    }

    fn from_scheduler(error: SchedulerError) -> Self {
        match error {
            SchedulerError::Wake(error) => {
                Self::transient(format!("failed to wake inference runners: {error}"))
            }
            SchedulerError::Router(error) => Self::from_router(error),
        }
    }

    fn from_router(error: RouterError) -> Self {
        let status = error.client_status().as_u16();
        let permanent = matches!(error, RouterError::UnknownModel(_))
            || ((400..500).contains(&status) && status != 408 && status != 429);
        Self {
            message: error.to_string(),
            retryable: !permanent,
        }
    }
}

/// Delay before attempt `attempts + 1`.
pub fn retry_delay(attempts: u32) -> Duration {
    RETRY_BASE
        .saturating_mul(1u32 << attempts.saturating_sub(1).min(16))
        .min(RETRY_MAX)
}

pub async fn run(
    state: Arc<AppState>,
    jobs: Arc<JobService>,
    stop: simple_server::lifecycle::Shutdown,
) {
    let running = Arc::new(AtomicUsize::new(0));
    let finished = Arc::new(Notify::new());
    let mut last_maintenance: Option<Instant> = None;
    let mut last_sweep: Option<Instant> = None;
    loop {
        if last_sweep.is_none_or(|at| at.elapsed() >= ORPHAN_SWEEP_INTERVAL) {
            if let Err(error) = jobs.sweep_orphans(ORPHAN_MIN_AGE).await {
                tracing::warn!(%error, "Job orphan sweep failed");
            }
            last_sweep = Some(Instant::now());
        }
        if last_maintenance.is_none_or(|at| at.elapsed() >= MAINTENANCE_INTERVAL) {
            if let Err(error) = jobs.maintain().await {
                tracing::warn!(%error, "Job maintenance failed");
            }
            last_maintenance = Some(Instant::now());
        }

        let free = jobs
            .config()
            .max_running
            .saturating_sub(running.load(Ordering::Acquire));
        match jobs.store().claim(free, now_ms()) {
            Ok(tasks) => {
                for task in tasks {
                    running.fetch_add(1, Ordering::AcqRel);
                    let state = state.clone();
                    let jobs = jobs.clone();
                    let running = running.clone();
                    let finished = finished.clone();
                    tokio::spawn(async move {
                        run_task(&state, &jobs, task).await;
                        running.fetch_sub(1, Ordering::AcqRel);
                        finished.notify_one();
                    });
                }
            }
            Err(error) => tracing::warn!(%error, "Cannot claim job tasks"),
        }

        tokio::select! {
            biased;
            _ = stop.requested() => break,
            _ = jobs.notifier().notified() => {}
            _ = finished.notified() => {}
            _ = tokio::time::sleep(IDLE_POLL) => {}
        }
    }
    // Tasks still running are requeued on the next start.
}

async fn run_task(state: &AppState, jobs: &JobService, task: ClaimedTask) {
    let remaining = Duration::from_millis((task.deadline_at - now_ms()).max(0) as u64);
    let _permit = state
        .request_scheduler
        .defer_until(&task.selector, tokio::time::Instant::now() + remaining)
        .await;
    let outcome = execute(state, jobs, &task).await;
    let recorded = match outcome {
        Ok(result) => jobs.store_result(&task, &result).await,
        Err(failure) => {
            let retry_at = (failure.retryable && task.attempts < jobs.config().max_attempts)
                .then(|| now_ms() + retry_delay(task.attempts).as_millis() as i64);
            tracing::info!(
                job_id = %task.job_id, task_id = %task.task_id, attempts = task.attempts,
                will_retry = retry_at.is_some(), error = %failure.message, "Job task failed"
            );
            jobs.record_failure(&task, &failure.message, retry_at).await
        }
    };
    if let Err(error) = recorded {
        tracing::warn!(job_id = %task.job_id, task_id = %task.task_id, %error, "Cannot record job task outcome");
    }
}

struct Executed {
    body: Vec<u8>,
    runner_id: String,
}

async fn execute(
    state: &AppState,
    jobs: &JobService,
    task: &ClaimedTask,
) -> Result<Vec<u8>, TaskFailure> {
    let kind = TaskKind::parse(&task.kind)
        .ok_or_else(|| TaskFailure::permanent(format!("unknown task type {}", task.kind)))?;
    let mut req_log = Request::new(task.user_id.clone(), kind.audit_path().to_string());
    req_log.model = Some(task.selector.clone());
    req_log.source_app = Some(AUDIT_SOURCE.to_string());
    let request_id = state
        .audit_logger
        .log_request_async(&req_log)
        .await
        .map_err(|e| TaskFailure::transient(format!("audit log unavailable: {e}")))?;
    let start = Instant::now();

    let outcome = match kind {
        TaskKind::Ocr => run_ocr(state, jobs, task).await,
        TaskKind::Embeddings => run_embeddings(state, task, &req_log.id).await,
        TaskKind::ChatCompletions => run_chat(state, task, &req_log.id).await,
        TaskKind::Translations => {
            let request = parse(task)?;
            let model = ModelRequest::parse(&task.selector);
            scheduled(
                state
                    .request_scheduler
                    .translation(&req_log.id, &task.selector, &model, &request)
                    .await,
            )
        }
        TaskKind::Summaries => {
            let request = parse(task)?;
            let model = ModelRequest::parse(&task.selector);
            scheduled(
                state
                    .request_scheduler
                    .summarize(&req_log.id, &task.selector, &model, &request)
                    .await,
            )
        }
        TaskKind::Classifications => {
            let request = parse(task)?;
            let model = ModelRequest::parse(&task.selector);
            scheduled(
                state
                    .request_scheduler
                    .classification(&req_log.id, &task.selector, &model, &request)
                    .await,
            )
        }
        TaskKind::Extractions => {
            let request = parse(task)?;
            let model = ModelRequest::parse(&task.selector);
            scheduled(
                state
                    .request_scheduler
                    .extraction(&req_log.id, &task.selector, &model, &request)
                    .await,
            )
        }
        TaskKind::AudioEmbeddings => run_audio_embeddings(state, jobs, task, &req_log.id).await,
        TaskKind::ImageEmbeddings => {
            run_vision::<simple_ai_common::ImageEmbeddingResponse>(state, jobs, task, &req_log.id)
                .await
        }
        TaskKind::Faces => {
            run_vision::<simple_ai_common::FaceResponse>(state, jobs, task, &req_log.id).await
        }
    };

    let mut resp_log = Response::new(
        request_id,
        match &outcome {
            Ok(_) => 200,
            Err(f) if f.retryable => 503,
            Err(_) => 400,
        },
    );
    resp_log.latency_ms = start.elapsed().as_millis() as u64;
    resp_log.model_class = Some(kind.as_str().to_string());
    match &outcome {
        Ok(executed) => resp_log.runner_id = Some(executed.runner_id.clone()),
        Err(failure) => resp_log.response_body = failure.message.clone(),
    }
    let _ = state.audit_logger.log_response_async(&resp_log).await;
    outcome.map(|executed| executed.body)
}

fn parse<T: serde::de::DeserializeOwned>(task: &ClaimedTask) -> Result<T, TaskFailure> {
    serde_json::from_str(&task.request)
        .map_err(|e| TaskFailure::permanent(format!("invalid {} request: {e}", task.kind)))
}

fn scheduled<T: serde::Serialize>(
    result: Result<crate::gateway::ScheduledResponse<T>, SchedulerError>,
) -> Result<Executed, TaskFailure> {
    let scheduled = result.map_err(TaskFailure::from_scheduler)?;
    Ok(Executed {
        body: serialize(&scheduled.response)?,
        runner_id: scheduled.runner_id,
    })
}

async fn read_job_input(jobs: &JobService, task: &ClaimedTask) -> Result<Vec<u8>, TaskFailure> {
    let sha = task
        .input_sha
        .as_deref()
        .ok_or_else(|| TaskFailure::permanent(format!("{} needs an input file", task.kind)))?;
    jobs.read_input(sha)
        .await
        .map_err(|e| TaskFailure::permanent(format!("job input unavailable: {e}")))
}

async fn run_audio_embeddings(
    state: &AppState,
    jobs: &JobService,
    task: &ClaimedTask,
    log_id: &str,
) -> Result<Executed, TaskFailure> {
    let bytes = read_job_input(jobs, task).await?;
    let model = ModelRequest::parse(&task.selector);
    scheduled(
        state
            .request_scheduler
            .audio_embedding(
                log_id,
                &task.selector,
                &model,
                task.input_name
                    .clone()
                    .unwrap_or_else(|| "upload.bin".to_string()),
                bytes,
                task.request.clone(),
            )
            .await,
    )
}

async fn run_vision<Resp: serde::de::DeserializeOwned + serde::Serialize>(
    state: &AppState,
    jobs: &JobService,
    task: &ClaimedTask,
    log_id: &str,
) -> Result<Executed, TaskFailure> {
    let bytes = read_job_input(jobs, task).await?;
    let options: serde_json::Value = parse(task)?;
    let kind = TaskKind::parse(&task.kind).expect("task kind checked by caller");
    let model = ModelRequest::parse(&task.selector);
    scheduled(
        state
            .request_scheduler
            .vision::<Resp>(
                log_id,
                &task.selector,
                &model,
                kind.audit_path(),
                Some((
                    task.input_name
                        .clone()
                        .unwrap_or_else(|| "upload.bin".to_string()),
                    bytes,
                )),
                options,
            )
            .await,
    )
}

fn serialize<T: serde::Serialize>(value: &T) -> Result<Vec<u8>, TaskFailure> {
    serde_json::to_vec(value).map_err(|e| TaskFailure::permanent(e.to_string()))
}

async fn run_ocr(
    state: &AppState,
    jobs: &JobService,
    task: &ClaimedTask,
) -> Result<Executed, TaskFailure> {
    let bytes = read_job_input(jobs, task).await?;
    // Validated at submission; re-checked so a bad row fails instead of looping.
    serde_json::from_str::<OcrOptions>(&task.request)
        .map_err(|e| TaskFailure::permanent(format!("invalid ocr options: {e}")))?;
    let routed = state
        .inference_router
        .ocr_multipart(
            task.input_name
                .clone()
                .unwrap_or_else(|| "upload.bin".to_string()),
            bytes,
            task.request.clone(),
        )
        .await
        .map_err(TaskFailure::from_router)?;
    Ok(Executed {
        body: serialize(&routed.response)?,
        runner_id: routed.runner_id,
    })
}

async fn run_embeddings(
    state: &AppState,
    task: &ClaimedTask,
    log_id: &str,
) -> Result<Executed, TaskFailure> {
    let mut request: EmbeddingRequest = serde_json::from_str(&task.request)
        .map_err(|e| TaskFailure::permanent(format!("invalid embeddings request: {e}")))?;
    // The deferred queue decided this is a good time to run; a model load is
    // part of that decision.
    request.allow_engine_swap = true;
    let model_request = ModelRequest::parse(&task.selector);
    let scheduled = state
        .request_scheduler
        .embeddings(log_id, &task.selector, &model_request, &request)
        .await
        .map_err(TaskFailure::from_scheduler)?;
    Ok(Executed {
        body: serialize(&scheduled.response)?,
        runner_id: scheduled.runner_id,
    })
}

async fn run_chat(
    state: &AppState,
    task: &ClaimedTask,
    log_id: &str,
) -> Result<Executed, TaskFailure> {
    let request: ChatCompletionRequest = serde_json::from_str(&task.request)
        .map_err(|e| TaskFailure::permanent(format!("invalid chat request: {e}")))?;
    let model_request = ModelRequest::parse(&task.selector);
    let scheduled = state
        .request_scheduler
        .chat_completion(
            log_id,
            &task.selector,
            &model_request,
            None,
            &request,
            state.batch_queue.is_some(),
        )
        .await
        .map_err(TaskFailure::from_scheduler)?;
    Ok(Executed {
        body: serialize(&scheduled.response)?,
        runner_id: scheduled.runner_id,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retry_delay_doubles_and_caps() {
        assert_eq!(retry_delay(1), Duration::from_secs(30));
        assert_eq!(retry_delay(2), Duration::from_secs(60));
        assert_eq!(retry_delay(3), Duration::from_secs(120));
        assert_eq!(retry_delay(10), RETRY_MAX);
    }

    #[test]
    fn router_errors_classified() {
        assert!(TaskFailure::from_router(RouterError::NoRunners).retryable);
        assert!(TaskFailure::from_router(RouterError::ConnectionFailed("x".into())).retryable);
        assert!(!TaskFailure::from_router(RouterError::UnknownModel("m".into())).retryable);
        assert!(
            !TaskFailure::from_router(RouterError::RunnerError {
                status: 400,
                body: "bad".into()
            })
            .retryable
        );
        assert!(
            TaskFailure::from_router(RouterError::RunnerError {
                status: 429,
                body: "busy".into()
            })
            .retryable
        );
    }
}
