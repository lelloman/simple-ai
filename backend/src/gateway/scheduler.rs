use std::sync::Arc;
use std::time::Duration;

use tokio::time::{sleep, timeout};

use simple_ai_common::{ChatCompletionRequest, ChatCompletionResponse, GatewayMessage};

use crate::config::RoutingConfig;
use crate::wol::{WakeError, WakeService};

use super::{
    AffinityContext, AffinityDecision, BatchQueue, InferenceRouter, ModelRequest, RoutePlan,
    RoutedStream, RouterError, RouterTelemetry, RunnerEvent, RunnerRegistry,
};
use crate::routes::embeddings::{EmbeddingRequest, EmbeddingResponse};
use simple_ai_common::{AudioEmbeddingResponse, SpeechRequest};
use simple_ai_common::{
    ClassificationRequest, ClassificationResponse, ExtractionRequest, ExtractionResponse,
};

/// How often a request waiting on another's wake re-plans; capacity freeing up emits no event.
const WAKE_WAITER_POLL: Duration = Duration::from_millis(200);

#[derive(Debug)]
pub struct ScheduledResponse<T> {
    pub model_revision: Option<String>,
    pub response: T,
    pub runner_id: String,
    pub resolved_model: String,
    pub wol_sent: bool,
}

#[derive(Debug)]
struct PreparedRequest {
    plan: RoutePlan,
    wol_sent: bool,
}

#[derive(Debug, thiserror::Error)]
pub enum SchedulerError {
    #[error("{0}")]
    Router(#[from] RouterError),
    #[error("{0}")]
    Wake(#[from] WakeError),
}

fn no_enabled_runner_error(plan: &RoutePlan) -> SchedulerError {
    match plan.class_hint {
        Some(class) => RouterError::NoEnabledRunner(class.to_string()).into(),
        None => RouterError::NoRunners.into(),
    }
}

#[derive(Clone)]
pub struct RequestScheduler {
    decision_races: Arc<
        tokio::sync::Mutex<
            std::collections::HashMap<String, tokio::sync::watch::Receiver<Option<String>>>,
        >,
    >,
    speculative_preparations: Arc<tokio::sync::Mutex<std::collections::HashSet<String>>>,
    capacity_monitors: Arc<tokio::sync::Mutex<std::collections::HashSet<String>>>,
    capacity_wake_attempts:
        Arc<tokio::sync::Mutex<std::collections::HashMap<String, tokio::time::Instant>>>,
    inference_router: Arc<InferenceRouter>,
    runner_registry: Arc<RunnerRegistry>,
    wake_service: Arc<WakeService>,
    router_telemetry: Arc<RouterTelemetry>,
    batch_queue: Option<Arc<BatchQueue>>,
    deferred: Option<Arc<super::DeferredQueue>>,
    routing_config: RoutingConfig,
}

impl RequestScheduler {
    pub fn new(
        inference_router: Arc<InferenceRouter>,
        runner_registry: Arc<RunnerRegistry>,
        wake_service: Arc<WakeService>,
        router_telemetry: Arc<RouterTelemetry>,
        batch_queue: Option<Arc<BatchQueue>>,
        routing_config: RoutingConfig,
    ) -> Self {
        Self {
            decision_races: Default::default(),
            speculative_preparations: Default::default(),
            capacity_monitors: Default::default(),
            capacity_wake_attempts: Default::default(),
            inference_router,
            runner_registry,
            wake_service,
            router_telemetry,
            batch_queue,
            deferred: None,
            routing_config,
        }
    }

    /// Enable deferred dispatch for requests that carry a max wait.
    pub fn with_deferred(mut self, queue: Arc<super::DeferredQueue>) -> Self {
        self.deferred = Some(queue);
        self
    }

    pub fn deferred_queue(&self) -> Option<&Arc<super::DeferredQueue>> {
        self.deferred.as_ref()
    }

    /// Wait, if the caller allowed it, until `selector` is cheap to run. Hold
    /// the returned permit until the response is complete. Returns immediately
    /// with `None` when deferral is disabled or no wait was requested.
    pub async fn defer(
        &self,
        selector: &str,
        max_wait: Option<Duration>,
    ) -> Option<super::DeferredPermit> {
        match (&self.deferred, max_wait) {
            (Some(queue), Some(max_wait)) => queue.wait(selector, Some(max_wait)).await,
            _ => None,
        }
    }

    /// Wait until `selector` is cheap to run or `deadline` is near, without
    /// the sync clamp. Used by async jobs. Returns at once when deferral is
    /// disabled.
    pub async fn defer_until(
        &self,
        selector: &str,
        deadline: tokio::time::Instant,
    ) -> Option<super::DeferredPermit> {
        match &self.deferred {
            Some(queue) => queue.wait_until(selector, deadline).await,
            None => None,
        }
    }

    pub async fn chat_completion(
        &self,
        request_id: &str,
        model: &str,
        model_request: &ModelRequest,
        affinity: Option<AffinityContext>,
        request: &ChatCompletionRequest,
        use_batching: bool,
    ) -> Result<ScheduledResponse<ChatCompletionResponse>, SchedulerError> {
        let first = self
            .chat_completion_once(
                request_id,
                model,
                model_request,
                affinity.clone(),
                request,
                use_batching,
            )
            .await;
        if !self.retry_unreachable(request_id, model, &first).await {
            return first;
        }
        self.chat_completion_once(
            request_id,
            model,
            model_request,
            affinity,
            request,
            use_batching,
        )
        .await
    }

    /// The planned runner's host never accepted the request, so nothing was
    /// sent: route it once more. The router has already dropped that runner,
    /// so planning picks another one or wakes the class's machines.
    async fn retry_unreachable<T>(
        &self,
        request_id: &str,
        model: &str,
        result: &Result<T, SchedulerError>,
    ) -> bool {
        let Err(SchedulerError::Router(RouterError::RunnerUnreachable(message))) = result else {
            return false;
        };
        tracing::warn!(%request_id, %model, error = %message, "Planned runner was unreachable; routing the request again");
        self.router_telemetry
            .emit(
                "dispatch_retried",
                format!("Runner unreachable, routing {} again: {}", model, message),
                Some(request_id.to_string()),
                None,
                Some(model.to_string()),
            )
            .await;
        true
    }

    async fn chat_completion_once(
        &self,
        request_id: &str,
        model: &str,
        model_request: &ModelRequest,
        affinity: Option<AffinityContext>,
        request: &ChatCompletionRequest,
        use_batching: bool,
    ) -> Result<ScheduledResponse<ChatCompletionResponse>, SchedulerError> {
        let prepared = self
            .prepare_chat_for_request(request_id, model, model_request, affinity.clone())
            .await?;
        let _activity = self
            .wake_service
            .keep_runner_awake(prepared.plan.runner.id.clone());
        let routed = if use_batching {
            let batch_queue = self
                .batch_queue
                .as_ref()
                .ok_or(RouterError::ConnectionFailed(
                    "Batch queue unavailable".to_string(),
                ))?;
            let queue_plan = prepared.plan.clone();
            let rx = batch_queue
                .enqueue_with_context(
                    queue_plan.resolved_model,
                    request_id.to_string(),
                    model.to_string(),
                    queue_plan.class_hint,
                    affinity.clone(),
                    request.clone(),
                )
                .await;
            let batched = rx.await.map_err(|_| {
                RouterError::ConnectionFailed("Batch queue response channel closed".to_string())
            })??;
            super::RoutedResponse {
                model_revision: batched.model_revision,
                response: batched.response,
                runner_id: batched.runner_id,
                resolved_model: batched.resolved_model,
            }
        } else {
            let plan = prepared.plan;
            let reserved = match self.inference_router.reserve_plan(plan).await {
                Ok(reserved) => reserved,
                Err(RouterError::StalePlan) => {
                    let retry = self
                        .inference_router
                        .plan_chat_request(model, affinity.clone())
                        .await?;
                    self.inference_router.reserve_plan(retry).await?
                }
                Err(error) => return Err(error.into()),
            };
            let _selected_activity = self
                .wake_service
                .keep_runner_awake(reserved.plan.runner.id.clone());
            self.emit_affinity_decision(request_id, &reserved.plan)
                .await;
            self.inference_router
                .execute_chat_plan(reserved, request)
                .await?
        };
        Ok(ScheduledResponse {
            model_revision: routed.model_revision.clone(),
            response: routed.response,
            runner_id: routed.runner_id,
            resolved_model: routed.resolved_model,
            wol_sent: prepared.wol_sent,
        })
    }

    pub async fn chat_completion_stream(
        &self,
        request_id: &str,
        model: &str,
        model_request: &ModelRequest,
        affinity: Option<AffinityContext>,
        request: &ChatCompletionRequest,
    ) -> Result<ScheduledResponse<RoutedStream>, SchedulerError> {
        let first = self
            .chat_completion_stream_once(
                request_id,
                model,
                model_request,
                affinity.clone(),
                request,
            )
            .await;
        if !self.retry_unreachable(request_id, model, &first).await {
            return first;
        }
        self.chat_completion_stream_once(request_id, model, model_request, affinity, request)
            .await
    }

    async fn chat_completion_stream_once(
        &self,
        request_id: &str,
        model: &str,
        model_request: &ModelRequest,
        affinity: Option<AffinityContext>,
        request: &ChatCompletionRequest,
    ) -> Result<ScheduledResponse<RoutedStream>, SchedulerError> {
        let prepared = self
            .prepare_chat_for_request(request_id, model, model_request, affinity.clone())
            .await?;
        let _activity = self
            .wake_service
            .keep_runner_awake(prepared.plan.runner.id.clone());
        let plan = prepared.plan;
        let reserved = match self.inference_router.reserve_plan(plan).await {
            Ok(reserved) => reserved,
            Err(RouterError::StalePlan) => {
                let retry = self
                    .inference_router
                    .plan_chat_request(model, affinity.clone())
                    .await?;
                self.inference_router.reserve_plan(retry).await?
            }
            Err(error) => return Err(error.into()),
        };
        self.emit_affinity_decision(request_id, &reserved.plan)
            .await;
        let routed = self
            .inference_router
            .execute_chat_stream_plan(reserved, request)
            .await?;
        Ok(ScheduledResponse {
            model_revision: routed.model_revision.clone(),
            runner_id: routed.runner_id.clone(),
            resolved_model: routed.resolved_model.clone(),
            response: routed,
            wol_sent: prepared.wol_sent,
        })
    }

    pub async fn embeddings(
        &self,
        request_id: &str,
        model: &str,
        model_request: &ModelRequest,
        request: &EmbeddingRequest,
    ) -> Result<ScheduledResponse<EmbeddingResponse>, SchedulerError> {
        let plan = self
            .inference_router
            .plan_embeddings(model, request.allow_engine_swap)
            .await;
        let (plan, wol_sent) = match plan {
            Ok(plan) => (plan, false),
            Err(RouterError::NoRunners | RouterError::NoModelsOfClass(_))
                if request.allow_engine_swap =>
            {
                // Preserve the existing wake path only for explicit bulk opt-in.
                let prepared = self
                    .prepare_for_request_inner(request_id, model, model_request, None)
                    .await?;
                (
                    self.inference_router.plan_embeddings(model, true).await?,
                    prepared.wol_sent,
                )
            }
            Err(error @ RouterError::NoNonEvictingRunner(_)) if !request.allow_engine_swap => {
                // Wake only offline capacity for the resolved model. Never use chat
                // preparation here: it could select and evict an online engine.
                let resolved_request = self
                    .inference_router
                    .plan_request(model)
                    .await
                    .ok()
                    .map(|plan| ModelRequest::Specific(plan.resolved_model));
                let wake_request = resolved_request.as_ref().unwrap_or(model_request);
                if !self.wake_service.is_enabled()
                    || (!self.wake_service.wake_pending(wake_request)
                        && self
                            .wake_service
                            .find_wakeable_runners(Some(wake_request))
                            .await?
                            .is_empty())
                {
                    return Err(error.into());
                }
                // The shared wake helper may finish on an unrelated connection.
                // Subscribe before waking and retain one deadline until safe capacity
                // actually exists, including registrations during the wake call.
                let mut events = self.runner_registry.subscribe_events();
                let wake_timeout = self.wake_service.wake_timeout();
                // One request per model owns the wake. Others wait for it, so a
                // runner that is booting or still loading is never joined by a
                // second machine. They take over only if the owner's wake fails.
                let plan = timeout(wake_timeout, async {
                    let mut claim = None;
                    let mut woke = false;
                    let mut joined_at = None;
                    loop {
                        match self.inference_router.plan_embeddings(model, false).await {
                            Ok(plan) => return Ok(plan),
                            Err(RouterError::NoNonEvictingRunner(_)) => {}
                            Err(error) => return Err(SchedulerError::Router(error)),
                        }
                        let owner_succeeded =
                            joined_at.is_some_and(|at| self.wake_service.wake_successes() != at);
                        if claim.is_none() && !owner_succeeded {
                            let successes = self.wake_service.wake_successes();
                            claim = self.wake_service.claim_wake(wake_request);
                            if claim.is_some() {
                                // Re-plan: the previous owner may just have finished.
                                continue;
                            }
                            joined_at.get_or_insert(successes);
                        } else if claim.is_some() && !woke {
                            woke = true;
                            self.wake_service
                                .speculative_wake_and_wait(wake_request)
                                .await?;
                            self.wake_service.record_wake_success();
                            continue;
                        }
                        tokio::select! {
                            event = events.recv() => {
                                if let Err(tokio::sync::broadcast::error::RecvError::Closed) = event {
                                    return Err(SchedulerError::Router(error));
                                }
                            }
                            _ = sleep(WAKE_WAITER_POLL) => {}
                        }
                    }
                })
                .await
                .map_err(|_| WakeError::Timeout(wake_timeout.as_secs()))??;
                (plan, true)
            }
            Err(error) => return Err(error.into()),
        };
        let _activity = self.wake_service.keep_runner_awake(plan.runner.id.clone());
        let routed = self
            .inference_router
            .embed::<EmbeddingRequest, EmbeddingResponse>(plan, request)
            .await?;
        Ok(ScheduledResponse {
            model_revision: routed.model_revision.clone(),
            response: routed.response,
            runner_id: routed.runner_id,
            resolved_model: routed.resolved_model,
            wol_sent,
        })
    }

    pub async fn translation(
        &self,
        request_id: &str,
        model: &str,
        model_request: &ModelRequest,
        request: &simple_ai_common::TranslationRequest,
    ) -> Result<ScheduledResponse<simple_ai_common::TranslationResponse>, SchedulerError> {
        let prepared = self
            .prepare_for_request(request_id, model, model_request, None)
            .await?;
        let _activity = self
            .wake_service
            .keep_runner_awake(prepared.plan.runner.id.clone());
        let routed = self
            .inference_router
            .translation::<simple_ai_common::TranslationRequest, simple_ai_common::TranslationResponse>(model, request)
            .await?;
        Ok(ScheduledResponse {
            model_revision: routed.model_revision.clone(),
            response: routed.response,
            runner_id: routed.runner_id,
            resolved_model: routed.resolved_model,
            wol_sent: prepared.wol_sent,
        })
    }

    pub async fn summarize(
        &self,
        request_id: &str,
        model: &str,
        model_request: &ModelRequest,
        request: &simple_ai_common::SummaryRequest,
    ) -> Result<ScheduledResponse<simple_ai_common::SummaryResponse>, SchedulerError> {
        let prepared = self
            .prepare_for_request(request_id, model, model_request, None)
            .await?;
        let _activity = self
            .wake_service
            .keep_runner_awake(prepared.plan.runner.id.clone());
        let routed = self
            .inference_router
            .summarize::<simple_ai_common::SummaryRequest, simple_ai_common::SummaryResponse>(
                model, request,
            )
            .await?;
        Ok(ScheduledResponse {
            model_revision: routed.model_revision.clone(),
            response: routed.response,
            runner_id: routed.runner_id,
            resolved_model: routed.resolved_model,
            wol_sent: prepared.wol_sent,
        })
    }

    pub async fn classification(
        &self,
        request_id: &str,
        model: &str,
        model_request: &ModelRequest,
        request: &ClassificationRequest,
    ) -> Result<ScheduledResponse<ClassificationResponse>, SchedulerError> {
        let prepared = self
            .prepare_for_request(request_id, model, model_request, None)
            .await?;
        let _activity = self
            .wake_service
            .keep_runner_awake(prepared.plan.runner.id.clone());
        let routed = self
            .inference_router
            .classification::<ClassificationRequest, ClassificationResponse>(model, request)
            .await?;
        Ok(ScheduledResponse {
            model_revision: routed.model_revision.clone(),
            response: routed.response,
            runner_id: routed.runner_id,
            resolved_model: routed.resolved_model,
            wol_sent: prepared.wol_sent,
        })
    }

    pub async fn extraction(
        &self,
        request_id: &str,
        model: &str,
        model_request: &ModelRequest,
        request: &ExtractionRequest,
    ) -> Result<ScheduledResponse<ExtractionResponse>, SchedulerError> {
        let prepared = self
            .prepare_for_request(request_id, model, model_request, None)
            .await?;
        let _activity = self
            .wake_service
            .keep_runner_awake(prepared.plan.runner.id.clone());
        let routed = self
            .inference_router
            .extraction::<ExtractionRequest, ExtractionResponse>(model, request)
            .await?;
        Ok(ScheduledResponse {
            model_revision: routed.model_revision.clone(),
            response: routed.response,
            runner_id: routed.runner_id,
            resolved_model: routed.resolved_model,
            wol_sent: prepared.wol_sent,
        })
    }

    pub async fn decision(
        &self,
        request_id: &str,
        model: &str,
        model_request: &ModelRequest,
        request: &simple_ai_common::DecisionRequest,
    ) -> Result<ScheduledResponse<simple_ai_common::DecisionResponse>, SchedulerError> {
        let prepared = if self.routing_config.decision_ready_race {
            self.prepare_decision_race(request_id, model, model_request)
                .await?
        } else {
            self.prepare_for_request(request_id, model, model_request, None)
                .await?
        };
        let _activity = self
            .wake_service
            .keep_runner_awake(prepared.plan.runner.id.clone());
        let routed = match self
            .inference_router
            .decision(&prepared.plan, request)
            .await
        {
            Err(RouterError::StalePlan) => {
                let retry = if self.routing_config.decision_ready_race {
                    self.prepare_decision_race(request_id, model, model_request)
                        .await?
                } else {
                    self.prepare_for_request(request_id, model, model_request, None)
                        .await?
                };
                self.inference_router.decision(&retry.plan, request).await?
            }
            other => other?,
        };
        Ok(ScheduledResponse {
            model_revision: routed.model_revision.clone(),
            response: routed.response,
            runner_id: routed.runner_id,
            resolved_model: routed.resolved_model,
            wol_sent: prepared.wol_sent,
        })
    }

    pub async fn audio_embedding(
        &self,
        request_id: &str,
        model: &str,
        model_request: &ModelRequest,
        file_name: String,
        file_bytes: Vec<u8>,
        options_json: String,
    ) -> Result<ScheduledResponse<AudioEmbeddingResponse>, SchedulerError> {
        let prepared = self
            .prepare_for_request(request_id, model, model_request, None)
            .await?;
        let _activity = self
            .wake_service
            .keep_runner_awake(prepared.plan.runner.id.clone());
        let routed = self
            .inference_router
            .audio_embedding_multipart(model, file_name, file_bytes, options_json)
            .await?;
        Ok(ScheduledResponse {
            model_revision: routed.model_revision.clone(),
            response: routed.response,
            runner_id: routed.runner_id,
            resolved_model: routed.resolved_model,
            wol_sent: prepared.wol_sent,
        })
    }

    /// Run a vision request (`/v1/images/embeddings`,
    /// `/v1/images/text-embeddings` or `/v1/faces`) on a runner offering `model`.
    pub async fn vision<Resp: serde::de::DeserializeOwned>(
        &self,
        request_id: &str,
        model: &str,
        model_request: &ModelRequest,
        path: &str,
        file: Option<(String, Vec<u8>)>,
        body: serde_json::Value,
    ) -> Result<ScheduledResponse<Resp>, SchedulerError> {
        let prepared = self
            .prepare_for_request(request_id, model, model_request, None)
            .await?;
        let _activity = self
            .wake_service
            .keep_runner_awake(prepared.plan.runner.id.clone());
        let routed = self
            .inference_router
            .vision(model, path, file, body)
            .await?;
        Ok(ScheduledResponse {
            model_revision: routed.model_revision.clone(),
            response: routed.response,
            runner_id: routed.runner_id,
            resolved_model: routed.resolved_model,
            wol_sent: prepared.wol_sent,
        })
    }

    pub async fn speech(
        &self,
        request_id: &str,
        model: &str,
        model_request: &ModelRequest,
        request: &SpeechRequest,
    ) -> Result<ScheduledResponse<reqwest::Response>, SchedulerError> {
        let prepared = self
            .prepare_for_request(request_id, model, model_request, None)
            .await?;
        let _activity = self
            .wake_service
            .keep_runner_awake(prepared.plan.runner.id.clone());
        let routed = self.inference_router.speech_raw(model, request).await?;
        Ok(ScheduledResponse {
            model_revision: routed.model_revision.clone(),
            response: routed.response,
            runner_id: routed.runner_id,
            resolved_model: routed.resolved_model,
            wol_sent: prepared.wol_sent,
        })
    }

    async fn prepare_decision_race(
        &self,
        request_id: &str,
        model: &str,
        request: &ModelRequest,
    ) -> Result<PreparedRequest, SchedulerError> {
        let ready = self.inference_router.ready_decision_plan(model).await;
        let preferred = self
            .routing_config
            .class_preferences
            .get("semantic_decisions")
            .and_then(|types| types.first());
        if ready
            .as_ref()
            .is_some_and(|p| preferred.map(String::as_str) == p.runner.machine_type.as_deref())
        {
            return Ok(PreparedRequest {
                plan: ready.unwrap(),
                wol_sent: false,
            });
        }
        let targets = self.wake_service.decision_race_targets(request).await?;
        if targets.is_empty() {
            if let Some(plan) = ready {
                return Ok(PreparedRequest {
                    plan,
                    wol_sent: false,
                });
            }
            let error = match request {
                ModelRequest::Class(class) => RouterError::NoEnabledRunner(class.to_string()),
                ModelRequest::Specific(_) => RouterError::NoRunners,
            };
            return Err(error.into());
        }
        // Class and concrete selectors share a preparation flight for the same
        // model. It outlives the winning request so RTX still finishes loading.
        let key = self
            .wake_service
            .decision_model(request)
            .ok_or(RouterError::NoRunners)?
            .to_string();
        let mut flights = self.decision_races.lock().await;
        let mut wol_sent = false;
        let completion = if let Some(receiver) = flights.get(&key) {
            receiver.clone()
        } else {
            for target in &targets {
                wol_sent |= self.runner_registry.get(&target.id).await.is_none();
            }
            let (tx, rx) = tokio::sync::watch::channel(None);
            flights.insert(key.clone(), rx.clone());
            let scheduler = self.clone();
            let selector = model.to_owned();
            let request_id = request_id.to_owned();
            tokio::spawn(async move {
                let outcomes = futures_util::future::join_all(targets.into_iter().map(|target| {
                    let scheduler = scheduler.clone();
                    let selector = selector.clone();
                    let request_id = request_id.clone();
                    async move {
                        let result = scheduler
                            .prepare_speculative_target(&request_id, &selector, &target)
                            .await;
                        if let Err(ref e) = result {
                            tracing::warn!(runner=%target.id, error=%e, "Decision model preparation failed");
                        }
                        result.err().map(|e| format!("{}: {}", target.id, e))
                    }
                }))
                .await;
                let errors = outcomes
                    .into_iter()
                    .flatten()
                    .collect::<Vec<_>>()
                    .join("; ");
                let _ = tx.send(Some(errors));
                scheduler.decision_races.lock().await.remove(&key);
            });
            rx
        };
        drop(flights);
        // Only model preparation is raced; inference is dispatched once.
        let deadline = self.wake_service.wake_timeout()
            + Duration::from_secs(self.routing_config.model_prepare_timeout_secs);
        timeout(deadline, async {
            loop {
                if let Some(plan) = self.inference_router.ready_decision_plan(model).await {
                    self.router_telemetry
                        .emit(
                            "decision_ready_selected",
                            format!("Selected ready decision runner {}", plan.runner.id),
                            Some(request_id.into()),
                            Some(plan.runner.id.clone()),
                            Some(plan.resolved_model.clone()),
                        )
                        .await;
                    return Ok(PreparedRequest { plan, wol_sent });
                }
                if let Some(errors) = completion.borrow().clone() {
                    return Err(SchedulerError::Router(RouterError::ConnectionFailed(
                        format!("No decision runner became ready: {errors}"),
                    )));
                }
                sleep(Duration::from_millis(100)).await;
            }
        })
        .await
        .map_err(|_| RouterError::ConnectionFailed("Timed out preparing decision runners".into()))?
    }

    async fn prepare_speculative_target(
        &self,
        request_id: &str,
        selector: &str,
        target: &crate::audit::RunnerRecord,
    ) -> Result<(), SchedulerError> {
        let _activity = self.wake_service.keep_runner_awake(target.id.clone());
        if self.runner_registry.get(&target.id).await.is_none() {
            self.router_telemetry
                .set_runner_state(&target.id, "waking", None)
                .await;
            if let Err(error) = self.wake_service.wake_runner(target).await {
                self.router_telemetry.clear_runner_state(&target.id).await;
                return Err(error.into());
            }
        }
        let plan = timeout(self.wake_service.wake_timeout(), async {
            loop {
                if self.runner_registry.state_of(&target.id).await
                    != crate::runner_state::RunnerState::Enabled
                {
                    return Err(RouterError::NoRunners);
                }
                if let Ok(plan) = self
                    .inference_router
                    .speculative_plan_on(selector, &target.id, false)
                    .await
                {
                    return Ok(plan);
                }
                sleep(Duration::from_millis(100)).await;
            }
        })
        .await
        .map_err(|_| {
            RouterError::ConnectionFailed(format!("Runner {} did not connect", target.id))
        });
        let result = match plan {
            Ok(Ok(plan)) => self.prepare_runner_model(request_id, &plan).await,
            Ok(Err(e)) => Err(e.into()),
            Err(e) => Err(e.into()),
        };
        self.router_telemetry.clear_runner_state(&target.id).await;
        result
    }

    async fn emit_affinity_decision(&self, request_id: &str, plan: &RoutePlan) {
        if matches!(
            plan.affinity_decision,
            AffinityDecision::Unkeyed | AffinityDecision::Disabled
        ) {
            return;
        }
        self.router_telemetry
            .emit(
                plan.affinity_decision.as_str(),
                format!(
                    "Cache affinity decision: {}",
                    plan.affinity_decision.as_str()
                ),
                Some(request_id.to_string()),
                Some(plan.runner.id.clone()),
                Some(plan.resolved_model.clone()),
            )
            .await;
    }

    // Keep serving the ready runner while the other fast-class targets boot and
    // load. Coalesce concurrent requests until each target is ready or times out.
    async fn prepare_fast_targets(&self, request_id: &str, request: &ModelRequest) {
        if !matches!(request, ModelRequest::Class(super::ModelClass::Fast))
            || !self.wake_service.is_enabled()
            || !self.routing_config.speculative_wake_enabled
            || self
                .routing_config
                .speculative_wake_targets
                .get("fast")
                .is_none_or(|t| t.is_empty())
        {
            return;
        }
        let targets = match self.wake_service.planned_wake_targets(request).await {
            Ok(targets) => targets,
            Err(error) => {
                tracing::warn!(%error, "Could not plan background fast-class wake");
                return;
            }
        };
        for target in targets {
            if !self
                .speculative_preparations
                .lock()
                .await
                .insert(target.id.clone())
            {
                continue;
            }
            let scheduler = self.clone();
            let request_id = request_id.to_string();
            tokio::spawn(async move {
                if let Err(error) = scheduler
                    .prepare_speculative_target(&request_id, "class:fast", &target)
                    .await
                {
                    tracing::warn!(runner_id = %target.id, %error, "Background fast-class preparation failed");
                }
                scheduler
                    .speculative_preparations
                    .lock()
                    .await
                    .remove(&target.id);
            });
        }
    }

    // The request is served where it was planned. If the class prefers another
    // connected runner that only lacks the model, load it there in the background
    // so the following requests move to it. Classes opt in through their
    // speculative wake targets, and a load never evicts another model.
    async fn warm_preferred_runners(&self, request_id: &str, plan: &RoutePlan) {
        let Some(class) = plan.class_hint else {
            return;
        };
        if !self.routing_config.speculative_wake_enabled
            || self
                .routing_config
                .speculative_wake_targets
                .get(class.as_str())
                .is_none_or(|targets| targets.is_empty())
        {
            return;
        }
        for target in self.inference_router.preferred_cold_runners(plan).await {
            if !self
                .speculative_preparations
                .lock()
                .await
                .insert(target.runner.id.clone())
            {
                continue;
            }
            tracing::info!(runner = %target.runner.id, model = %target.resolved_model, serving = %plan.runner.id,
                "Loading the class's model on its preferred runner");
            let scheduler = self.clone();
            let request_id = request_id.to_string();
            tokio::spawn(async move {
                if let Err(error) = scheduler.prepare_runner_model(&request_id, &target).await {
                    tracing::warn!(runner_id = %target.runner.id, %error, "Preferred runner preparation failed");
                }
                scheduler
                    .speculative_preparations
                    .lock()
                    .await
                    .remove(&target.runner.id);
            });
        }
    }

    // Online chat is prepared by the HTTP request itself. A separate WebSocket
    // load has no client lifetime and can evict a model before its inference
    // arrives. Sleeping hosts retain the existing wake/prepare path.
    async fn prepare_chat_for_request(
        &self,
        request_id: &str,
        model: &str,
        model_request: &ModelRequest,
        affinity: Option<AffinityContext>,
    ) -> Result<PreparedRequest, SchedulerError> {
        if let Ok(plan) = self.plan_chat_request(model, affinity.clone()).await {
            self.prepare_fast_targets(request_id, model_request).await;
            self.warm_preferred_runners(request_id, &plan).await;
            self.monitor_capacity(request_id, &plan.resolved_model)
                .await;
            return Ok(PreparedRequest {
                plan,
                wol_sent: false,
            });
        }
        self.prepare_for_request(request_id, model, model_request, affinity)
            .await
    }

    async fn prepare_for_request(
        &self,
        request_id: &str,
        model: &str,
        model_request: &ModelRequest,
        affinity: Option<AffinityContext>,
    ) -> Result<PreparedRequest, SchedulerError> {
        let prepared = self
            .prepare_for_request_inner(request_id, model, model_request, affinity)
            .await?;
        self.monitor_capacity(request_id, &prepared.plan.resolved_model)
            .await;
        Ok(prepared)
    }

    /// Watch active work, including streams and requests already dispatched to
    /// an engine's queue. Waiting only on the gateway batch queue misses these.
    async fn monitor_capacity(&self, request_id: &str, model: &str) {
        if !self.wake_service.is_enabled()
            || !self
                .capacity_monitors
                .lock()
                .await
                .insert(model.to_string())
        {
            return;
        }
        let scheduler = self.clone();
        let model = model.to_string();
        let request_id = request_id.to_string();
        tokio::spawn(async move {
            scheduler.expand_capacity(&request_id, &model).await;
            scheduler.capacity_monitors.lock().await.remove(&model);
        });
    }

    async fn expand_capacity(&self, request_id: &str, model: &str) {
        let mut saturated_samples = 0;
        loop {
            // Three consecutive samples avoid waking machines for short bursts.
            // The initial delay also lets the triggering request reserve capacity.
            sleep(Duration::from_secs(1)).await;
            let runners = self.runner_registry.with_model(model).await;
            let active: Vec<_> = runners
                .iter()
                .map(|runner| {
                    runner
                        .active_requests
                        .load(std::sync::atomic::Ordering::SeqCst)
                })
                .collect();
            if active.iter().all(|count| *count == 0) {
                return;
            }
            let saturated = runners.iter().zip(&active).all(|(runner, count)| {
                *count >= runner.batch_size_for_model(model).max(1) as usize
            });
            saturated_samples = if saturated { saturated_samples + 1 } else { 0 };
            if saturated_samples < 3 {
                continue;
            }
            let request = ModelRequest::Specific(model.to_string());
            let target = match self.wake_service.find_best_runner_to_wake(&request).await {
                Ok(Some(target)) => target,
                Ok(None) => return,
                Err(error) => {
                    tracing::warn!(%model, %error, "Could not plan capacity wake");
                    return;
                }
            };
            // Share target coalescing with speculative preparation, and retain a
            // cooldown across monitor lifetimes if a machine fails to come up.
            let mut preparations = self.speculative_preparations.lock().await;
            let mut attempts = self.capacity_wake_attempts.lock().await;
            if preparations.contains(&target.id)
                || attempts
                    .get(&target.id)
                    .is_some_and(|last| last.elapsed() < Duration::from_secs(60))
            {
                continue;
            }
            preparations.insert(target.id.clone());
            attempts.insert(target.id.clone(), tokio::time::Instant::now());
            drop(attempts);
            drop(preparations);
            self.router_telemetry
                .emit(
                    "capacity_wake_started",
                    format!(
                        "Waking {} after sustained saturation for {}",
                        target.id, model
                    ),
                    Some(request_id.to_string()),
                    Some(target.id.clone()),
                    Some(model.to_string()),
                )
                .await;
            let result = self
                .prepare_speculative_target(request_id, model, &target)
                .await;
            let (event, message) = match result {
                Ok(()) => (
                    "capacity_wake_ready",
                    format!("Runner {} ready for {}", target.id, model),
                ),
                Err(error) => {
                    tracing::warn!(runner_id = %target.id, %model, %error, "Capacity preparation failed");
                    (
                        "capacity_wake_failed",
                        format!(
                            "Runner {} failed to prepare {}: {}",
                            target.id, model, error
                        ),
                    )
                }
            };
            self.router_telemetry
                .emit(
                    event,
                    message,
                    Some(request_id.to_string()),
                    Some(target.id.clone()),
                    Some(model.to_string()),
                )
                .await;
            self.capacity_wake_attempts
                .lock()
                .await
                .insert(target.id.clone(), tokio::time::Instant::now());
            self.speculative_preparations
                .lock()
                .await
                .remove(&target.id);
            // Add one machine at a time and reassess after it is ready.
            saturated_samples = 0;
        }
    }

    async fn prepare_for_request_inner(
        &self,
        request_id: &str,
        model: &str,
        model_request: &ModelRequest,
        affinity: Option<AffinityContext>,
    ) -> Result<PreparedRequest, SchedulerError> {
        self.router_telemetry
            .emit(
                "request_received",
                format!("Scheduler received request for {}", model),
                Some(request_id.to_string()),
                None,
                Some(model.to_string()),
            )
            .await;

        let mut initial_plan = self.plan_chat_request(model, affinity.clone()).await;
        let mut woke_fast_targets = false;
        if matches!(model_request, ModelRequest::Class(super::ModelClass::Fast))
            && self.wake_service.is_enabled()
            && self.routing_config.speculative_wake_enabled
            && self
                .routing_config
                .speculative_wake_targets
                .get("fast")
                .is_some_and(|t| !t.is_empty())
            && matches!(
                &initial_plan,
                Err(RouterError::NoRunners) | Err(RouterError::NoModelsOfClass(_))
            )
            && !self
                .wake_service
                .find_wakeable_runners(Some(model_request))
                .await?
                .is_empty()
        {
            self.prepare_fast_targets(request_id, model_request).await;
            timeout(
                self.wake_service.wake_timeout()
                    + Duration::from_secs(self.routing_config.model_prepare_timeout_secs),
                async {
                    loop {
                        if self
                            .plan_chat_request(model, affinity.clone())
                            .await
                            .is_ok_and(|p| p.is_loaded)
                        {
                            break;
                        }
                        sleep(Duration::from_millis(100)).await;
                    }
                },
            )
            .await
            .map_err(|_| {
                RouterError::ConnectionFailed("Timed out preparing fast-class runners".into())
            })?;
            woke_fast_targets = true;
            initial_plan = self.plan_chat_request(model, affinity.clone()).await;
        }

        match initial_plan {
            Ok(plan) => {
                self.prepare_fast_targets(request_id, model_request).await;
                self.warm_preferred_runners(request_id, &plan).await;
                self.router_telemetry
                    .emit(
                        "scheduler_planned",
                        format!(
                            "Selected runner {} for {} ({})",
                            plan.runner.id,
                            plan.resolved_model,
                            if plan.is_loaded { "ready" } else { "load" }
                        ),
                        Some(request_id.to_string()),
                        Some(plan.runner.id.clone()),
                        Some(plan.resolved_model.clone()),
                    )
                    .await;
                if !plan.is_loaded {
                    self.prepare_runner_model(request_id, &plan).await?;
                }
                Ok(PreparedRequest {
                    plan,
                    wol_sent: woke_fast_targets,
                })
            }
            Err(RouterError::NoRunners) | Err(RouterError::NoModelsOfClass(_)) => {
                if self.wake_service.is_enabled()
                    && !self
                        .wake_service
                        .find_wakeable_runners(Some(model_request))
                        .await?
                        .is_empty()
                {
                    let wake_targets = self
                        .wake_service
                        .planned_wake_targets(model_request)
                        .await?;
                    for target in &wake_targets {
                        self.router_telemetry
                            .set_runner_state(&target.id, "waking", None)
                            .await;
                        self.router_telemetry
                            .emit(
                                "runner_marked_waking",
                                format!("Marked runner {} as waking", target.id),
                                Some(request_id.to_string()),
                                Some(target.id.clone()),
                                None,
                            )
                            .await;
                    }
                    self.router_telemetry
                        .emit(
                            "wake_started",
                            format!("Waking capacity for {}", model),
                            Some(request_id.to_string()),
                            None,
                            Some(model.to_string()),
                        )
                        .await;
                    if let Err(err) = self
                        .wake_service
                        .speculative_wake_and_wait(model_request)
                        .await
                    {
                        for target in &wake_targets {
                            self.router_telemetry.clear_runner_state(&target.id).await;
                        }
                        self.router_telemetry
                            .emit(
                                "wake_failed",
                                format!("Wake failed for {}: {}", model, err),
                                Some(request_id.to_string()),
                                None,
                                Some(model.to_string()),
                            )
                            .await;
                        return Err(err.into());
                    }
                    for target in &wake_targets {
                        self.router_telemetry.clear_runner_state(&target.id).await;
                    }
                    self.router_telemetry
                        .emit(
                            "wake_succeeded",
                            format!("Capacity became available for {}", model),
                            Some(request_id.to_string()),
                            None,
                            Some(model.to_string()),
                        )
                        .await;
                    let plan = self.plan_chat_request(model, affinity).await?;
                    self.router_telemetry
                        .emit(
                            "scheduler_planned",
                            format!(
                                "Selected runner {} for {} after wake",
                                plan.runner.id, plan.resolved_model
                            ),
                            Some(request_id.to_string()),
                            Some(plan.runner.id.clone()),
                            Some(plan.resolved_model.clone()),
                        )
                        .await;
                    if !plan.is_loaded {
                        self.prepare_runner_model(request_id, &plan).await?;
                    }
                    Ok(PreparedRequest {
                        plan,
                        wol_sent: true,
                    })
                } else {
                    let error = match model_request {
                        ModelRequest::Class(class) => {
                            RouterError::NoEnabledRunner(class.to_string())
                        }
                        ModelRequest::Specific(_) => RouterError::NoRunners,
                    };
                    Err(error.into())
                }
            }
            Err(e) => Err(e.into()),
        }
    }

    async fn plan_chat_request(
        &self,
        model: &str,
        affinity: Option<AffinityContext>,
    ) -> Result<RoutePlan, RouterError> {
        match affinity {
            Some(context) => {
                self.inference_router
                    .plan_chat_request(model, Some(context))
                    .await
            }
            None => self.inference_router.plan_request(model).await,
        }
    }

    async fn prepare_runner_model(
        &self,
        request_id: &str,
        plan: &RoutePlan,
    ) -> Result<(), SchedulerError> {
        if plan.is_loaded {
            return Ok(());
        }
        if self.runner_registry.state_of(&plan.runner.id).await
            != crate::runner_state::RunnerState::Enabled
        {
            return Err(no_enabled_runner_error(plan));
        }

        let _activity = self.wake_service.keep_runner_awake(plan.runner.id.clone());
        self.router_telemetry
            .set_runner_state(
                &plan.runner.id,
                "loading",
                Some(plan.resolved_model.clone()),
            )
            .await;
        self.router_telemetry
            .emit(
                "model_load_started",
                format!(
                    "Loading {} on runner {}",
                    plan.resolved_model, plan.runner.id
                ),
                Some(request_id.to_string()),
                Some(plan.runner.id.clone()),
                Some(plan.resolved_model.clone()),
            )
            .await;

        let request_id = format!(
            "scheduler-load-{}-{}",
            plan.runner.id,
            uuid::Uuid::new_v4().simple()
        );
        // Subscribe before dispatch so immediate command failures are not lost.
        let events = self.runner_registry.subscribe_events();
        if self
            .runner_registry
            .send_load_if_dispatchable(
                &plan.runner.id,
                plan.runner.generation,
                &plan.resolved_model,
                GatewayMessage::LoadModel {
                    model_id: plan.resolved_model.clone(),
                    request_id: request_id.clone(),
                },
            )
            .await
            .is_err()
        {
            self.router_telemetry
                .clear_runner_state(&plan.runner.id)
                .await;
            return Err(no_enabled_runner_error(plan));
        }

        self.wait_for_model_ready(&plan.runner.id, &plan.resolved_model, &request_id, events)
            .await
    }

    async fn wait_for_model_ready(
        &self,
        runner_id: &str,
        model_id: &str,
        request_id: &str,
        mut events: tokio::sync::broadcast::Receiver<RunnerEvent>,
    ) -> Result<(), SchedulerError> {
        let timeout_duration = Duration::from_secs(self.routing_config.model_prepare_timeout_secs);

        timeout(timeout_duration, async {
            loop {
                if let Some(runner) = self.runner_registry.get(runner_id).await {
                    if !runner.is_dispatchable() {
                        self.runner_registry.enforce_runner_state(runner_id);
                        self.router_telemetry.clear_runner_state(runner_id).await;
                        return Err(RouterError::NoRunners);
                    }
                    if runner.has_model_or_alias(model_id) {
                        self.router_telemetry.clear_runner_state(runner_id).await;
                        self.router_telemetry
                            .emit(
                                "model_load_ready",
                                format!("Model {} is ready on runner {}", model_id, runner_id),
                                None,
                                Some(runner_id.to_string()),
                                Some(model_id.to_string()),
                            )
                            .await;
                        return Ok(());
                    }
                }

                match events.recv().await {
                    Ok(RunnerEvent::StatusChanged {
                        runner_id: changed_runner,
                        ..
                    })
                    | Ok(RunnerEvent::Connected {
                        runner_id: changed_runner,
                        ..
                    }) => {
                        if changed_runner == runner_id {
                            continue;
                        }
                    }
                    Ok(RunnerEvent::CommandCompleted {
                        runner_id: changed_runner,
                        request_id: completed_request_id,
                        success,
                        error,
                    }) => {
                        if changed_runner == runner_id && completed_request_id == request_id {
                            if success {
                                continue;
                            }
                            self.router_telemetry.clear_runner_state(runner_id).await;
                            return Err(RouterError::ConnectionFailed(format!(
                                "Runner {} failed to prepare model {}: {}",
                                runner_id,
                                model_id,
                                error.unwrap_or_else(|| "unknown error".to_string())
                            )));
                        }
                    }
                    Ok(RunnerEvent::StateChanged {
                        runner_id: changed_runner,
                        ..
                    }) => {
                        if changed_runner == runner_id {
                            continue;
                        }
                    }
                    Ok(RunnerEvent::Disconnected {
                        runner_id: changed_runner,
                    }) => {
                        if changed_runner == runner_id {
                            self.router_telemetry.clear_runner_state(runner_id).await;
                            return Err(RouterError::ConnectionFailed(format!(
                                "Runner {} disconnected while preparing model {}",
                                runner_id, model_id
                            )));
                        }
                    }
                    Err(_) => sleep(Duration::from_millis(50)).await,
                }
            }
        })
        .await
        .map_err(|_| {
            let telemetry = self.router_telemetry.clone();
            let runner_id = runner_id.to_string();
            let cleanup_runner_id = runner_id.clone();
            tokio::spawn(async move {
                telemetry.clear_runner_state(&cleanup_runner_id).await;
            });
            RouterError::ConnectionFailed(format!(
                "Timed out waiting for runner {} to prepare model {}",
                runner_id, model_id
            ))
        })??;

        Ok(())
    }
}

#[cfg(test)]
mod decision_race_tests {
    use super::*;
    use crate::audit::AuditLogger;
    use crate::config::{GatewayConfig, ModelsConfig, WolConfig};
    use simple_ai_common::{EngineStatus, ModelInfo, RunnerHealth, RunnerStatus, DECISION_MODEL};
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn status(loaded: bool) -> RunnerStatus {
        RunnerStatus {
            health: RunnerHealth::Healthy,
            capabilities: vec![],
            metrics: None,
            model_aliases: Default::default(),
            engines: vec![EngineStatus {
                engine_type: "decisions".into(),
                resource_group: Some("gpu:0".into()),
                is_healthy: true,
                version: None,
                error: None,
                batch_size: 1,
                prompt_cache: None,
                loaded_models: if loaded {
                    vec![DECISION_MODEL.into()]
                } else {
                    vec![]
                },
                available_models: vec![ModelInfo {
                    revision: None,
                    id: DECISION_MODEL.into(),
                    name: "JEV".into(),
                    size_bytes: None,
                    parameter_count: None,
                    context_length: Some(18432),
                    quantization: None,
                    modified_at: None,
                    reasoning: None,
                }],
            }],
        }
    }

    fn setup() -> (RequestScheduler, Arc<AuditLogger>) {
        setup_with_fast(false)
    }

    fn setup_with_fast(fast: bool) -> (RequestScheduler, Arc<AuditLogger>) {
        let registry = Arc::new(RunnerRegistry::new());
        let audit = Arc::new(AuditLogger::new(":memory:").unwrap());
        let models = ModelsConfig {
            semantic_decisions: vec![DECISION_MODEL.into()],
            fast: if fast {
                vec![DECISION_MODEL.into()]
            } else {
                vec![]
            },
            ..Default::default()
        };
        let routing = RoutingConfig {
            decision_ready_race: true,
            model_prepare_timeout_secs: 2,
            class_preferences: std::collections::HashMap::from([
                ("fast".into(), vec!["gpu-server".into(), "halo".into()]),
                (
                    "semantic_decisions".into(),
                    vec!["gpu-server".into(), "halo".into()],
                ),
            ]),
            speculative_wake_targets: std::collections::HashMap::from([(
                "semantic_decisions".into(),
                vec!["gpu-server".into(), "halo".into()],
            )]),
            ..Default::default()
        };
        let wake = Arc::new(WakeService::new(
            registry.clone(),
            audit.clone(),
            GatewayConfig {
                wake_timeout_secs: 1,
                ..Default::default()
            },
            WolConfig::default(),
            models.clone(),
            routing.clone(),
        ));
        let router = Arc::new(InferenceRouter::new(
            registry.clone(),
            models,
            routing.clone(),
            audit.clone(),
        ));
        (
            RequestScheduler::new(
                router,
                registry,
                wake,
                Arc::new(RouterTelemetry::new()),
                None,
                routing,
            ),
            audit,
        )
    }

    async fn runner(
        s: &RequestScheduler,
        audit: &AuditLogger,
        id: &str,
        machine: &str,
        loaded: bool,
        delay: Duration,
        fail: bool,
    ) -> Arc<AtomicUsize> {
        audit
            .upsert_runner(id, id, None, Some(machine), Some(&[DECISION_MODEL.into()]))
            .unwrap();
        let (tx, mut rx) = tokio::sync::mpsc::channel(16);
        s.runner_registry
            .register(
                id.into(),
                id.into(),
                Some(machine.into()),
                status(loaded),
                None,
                tx,
                None,
            )
            .await;
        let registry = s.runner_registry.clone();
        let id = id.to_string();
        let count = Arc::new(AtomicUsize::new(0));
        let seen = count.clone();
        tokio::spawn(async move {
            while let Some(command) = rx.recv().await {
                if let GatewayMessage::LoadModel { request_id, .. } = command {
                    seen.fetch_add(1, Ordering::SeqCst);
                    sleep(delay).await;
                    if fail {
                        registry.emit_command_response(
                            &id,
                            &simple_ai_common::CommandResponse {
                                request_id,
                                success: false,
                                error: Some("test load failed".into()),
                                status: None,
                            },
                        );
                    } else {
                        registry.update_status(&id, status(true)).await;
                    }
                }
            }
        });
        count
    }

    #[tokio::test]
    async fn embeddings_dispatch_selected_http_target_without_background_preparation() {
        use simple_server::web::{routing::post, Json, Router};
        let (scheduler, audit) = setup();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let app = Router::new().route("/v1/embeddings", post(|Json(body): Json<serde_json::Value>| async move {
            assert_eq!(body["model"], "generic-embedder");
            assert!(body["allow_engine_swap"].is_boolean());
            Json(serde_json::json!({"object":"list", "model":"generic-embedder", "data":[], "usage":{"prompt_tokens":1,"total_tokens":1}}))
        }));
        let server = tokio::spawn(async move {
            simple_server::web::serve(listener, app, simple_server::lifecycle::Shutdown::new())
                .await
                .unwrap();
        });
        let mut receivers = vec![];
        for (id, machine, group, other) in [
            ("gpu", "gpu-server", "gpu", true),
            ("cpu", "halo", "cpu:embed", false),
        ] {
            let (tx, rx) = tokio::sync::mpsc::channel(16);
            receivers.push(rx);
            let mut status = status(false);
            status.engines[0].available_models[0].id = "generic-embedder".into();
            status.engines[0].resource_group = Some(group.into());
            if other {
                let mut peer = status.engines[0].clone();
                peer.engine_type = "tag".into();
                peer.loaded_models = vec!["tag-model".into()];
                peer.available_models.clear();
                status.engines.push(peer);
            }
            scheduler
                .runner_registry
                .register(
                    id.into(),
                    id.into(),
                    Some(machine.into()),
                    status,
                    Some(url.clone()),
                    tx,
                    None,
                )
                .await;
        }
        for (allow_engine_swap, expected) in [(false, "cpu"), (true, "gpu")] {
            let request = serde_json::from_value(serde_json::json!({"model":"generic-embedder", "input":"text", "allow_engine_swap":allow_engine_swap})).unwrap();
            let response = scheduler
                .embeddings(
                    "embed",
                    "generic-embedder",
                    &ModelRequest::parse("generic-embedder"),
                    &request,
                )
                .await
                .unwrap();
            assert_eq!(response.runner_id, expected);
            assert!(!response.wol_sent);
        }
        scheduler.runner_registry.unregister("cpu").await;
        audit
            .upsert_runner(
                "cpu",
                "CPU",
                Some("00:11:22:33:44:55"),
                Some("halo"),
                Some(&["generic-embedder".into()]),
            )
            .unwrap();
        let request =
            serde_json::from_value(serde_json::json!({"model":"generic-embedder", "input":"text"}))
                .unwrap();
        assert!(matches!(
            timeout(
                Duration::from_millis(200),
                scheduler.embeddings(
                    "offline",
                    "generic-embedder",
                    &ModelRequest::parse("generic-embedder"),
                    &request
                )
            )
            .await
            .unwrap(),
            Err(SchedulerError::Router(RouterError::NoNonEvictingRunner(_)))
        ));
        assert!(scheduler.capacity_monitors.lock().await.is_empty());
        for rx in &mut receivers {
            assert!(rx.try_recv().is_err());
        }
        let gpu = scheduler.runner_registry.get("gpu").await.unwrap();
        assert_eq!(gpu.active_requests.load(Ordering::SeqCst), 0);
        assert!(gpu.active_requests_by_model().is_empty());
        server.abort();
    }

    #[tokio::test]
    async fn default_embeddings_without_matching_offline_capacity_return_503() {
        let (mut s, audit) = setup();
        let socket = capacity_wake_setup(&mut s, &audit).await;
        let request = serde_json::from_value(
            serde_json::json!({"model":"unavailable-embedder","input":"query"}),
        )
        .unwrap();
        let result = s
            .embeddings(
                "no-capacity",
                "unavailable-embedder",
                &ModelRequest::Specific("unavailable-embedder".into()),
                &request,
            )
            .await;
        assert!(matches!(
            result,
            Err(SchedulerError::Router(RouterError::NoNonEvictingRunner(_)))
        ));
        let mut packet = [0; 1024];
        assert!(timeout(Duration::from_millis(50), socket.recv(&mut packet))
            .await
            .is_err());
    }

    #[tokio::test]
    async fn default_embeddings_wake_offline_capacity_without_swapping() {
        use simple_server::web::{routing::post, Json, Router};
        for (busy_online, speculative) in
            [(false, false), (true, false), (false, true), (true, true)]
        {
            let (mut s, audit) = setup();
            s.routing_config.speculative_wake_enabled = speculative;
            let socket = capacity_wake_setup(&mut s, &audit).await;
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = format!("http://{}", listener.local_addr().unwrap());
            let app = Router::new().route("/v1/embeddings", post(|Json(body): Json<serde_json::Value>| async move {
                assert_eq!(body["allow_engine_swap"], false);
                Json(serde_json::json!({"object":"list", "model":DECISION_MODEL, "data":[], "usage":{"prompt_tokens":1,"total_tokens":1}}))
            }));
            let server = tokio::spawn(async move {
                simple_server::web::serve(listener, app, simple_server::lifecycle::Shutdown::new())
                    .await
                    .unwrap();
            });
            let busy_loads = if busy_online {
                let loads = runner(
                    &s,
                    &audit,
                    "busy",
                    "gpu-server",
                    false,
                    Duration::ZERO,
                    false,
                )
                .await;
                let mut conflict = status(false);
                let mut peer = conflict.engines[0].clone();
                peer.engine_type = "tag".into();
                peer.loaded_models = vec!["tag-model".into()];
                peer.available_models.clear();
                conflict.engines.push(peer);
                s.runner_registry.update_status("busy", conflict).await;
                Some(loads)
            } else {
                None
            };
            let request =
                serde_json::from_value(serde_json::json!({"model":DECISION_MODEL,"input":"query"}))
                    .unwrap();
            let register = async {
                let mut packet = [0; 1024];
                timeout(Duration::from_secs(1), socket.recv(&mut packet))
                    .await
                    .unwrap()
                    .unwrap();
                // An unrelated reconnect must not end the embedding wake wait.
                let (unrelated_tx, _unrelated_rx) = tokio::sync::mpsc::channel(4);
                let mut unrelated = status(false);
                unrelated.engines[0].available_models.clear();
                s.runner_registry
                    .register(
                        "unrelated".into(),
                        "unrelated".into(),
                        None,
                        unrelated,
                        None,
                        unrelated_tx,
                        None,
                    )
                    .await;
                sleep(Duration::from_millis(50)).await;
                let (tx, mut rx) = tokio::sync::mpsc::channel(4);
                let mut independent = status(false);
                independent.engines[0].resource_group = Some("cpu:embed".into());
                s.runner_registry
                    .register(
                        "offline".into(),
                        "offline".into(),
                        Some("halo".into()),
                        independent,
                        Some(url),
                        tx,
                        None,
                    )
                    .await;
                // HTTP owns cold loading; no detached WebSocket preparation.
                sleep(Duration::from_millis(50)).await;
                assert!(rx.try_recv().is_err());
            };
            let model_request = ModelRequest::Specific(DECISION_MODEL.into());
            let (response, ()) = tokio::join!(
                s.embeddings("wake-embed", DECISION_MODEL, &model_request, &request),
                register
            );
            let response = response.unwrap();
            assert_eq!(response.runner_id, "offline");
            assert!(response.wol_sent);
            audit
                .upsert_runner(
                    "spare-offline",
                    "spare",
                    Some("00:11:22:33:44:77"),
                    Some("halo"),
                    Some(&[DECISION_MODEL.into()]),
                )
                .unwrap();
            let response = s
                .embeddings("online-safe", DECISION_MODEL, &model_request, &request)
                .await
                .unwrap();
            assert_eq!(response.runner_id, "offline");
            assert!(!response.wol_sent);
            let mut packet = [0; 1024];
            assert!(timeout(Duration::from_millis(50), socket.recv(&mut packet))
                .await
                .is_err());
            if let Some(loads) = busy_loads {
                assert_eq!(loads.load(Ordering::SeqCst), 0);
                assert!(s
                    .runner_registry
                    .get("busy")
                    .await
                    .unwrap()
                    .has_model_or_alias("tag-model"));
            }
            server.abort();
        }
    }

    #[tokio::test]
    async fn embedding_wake_waits_for_booting_runner_without_waking_another() {
        use simple_server::web::{routing::post, Json, Router};
        let (mut s, audit) = setup();
        let socket = capacity_wake_setup(&mut s, &audit).await;
        audit
            .upsert_runner(
                "spare",
                "spare",
                Some("00:11:22:33:44:77"),
                Some("halo"),
                Some(&[DECISION_MODEL.into()]),
            )
            .unwrap();
        let _ = audit.record_metric("offline", "boot", 1_000);
        let _ = audit.record_metric("spare", "boot", 5_000);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let app = Router::new().route(
            "/v1/embeddings",
            post(|Json(_): Json<serde_json::Value>| async move {
                Json(serde_json::json!({"object":"list", "model":DECISION_MODEL, "data":[], "usage":{"prompt_tokens":1,"total_tokens":1}}))
            }),
        );
        let server = tokio::spawn(async move {
            simple_server::web::serve(listener, app, simple_server::lifecycle::Shutdown::new())
                .await
                .unwrap();
        });
        let woken = Arc::new(std::sync::Mutex::new(Vec::<[u8; 6]>::new()));
        let collector = {
            let woken = woken.clone();
            tokio::spawn(async move {
                let mut packet = [0; 1024];
                while let Ok(read) = socket.recv(&mut packet).await {
                    if read >= 12 {
                        woken
                            .lock()
                            .unwrap()
                            .push(packet[6..12].try_into().unwrap());
                    }
                }
            })
        };
        let request =
            serde_json::from_value(serde_json::json!({"model":DECISION_MODEL,"input":"query"}))
                .unwrap();
        let model_request = ModelRequest::Specific(DECISION_MODEL.into());
        let boot = async {
            while woken.lock().unwrap().is_empty() {
                sleep(Duration::from_millis(10)).await;
            }
            // Connected, but still starting and not advertising the embedder.
            let (tx, _rx) = tokio::sync::mpsc::channel(4);
            let mut starting = status(false);
            starting.health = RunnerHealth::Starting;
            starting.engines.clear();
            s.runner_registry
                .register(
                    "offline".into(),
                    "offline".into(),
                    Some("halo".into()),
                    starting,
                    Some(url.clone()),
                    tx,
                    None,
                )
                .await;
            sleep(Duration::from_millis(300)).await;
            let mut ready = status(false);
            ready.engines[0].resource_group = Some("cpu:embed".into());
            s.runner_registry.update_status("offline", ready).await;
        };
        let concurrent = async {
            sleep(Duration::from_millis(150)).await;
            s.embeddings("concurrent", DECISION_MODEL, &model_request, &request)
                .await
        };
        let (first, second, ()) = tokio::join!(
            s.embeddings("first", DECISION_MODEL, &model_request, &request),
            concurrent,
            boot
        );
        assert_eq!(first.unwrap().runner_id, "offline");
        assert_eq!(second.unwrap().runner_id, "offline");
        sleep(Duration::from_millis(100)).await;
        assert_eq!(
            *woken.lock().unwrap(),
            vec![[0x00, 0x11, 0x22, 0x33, 0x44, 0x66]]
        );
        assert!(!s.wake_service.wake_pending(&model_request));
        collector.abort();
        server.abort();
    }

    #[tokio::test]
    async fn online_chat_reserves_cold_model_without_detached_load_command() {
        let (scheduler, audit) = setup_with_fast(true);
        let loads = runner(
            &scheduler,
            &audit,
            "rtx",
            "gpu-server",
            false,
            Duration::ZERO,
            false,
        )
        .await;
        let prepared = scheduler
            .prepare_chat_for_request(
                "chat",
                "class:fast",
                &ModelRequest::parse("class:fast"),
                None,
            )
            .await
            .unwrap();
        assert!(!prepared.plan.is_loaded);
        let reserved = scheduler
            .inference_router
            .reserve_plan(prepared.plan)
            .await
            .unwrap();
        assert_eq!(reserved.plan.runner.id, "rtx");
        assert_eq!(loads.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn capacity_wake_coalesces_alias_requests_and_loads_one_extra_runner() {
        let (mut s, audit) = setup();
        let socket = capacity_wake_setup(&mut s, &audit).await;
        runner(&s, &audit, "halo2", "halo", true, Duration::ZERO, false).await;
        let mut alias_status = status(true);
        alias_status
            .model_aliases
            .insert("code:smart".into(), DECISION_MODEL.into());
        s.runner_registry
            .update_status("halo2", alias_status.clone())
            .await;
        s.runner_registry
            .get("halo2")
            .await
            .unwrap()
            .active_requests
            .store(2, Ordering::SeqCst);
        audit
            .upsert_runner(
                "halo1",
                "halo1",
                Some("00:11:22:33:44:55"),
                Some("halo"),
                Some(&["code:smart".into()]),
            )
            .unwrap();
        for _ in 0..4 {
            let prepared = timeout(
                Duration::from_millis(200),
                s.prepare_for_request(
                    "busy",
                    "code:smart",
                    &ModelRequest::parse("code:smart"),
                    None,
                ),
            )
            .await
            .unwrap()
            .unwrap();
            assert_eq!(prepared.plan.runner.id, "halo2");
        }
        let mut packet = [0; 1024];
        timeout(Duration::from_secs(5), socket.recv(&mut packet))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(s.capacity_monitors.lock().await.len(), 1);
        assert!(
            timeout(Duration::from_millis(100), socket.recv(&mut packet))
                .await
                .is_err()
        );
        // Connect unloaded and acknowledge the exact alias requested by the scaler.
        let (tx, mut rx) = tokio::sync::mpsc::channel(4);
        let mut unloaded = alias_status.clone();
        unloaded.engines[0].loaded_models.clear();
        s.runner_registry
            .register(
                "halo1".into(),
                "halo1".into(),
                Some("halo".into()),
                unloaded,
                None,
                tx,
                None,
            )
            .await;
        let command = timeout(Duration::from_secs(1), rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert!(
            matches!(command, GatewayMessage::LoadModel { model_id, .. } if model_id == "code:smart")
        );
        s.runner_registry.update_status("halo1", alias_status).await;
        timeout(Duration::from_secs(1), async {
            while !s.speculative_preparations.lock().await.is_empty() {
                sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();
        s.runner_registry
            .get("halo2")
            .await
            .unwrap()
            .active_requests
            .store(0, Ordering::SeqCst);
        timeout(Duration::from_secs(2), async {
            while !s.capacity_monitors.lock().await.is_empty() {
                sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();
    }

    async fn capacity_wake_setup(
        s: &mut RequestScheduler,
        audit: &Arc<AuditLogger>,
    ) -> tokio::net::UdpSocket {
        let socket = tokio::net::UdpSocket::bind("127.0.0.1:0").await.unwrap();
        s.wake_service = Arc::new(WakeService::new(
            s.runner_registry.clone(),
            audit.clone(),
            GatewayConfig {
                auto_wake_enabled: true,
                wake_timeout_secs: 1,
                ..Default::default()
            },
            WolConfig {
                broadcast_address: "127.0.0.1".into(),
                port: socket.local_addr().unwrap().port(),
                ..Default::default()
            },
            ModelsConfig {
                semantic_decisions: vec![DECISION_MODEL.into()],
                ..Default::default()
            },
            s.routing_config.clone(),
        ));
        audit
            .upsert_runner(
                "offline",
                "offline",
                Some("00:11:22:33:44:66"),
                Some("halo"),
                Some(&[DECISION_MODEL.into()]),
            )
            .unwrap();
        socket
    }

    #[tokio::test]
    async fn capacity_wake_ignores_spare_capacity_and_short_bursts() {
        let (mut s, audit) = setup();
        let socket = capacity_wake_setup(&mut s, &audit).await;
        runner(&s, &audit, "busy", "halo", true, Duration::ZERO, false).await;
        runner(&s, &audit, "spare", "halo", true, Duration::ZERO, false).await;
        let busy = s.runner_registry.get("busy").await.unwrap();
        busy.active_requests.store(2, Ordering::SeqCst);
        s.monitor_capacity("spare", DECISION_MODEL).await;
        let mut packet = [0; 1024];
        assert!(timeout(Duration::from_secs(4), socket.recv(&mut packet))
            .await
            .is_err());
        // A short saturation burst must not cause a delayed wake after it ends.
        let spare = s.runner_registry.get("spare").await.unwrap();
        spare.active_requests.store(1, Ordering::SeqCst);
        sleep(Duration::from_millis(1200)).await;
        busy.active_requests.store(0, Ordering::SeqCst);
        spare.active_requests.store(0, Ordering::SeqCst);
        assert!(timeout(Duration::from_secs(2), socket.recv(&mut packet))
            .await
            .is_err());
        assert!(s.capacity_monitors.lock().await.is_empty());
    }

    #[tokio::test]
    async fn capacity_wake_respects_disabled_auto_wake_and_failure_cooldown() {
        let (mut s, audit) = setup();
        runner(&s, &audit, "busy", "halo", true, Duration::ZERO, false).await;
        let busy = s.runner_registry.get("busy").await.unwrap();
        busy.active_requests.store(2, Ordering::SeqCst);
        s.monitor_capacity("disabled", DECISION_MODEL).await;
        assert!(s.capacity_monitors.lock().await.is_empty());
        let socket = capacity_wake_setup(&mut s, &audit).await;
        s.monitor_capacity("failed", DECISION_MODEL).await;
        let mut packet = [0; 1024];
        timeout(Duration::from_secs(5), socket.recv(&mut packet))
            .await
            .unwrap()
            .unwrap();
        // The target never connects. Sustained load must not send another WOL.
        assert!(timeout(Duration::from_secs(5), socket.recv(&mut packet))
            .await
            .is_err());
        assert!(s.speculative_preparations.lock().await.is_empty());
        busy.active_requests.store(0, Ordering::SeqCst);
    }

    #[tokio::test]
    async fn fast_serves_halo_while_waking_and_preparing_rtx_once() {
        fast_wake_scenario(true).await;
    }

    #[tokio::test]
    async fn fast_cold_start_serves_first_ready_and_prepares_rtx() {
        fast_wake_scenario(false).await;
    }

    async fn fast_wake_scenario(halo_online: bool) {
        let (mut s, audit) = setup_with_fast(true);
        s.routing_config.speculative_wake_enabled = true;
        s.routing_config
            .speculative_wake_targets
            .insert("fast".into(), vec!["gpu-server".into(), "halo".into()]);
        let socket = tokio::net::UdpSocket::bind("127.0.0.1:0").await.unwrap();
        s.wake_service = Arc::new(WakeService::new(
            s.runner_registry.clone(),
            audit.clone(),
            GatewayConfig {
                auto_wake_enabled: true,
                wake_timeout_secs: 2,
                ..Default::default()
            },
            WolConfig {
                broadcast_address: "127.0.0.1".into(),
                port: socket.local_addr().unwrap().port(),
                ..Default::default()
            },
            ModelsConfig {
                fast: vec![DECISION_MODEL.into()],
                ..Default::default()
            },
            s.routing_config.clone(),
        ));
        if halo_online {
            runner(&s, &audit, "halo", "halo", true, Duration::ZERO, false).await;
        } else {
            audit
                .upsert_runner(
                    "halo",
                    "halo",
                    Some("00:11:22:33:44:66"),
                    Some("halo"),
                    Some(&[DECISION_MODEL.into()]),
                )
                .unwrap();
        }
        audit
            .upsert_runner(
                "rtx",
                "rtx",
                Some("00:11:22:33:44:55"),
                Some("gpu-server"),
                Some(&[DECISION_MODEL.into()]),
            )
            .unwrap();
        let request = ModelRequest::Class(super::super::ModelClass::Fast);
        let mut packet = [0; 1024];
        if !halo_online {
            let scheduler = s.clone();
            let pending = tokio::spawn(async move {
                scheduler
                    .prepare_for_request(
                        "cold",
                        "class:fast",
                        &ModelRequest::parse("class:fast"),
                        None,
                    )
                    .await
            });
            for _ in 0..2 {
                timeout(Duration::from_secs(1), socket.recv(&mut packet))
                    .await
                    .unwrap()
                    .unwrap();
            }
            runner(&s, &audit, "halo", "halo", true, Duration::ZERO, false).await;
            let result = timeout(Duration::from_secs(1), pending)
                .await
                .unwrap()
                .unwrap()
                .unwrap();
            assert_eq!(result.plan.runner.id, "halo");
            assert!(result.wol_sent);
        } else {
            s.routing_config.speculative_wake_enabled = false;
            assert_eq!(
                s.prepare_for_request("disabled", "class:fast", &request, None)
                    .await
                    .unwrap()
                    .plan
                    .runner
                    .id,
                "halo"
            );
            assert!(
                timeout(Duration::from_millis(100), socket.recv(&mut packet))
                    .await
                    .is_err()
            );
            s.routing_config.speculative_wake_enabled = true;
        }
        for _ in 0..3 {
            let plan = timeout(
                Duration::from_millis(200),
                s.prepare_for_request("test", "class:fast", &request, None),
            )
            .await
            .unwrap()
            .unwrap();
            assert_eq!(plan.plan.runner.id, "halo");
        }
        if halo_online {
            timeout(Duration::from_secs(1), socket.recv(&mut packet))
                .await
                .unwrap()
                .unwrap();
        }
        assert!(
            timeout(Duration::from_millis(100), socket.recv(&mut packet))
                .await
                .is_err()
        );
        let loads = runner(
            &s,
            &audit,
            "rtx",
            "gpu-server",
            false,
            Duration::from_millis(50),
            false,
        )
        .await;
        timeout(Duration::from_secs(1), async {
            while !s.speculative_preparations.lock().await.is_empty() {
                sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();
        assert_eq!(loads.load(Ordering::SeqCst), 1);
        assert!(s
            .runner_registry
            .get("rtx")
            .await
            .unwrap()
            .has_model_or_alias(DECISION_MODEL));
        assert_eq!(
            s.prepare_for_request("next", "class:fast", &request, None)
                .await
                .unwrap()
                .plan
                .runner
                .id,
            "rtx"
        );
    }

    /// Halo has the fast model loaded and the RTX is connected but cold: the
    /// request is served on halo at once, the RTX loads the model in the
    /// background exactly once, and the next request goes to the RTX.
    #[tokio::test]
    async fn fast_warms_connected_cold_rtx_and_then_prefers_it() {
        let (mut s, audit) = setup_with_fast(true);
        s.routing_config.speculative_wake_enabled = true;
        s.routing_config
            .speculative_wake_targets
            .insert("fast".into(), vec!["gpu-server".into(), "halo".into()]);
        runner(&s, &audit, "halo", "halo", true, Duration::ZERO, false).await;
        let loads = runner(
            &s,
            &audit,
            "rtx",
            "gpu-server",
            false,
            Duration::from_millis(50),
            false,
        )
        .await;
        let request = ModelRequest::parse("class:fast");
        for id in ["first", "second"] {
            let prepared = s
                .prepare_chat_for_request(id, "class:fast", &request, None)
                .await
                .unwrap();
            assert_eq!(
                prepared.plan.runner.id, "halo",
                "{id} is served where the model is ready"
            );
        }
        timeout(Duration::from_secs(1), async {
            while !s.speculative_preparations.lock().await.is_empty() {
                sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();
        assert_eq!(loads.load(Ordering::SeqCst), 1);
        let prepared = s
            .prepare_chat_for_request("warm", "class:fast", &request, None)
            .await
            .unwrap();
        assert_eq!(prepared.plan.runner.id, "rtx");
        assert!(prepared.plan.is_loaded);
    }

    /// Without speculative wake targets for the class, nothing is loaded behind
    /// the request's back.
    #[tokio::test]
    async fn preferred_runner_is_not_warmed_without_opt_in() {
        let (s, audit) = setup_with_fast(true);
        runner(&s, &audit, "halo", "halo", true, Duration::ZERO, false).await;
        let loads = runner(
            &s,
            &audit,
            "rtx",
            "gpu-server",
            false,
            Duration::ZERO,
            false,
        )
        .await;
        let request = ModelRequest::parse("class:fast");
        let prepared = s
            .prepare_chat_for_request("first", "class:fast", &request, None)
            .await
            .unwrap();
        assert_eq!(prepared.plan.runner.id, "halo");
        sleep(Duration::from_millis(100)).await;
        assert_eq!(loads.load(Ordering::SeqCst), 0);
    }

    /// The registered RTX is asleep: its WebSocket never closed but its host
    /// refuses connections. The request is routed again, to halo, and the RTX
    /// registration is dropped so later requests do not try it.
    #[tokio::test]
    async fn unreachable_runner_is_dropped_and_the_chat_is_routed_again() {
        use simple_server::web::{routing::post, Router};
        let (s, _audit) = setup_with_fast(true);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let live = format!("http://{}", listener.local_addr().unwrap());
        let calls = Arc::new(AtomicUsize::new(0));
        let seen = calls.clone();
        let app = Router::new().route(
            "/v1/chat/completions",
            post(move || {
                seen.fetch_add(1, Ordering::SeqCst);
                async { "data: [DONE]\n\n" }
            }),
        );
        let server = tokio::spawn(async move {
            simple_server::web::serve(listener, app, simple_server::lifecycle::Shutdown::new())
                .await
                .unwrap();
        });
        let closed = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let asleep = format!("http://{}", closed.local_addr().unwrap());
        drop(closed);
        let mut receivers = vec![];
        for (id, machine, url) in [("rtx", "gpu-server", asleep), ("halo", "halo", live)] {
            let (tx, rx) = tokio::sync::mpsc::channel(16);
            receivers.push(rx);
            s.runner_registry
                .register(
                    id.into(),
                    id.into(),
                    Some(machine.into()),
                    status(true),
                    Some(url),
                    tx,
                    None,
                )
                .await;
        }
        let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "class:fast",
            "stream": true,
            "messages": [{"role": "user", "content": "hi"}],
        }))
        .unwrap();
        let routed = s
            .chat_completion_stream(
                "asleep",
                "class:fast",
                &ModelRequest::parse("class:fast"),
                None,
                &request,
            )
            .await
            .unwrap();
        assert_eq!(routed.runner_id, "halo");
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert!(s.runner_registry.get("rtx").await.is_none());
        server.abort();
    }

    /// Today's incident: halo was suspended but still registered and the RTX was
    /// off. The first dispatch is refused, halo is dropped, and the retry wakes
    /// the class's machines and is served by the first one ready.
    #[tokio::test]
    async fn unreachable_only_runner_is_woken_and_serves_the_retry() {
        use simple_server::web::{routing::post, Router};
        let (mut s, audit) = setup_with_fast(true);
        s.routing_config.speculative_wake_enabled = true;
        s.routing_config
            .speculative_wake_targets
            .insert("fast".into(), vec!["gpu-server".into(), "halo".into()]);
        let socket = tokio::net::UdpSocket::bind("127.0.0.1:0").await.unwrap();
        s.wake_service = Arc::new(WakeService::new(
            s.runner_registry.clone(),
            audit.clone(),
            GatewayConfig {
                auto_wake_enabled: true,
                wake_timeout_secs: 2,
                ..Default::default()
            },
            WolConfig {
                broadcast_address: "127.0.0.1".into(),
                port: socket.local_addr().unwrap().port(),
                ..Default::default()
            },
            ModelsConfig {
                fast: vec![DECISION_MODEL.into()],
                ..Default::default()
            },
            s.routing_config.clone(),
        ));
        for (id, mac, machine) in [
            ("halo", "00:11:22:33:44:66", "halo"),
            ("rtx", "00:11:22:33:44:55", "gpu-server"),
        ] {
            audit
                .upsert_runner(
                    id,
                    id,
                    Some(mac),
                    Some(machine),
                    Some(&[DECISION_MODEL.into()]),
                )
                .unwrap();
        }
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let live = format!("http://{}", listener.local_addr().unwrap());
        let app = Router::new().route(
            "/v1/chat/completions",
            post(|| async { "data: [DONE]\n\n" }),
        );
        let server = tokio::spawn(async move {
            simple_server::web::serve(listener, app, simple_server::lifecycle::Shutdown::new())
                .await
                .unwrap();
        });
        let closed = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let asleep = format!("http://{}", closed.local_addr().unwrap());
        drop(closed);
        let (tx, _stale) = tokio::sync::mpsc::channel(16);
        s.runner_registry
            .register(
                "halo".into(),
                "halo".into(),
                Some("halo".into()),
                status(true),
                Some(asleep),
                tx,
                None,
            )
            .await;

        let scheduler = s.clone();
        let pending = tokio::spawn(async move {
            let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
                "model": "class:fast",
                "stream": true,
                "messages": [{"role": "user", "content": "hi"}],
            }))
            .unwrap();
            scheduler
                .chat_completion_stream(
                    "asleep",
                    "class:fast",
                    &ModelRequest::parse("class:fast"),
                    None,
                    &request,
                )
                .await
                .map(|routed| (routed.runner_id, routed.wol_sent))
        });
        // Both machines of the class are woken.
        let mut packet = [0; 1024];
        for _ in 0..2 {
            timeout(Duration::from_secs(1), socket.recv(&mut packet))
                .await
                .unwrap()
                .unwrap();
        }
        // Halo resumes first and reconnects with the model loaded.
        let (tx, _awake) = tokio::sync::mpsc::channel(16);
        s.runner_registry
            .register(
                "halo".into(),
                "halo".into(),
                Some("halo".into()),
                status(true),
                Some(live),
                tx,
                None,
            )
            .await;
        let (runner, wol_sent) = timeout(Duration::from_secs(2), pending)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(runner, "halo");
        assert!(wol_sent);
        server.abort();
    }

    /// A refused connection on the retry too is reported, not retried forever.
    #[tokio::test]
    async fn a_second_unreachable_runner_fails_the_request() {
        let (s, _audit) = setup_with_fast(true);
        let mut receivers = vec![];
        for (id, machine) in [("rtx", "gpu-server"), ("halo", "halo")] {
            let closed = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = format!("http://{}", closed.local_addr().unwrap());
            drop(closed);
            let (tx, rx) = tokio::sync::mpsc::channel(16);
            receivers.push(rx);
            s.runner_registry
                .register(
                    id.into(),
                    id.into(),
                    Some(machine.into()),
                    status(true),
                    Some(url),
                    tx,
                    None,
                )
                .await;
        }
        let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "class:fast",
            "messages": [{"role": "user", "content": "hi"}],
        }))
        .unwrap();
        let result = s
            .chat_completion(
                "asleep",
                "class:fast",
                &ModelRequest::parse("class:fast"),
                None,
                &request,
                false,
            )
            .await;
        assert!(matches!(
            result,
            Err(SchedulerError::Router(RouterError::RunnerUnreachable(_)))
        ));
        assert_eq!(s.runner_registry.count().await, 0);
    }

    #[tokio::test]
    async fn disabling_between_planning_and_loading_sends_no_load() {
        let (s, audit) = setup();
        let loads = runner(&s, &audit, "halo1", "halo", false, Duration::ZERO, false).await;
        let plan = s
            .inference_router
            .plan_request(DECISION_MODEL)
            .await
            .unwrap();
        s.runner_registry
            .set_state("halo1", crate::runner_state::RunnerState::Disabled)
            .await;

        let error = s.prepare_runner_model("test", &plan).await.unwrap_err();
        assert!(matches!(
            error,
            SchedulerError::Router(RouterError::NoEnabledRunner(_))
        ));
        sleep(Duration::from_millis(100)).await;
        assert_eq!(loads.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn decision_race_all_disabled_reports_no_enabled_runner() {
        let (s, audit) = setup();
        runner(&s, &audit, "rtx", "gpu-server", true, Duration::ZERO, false).await;
        runner(&s, &audit, "halo1", "halo", true, Duration::ZERO, false).await;
        for id in ["rtx", "halo1"] {
            s.runner_registry
                .set_state(id, crate::runner_state::RunnerState::Disabled)
                .await;
        }
        let selector = "class:semantic_decisions";
        let request = ModelRequest::parse(selector);
        let decision = simple_ai_common::DecisionRequest {
            model: DECISION_MODEL.to_string(),
            state: serde_json::Value::Null,
            questions: vec![],
        };
        let error = s
            .decision("test", selector, &request, &decision)
            .await
            .unwrap_err();
        assert!(matches!(
            error,
            SchedulerError::Router(RouterError::NoEnabledRunner(class))
                if class == "semantic_decisions"
        ));
    }

    #[tokio::test]
    async fn decision_race_first_ready_then_rtx_and_only_one_halo() {
        let (s, audit) = setup();
        let rtx = runner(
            &s,
            &audit,
            "rtx",
            "gpu-server",
            false,
            Duration::from_millis(600),
            false,
        )
        .await;
        let h1 = runner(
            &s,
            &audit,
            "halo1",
            "halo",
            false,
            Duration::from_millis(20),
            false,
        )
        .await;
        let h2 = runner(&s, &audit, "halo2", "halo", false, Duration::ZERO, false).await;
        let selector = "class:semantic_decisions";
        let request = ModelRequest::parse(selector);
        let (a, b) = tokio::join!(
            s.prepare_decision_race("a", selector, &request),
            s.prepare_decision_race("b", selector, &request)
        );
        assert_eq!(a.unwrap().plan.runner.id, "halo1");
        assert_eq!(b.unwrap().plan.runner.id, "halo1");
        assert_eq!(h1.load(Ordering::SeqCst), 1);
        assert_eq!(h2.load(Ordering::SeqCst), 0);
        timeout(Duration::from_secs(2), async {
            while !s
                .runner_registry
                .get("rtx")
                .await
                .unwrap()
                .has_model(DECISION_MODEL)
            {
                sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .unwrap();
        let next = s
            .prepare_decision_race("c", DECISION_MODEL, &ModelRequest::parse(DECISION_MODEL))
            .await
            .unwrap();
        assert_eq!(next.plan.runner.id, "rtx");
        assert_eq!(rtx.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn chat_model_that_also_serves_decisions_is_found_and_woken() {
        // The same model listed as `fast` and as `semantic_decisions`.
        let (s, audit) = setup_with_fast(true);
        runner(&s, &audit, "rtx", "gpu-server", true, Duration::ZERO, false).await;
        for selector in ["class:semantic_decisions", DECISION_MODEL] {
            let request = ModelRequest::parse(selector);
            let targets = s
                .wake_service
                .decision_race_targets(&request)
                .await
                .unwrap();
            assert_eq!(targets.len(), 1, "{selector}");
            let ready = s
                .prepare_decision_race("t", selector, &request)
                .await
                .unwrap();
            assert_eq!(ready.plan.runner.id, "rtx");
        }
        // Without the readiness race the ordinary class selection finds it too.
        let plan = s
            .inference_router
            .plan_request("class:semantic_decisions")
            .await
            .unwrap();
        assert_eq!(plan.resolved_model, DECISION_MODEL);
        // Chat requests for the model keep their chat class.
        assert_eq!(
            ModelRequest::parse(DECISION_MODEL).effective_class(&ModelsConfig {
                fast: vec![DECISION_MODEL.into()],
                semantic_decisions: vec![DECISION_MODEL.into()],
                ..Default::default()
            }),
            Some(super::super::ModelClass::Fast)
        );
    }

    #[tokio::test]
    async fn decision_race_reuses_ready_halo2_and_survives_rtx_failure() {
        let (s, audit) = setup();
        let h1 = runner(&s, &audit, "halo1", "halo", false, Duration::ZERO, false).await;
        runner(&s, &audit, "halo2", "halo", true, Duration::ZERO, false).await;
        runner(&s, &audit, "rtx", "gpu-server", false, Duration::ZERO, true).await;
        let request = ModelRequest::parse("class:semantic_decisions");
        let selected = s
            .prepare_decision_race("test", "class:semantic_decisions", &request)
            .await
            .unwrap();
        assert_eq!(selected.plan.runner.id, "halo2");
        sleep(Duration::from_millis(100)).await;
        assert_eq!(h1.load(Ordering::SeqCst), 0);
        assert!(s
            .inference_router
            .ready_decision_plan("class:semantic_decisions")
            .await
            .is_some());
    }

    #[tokio::test]
    async fn decision_race_reports_all_load_failures() {
        let (s, audit) = setup();
        runner(&s, &audit, "rtx", "gpu-server", false, Duration::ZERO, true).await;
        runner(&s, &audit, "halo1", "halo", false, Duration::ZERO, true).await;
        let request = ModelRequest::parse("class:semantic_decisions");
        let error = s
            .prepare_decision_race("test", "class:semantic_decisions", &request)
            .await
            .unwrap_err();
        assert!(error.to_string().contains("test load failed"));
    }
    #[tokio::test]
    async fn decision_race_offline_targets_are_one_per_type() {
        let (s, audit) = setup();
        for (id, machine) in [("rtx", "gpu-server"), ("halo1", "halo"), ("halo2", "halo")] {
            audit
                .upsert_runner(
                    id,
                    id,
                    Some("00:11:22:33:44:55"),
                    Some(machine),
                    Some(&[DECISION_MODEL.into()]),
                )
                .unwrap();
        }
        let wake = WakeService::new(
            s.runner_registry.clone(),
            audit.clone(),
            GatewayConfig {
                auto_wake_enabled: true,
                ..Default::default()
            },
            WolConfig::default(),
            ModelsConfig {
                semantic_decisions: vec![DECISION_MODEL.into()],
                ..Default::default()
            },
            s.routing_config.clone(),
        );
        let request = ModelRequest::parse("class:semantic_decisions");
        let targets = wake.decision_race_targets(&request).await.unwrap();
        assert_eq!(
            targets.iter().map(|r| r.id.as_str()).collect::<Vec<_>>(),
            vec!["rtx", "halo1"]
        );
        runner(&s, &audit, "halo2", "halo", true, Duration::ZERO, false).await;
        let targets = wake.decision_race_targets(&request).await.unwrap();
        assert_eq!(
            targets.iter().map(|r| r.id.as_str()).collect::<Vec<_>>(),
            vec!["rtx", "halo2"]
        );
    }

    #[tokio::test]
    async fn decision_race_never_dispatches_to_unhealthy_loaded_model() {
        let (s, audit) = setup();
        runner(&s, &audit, "rtx", "gpu-server", true, Duration::ZERO, false).await;
        runner(&s, &audit, "halo1", "halo", true, Duration::ZERO, false).await;
        let mut unhealthy = status(true);
        unhealthy.engines[0].is_healthy = false;
        s.runner_registry.update_status("rtx", unhealthy).await;
        let plan = s
            .inference_router
            .ready_decision_plan("class:semantic_decisions")
            .await
            .unwrap();
        assert_eq!(plan.runner.id, "halo1");
    }
}
