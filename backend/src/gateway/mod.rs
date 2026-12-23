//! Gateway module for managing inference runners.
//!
//! This module provides:
//! - WebSocket server for runner connections
//! - Runner registry for tracking connected runners
//! - Load balancer for routing inference requests
//! - Request proxying to runners
//! - Model classification for routing and permissions
//! - Request batching for improved throughput

pub mod affinity;
pub mod batch_dispatcher;
pub mod batch_queue;
pub mod deferred;
pub mod model_class;
pub mod pressure;
mod registry;
pub mod router;
pub mod scheduler;
pub mod telemetry;
mod ws;

pub use affinity::{
    random_affinity_secret, AffinityBinding, AffinityContext, AffinityKey, AffinityMetrics,
    AffinityMetricsSnapshot, AffinityRemovalReason, AffinityStore, PromptCacheKeyError,
    ValidatedPromptCacheKey,
};
pub use batch_dispatcher::BatchDispatcher;
pub use batch_queue::{BatchQueue, BatchQueueConfig, BatchedResponse, ModelQueueStats};
pub use deferred::{
    DeferredGroupStats, DeferredPermit, DeferredQueue, DeferredQueueConfig, RouterResidency,
};
pub use model_class::{
    can_request_model, classify_model, model_serves_class, ModelClass, ModelRequest,
};
pub use pressure::{PressureLevel, PressureSnapshot, PressureTracker};
pub use registry::{CapacityReservation, ConnectedRunner, RunnerEvent, RunnerRegistry};
pub use router::{
    AffinityDecision, InferenceRouter, ReservedRoute, RoutePlan, RoutedResponse, RoutedStream,
    RouterError,
};
pub use scheduler::{RequestScheduler, ScheduledResponse, SchedulerError};
pub use telemetry::{RouterAffinityState, RouterEventRecord, RouterStateSnapshot, RouterTelemetry};
pub use ws::{ws_handler, RunnerLiveness, WsState};
