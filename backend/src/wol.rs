//! Wake-on-LAN (WOL) implementation and WakeService.
//!
//! Sends magic packets to wake up offline machines.
//! Supports direct UDP broadcast or sending via a bouncer service (for Docker).
//! WakeService provides wake-on-demand functionality for the gateway.

use std::net::UdpSocket;
use std::sync::Arc;
use std::time::Duration;

use futures_util::future::join_all;
use tokio::sync::broadcast;
use tokio::time::timeout;

use crate::audit::{AuditLogger, RunnerRecord};
use crate::config::ModelsConfig;
use crate::config::{GatewayConfig, RoutingConfig, WolConfig};
use crate::gateway::{
    classify_model, model_serves_class, ModelClass, ModelRequest, RunnerEvent, RunnerRegistry,
};
use crate::runner_state::RunnerState;

/// Request-owned activity lease. Cancellation drops it and stops renewal.
pub struct RunnerActivity(tokio::task::JoinHandle<()>);
impl RunnerActivity {
    fn start(period: Duration, renew: impl Fn() + Send + 'static) -> Self {
        Self(tokio::spawn(async move {
            let mut ticks = tokio::time::interval(period);
            loop {
                ticks.tick().await;
                renew();
            }
        }))
    }
}
impl Drop for RunnerActivity {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// Errors that can occur during WOL operations.
#[derive(Debug, thiserror::Error)]
pub enum WolError {
    #[error("Invalid MAC address format: {0}")]
    InvalidMacAddress(String),
    #[error("Network error: {0}")]
    NetworkError(String),
    #[error("Bouncer error: {0}")]
    BouncerError(String),
}

/// Parse a MAC address string (AA:BB:CC:DD:EE:FF) into bytes.
fn parse_mac_address(mac: &str) -> Result<[u8; 6], WolError> {
    let parts: Vec<&str> = mac.split(':').collect();
    if parts.len() != 6 {
        return Err(WolError::InvalidMacAddress(format!(
            "Expected 6 octets separated by ':', got {}",
            parts.len()
        )));
    }

    let mut bytes = [0u8; 6];
    for (i, part) in parts.iter().enumerate() {
        bytes[i] = u8::from_str_radix(part, 16)
            .map_err(|_| WolError::InvalidMacAddress(format!("Invalid hex octet: {}", part)))?;
    }

    Ok(bytes)
}

/// Build a Wake-on-LAN magic packet.
///
/// The magic packet consists of:
/// - 6 bytes of 0xFF
/// - 16 repetitions of the target MAC address (96 bytes)
///
/// Total: 102 bytes
fn build_magic_packet(mac_bytes: &[u8; 6]) -> [u8; 102] {
    let mut packet = [0u8; 102];

    // First 6 bytes are 0xFF
    for byte in packet.iter_mut().take(6) {
        *byte = 0xFF;
    }

    // Repeat MAC address 16 times
    for i in 0..16 {
        let offset = 6 + (i * 6);
        packet[offset..offset + 6].copy_from_slice(mac_bytes);
    }

    packet
}

/// Send a Wake-on-LAN magic packet to wake a machine.
///
/// # Arguments
/// * `mac_address` - Target MAC address in format AA:BB:CC:DD:EE:FF
/// * `broadcast_addr` - Broadcast address to send to (e.g., "255.255.255.255")
/// * `port` - UDP port (typically 9 or 7)
///
/// # Example
/// ```ignore
/// send_wol("AA:BB:CC:DD:EE:FF", "255.255.255.255", 9)?;
/// ```
pub fn send_wol(mac_address: &str, broadcast_addr: &str, port: u16) -> Result<(), WolError> {
    let mac_bytes = parse_mac_address(mac_address)?;
    let packet = build_magic_packet(&mac_bytes);

    let socket = UdpSocket::bind("0.0.0.0:0")
        .map_err(|e| WolError::NetworkError(format!("Failed to bind socket: {}", e)))?;

    socket
        .set_broadcast(true)
        .map_err(|e| WolError::NetworkError(format!("Failed to enable broadcast: {}", e)))?;

    let dest = format!("{}:{}", broadcast_addr, port);
    socket
        .send_to(&packet, &dest)
        .map_err(|e| WolError::NetworkError(format!("Failed to send packet: {}", e)))?;

    tracing::info!(
        "Sent WOL magic packet for MAC {} to {}:{}",
        mac_address,
        broadcast_addr,
        port
    );

    Ok(())
}

/// Send WOL via bouncer service (TCP).
///
/// Sends `MAC BROADCAST_ADDR` (space-separated) to the bouncer so it can
/// use the correct subnet-directed broadcast address.
///
/// # Arguments
/// * `bouncer_addr` - Address of the bouncer service (e.g., "localhost:9999")
/// * `mac_address` - Target MAC address in format AA:BB:CC:DD:EE:FF
/// * `broadcast_addr` - Broadcast address (e.g., "192.168.1.255")
pub async fn send_wol_via_bouncer(
    bouncer_addr: &str,
    mac_address: &str,
    broadcast_addr: &str,
) -> Result<(), WolError> {
    use tokio::io::AsyncWriteExt;
    use tokio::net::TcpStream;

    // Strip protocol prefix if present
    let addr = bouncer_addr
        .trim_start_matches("tcp://")
        .trim_start_matches("http://");

    let mut stream = TcpStream::connect(addr).await.map_err(|e| {
        WolError::BouncerError(format!("Failed to connect to bouncer at {}: {}", addr, e))
    })?;

    stream
        .write_all(format!("{} {}\n", mac_address, broadcast_addr).as_bytes())
        .await
        .map_err(|e| WolError::BouncerError(format!("Failed to send MAC to bouncer: {}", e)))?;

    tracing::info!(
        "Sent WOL via bouncer for MAC {} (broadcast: {})",
        mac_address,
        broadcast_addr
    );

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_mac_address_valid() {
        let mac = parse_mac_address("AA:BB:CC:DD:EE:FF").unwrap();
        assert_eq!(mac, [0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF]);
    }

    #[test]
    fn test_parse_mac_address_lowercase() {
        let mac = parse_mac_address("aa:bb:cc:dd:ee:ff").unwrap();
        assert_eq!(mac, [0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF]);
    }

    #[test]
    fn test_parse_mac_address_mixed_case() {
        let mac = parse_mac_address("Aa:Bb:Cc:Dd:Ee:Ff").unwrap();
        assert_eq!(mac, [0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF]);
    }

    #[test]
    fn test_parse_mac_address_zeros() {
        let mac = parse_mac_address("00:00:00:00:00:00").unwrap();
        assert_eq!(mac, [0x00, 0x00, 0x00, 0x00, 0x00, 0x00]);
    }

    #[test]
    fn test_parse_mac_address_invalid_too_short() {
        let result = parse_mac_address("AA:BB:CC:DD:EE");
        assert!(matches!(result, Err(WolError::InvalidMacAddress(_))));
    }

    #[test]
    fn test_parse_mac_address_invalid_too_long() {
        let result = parse_mac_address("AA:BB:CC:DD:EE:FF:00");
        assert!(matches!(result, Err(WolError::InvalidMacAddress(_))));
    }

    #[test]
    fn test_parse_mac_address_invalid_hex() {
        let result = parse_mac_address("GG:BB:CC:DD:EE:FF");
        assert!(matches!(result, Err(WolError::InvalidMacAddress(_))));
    }

    #[test]
    fn test_parse_mac_address_wrong_delimiter() {
        let result = parse_mac_address("AA-BB-CC-DD-EE-FF");
        assert!(matches!(result, Err(WolError::InvalidMacAddress(_))));
    }

    #[test]
    fn test_build_magic_packet() {
        let mac = [0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF];
        let packet = build_magic_packet(&mac);

        // Check length
        assert_eq!(packet.len(), 102);

        // Check first 6 bytes are 0xFF
        assert_eq!(&packet[0..6], &[0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF]);

        // Check MAC is repeated 16 times
        for i in 0..16 {
            let offset = 6 + (i * 6);
            assert_eq!(&packet[offset..offset + 6], &mac);
        }
    }

    #[test]
    fn test_wol_error_display() {
        let err = WolError::InvalidMacAddress("test".to_string());
        assert!(err.to_string().contains("Invalid MAC address"));

        let err = WolError::NetworkError("test".to_string());
        assert!(err.to_string().contains("Network error"));
    }
}

// ============================================================================
// WakeService - Wake-on-demand functionality
// ============================================================================

/// Errors that can occur during wake operations.
#[derive(Debug, thiserror::Error)]
pub enum WakeError {
    #[error("No wakeable runners configured")]
    NoWakeableRunners,
    #[error("Failed to wake runners: {0}")]
    WakeFailed(String),
    #[error("Timeout waiting for runner to connect after {0}s")]
    Timeout(u64),
    #[error("Database error: {0}")]
    DatabaseError(String),
    #[error("Idle manager error: {0}")]
    IdleManagerError(String),
}

/// Result of a successful wake operation.
#[derive(Debug)]
pub struct WakeResult {
    /// ID of the runner that connected.
    pub runner_id: String,
    /// How long we waited for the runner to connect.
    pub wait_duration: Duration,
    /// Number of runners we attempted to wake.
    pub runners_woken: usize,
}

/// Service for waking offline runners on demand.
pub struct WakeService {
    registry: Arc<RunnerRegistry>,
    audit_logger: Arc<AuditLogger>,
    gateway_config: GatewayConfig,
    wol_config: WolConfig,
    models_config: ModelsConfig,
    routing_config: RoutingConfig,
    http_client: reqwest::Client,
    pending_wakes: Arc<std::sync::Mutex<std::collections::HashSet<ModelRequest>>>,
    wake_successes: std::sync::atomic::AtomicU64,
}

/// Held by the request that owns the wake for a model request, from the
/// moment it picks a runner until a safe plan exists or it gives up. Other
/// requests for the same model wait for it instead of waking more machines.
pub(crate) struct WakeClaim {
    pending: Arc<std::sync::Mutex<std::collections::HashSet<ModelRequest>>>,
    request: ModelRequest,
}

impl Drop for WakeClaim {
    fn drop(&mut self) {
        self.pending
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&self.request);
    }
}

impl WakeService {
    /// Create a new WakeService.
    pub fn new(
        registry: Arc<RunnerRegistry>,
        audit_logger: Arc<AuditLogger>,
        gateway_config: GatewayConfig,
        wol_config: WolConfig,
        models_config: ModelsConfig,
        routing_config: RoutingConfig,
    ) -> Self {
        Self {
            registry,
            audit_logger,
            gateway_config,
            wol_config,
            models_config,
            routing_config,
            http_client: reqwest::Client::new(),
            pending_wakes: Default::default(),
            wake_successes: Default::default(),
        }
    }

    /// Number of claimed wakes that brought a runner up. A request waiting on
    /// another request's wake uses it to tell success from failure once the
    /// claim is released.
    pub(crate) fn wake_successes(&self) -> u64 {
        self.wake_successes
            .load(std::sync::atomic::Ordering::SeqCst)
    }

    pub(crate) fn record_wake_success(&self) {
        self.wake_successes
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }

    /// Claim the wake for `request`; `None` means another request already owns it.
    pub(crate) fn claim_wake(&self, request: &ModelRequest) -> Option<WakeClaim> {
        let inserted = self
            .pending_wakes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(request.clone());
        inserted.then(|| WakeClaim {
            pending: self.pending_wakes.clone(),
            request: request.clone(),
        })
    }

    /// Whether a request currently owns the wake for `request`.
    pub(crate) fn wake_pending(&self, request: &ModelRequest) -> bool {
        self.pending_wakes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains(request)
    }

    /// Check if speculative wake is enabled.
    pub fn is_speculative_wake_enabled(&self) -> bool {
        self.routing_config.speculative_wake_enabled
    }

    /// Check if auto-wake is enabled.
    pub fn is_enabled(&self) -> bool {
        self.gateway_config.auto_wake_enabled
    }

    /// Find runners that are offline but have MAC addresses (wakeable).
    ///
    /// Returns runners from the database that:
    /// 1. Have a MAC address configured
    /// 2. Are NOT currently connected (not in live registry)
    /// 3. Have models matching the requested model/class (if specified)
    pub async fn find_wakeable_runners(
        &self,
        model_request: Option<&ModelRequest>,
    ) -> Result<Vec<RunnerRecord>, WakeError> {
        // Get all runners from the database
        let all_runners = self
            .audit_logger
            .get_all_runners()
            .map_err(|e| WakeError::DatabaseError(e.to_string()))?;

        // Get currently connected runner IDs
        let connected = self.registry.all().await;
        let connected_ids: std::collections::HashSet<_> =
            connected.iter().map(|r| r.id.as_str()).collect();
        let states = self.registry.states().await;

        // Filter to runners that are enabled, offline and have MAC addresses.
        // Disabled runners must never be woken.
        let mut wakeable: Vec<RunnerRecord> = all_runners
            .into_iter()
            .filter(|r| {
                r.mac_address.is_some()
                    && !connected_ids.contains(r.id.as_str())
                    && states.get(&r.id).copied().unwrap_or_default() == RunnerState::Enabled
            })
            .collect();

        // Further filter by model request if specified
        if let Some(request) = model_request {
            wakeable.retain(|r| self.runner_matches_request(r, request));
        }

        // Sort by last_seen_at descending (most recently seen first)
        wakeable.sort_by(|a, b| b.last_seen_at.cmp(&a.last_seen_at));

        Ok(wakeable)
    }

    /// Check if a runner has models matching the request.
    fn runner_matches_request(&self, runner: &RunnerRecord, request: &ModelRequest) -> bool {
        match request {
            ModelRequest::Specific(model_id) => {
                // Check if runner has this specific model
                runner.available_models.iter().any(|m| m == model_id)
            }
            ModelRequest::Class(class) => {
                if self
                    .routing_config
                    .wake_preferred_classes
                    .iter()
                    .any(|configured| configured.eq_ignore_ascii_case(class.as_str()))
                {
                    let preferred = match class {
                        ModelClass::Big => self.models_config.big.first(),
                        ModelClass::Fast => self.models_config.fast.first(),
                        ModelClass::EmbedSmall => self.models_config.embed_small.first(),
                        ModelClass::EmbedLarge => self.models_config.embed_large.first(),
                        ModelClass::AudioEmbeddings => self.models_config.audio_embeddings.first(),
                        ModelClass::Tts => self.models_config.tts.first(),
                        ModelClass::Vision => self.models_config.vision.first(),
                        ModelClass::SemanticDecisions => {
                            self.models_config.semantic_decisions.first()
                        }
                        ModelClass::InformationExtraction => {
                            self.models_config.information_extraction.first()
                        }
                        ModelClass::Translate => self.models_config.translate.first(),
                        ModelClass::Summarize => self.models_config.summarize.first(),
                        ModelClass::Tag => self.models_config.tag.first(),
                        ModelClass::Tagger => self.models_config.tagger.first(),
                        ModelClass::TextClassification => {
                            self.models_config.text_classification.first()
                        }
                    };
                    return preferred.is_some_and(|model| {
                        runner
                            .available_models
                            .iter()
                            .any(|available| available == model)
                    });
                }
                // Check if runner has any model of this class
                runner
                    .available_models
                    .iter()
                    .any(|m| model_serves_class(m, *class, &self.models_config))
            }
        }
    }

    /// Find the best runner to wake for a model request.
    ///
    /// Returns the runner with the fastest historical boot time that:
    /// 1. Is offline
    /// 2. Has a MAC address
    /// 3. Has models matching the request
    ///
    /// Falls back to most recently seen if no boot metrics are available.
    pub async fn find_best_runner_to_wake(
        &self,
        model_request: &ModelRequest,
    ) -> Result<Option<RunnerRecord>, WakeError> {
        Ok(self
            .wakeable_by_boot_time(model_request)
            .await?
            .into_iter()
            .next())
    }

    /// Wakeable runners for a request, fastest historical boot first.
    async fn wakeable_by_boot_time(
        &self,
        model_request: &ModelRequest,
    ) -> Result<Vec<RunnerRecord>, WakeError> {
        let mut wakeable = self.find_wakeable_runners(Some(model_request)).await?;
        if wakeable.is_empty() {
            return Ok(wakeable);
        }
        let all_metrics = self.audit_logger.get_all_metrics().unwrap_or_default();
        let boot_ms = |id: &str| {
            all_metrics
                .iter()
                .find(|m| m.runner_id == id && m.model_class == "boot")
                .and_then(|m| m.avg_ms())
                .map(|ms| ms as u64)
                .unwrap_or(u64::MAX)
        };
        wakeable.sort_by_key(|r| boot_ms(&r.id));
        if let Some(best) = wakeable.first() {
            tracing::debug!(
                "Best runner to wake: {} (avg boot time: {:?}ms)",
                best.id,
                boot_ms(&best.id)
            );
        }
        Ok(wakeable)
    }

    /// Find runners to wake speculatively for a model class.
    ///
    /// Returns runners matching the speculative_wake_targets config for the class.
    fn find_speculative_wake_targets(
        &self,
        class: ModelClass,
        wakeable: &[RunnerRecord],
    ) -> Vec<RunnerRecord> {
        let class_name = class.as_str();
        let targets = match self.routing_config.speculative_wake_targets.get(class_name) {
            Some(t) => t,
            None => return Vec::new(),
        };

        // Find wakeable runners that match any target machine type
        let mut result = Vec::new();
        for target_machine in targets {
            for runner in wakeable {
                if runner.machine_type.as_deref() == Some(target_machine)
                    && !result.iter().any(|r: &RunnerRecord| r.id == runner.id)
                {
                    result.push(runner.clone());
                }
            }
        }

        result
    }

    /// Plan which offline runners would be woken for a request.
    pub async fn planned_wake_targets(
        &self,
        model_request: &ModelRequest,
    ) -> Result<Vec<RunnerRecord>, WakeError> {
        let class = match model_request {
            ModelRequest::Class(c) => Some(*c),
            ModelRequest::Specific(model_id) => classify_model(model_id, &self.models_config),
        };

        let wakeable = self.find_wakeable_runners(Some(model_request)).await?;
        if wakeable.is_empty() {
            return Ok(Vec::new());
        }

        if self.routing_config.speculative_wake_enabled {
            if let Some(class) = class {
                let targets = self.find_speculative_wake_targets(class, &wakeable);
                if !targets.is_empty() {
                    return Ok(targets);
                }
            }
        }

        Ok(self
            .find_best_runner_to_wake(model_request)
            .await?
            .into_iter()
            .collect())
    }

    pub(crate) fn wake_timeout(&self) -> Duration {
        Duration::from_secs(self.gateway_config.wake_timeout_secs)
    }

    /// Model that serves a decision request: the named one, or the first
    /// configured for the class.
    pub(crate) fn decision_model<'a>(&'a self, request: &'a ModelRequest) -> Option<&'a str> {
        match request {
            ModelRequest::Specific(id) => Some(id),
            ModelRequest::Class(_) => self
                .models_config
                .semantic_decisions
                .first()
                .map(String::as_str),
        }
    }

    /// One runner per configured machine type, including connected runners.
    /// Reuse a loaded/connected Halo before considering another powered-off one.
    pub(crate) async fn decision_race_targets(
        &self,
        request: &ModelRequest,
    ) -> Result<Vec<RunnerRecord>, WakeError> {
        let Some(model) = self.decision_model(request) else {
            return Ok(Vec::new());
        };
        let live = self.registry.all().await;
        let states = self.registry.states().await;
        let mut records = self
            .audit_logger
            .get_all_runners()
            .map_err(|e| WakeError::DatabaseError(e.to_string()))?;
        records.retain(|r| {
            self.runner_matches_request(r, request)
                && states.get(&r.id).copied().unwrap_or_default() == RunnerState::Enabled
                && (live.iter().any(|l| l.id == r.id)
                    || (self.is_enabled() && r.mac_address.is_some()))
        });
        records.sort_by_key(|record| {
            let rank = match live.iter().find(|l| l.id == record.id) {
                Some(r) if r.has_model_or_alias(model) => 0,
                Some(r) if !r.has_resource_conflict_for_model(model) => 1,
                Some(_) => 2,
                None => 3,
            };
            (
                rank,
                live.iter()
                    .find(|r| r.id == record.id)
                    .map(|r| r.active_requests.load(std::sync::atomic::Ordering::SeqCst))
                    .unwrap_or(0),
                record.id.clone(),
            )
        });
        let types = self
            .routing_config
            .speculative_wake_targets
            .get("semantic_decisions")
            .or_else(|| {
                self.routing_config
                    .class_preferences
                    .get("semantic_decisions")
            });
        let Some(types) = types else {
            return Ok(Vec::new());
        };
        let mut selected = Vec::new();
        for machine in types {
            if let Some(record) = records
                .iter()
                .find(|r| r.machine_type.as_ref() == Some(machine))
            {
                if !selected.iter().any(|r: &RunnerRecord| r.id == record.id) {
                    selected.push(record.clone());
                }
            }
        }
        Ok(selected)
    }

    /// Reject a wake attempt for a runner that is not enabled right now.
    async fn ensure_enabled(&self, runner_id: &str) -> Result<(), WakeError> {
        let state = self.registry.state_of(runner_id).await;
        if state != RunnerState::Enabled {
            return Err(WakeError::WakeFailed(format!(
                "Runner {runner_id} is {state}"
            )));
        }
        Ok(())
    }

    /// Wake a single runner by MAC address.
    ///
    /// Tries idle-manager first (if configured), falls back to direct WOL.
    pub(crate) async fn wake_runner(&self, runner: &RunnerRecord) -> Result<(), WakeError> {
        let mac = runner
            .mac_address
            .as_ref()
            .ok_or_else(|| WakeError::WakeFailed("No MAC address".to_string()))?;
        self.ensure_enabled(&runner.id).await?;

        // Try idle-manager first if configured
        if let Some(ref idle_manager_url) = self.gateway_config.idle_manager_url {
            match self
                .wake_via_idle_manager(idle_manager_url, &runner.id)
                .await
            {
                Ok(()) => {
                    tracing::info!("Woke runner {} via idle-manager", runner.id);
                    return Ok(());
                }
                Err(e) => {
                    // The state may have changed while the request was in
                    // flight. Never fall back to another wake path for a
                    // runner that is no longer enabled.
                    self.ensure_enabled(&runner.id).await?;
                    tracing::warn!(
                        "Failed to wake {} via idle-manager ({}), falling back to direct WOL",
                        runner.id,
                        e
                    );
                }
            }
        }

        // Re-check immediately before the direct send; another task may have
        // changed the state while this one was waiting.
        self.ensure_enabled(&runner.id).await?;

        // Fall back to direct WOL
        if let Some(ref bouncer_url) = self.wol_config.bouncer_url {
            send_wol_via_bouncer(bouncer_url, mac, &self.wol_config.broadcast_address)
                .await
                .map_err(|e| WakeError::WakeFailed(e.to_string()))?;
        } else {
            send_wol(
                mac,
                &self.wol_config.broadcast_address,
                self.wol_config.port,
            )
            .map_err(|e| WakeError::WakeFailed(e.to_string()))?;
        }

        tracing::info!("Sent WOL packet to runner {} (MAC: {})", runner.id, mac);
        Ok(())
    }

    /// Keep loading/queued/in-flight work visible to the power manager.
    pub fn keep_runner_awake(self: &Arc<Self>, runner_id: String) -> RunnerActivity {
        let service = self.clone();
        RunnerActivity::start(Duration::from_secs(30), move || {
            service.keepalive_runner(runner_id.clone());
        })
    }

    /// Send a keepalive signal to idle-manager for a runner.
    ///
    /// Fire-and-forget: logs a warning on failure but never blocks the caller.
    pub fn keepalive_runner(&self, runner_id: String) {
        let idle_manager_url = match self.gateway_config.idle_manager_url {
            Some(ref url) => url.clone(),
            None => return,
        };

        let client = self.http_client.clone();
        let registry = self.registry.clone();
        tokio::spawn(async move {
            // Disabled and draining runners do not keep a host awake, but an
            // already admitted request still needs the host to stay up until
            // it finishes.
            let active = registry
                .get(&runner_id)
                .await
                .map(|runner| {
                    runner
                        .active_requests
                        .load(std::sync::atomic::Ordering::SeqCst)
                })
                .unwrap_or(0);
            if registry.state_of(&runner_id).await != RunnerState::Enabled && active == 0 {
                return;
            }
            let url = format!(
                "{}/nodes/{}/keepalive",
                idle_manager_url.trim_end_matches('/'),
                runner_id
            );
            match client
                .post(&url)
                .timeout(Duration::from_secs(5))
                .send()
                .await
            {
                Ok(resp) if resp.status().is_success() => {
                    tracing::debug!("Sent keepalive for runner {}", runner_id);
                }
                // idle-manager answers 400 while the node is asleep or still
                // booting: there is no idle timer to reset yet.
                Ok(resp) if resp.status() == reqwest::StatusCode::BAD_REQUEST => {
                    tracing::debug!(
                        "Keepalive for runner {} skipped: node is not awake",
                        runner_id
                    );
                }
                Ok(resp) => {
                    tracing::warn!(
                        "Keepalive for runner {} failed: HTTP {}",
                        runner_id,
                        resp.status()
                    );
                }
                Err(e) => {
                    tracing::warn!("Keepalive for runner {} failed: {}", runner_id, e);
                }
            }
        });
    }

    /// Wake runner via idle-manager service.
    async fn wake_via_idle_manager(
        &self,
        idle_manager_url: &str,
        runner_id: &str,
    ) -> Result<(), WakeError> {
        let url = format!(
            "{}/nodes/{}/wake",
            idle_manager_url.trim_end_matches('/'),
            runner_id
        );

        let response = self
            .http_client
            .post(&url)
            .timeout(Duration::from_secs(10))
            .send()
            .await
            .map_err(|e| WakeError::IdleManagerError(e.to_string()))?;

        if !response.status().is_success() {
            let status = response.status();
            let body = response.text().await.unwrap_or_default();
            return Err(WakeError::IdleManagerError(format!(
                "HTTP {}: {}",
                status, body
            )));
        }

        Ok(())
    }

    async fn wait_for_ready_connection(&self, rx: &mut broadcast::Receiver<RunnerEvent>) -> String {
        let mut starting = std::collections::HashSet::<String>::new();
        loop {
            for runner_id in &starting {
                if let Some(runner) = self.registry.get(runner_id).await {
                    if runner.status.health != simple_ai_common::RunnerHealth::Starting {
                        return runner_id.clone();
                    }
                }
            }
            match rx.recv().await {
                Ok(RunnerEvent::Connected { runner_id, .. }) => {
                    starting.insert(runner_id);
                }
                Ok(_) | Err(broadcast::error::RecvError::Lagged(_)) => {}
                Err(broadcast::error::RecvError::Closed) => return String::new(),
            }
        }
    }

    /// Wake a runner that can handle the model request and wait for it to connect.
    ///
    /// This is the main entry point for wake-on-demand.
    ///
    /// # Algorithm:
    /// 1. Find the best wakeable runner for the model request
    /// 2. Subscribe to registry connection events BEFORE waking
    /// 3. Wake the runner
    /// 4. Wait for it to connect or timeout
    pub async fn wake_and_wait(
        &self,
        model_request: &ModelRequest,
    ) -> Result<WakeResult, WakeError> {
        let start = std::time::Instant::now();

        // 1. Candidates for this request, best first
        let candidates = self.wakeable_by_boot_time(model_request).await?;
        if candidates.is_empty() {
            return Err(WakeError::NoWakeableRunners);
        }

        // 2. Subscribe BEFORE waking to avoid race conditions
        let mut rx = self.registry.subscribe_events();

        // 3. Wake the best candidate; only a failed wake moves on to the next
        let mut woken = None;
        let mut last_error = None;
        for runner in candidates {
            tracing::info!(
                "Found wakeable runner {} for {:?} (models: {:?})",
                runner.id,
                model_request,
                runner.available_models
            );
            match self.wake_runner(&runner).await {
                Ok(()) => {
                    woken = Some(runner);
                    break;
                }
                Err(error) => {
                    tracing::warn!("Wake of runner {} failed: {}", runner.id, error);
                    last_error = Some(error);
                }
            }
        }
        let runner = match woken {
            Some(runner) => runner,
            None => return Err(last_error.unwrap_or(WakeError::NoWakeableRunners)),
        };

        tracing::info!(
            "Sent wake signal to runner {}, waiting for connection...",
            runner.id
        );

        // A prompt starting registration must not end preparation before
        // the runner has advertised its engines through a status update.
        let timeout_duration = Duration::from_secs(self.gateway_config.wake_timeout_secs);
        let runner_id = timeout(timeout_duration, self.wait_for_ready_connection(&mut rx))
            .await
            .map_err(|_| WakeError::Timeout(self.gateway_config.wake_timeout_secs))?;

        if runner_id.is_empty() {
            return Err(WakeError::Timeout(self.gateway_config.wake_timeout_secs));
        }

        let wait_duration = start.elapsed();
        tracing::info!(
            "Runner {} connected after {:.1}s",
            runner_id,
            wait_duration.as_secs_f64()
        );

        // Record boot time metric (ignore errors)
        let _ =
            self.audit_logger
                .record_metric(&runner_id, "boot", wait_duration.as_millis() as u64);

        Ok(WakeResult {
            runner_id,
            wait_duration,
            runners_woken: 1,
        })
    }

    /// Speculatively wake multiple runners and wait for the first to connect.
    ///
    /// This is an optimized wake strategy that:
    /// 1. Wakes ALL runners matching the speculative_wake_targets config
    /// 2. Waits for the FIRST runner to connect
    /// 3. Records boot time metrics
    ///
    /// Falls back to single wake_and_wait if speculative wake is disabled or
    /// no targets are configured.
    pub async fn speculative_wake_and_wait(
        &self,
        model_request: &ModelRequest,
    ) -> Result<WakeResult, WakeError> {
        // Get the model class for speculative wake targets lookup
        let class = match model_request {
            ModelRequest::Class(c) => Some(*c),
            ModelRequest::Specific(model_id) => classify_model(model_id, &self.models_config),
        };

        // If speculative wake is disabled or no class, use regular wake
        if !self.routing_config.speculative_wake_enabled {
            tracing::debug!("Speculative wake disabled, using regular wake_and_wait");
            return self.wake_and_wait(model_request).await;
        }

        let class = match class {
            Some(c) => c,
            None => {
                tracing::debug!("No model class for speculative wake, using regular wake_and_wait");
                return self.wake_and_wait(model_request).await;
            }
        };

        // Find all wakeable runners
        let wakeable = self.find_wakeable_runners(Some(model_request)).await?;
        if wakeable.is_empty() {
            return Err(WakeError::NoWakeableRunners);
        }

        // Find speculative wake targets
        let targets = self.find_speculative_wake_targets(class, &wakeable);
        if targets.is_empty() {
            tracing::debug!(
                "No speculative wake targets for class:{}, using regular wake_and_wait",
                class
            );
            return self.wake_and_wait(model_request).await;
        }

        let start = std::time::Instant::now();
        let target_count = targets.len();

        tracing::info!(
            "Speculative wake: waking {} runners for class:{} (targets: {:?})",
            target_count,
            class,
            targets.iter().map(|r| r.id.as_str()).collect::<Vec<_>>()
        );

        // Subscribe to events BEFORE waking
        let mut rx = self.registry.subscribe_events();

        // Wake ALL targets in parallel
        let wake_futures: Vec<_> = targets
            .iter()
            .map(|runner| self.wake_runner(runner))
            .collect();

        let wake_results = join_all(wake_futures).await;

        // Count successful wakes
        let wakes_sent: usize = wake_results.iter().filter(|r| r.is_ok()).count();
        if wakes_sent == 0 {
            return Err(WakeError::WakeFailed(
                "All wake attempts failed".to_string(),
            ));
        }

        tracing::info!(
            "Speculative wake: sent {} wake signals, waiting for first connection...",
            wakes_sent
        );

        // A prompt starting registration must not end preparation before
        // the runner has advertised its engines through a status update.
        let timeout_duration = Duration::from_secs(self.gateway_config.wake_timeout_secs);
        let runner_id = timeout(timeout_duration, self.wait_for_ready_connection(&mut rx))
            .await
            .map_err(|_| WakeError::Timeout(self.gateway_config.wake_timeout_secs))?;

        if runner_id.is_empty() {
            return Err(WakeError::Timeout(self.gateway_config.wake_timeout_secs));
        }

        let wait_duration = start.elapsed();
        tracing::info!(
            "Speculative wake: runner {} connected after {:.1}s (woke {} runners)",
            runner_id,
            wait_duration.as_secs_f64(),
            wakes_sent
        );

        // Record boot time metric for the runner that connected
        let _ =
            self.audit_logger
                .record_metric(&runner_id, "boot", wait_duration.as_millis() as u64);

        Ok(WakeResult {
            runner_id,
            wait_duration,
            runners_woken: wakes_sent,
        })
    }
}

#[cfg(test)]
mod wake_service_tests {
    use super::*;

    #[test]
    fn test_wake_error_display() {
        let err = WakeError::NoWakeableRunners;
        assert!(err.to_string().contains("No wakeable runners"));

        let err = WakeError::Timeout(90);
        assert!(err.to_string().contains("90s"));

        let err = WakeError::WakeFailed("test".to_string());
        assert!(err.to_string().contains("test"));
    }

    #[test]
    fn test_wake_result_struct() {
        let result = WakeResult {
            runner_id: "runner-1".to_string(),
            wait_duration: Duration::from_secs(5),
            runners_woken: 2,
        };
        assert_eq!(result.runner_id, "runner-1");
        assert_eq!(result.runners_woken, 2);
    }

    #[tokio::test]
    async fn disabling_while_idle_manager_wake_is_pending_skips_wol_fallback() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::sync::oneshot;

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let (request_seen_tx, request_seen_rx) = oneshot::channel();
        let (release_tx, release_rx) = oneshot::channel();
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut request = [0; 1024];
            let read = socket.read(&mut request).await.unwrap();
            assert!(read > 0);
            let _ = request_seen_tx.send(());
            let _ = release_rx.await;
            let _ = socket
                .write_all(
                    b"HTTP/1.1 500 Internal Server Error\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                )
                .await;
        });

        let dir = tempfile::tempdir().unwrap();
        let audit = Arc::new(
            AuditLogger::new(dir.path().join("wake-state.sqlite").to_str().unwrap()).unwrap(),
        );
        audit
            .upsert_runner(
                "halo",
                "Halo",
                Some("AA:BB:CC:DD:EE:FF"),
                Some("halo"),
                Some(&["model-x".to_string()]),
            )
            .unwrap();
        let registry = Arc::new(RunnerRegistry::new());
        let socket = tokio::net::UdpSocket::bind("127.0.0.1:0").await.unwrap();
        let service = Arc::new(WakeService::new(
            registry.clone(),
            audit.clone(),
            GatewayConfig {
                auto_wake_enabled: true,
                idle_manager_url: Some(format!("http://{address}")),
                ..Default::default()
            },
            WolConfig {
                broadcast_address: "127.0.0.1".into(),
                port: socket.local_addr().unwrap().port(),
                ..Default::default()
            },
            ModelsConfig::default(),
            RoutingConfig::default(),
        ));
        let record = audit.get_runner("halo").unwrap().unwrap();
        let waking = {
            let service = service.clone();
            tokio::spawn(async move { service.wake_runner(&record).await })
        };

        request_seen_rx.await.unwrap();
        registry.set_state("halo", RunnerState::Disabled).await;
        release_tx.send(()).unwrap();

        let result = timeout(Duration::from_secs(2), waking)
            .await
            .unwrap()
            .unwrap();
        assert!(result.is_err());

        let mut packet = [0; 1024];
        assert!(
            timeout(Duration::from_millis(250), socket.recv(&mut packet))
                .await
                .is_err(),
            "a disabled runner must not receive a WOL fallback packet"
        );
        server.await.unwrap();
    }

    #[tokio::test]
    async fn failed_wake_falls_back_to_next_runner_and_claims_are_exclusive() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let seen = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let server = {
            let seen = seen.clone();
            tokio::spawn(async move {
                loop {
                    let (mut socket, _) = listener.accept().await.unwrap();
                    let mut request = [0; 1024];
                    let read = socket.read(&mut request).await.unwrap();
                    let head = String::from_utf8_lossy(&request[..read]).to_string();
                    let path = head
                        .split_whitespace()
                        .nth(1)
                        .unwrap_or_default()
                        .to_string();
                    let reply: &[u8] = if path.contains("/nodes/a/") {
                        b"HTTP/1.1 500 Internal Server Error\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                    } else {
                        b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                    };
                    seen.lock().unwrap().push(path);
                    let _ = socket.write_all(reply).await;
                }
            })
        };
        let dir = tempfile::tempdir().unwrap();
        let audit = Arc::new(
            AuditLogger::new(dir.path().join("wake-state.sqlite").to_str().unwrap()).unwrap(),
        );
        for (id, mac) in [("a", "AA:BB:CC:DD:EE:01"), ("b", "AA:BB:CC:DD:EE:02")] {
            audit
                .upsert_runner(
                    id,
                    id,
                    Some(mac),
                    Some("halo"),
                    Some(&["model-x".to_string()]),
                )
                .unwrap();
        }
        let _ = audit.record_metric("a", "boot", 1_000);
        let _ = audit.record_metric("b", "boot", 5_000);
        let service = WakeService::new(
            Arc::new(RunnerRegistry::new()),
            audit,
            GatewayConfig {
                auto_wake_enabled: true,
                idle_manager_url: Some(format!("http://{address}")),
                wake_timeout_secs: 1,
                ..Default::default()
            },
            WolConfig {
                // Direct WOL fallback fails, so a failed idle-manager wake is a failed wake.
                bouncer_url: Some("http://127.0.0.1:1".into()),
                ..Default::default()
            },
            ModelsConfig::default(),
            RoutingConfig::default(),
        );
        let request = ModelRequest::Specific("model-x".into());
        let result = service.wake_and_wait(&request).await;
        assert!(matches!(result, Err(WakeError::Timeout(1))), "{result:?}");
        assert_eq!(
            *seen.lock().unwrap(),
            vec!["/nodes/a/wake".to_string(), "/nodes/b/wake".to_string()]
        );

        let claim = service.claim_wake(&request).unwrap();
        assert!(service.wake_pending(&request));
        assert!(service.claim_wake(&request).is_none());
        drop(claim);
        assert!(!service.wake_pending(&request));
        assert!(service.claim_wake(&request).is_some());
        server.abort();
    }

    #[tokio::test]
    async fn only_enabled_runners_are_wakeable() {
        let dir = tempfile::tempdir().unwrap();
        let audit = Arc::new(
            AuditLogger::new(dir.path().join("wake-state.sqlite").to_str().unwrap()).unwrap(),
        );
        audit
            .upsert_runner(
                "halo",
                "Halo",
                Some("AA:BB:CC:DD:EE:FF"),
                Some("halo"),
                Some(&["model-x".to_string()]),
            )
            .unwrap();
        let registry = Arc::new(RunnerRegistry::new());
        let service = WakeService::new(
            registry.clone(),
            audit.clone(),
            GatewayConfig::default(),
            WolConfig::default(),
            ModelsConfig::default(),
            RoutingConfig::default(),
        );
        let request = ModelRequest::Specific("model-x".to_string());

        assert_eq!(
            service
                .find_wakeable_runners(Some(&request))
                .await
                .unwrap()
                .len(),
            1
        );
        for state in [RunnerState::Draining, RunnerState::Disabled] {
            audit.set_runner_state("halo", state).unwrap();
            registry.set_state("halo", state).await;
            assert!(service
                .find_wakeable_runners(Some(&request))
                .await
                .unwrap()
                .is_empty());
            assert!(service
                .planned_wake_targets(&request)
                .await
                .unwrap()
                .is_empty());
        }

        audit
            .set_runner_state("halo", RunnerState::Enabled)
            .unwrap();
        registry.set_state("halo", RunnerState::Enabled).await;
        assert_eq!(
            service
                .find_wakeable_runners(Some(&request))
                .await
                .unwrap()
                .len(),
            1
        );
    }
}

#[cfg(test)]
mod activity_tests {
    use super::*;
    #[tokio::test]
    async fn activity_renews_until_request_is_dropped() {
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let activity = RunnerActivity::start(Duration::from_millis(10), move || {
            let _ = tx.send(());
        });
        timeout(Duration::from_secs(1), rx.recv())
            .await
            .unwrap()
            .unwrap();
        timeout(Duration::from_secs(1), rx.recv())
            .await
            .unwrap()
            .unwrap();
        drop(activity);
        while rx.try_recv().is_ok() {}
        // Aborting the request must drop the renewal sender, not leave an
        // orphan task keeping a machine awake forever.
        assert_eq!(
            timeout(Duration::from_secs(1), rx.recv()).await.unwrap(),
            None
        );
    }
}
