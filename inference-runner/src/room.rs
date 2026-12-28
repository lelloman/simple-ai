//! Room for models on a machine shared with other work.
//!
//! Dinonoma places CI jobs on some of the runner's machines. The runner tells it how much
//! memory its models hold there, all of it at once and again every few seconds, and before
//! a load it adds the new model and waits until that much is free. Models never depend on
//! Dinonoma being up: if it does not answer, or CI does not go in time, the model loads
//! anyway.

use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Mutex,
    },
    time::Duration,
};

use serde::{Deserialize, Serialize};
use tokio::time::Instant;

/// How often what is held is repeated, and how long Dinonoma believes it.
pub const REPEAT: Duration = Duration::from_secs(15);
const TTL_SECS: u32 = 60;
/// An engine that cannot say what it has loaded is believed to have it this long.
const UNSURE: Duration = Duration::from_secs(300);
/// Between two questions whether the room is free yet.
const ASK_AGAIN: Duration = Duration::from_secs(1);
/// Failed calls in a row before a load goes ahead without Dinonoma.
const TRIES: u32 = 3;

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RoomConfig {
    /// Dinonoma's address.
    pub url: String,
    /// This machine, as Dinonoma names it.
    pub machine: String,
    /// A model loads anyway after waiting this long.
    #[serde(default = "two_minutes")]
    pub wait_secs: u64,
    /// Memory each model takes, by its local name. One not listed gets the whole machine.
    #[serde(default)]
    pub model_mib: HashMap<String, u64>,
    /// Memory a peer takes while it has a resource group reserved (`[reservations]`).
    #[serde(default)]
    pub reserved_mib: HashMap<String, u64>,
}

impl RoomConfig {
    /// The config loader lowercases map keys; model names keep their casing.
    pub fn size(&self, model: &str) -> Option<u64> {
        self.model_mib
            .iter()
            .find(|(name, _)| name.eq_ignore_ascii_case(model))
            .map(|(_, mib)| *mib)
    }
}

fn two_minutes() -> u64 {
    120
}

/// What Dinonoma is told. No size: the whole machine.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Room {
    pub model: String,
    pub memory_mib: Option<u64>,
}

impl Room {
    fn covers(&self, other: &Room) -> bool {
        match (self.memory_mib, other.memory_mib) {
            (None, _) => true,
            (Some(have), Some(want)) => have >= want,
            (Some(_), None) => false,
        }
    }
}

#[derive(Default)]
struct State {
    /// Found loaded at the last look. The key names memory that models take turns in.
    loaded: HashMap<String, Room>,
    /// When an engine last confirmed that.
    seen: HashMap<String, Instant>,
    /// Loads under way.
    loading: HashMap<u64, (String, Room)>,
    /// Room a load has waited for, whether or not it got it: no need to ask again.
    settled: HashMap<String, Room>,
}

/// Adds a room under a key that may have one: the larger counts.
pub fn add(all: &mut HashMap<String, Room>, key: String, room: Room) {
    match all.get_mut(&key) {
        Some(known) if known.covers(&room) => {}
        Some(known) => *known = room,
        None => {
            all.insert(key, room);
        }
    }
}

impl State {
    /// The largest of the models that share a key.
    fn all(&self) -> HashMap<String, Room> {
        let mut all = self.loaded.clone();
        for (key, room) in self.loading.values() {
            add(&mut all, key.clone(), room.clone());
        }
        all
    }
}

pub struct Rooms {
    config: RoomConfig,
    http: reqwest::Client,
    next: AtomicU64,
    state: Mutex<State>,
}

/// A load under way. Its room is declared until this is dropped; by then the model is
/// loaded and found by the next look, or it failed.
pub struct Loading {
    rooms: Arc<Rooms>,
    id: u64,
}

impl Drop for Loading {
    fn drop(&mut self) {
        self.rooms.state.lock().unwrap().loading.remove(&self.id);
    }
}

impl Rooms {
    pub fn new(config: RoomConfig) -> Result<Arc<Self>, reqwest::Error> {
        Ok(Arc::new(Self {
            http: reqwest::Client::builder()
                .timeout(Duration::from_secs(5))
                .build()?,
            config,
            next: AtomicU64::new(0),
            state: Mutex::default(),
        }))
    }

    pub fn of_model(&self, model: &str) -> Room {
        Room {
            model: model.to_owned(),
            memory_mib: self.config.size(model),
        }
    }

    /// A peer's, for as long as it has the group reserved.
    pub fn of_holder(&self, group: &str, holder: &str) -> Room {
        Room {
            model: holder.to_owned(),
            memory_mib: self.config.reserved_mib.get(group).copied(),
        }
    }

    /// Before a load: returns once there is room, or no point in waiting. Keep what it
    /// gives until the load is over.
    pub async fn wait(self: &Arc<Self>, key: String, room: Room) -> Loading {
        let id = self.next.fetch_add(1, Ordering::Relaxed);
        let settled = {
            let mut state = self.state.lock().unwrap();
            state.loading.insert(id, (key.clone(), room.clone()));
            state.settled.get(&key).is_some_and(|s| s.covers(&room))
        };
        let loading = Loading {
            rooms: self.clone(),
            id,
        };
        if settled {
            return loading;
        }
        if room.memory_mib.is_none() {
            tracing::warn!(model = %room.model, "No size in [dinonoma]; asking for the whole machine");
        }
        let started = Instant::now();
        let mut failed = 0;
        loop {
            match self.declare().await {
                Ok(true) => {
                    tracing::info!(model = %room.model, memory_mib = ?room.memory_mib,
                        waited_ms = started.elapsed().as_millis() as u64, "Room for the model");
                    break;
                }
                Ok(false) => failed = 0,
                Err(error) => {
                    failed += 1;
                    if failed == TRIES {
                        tracing::warn!(model = %room.model, %error,
                            "Dinonoma does not answer; loading without asking for room");
                        break;
                    }
                }
            }
            if started.elapsed() >= Duration::from_secs(self.config.wait_secs) {
                tracing::warn!(model = %room.model, "No room in time; loading anyway");
                break;
            }
            tokio::time::sleep(ASK_AGAIN).await;
        }
        self.state.lock().unwrap().settled.insert(key, room);
        loading
    }

    /// Takes note of what is loaded now, and tells Dinonoma.
    pub async fn found(&self, loaded: HashMap<String, Room>) {
        {
            let mut state = self.state.lock().unwrap();
            state.loaded = loaded;
            let all = state.all();
            state.seen.retain(|key, _| all.contains_key(key));
            // Room given back must be asked for again.
            state.settled.retain(|key, _| all.contains_key(key));
            for (key, settled) in &mut state.settled {
                if !all[key].covers(settled) {
                    *settled = all[key].clone();
                }
            }
        }
        if let Err(error) = self.declare().await {
            tracing::debug!(%error, "Dinonoma does not answer");
        }
    }

    /// An engine says that this is loaded.
    pub fn saw(&self, key: &str) {
        let mut state = self.state.lock().unwrap();
        state.seen.insert(key.to_owned(), Instant::now());
    }

    /// Whether an engine said so a short while ago. One that crashed or was stopped by
    /// someone else also looks as if it could not answer.
    pub fn seen_lately(&self, key: &str) -> bool {
        let state = self.state.lock().unwrap();
        state.seen.get(key).is_some_and(|at| at.elapsed() < UNSURE)
    }

    /// What was found last, by key: for when an engine cannot say.
    pub fn last(&self) -> HashMap<String, Room> {
        self.state.lock().unwrap().loaded.clone()
    }

    async fn declare(&self) -> Result<bool, reqwest::Error> {
        #[derive(Deserialize)]
        struct Answer {
            ready: bool,
        }
        let mut rooms: Vec<Room> = self.state.lock().unwrap().all().into_values().collect();
        rooms.sort_by(|a, b| a.model.cmp(&b.model));
        let answer: Answer = self
            .http
            .put(format!(
                "{}/api/share/{}/rooms",
                self.config.url.trim_end_matches('/'),
                self.config.machine
            ))
            .header("X-Dinonoma", "simple-ai")
            .json(&serde_json::json!({ "rooms": rooms, "ttl_secs": TTL_SECS }))
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;
        Ok(answer.ready)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use simple_server::lifecycle::{Lifecycle, ShutdownOptions};
    use simple_server::web::{extract::State as Shared, routing::put, Json, Router};

    /// Dinonoma as the runner sees it: what it was told, and what it answers.
    #[derive(Default)]
    pub(crate) struct Fake {
        pub told: Mutex<Vec<serde_json::Value>>,
        pub ready: std::sync::atomic::AtomicBool,
    }

    pub(crate) async fn fake() -> (Arc<Fake>, String) {
        let fake = Arc::new(Fake::default());
        let app = Router::new()
            .route(
                "/api/share/halo/rooms",
                put(
                    |Shared(fake): Shared<Arc<Fake>>, Json(body): Json<serde_json::Value>| async move {
                        fake.told.lock().unwrap().push(body["rooms"].clone());
                        Json(serde_json::json!({ "ready": fake.ready.load(Ordering::SeqCst) }))
                    },
                ),
            )
            .with_state(fake.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move {
            // Kept here: dropped, it would end the server.
            let lifecycle = Lifecycle::new(ShutdownOptions {
                grace_period: Duration::from_secs(1),
            });
            simple_server::web::serve(listener, app, lifecycle.shutdown()).await
        });
        (fake, url)
    }

    pub(crate) fn rooms(url: &str, wait_secs: u64) -> Arc<Rooms> {
        Rooms::new(RoomConfig {
            url: url.into(),
            machine: "halo".into(),
            wait_secs,
            model_mib: [("small".to_owned(), 10), ("big".to_owned(), 50)].into(),
            reserved_mib: [("gpu".to_owned(), 90)].into(),
        })
        .unwrap()
    }

    #[tokio::test]
    async fn a_load_waits_for_room_and_asks_once() {
        let (fake, url) = fake().await;
        let rooms = rooms(&url, 60);
        let waiting = {
            let rooms = rooms.clone();
            tokio::spawn(async move { rooms.wait("gpu".into(), rooms.of_model("big")).await })
        };
        tokio::time::sleep(Duration::from_millis(300)).await;
        assert!(!waiting.is_finished());
        fake.ready.store(true, Ordering::SeqCst);
        let loading = waiting.await.unwrap();
        let told = std::mem::take(&mut *fake.told.lock().unwrap());
        assert_eq!(
            told[0],
            serde_json::json!([{ "model": "big", "memory_mib": 50 }])
        );
        // Room it has already: no question.
        drop(rooms.wait("gpu".into(), rooms.of_model("small")).await);
        assert!(fake.told.lock().unwrap().is_empty());
        // Still loading, so still declared though no engine reports it.
        rooms.found(HashMap::new()).await;
        assert_eq!(fake.told.lock().unwrap().pop().unwrap()[0]["model"], "big");
        drop(loading);
        rooms.found(HashMap::new()).await;
        assert_eq!(
            fake.told.lock().unwrap().pop().unwrap(),
            serde_json::json!([])
        );
        // Gone since: asked again.
        fake.told.lock().unwrap().clear();
        drop(rooms.wait("gpu".into(), rooms.of_model("big")).await);
        assert_eq!(fake.told.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn models_that_take_turns_count_once() {
        let (fake, url) = fake().await;
        fake.ready.store(true, Ordering::SeqCst);
        let rooms = rooms(&url, 60);
        rooms
            .found([("gpu".to_owned(), rooms.of_model("small"))].into())
            .await;
        let _big = rooms.wait("gpu".into(), rooms.of_model("big")).await;
        let _other = rooms.wait("cpu".into(), rooms.of_model("unknown")).await;
        assert_eq!(
            *fake.told.lock().unwrap().last().unwrap(),
            serde_json::json!([
                { "model": "big", "memory_mib": 50 },
                { "model": "unknown", "memory_mib": null },
            ])
        );
    }

    #[tokio::test]
    async fn a_model_loads_without_dinonoma() {
        // Nothing listens there.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        drop(listener);
        let gone = rooms(&url, 60);
        let _loading = tokio::time::timeout(
            Duration::from_secs(20),
            gone.wait("gpu".into(), gone.of_model("big")),
        )
        .await
        .unwrap();
        // It answers, but CI never goes.
        let (_fake, url) = fake().await;
        let full = rooms(&url, 1);
        let _loading = tokio::time::timeout(
            Duration::from_secs(20),
            full.wait("gpu".into(), full.of_model("big")),
        )
        .await
        .unwrap();
    }
}
