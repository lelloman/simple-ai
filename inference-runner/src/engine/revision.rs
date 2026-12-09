//! Weight identity is computed in the background after a load starts, never
//! during inference or status polling. A model is served while its identity is
//! still being computed; until then its revision is unknown (absent), which
//! clients must already accept. Digests are cached in memory for the runner's
//! lifetime, keyed by canonical path and file identity (size, mtime, ctime,
//! inode), so reloading unchanged weights does not re-read them.
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::{Arc, Mutex, OnceLock},
};

#[derive(Default)]
struct Entry {
    /// Bumped on every load or clear, so a stale background hash never lands.
    generation: u64,
    revision: Option<String>,
}

#[derive(Default)]
pub struct Revisions(Arc<Mutex<HashMap<String, Entry>>>);
impl Revisions {
    pub fn get(&self, id: &str) -> Option<String> {
        self.0
            .lock()
            .unwrap()
            .get(id)
            .and_then(|entry| entry.revision.clone())
    }
    pub fn attempted(&self, id: &str) -> bool {
        self.0.lock().unwrap().contains_key(id)
    }
    pub fn clear(&self, id: &str) {
        self.0.lock().unwrap().remove(id);
    }
    pub async fn load_hf(&self, id: &str) {
        let root = std::env::var_os("HF_HUB_CACHE")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HF_HOME").map(|p| PathBuf::from(p).join("hub")))
            .unwrap_or_else(|| {
                PathBuf::from(std::env::var_os("HOME").unwrap_or_default())
                    .join(".cache/huggingface/hub")
            });
        let repo = root.join(format!("models--{}", id.replace('/', "--")));
        if Path::new(id).exists() {
            self.load(id, Path::new(id)).await;
        } else if let Ok(commit) = std::fs::read_to_string(repo.join("refs/main")) {
            self.load(id, &repo.join("snapshots").join(commit.trim()))
                .await;
        } else {
            tracing::warn!(
                model = id,
                "No offline HF snapshot found for revision reporting"
            );
        }
    }
    /// Starts identifying the weights and returns without waiting for it.
    pub async fn load(&self, id: &str, path: &Path) {
        drop(self.start(id, path));
    }
    /// Clears any stale identity, then identifies `path` on a blocking thread.
    /// The returned handle completes once the identity is recorded (or failed).
    fn start(&self, id: &str, path: &Path) -> tokio::task::JoinHandle<()> {
        let generation = {
            let mut map = self.0.lock().unwrap();
            let entry = map.entry(id.into()).or_default();
            entry.generation += 1;
            entry.revision = None;
            entry.generation
        };
        let map = self.0.clone();
        let (id, path) = (id.to_owned(), path.to_owned());
        tokio::spawn(async move {
            let started = std::time::Instant::now();
            match tokio::task::spawn_blocking(move || identity(&path)).await {
                Ok(Ok(revision)) => {
                    let mut map = map.lock().unwrap();
                    match map.get_mut(&id) {
                        Some(entry) if entry.generation == generation => {
                            tracing::info!(
                                model = %id,
                                elapsed_ms = started.elapsed().as_millis() as u64,
                                "Model weight identity ready"
                            );
                            entry.revision = Some(revision);
                        }
                        _ => tracing::debug!(model = %id, "Discarding superseded weight identity"),
                    }
                }
                result => {
                    tracing::warn!(model = %id, error = ?result, "Unable to identify model weights")
                }
            }
        })
    }
}
/// Digests of files hashed by this process: canonical path -> (fingerprint, digest).
fn digest_cache() -> &'static Mutex<HashMap<PathBuf, (String, String)>> {
    static CACHE: OnceLock<Mutex<HashMap<PathBuf, (String, String)>>> = OnceLock::new();
    CACHE.get_or_init(Default::default)
}
/// SHA-256 of `path`, reused from memory while the file identity is unchanged.
/// Returns whether the digest was freshly computed.
fn cached_hash_file(path: &Path) -> std::io::Result<(String, bool)> {
    let key = path.canonicalize()?;
    let stamp = fingerprint(&key)?;
    if let Some((cached_stamp, digest)) = digest_cache().lock().unwrap().get(&key) {
        if *cached_stamp == stamp {
            return Ok((digest.clone(), false));
        }
    }
    let digest = hash_file(&key)?;
    digest_cache()
        .lock()
        .unwrap()
        .insert(key, (stamp, digest.clone()));
    Ok((digest, true))
}
fn hash_file(path: &Path) -> std::io::Result<String> {
    let stamp = fingerprint(path)?;
    let mut file = std::fs::File::open(path)?;
    let mut hash = Sha256::new();
    let mut buf = vec![0; 1024 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hash.update(&buf[..n]);
    }
    if fingerprint(path)? != stamp {
        return Err(std::io::Error::other("weights changed while hashing"));
    }
    Ok(format!("{:x}", hash.finalize()))
}
fn fingerprint(path: &Path) -> std::io::Result<String> {
    let m = std::fs::metadata(path)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        Ok(format!(
            "{}:{}:{}:{}:{}:{}",
            m.len(),
            m.mtime(),
            m.mtime_nsec(),
            m.ctime(),
            m.ctime_nsec(),
            m.ino()
        ))
    }
    #[cfg(not(unix))]
    {
        Ok(format!("{}:{:?}", m.len(), m.modified()?))
    }
}
fn identity(path: &Path) -> std::io::Result<String> {
    let path = path.canonicalize()?;
    if path.is_file() {
        let stamp = fingerprint(&path)?;
        let cache = PathBuf::from(format!("{}.simple-ai-sha256", path.display()));
        let (digest, fresh) = cached_hash_file(&path)?;
        if fingerprint(&path)? != stamp {
            return Err(std::io::Error::other("weights changed while hashing"));
        }
        if !fresh {
            return Ok(digest);
        }
        // Atomic sidecar replacement. A read-only model directory does not prevent serving.
        let written = (|| -> std::io::Result<()> {
            let mut file = tempfile::NamedTempFile::new_in(path.parent().unwrap())?;
            writeln!(file, "{digest}")?;
            file.persist(&cache).map_err(|e| e.error)?;
            Ok(())
        })();
        if let Err(error) = written {
            tracing::warn!(path = %path.display(), %error, "Unable to cache weight SHA-256 beside file");
        }
        return Ok(digest);
    }
    if path
        .parent()
        .and_then(Path::file_name)
        .is_some_and(|p| p == "snapshots")
    {
        if let Some(commit) = path
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| s.len() == 40 && s.bytes().all(|b| b.is_ascii_hexdigit()))
        {
            return Ok(commit.into());
        }
    }
    fn files(
        root: &Path,
        out: &mut Vec<PathBuf>,
        seen: &mut std::collections::HashSet<PathBuf>,
    ) -> std::io::Result<()> {
        if !seen.insert(root.canonicalize()?) {
            return Err(std::io::Error::other(
                "checkpoint directory cycle or duplicate directory symlink",
            ));
        }
        for entry in std::fs::read_dir(root)? {
            let p = entry?.path();
            if p.file_name()
                .is_some_and(|s| s.to_string_lossy().ends_with(".simple-ai-sha256"))
            {
                continue;
            }
            let metadata = std::fs::metadata(&p)?;
            if metadata.is_dir() {
                files(&p, out, seen)?;
            } else if metadata.is_file() {
                out.push(p);
            } else {
                return Err(std::io::Error::other("unsupported checkpoint entry"));
            }
        }
        Ok(())
    }
    let mut paths = Vec::new();
    files(&path, &mut paths, &mut Default::default())?;
    paths.sort();
    if paths.is_empty() {
        return Err(std::io::Error::other("empty checkpoint directory"));
    }
    let mut hash = Sha256::new();
    for file in paths {
        let name = file
            .strip_prefix(&path)
            .unwrap()
            .as_os_str()
            .as_encoded_bytes();
        hash.update((name.len() as u64).to_le_bytes());
        hash.update(name);
        hash.update(cached_hash_file(&file)?.0.as_bytes());
    }
    Ok(format!("{:x}", hash.finalize()))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn hashes_weights_and_replaces_sidecar_each_load() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.gguf");
        std::fs::write(&path, b"abc").unwrap();
        let first = identity(&path).unwrap();
        assert_eq!(
            first,
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(identity(&path).unwrap(), first);
        // An in-place rewrite of real weights spans timestamp ticks; model that here.
        std::fs::write(&path, b"xyz").unwrap();
        std::fs::File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1))
            .unwrap();
        let second = identity(&path).unwrap();
        assert_ne!(second, first);
        assert_eq!(
            std::fs::read_to_string(format!("{}.simple-ai-sha256", path.display()))
                .unwrap()
                .trim(),
            second
        );
    }
    #[test]
    fn directory_identity_tracks_content_and_names() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a"), b"weights").unwrap();
        let a = identity(dir.path()).unwrap();
        assert_eq!(identity(dir.path()).unwrap(), a);
        std::fs::rename(dir.path().join("a"), dir.path().join("b")).unwrap();
        assert_ne!(identity(dir.path()).unwrap(), a);
    }
    #[tokio::test]
    async fn failed_reload_clears_identity_and_can_retry() {
        let revisions = Revisions::default();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("weights.gguf");
        std::fs::write(&path, b"weights").unwrap();
        revisions.start("model", &path).await.unwrap();
        assert!(revisions.get("model").is_some());
        std::fs::remove_file(&path).unwrap();
        revisions.start("model", &path).await.unwrap();
        assert_eq!(revisions.get("model"), None);
        assert!(revisions.attempted("model"));
        std::fs::write(&path, b"replacement").unwrap();
        revisions.start("model", &path).await.unwrap();
        assert!(revisions.get("model").is_some());
    }
    #[tokio::test]
    async fn load_returns_before_identity_and_clears_stale_revision() {
        let revisions = Revisions::default();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("weights.gguf");
        std::fs::write(&path, b"weights").unwrap();
        revisions.start("model", &path).await.unwrap();
        let first = revisions.get("model").unwrap();
        // A new load hides the previous identity until the new one is known.
        let pending = revisions.start("model", &path);
        assert_eq!(revisions.get("model"), None);
        pending.await.unwrap();
        assert_eq!(revisions.get("model"), Some(first));
    }
    #[tokio::test]
    async fn superseded_identity_is_discarded() {
        let revisions = Revisions::default();
        let dir = tempfile::tempdir().unwrap();
        let (a, b) = (dir.path().join("a.gguf"), dir.path().join("b.gguf"));
        std::fs::write(&a, b"a").unwrap();
        std::fs::write(&b, b"b").unwrap();
        let old = revisions.start("model", &a);
        let new = revisions.start("model", &b);
        old.await.unwrap();
        new.await.unwrap();
        assert_eq!(revisions.get("model"), Some(identity(&b).unwrap()));
    }
    #[test]
    fn unchanged_file_is_not_rehashed_but_replacement_is() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.gguf");
        std::fs::write(&path, b"abc").unwrap();
        assert!(cached_hash_file(&path).unwrap().1);
        assert_eq!(
            cached_hash_file(&path).unwrap(),
            (identity(&path).unwrap(), false)
        );
        // Replace by rename: new inode, so the cached digest must not be reused.
        let tmp = dir.path().join("new.tmp");
        std::fs::write(&tmp, b"xyz").unwrap();
        std::fs::rename(&tmp, &path).unwrap();
        let (digest, fresh) = cached_hash_file(&path).unwrap();
        assert!(fresh);
        assert_eq!(
            digest,
            "3608bca1e44ea6c4d268eb6db02260269892c0b42b86bbf1e77a6fa16c3c9282"
        );
    }
    #[test]
    fn hf_snapshot_uses_commit() {
        let dir = tempfile::tempdir().unwrap();
        let commit = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3";
        let snapshot = dir.path().join("snapshots").join(commit);
        std::fs::create_dir_all(&snapshot).unwrap();
        assert_eq!(identity(&snapshot).unwrap(), commit);
    }
    #[cfg(unix)]
    #[test]
    fn checkpoint_directory_cycle_fails_without_recursing_forever() {
        let dir = tempfile::tempdir().unwrap();
        std::os::unix::fs::symlink(dir.path(), dir.path().join("cycle")).unwrap();
        assert!(identity(dir.path())
            .unwrap_err()
            .to_string()
            .contains("cycle"));
    }
}
