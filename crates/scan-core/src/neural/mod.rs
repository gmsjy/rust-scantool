//! Optional small-model helpers (ONNX Runtime, CPU).
//!
//! Two models are supported, both discovered on disk and both strictly
//! opt-in: a DocAligner corner detector that rescues failed classical
//! detection, and UVDoc grid dewarping for curved pages. Missing models or
//! inference failures never break the pipeline; callers fall back to the
//! existing heuristic paths.
//!
//! Sessions share the process-wide ONNX Runtime environment owned by
//! `oar-ocr`, so OCR and these helpers coexist in one runtime.

pub mod docaligner;
pub mod uvdoc;

use anyhow::{Context, Result};
use ndarray::Array4;
use ort::session::Session;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::SystemTime;

/// Pinned identity of a bundled model: exact byte size plus SHA-256.
/// Files that do not match are rejected before loading (architecture
/// review H3); the digests are documented in `models/README.md`.
#[derive(Clone, Copy)]
pub(crate) struct ModelSpec {
    pub relative: &'static str,
    pub size: u64,
    pub sha256: &'static str,
}

pub(crate) const DOCALIGNER_LCNET100: ModelSpec = ModelSpec {
    relative: "docaligner/docaligner-lcnet100.onnx",
    size: 4_767_987,
    sha256: "f4117b786e3a18470f3865c93f3c2bd69d9b998edd60f385574a5c665e79594e",
};

pub(crate) const UVDOC_MIT: ModelSpec = ModelSpec {
    relative: "uvdoc/uvdoc-mit.onnx",
    size: 31_602_485,
    sha256: "8f1ec0cecc8c8921ef0a579dc35b9e8f8650240d515d683cfbb4db48cd477cea",
};

/// Candidate directories for bundled models, mirroring `ocr.rs` discovery:
/// `SCANTOOL_MODELS_DIR`, the executable's `models/`, then `./models`.
pub(crate) fn model_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Some(dir) = std::env::var_os("SCANTOOL_MODELS_DIR") {
        roots.push(PathBuf::from(dir));
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(parent) = exe.parent()
    {
        roots.push(parent.join("models"));
    }
    if let Ok(cwd) = std::env::current_dir() {
        roots.push(cwd.join("models"));
    }
    // Workspace root for dev builds and tests (unit + integration); never
    // bake the build machine's absolute path into release binaries
    // (architecture review M1).
    #[cfg(any(test, debug_assertions))]
    roots.push(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models"));
    roots
}

pub(crate) fn find_model_file(spec: &ModelSpec) -> Option<PathBuf> {
    model_roots()
        .into_iter()
        .map(|root| root.join(spec.relative))
        .find(|path| {
            path.metadata()
                .map(|meta| meta.is_file() && meta.len() == spec.size)
                .unwrap_or(false)
        })
}

/// Streaming SHA-256 (no extra dependency; models are ≤ 32 MB).
fn sha256_file(path: &Path) -> Result<String> {
    let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    Ok(sha256_hex(&bytes))
}

fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut state: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64) * 8;
    let mut message = data.to_vec();
    message.push(0x80);
    while message.len() % 64 != 56 {
        message.push(0);
    }
    message.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in message.chunks_exact(64) {
        let mut w = [0u32; 64];
        for (index, word) in chunk.chunks_exact(4).enumerate() {
            w[index] = u32::from_be_bytes([word[0], word[1], word[2], word[3]]);
        }
        for index in 16..64 {
            let s0 = w[index - 15].rotate_right(7)
                ^ w[index - 15].rotate_right(18)
                ^ (w[index - 15] >> 3);
            let s1 = w[index - 2].rotate_right(17)
                ^ w[index - 2].rotate_right(19)
                ^ (w[index - 2] >> 10);
            w[index] = w[index - 16]
                .wrapping_add(s0)
                .wrapping_add(w[index - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = state;
        for index in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[index])
                .wrapping_add(w[index]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        for (slot, value) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *slot = slot.wrapping_add(value);
        }
    }
    let mut out = String::with_capacity(64);
    for word in state {
        out.push_str(&format!("{word:08x}"));
    }
    out
}

pub(crate) fn build_session(path: &Path, intra_threads: usize) -> Result<Session> {
    let environment = oar_ocr_core::core::inference::initialize_ort_environment()
        .map_err(|error| anyhow::anyhow!("ONNX Runtime environment: {error}"))?;
    let mut builder = Session::builder(&environment)
        .map_err(|error| anyhow::anyhow!("ONNX session builder: {error}"))?
        .with_intra_threads(intra_threads)
        .map_err(|error| anyhow::anyhow!("ONNX thread configuration: {error}"))?;
    builder
        .commit_from_file(path)
        .with_context(|| format!("load ONNX model {}", path.display()))
}

/// Cached session with retry-on-change semantics (architecture review H3).
///
/// A failed load is remembered together with the file's size/mtime; when
/// the file changes (user drops in a fixed model) the next call retries.
/// A poisoned mutex drops the session instead of reusing unknown state.
pub(crate) struct SessionSlot {
    state: Mutex<SlotState>,
}

enum SlotState {
    Unloaded,
    Ready {
        session: Session,
        fingerprint: FileFingerprint,
    },
    Failed {
        fingerprint: Option<FileFingerprint>,
    },
}

#[derive(Clone, Debug, PartialEq)]
struct FileFingerprint {
    size: u64,
    modified: Option<SystemTime>,
}

impl FileFingerprint {
    fn of(path: &Path) -> Option<Self> {
        let meta = path.metadata().ok()?;
        Some(Self {
            size: meta.len(),
            modified: meta.modified().ok(),
        })
    }
}

impl SessionSlot {
    pub(crate) const fn new() -> Self {
        Self {
            state: Mutex::new(SlotState::Unloaded),
        }
    }

    pub(crate) fn with<R>(
        &self,
        spec: &ModelSpec,
        intra_threads: usize,
        run: impl FnOnce(&mut Session) -> Result<R>,
    ) -> Option<Result<R>> {
        let mut state = match self.state.lock() {
            Ok(guard) => guard,
            Err(poisoned) => {
                // A panic during inference leaves the session in unknown
                // state; rebuild from disk rather than reuse it.
                let mut guard = poisoned.into_inner();
                *guard = SlotState::Unloaded;
                guard
            }
        };
        let path = find_model_file(spec)?;
        let fingerprint = FileFingerprint::of(&path)?;
        let needs_load = match &*state {
            SlotState::Ready {
                fingerprint: cached,
                ..
            } => *cached != fingerprint,
            SlotState::Failed {
                fingerprint: cached,
            } => *cached != Some(fingerprint.clone()),
            SlotState::Unloaded => true,
        };
        if needs_load {
            *state = match load_verified(&path, spec, intra_threads) {
                Ok(session) => SlotState::Ready {
                    session,
                    fingerprint: fingerprint.clone(),
                },
                Err(error) => {
                    eprintln!("neural model unavailable ({}): {error:#}", path.display());
                    SlotState::Failed {
                        fingerprint: Some(fingerprint.clone()),
                    }
                }
            };
        }
        match &mut *state {
            SlotState::Ready { session, .. } => Some(run(session)),
            _ => None,
        }
    }
}

fn load_verified(path: &Path, spec: &ModelSpec, intra_threads: usize) -> Result<Session> {
    let digest = sha256_file(path)?;
    if digest != spec.sha256 {
        anyhow::bail!(
            "SHA-256 mismatch for {} (expected {}, got {digest}); refusing to load",
            path.display(),
            spec.sha256
        );
    }
    build_session(path, intra_threads)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_known_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        let long = vec![b'a'; 1_000_000];
        assert_eq!(
            sha256_hex(&long),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
    }

    #[test]
    fn fingerprint_tracks_size_and_mtime() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.onnx");
        std::fs::write(&path, b"one").unwrap();
        let first = FileFingerprint::of(&path).unwrap();
        let same = FileFingerprint::of(&path).unwrap();
        assert_eq!(first, same);
        std::fs::write(&path, b"longer content").unwrap();
        let changed = FileFingerprint::of(&path).unwrap();
        assert_ne!(first, changed);
        assert!(FileFingerprint::of(&dir.path().join("missing")).is_none());
    }
}

/// Run a single-input/single-output float session and copy the first output.
pub(crate) fn run_float(session: &mut Session, input: Array4<f32>) -> Result<(Vec<i64>, Vec<f32>)> {
    let input_name = session
        .inputs()
        .first()
        .context("model has no inputs")?
        .name()
        .to_owned();
    let tensor = ort::value::Tensor::from_array(input)
        .map_err(|error| anyhow::anyhow!("build input tensor: {error}"))?;
    let outputs = session
        .run(vec![(input_name, tensor)])
        .map_err(|error| anyhow::anyhow!("model inference: {error}"))?;
    let value = &outputs[0];
    let (shape, data) = value
        .try_extract_tensor::<f32>()
        .map_err(|error| anyhow::anyhow!("read model output: {error}"))?;
    Ok((shape.to_vec(), data.to_vec()))
}
