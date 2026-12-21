use crate::error::{StoreError, StoreResult};
#[cfg(test)]
use crate::lexical::rank;
use crate::lexical::Scored;
use crate::query_index::{QueryDoc, QuerySelection};
use crate::schema::{resolve_revision, sql_placeholders, Store};
use crate::types::{
    EmbedHookFn, EmbedRequest, EmbedStatus, EmbeddingConfig, LAYER_EMBED_BATCH, LAYER_EMBED_TEXT,
};
use rusqlite::{params, params_from_iter, TransactionBehavior};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Duration;

pub fn vector_dot(a: &[f32], b: &[f32]) -> f64 {
    if b.len() < a.len() {
        return f64::NAN;
    }
    let mut sum = 0.0f64;
    for (i, &av) in a.iter().enumerate() {
        sum += (av as f64) * (b[i] as f64);
    }
    sum
}

pub(crate) fn unit_vector(values: &[f64]) -> Vec<f32> {
    let mut out = Vec::with_capacity(values.len());
    let mut norm = 0.0f64;
    for &v in values {
        let f32_val = v as f32;
        out.push(f32_val);
        let f = f32_val as f64;
        norm += f * f;
    }
    norm = norm.sqrt();
    if norm == 0.0 {
        norm = 1.0;
    }
    for val in &mut out {
        *val = ((*val as f64) / norm) as f32;
    }
    out
}

pub(crate) fn encode_vector(v: &[f32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(v.len() * 4);
    for &f in v {
        b.extend_from_slice(&f.to_bits().to_le_bytes());
    }
    b
}

pub(crate) fn decode_vector(b: &[u8]) -> StoreResult<Vec<f32>> {
    if b.len() % 4 != 0 {
        return Err(StoreError::other("Invalid stored vector"));
    }
    let mut v = Vec::with_capacity(b.len() / 4);
    for chunk in b.chunks_exact(4) {
        let bits = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        v.push(f32::from_bits(bits));
    }
    Ok(v)
}

pub(crate) fn text_hash(text: &str) -> String {
    horizon_safety::sha256_hex(text)
}

pub(crate) fn vector_key(hash: &str, cfg: &EmbeddingConfig, prefix: &str) -> String {
    format!("{hash}\x00{}\x00{prefix}", cfg.model)
}

#[derive(Serialize)]
struct EmbedHttpRequest<'a> {
    model: &'a str,
    input: Vec<String>,
    truncate: bool,
}

#[derive(Deserialize)]
struct EmbedHttpReply {
    embeddings: Vec<Vec<f64>>,
}

fn is_loopback_url(url: &str) -> bool {
    let Ok(parsed) = reqwest::Url::parse(url) else {
        return false;
    };
    let Some(host) = parsed.host_str() else {
        return false;
    };
    let trimmed = host.trim_matches(|c| c == '[' || c == ']');
    trimmed.eq_ignore_ascii_case("localhost")
        || trimmed == "::1"
        || trimmed.starts_with("127.")
}

/// Runs `/api/embed` HTTP POST batches of 64 inside a dedicated OS thread so
/// `reqwest::blocking::Client` is never created or dropped on an async Tokio thread.
fn embed_http(texts: &[String], cfg: &EmbeddingConfig, prefix: &str) -> StoreResult<Vec<Vec<f32>>> {
    if texts.is_empty() {
        return Ok(Vec::new());
    }
    let texts_owned = texts.to_vec();
    let model = cfg.model.clone();
    let url = format!("{}/api/embed", cfg.url.trim_end_matches('/'));
    let prefix_owned = prefix.to_string();

    let join_res = std::thread::spawn(move || -> StoreResult<Vec<Vec<f32>>> {
        let mut builder = reqwest::blocking::Client::builder().timeout(Duration::from_secs(300));
        if is_loopback_url(&url) {
            builder = builder.no_proxy();
        }
        let client = builder
            .build()
            .map_err(|e| StoreError::other(format!("Embedding request failed: {e}")))?;

        let mut out = Vec::with_capacity(texts_owned.len());
        for batch in texts_owned.chunks(64) {
            let input: Vec<String> = batch
                .iter()
                .map(|t| format!("{prefix_owned}{t}"))
                .collect();
            let body = EmbedHttpRequest {
                model: &model,
                input,
                truncate: true,
            };
            let expected_len = body.input.len();
            let resp = client
                .post(&url)
                .header("content-type", "application/json")
                .json(&body)
                .send()
                .map_err(|e| StoreError::other(format!("Embedding request failed: {e}")))?;

            let status = resp.status();
            let parsed: Result<EmbedHttpReply, _> = resp.json();
            if !status.is_success() {
                return Err(StoreError::other(format!(
                    "Embedding request failed: {}",
                    status.as_u16()
                )));
            }
            let reply = parsed
                .map_err(|_| StoreError::other("Embedding reply does not match its request"))?;
            if reply.embeddings.len() != expected_len {
                return Err(StoreError::other(
                    "Embedding reply does not match its request",
                ));
            }
            for vec_f64 in &reply.embeddings {
                out.push(unit_vector(vec_f64));
            }
        }
        Ok(out)
    })
    .join();

    match join_res {
        Ok(res) => res,
        Err(_) => Err(StoreError::other("Embedding request worker panicked")),
    }
}

pub(crate) fn vector_scores(
    target: &[f32],
    docs: &[QueryDoc],
    values: &[Vec<f32>],
) -> Vec<Scored> {
    let mut hits = Vec::with_capacity(docs.len());
    for (i, doc) in docs.iter().enumerate() {
        hits.push(Scored {
            id: doc.id.clone(),
            score: vector_dot(target, &values[i]),
        });
    }
    hits
}

impl Store {
    pub fn set_embed_hook(&self, hook: Option<EmbedHookFn>) {
        *self.embed_hook.lock() = hook;
    }

    fn embed_with_hook(
        &self,
        texts: &[String],
        cfg: &EmbeddingConfig,
        prefix: &str,
    ) -> StoreResult<Vec<Vec<f32>>> {
        let hook_opt = self.embed_hook.lock().clone();
        if let Some(hook) = hook_opt {
            let mut out: Option<Vec<Vec<f32>>> = None;
            let mut call = || -> StoreResult<()> {
                out = Some(embed_http(texts, cfg, prefix)?);
                Ok(())
            };
            hook(texts.len(), &cfg.model, &mut call)?;
            return Ok(out.unwrap_or_default());
        }
        embed_http(texts, cfg, prefix)
    }

    pub fn derived_vectors(
        &self,
        texts: &[String],
        cfg: &EmbeddingConfig,
        fill: bool,
    ) -> StoreResult<Vec<Option<Vec<f32>>>> {
        if texts.len() > 512 {
            return Err(StoreError::other("derived vector batch exceeds 512"));
        }
        let size: usize = texts.iter().map(|t| t.len()).sum();
        if size > (2 << 20) {
            return Err(StoreError::other("derived vector batch exceeds 2 MiB"));
        }
        self.vectors_internal(texts, cfg, &cfg.document_prefix, fill)
    }

    pub fn embed_documents(
        &self,
        texts: &[String],
        cfg: &EmbeddingConfig,
    ) -> StoreResult<Vec<Vec<f32>>> {
        if texts.len() > 512 {
            return Err(StoreError::other("document embedding batch exceeds 512"));
        }
        let size: usize = texts.iter().map(|t| t.len()).sum();
        if size > (2 << 20) {
            return Err(StoreError::other("document embedding batch exceeds 2 MiB"));
        }
        self.embed_with_hook(texts, cfg, &cfg.document_prefix)
    }

    pub fn query_vector(&self, text: &str, cfg: &EmbeddingConfig) -> StoreResult<Vec<f32>> {
        let key = vector_key(&text_hash(text), cfg, &cfg.query_prefix);
        if let Some(cached) = self.cached_query_vector(&key) {
            return Ok(cached);
        }
        let mut values =
            self.embed_with_hook(std::slice::from_ref(&text.to_string()), cfg, &cfg.query_prefix)?;
        let vec = values
            .pop()
            .ok_or_else(|| StoreError::other("Embedding reply does not match its request"))?;
        self.keep_query_vector(key, vec.clone());
        Ok(vec)
    }

    pub fn embed(&self, req: EmbedRequest, status_only: bool) -> StoreResult<EmbedStatus> {
        if !status_only {
            self.build_lexical()?;
        }
        let (rev, hash) = {
            let conn = self.read_conn()?;
            resolve_revision(&conn, &req.revision)?
        };
        let records = self.load_query_records(rev, &hash)?;
        let mut status = EmbedStatus {
            total: records.len(),
            embedded: 0,
            coverage: 1.0,
        };
        for part in records.chunks(2048) {
            let texts: Vec<String> = part.iter().map(|r| r.vector_text.clone()).collect();
            let values = self.vectors_internal(
                &texts,
                &req.embedding,
                &req.embedding.document_prefix,
                !status_only,
            )?;
            for v in values {
                if v.is_some() {
                    status.embedded += 1;
                }
            }
        }
        if status.total > 0 {
            status.coverage = status.embedded as f64 / status.total as f64;
        }
        Ok(status)
    }

    pub fn document_vectors(
        &self,
        texts: &[String],
        cfg: &EmbeddingConfig,
        persist: bool,
    ) -> StoreResult<Vec<Option<Vec<f32>>>> {
        let mut out = Vec::with_capacity(texts.len());
        for batch in texts.chunks(LAYER_EMBED_BATCH) {
            let sliced: Vec<String> = batch
                .iter()
                .map(|t| horizon_safety::js_slice(t, 0, LAYER_EMBED_TEXT).to_string())
                .collect();
            if persist {
                out.extend(self.derived_vectors(&sliced, cfg, true)?);
            } else {
                out.extend(
                    self.embed_documents(&sliced, cfg)?
                        .into_iter()
                        .map(Some),
                );
            }
        }
        Ok(out)
    }

    pub fn cached_document_vectors(
        &self,
        texts: &[String],
        cfg: &EmbeddingConfig,
    ) -> StoreResult<Vec<Option<Vec<f32>>>> {
        let mut out = Vec::with_capacity(texts.len());
        for batch in texts.chunks(LAYER_EMBED_BATCH) {
            let sliced: Vec<String> = batch
                .iter()
                .map(|t| horizon_safety::js_slice(t, 0, LAYER_EMBED_TEXT).to_string())
                .collect();
            out.extend(self.derived_vectors(&sliced, cfg, false)?);
        }
        Ok(out)
    }

    fn vectors_internal(
        &self,
        texts: &[String],
        cfg: &EmbeddingConfig,
        prefix: &str,
        fill: bool,
    ) -> StoreResult<Vec<Option<Vec<f32>>>> {
        let mut known: HashMap<String, Vec<f32>> = HashMap::new();
        let mut seen: HashSet<String> = HashSet::new();
        let mut keys: Vec<String> = Vec::new();
        let mut uncached: Vec<String> = Vec::new();
        let mut hashes: Vec<String> = Vec::with_capacity(texts.len());

        for text in texts {
            let key = text_hash(text);
            hashes.push(key.clone());
            if !seen.insert(key.clone()) {
                continue;
            }
            if let Some(val) = self.cached_vector(&key, cfg, prefix) {
                known.insert(key, val);
                continue;
            }
            keys.push(key);
            uncached.push(text.clone());
        }

        self.load_vectors(&keys, cfg, prefix, &mut known)?;

        let mut missing: Vec<String> = Vec::new();
        if fill {
            for (i, key) in keys.iter().enumerate() {
                if !known.contains_key(key) {
                    missing.push(uncached[i].clone());
                }
            }
        }

        if !missing.is_empty() && self.readonly {
            return Err(StoreError::ReadOnly(
                "Missing record embeddings; run records embed before --readonly query".to_string(),
            ));
        }

        for part in missing.chunks(64) {
            let values = self.embed_with_hook(part, cfg, prefix)?;
            self.save_vectors(part, &values, cfg, prefix)?;
            for (i, text) in part.iter().enumerate() {
                let h = text_hash(text);
                self.keep_vector(&h, cfg, prefix, values[i].clone());
                known.insert(h, values[i].clone());
            }
        }

        let mut out = Vec::with_capacity(texts.len());
        for key in hashes {
            out.push(known.get(&key).cloned());
        }
        Ok(out)
    }

    fn save_vectors(
        &self,
        texts: &[String],
        values: &[Vec<f32>],
        cfg: &EmbeddingConfig,
        prefix: &str,
    ) -> StoreResult<()> {
        let mut conn = self.db.lock_conn()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        {
            let mut stmt = tx.prepare("INSERT OR IGNORE INTO embeddings VALUES(?1,?2,?3,?4)")?;
            for (i, text) in texts.iter().enumerate() {
                stmt.execute(params![
                    text_hash(text),
                    cfg.model,
                    prefix,
                    encode_vector(&values[i])
                ])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    fn load_vectors(
        &self,
        keys: &[String],
        cfg: &EmbeddingConfig,
        prefix: &str,
        known: &mut HashMap<String, Vec<f32>>,
    ) -> StoreResult<()> {
        if keys.is_empty() {
            return Ok(());
        }
        let conn = self.read_conn()?;
        for part in keys.chunks(512) {
            let ph = sql_placeholders(part.len());
            let sql = format!(
                "SELECT text_hash, vector FROM embeddings WHERE model=? AND prefix=? AND text_hash IN ({ph})"
            );
            let mut bind: Vec<rusqlite::types::Value> = Vec::with_capacity(2 + part.len());
            bind.push(rusqlite::types::Value::Text(cfg.model.clone()));
            bind.push(rusqlite::types::Value::Text(prefix.to_string()));
            for k in part {
                bind.push(rusqlite::types::Value::Text(k.clone()));
            }
            let mut stmt = conn.prepare(&sql)?;
            let mut rows = stmt.query(params_from_iter(bind))?;
            while let Some(row) = rows.next()? {
                let key: String = row.get(0)?;
                let blob: Vec<u8> = row.get(1)?;
                let val = decode_vector(&blob)?;
                self.keep_vector(&key, cfg, prefix, val.clone());
                known.insert(key, val);
            }
        }
        Ok(())
    }

    fn load_selection_vectors(
        &self,
        docs: &[QueryDoc],
        cfg: &EmbeddingConfig,
    ) -> StoreResult<Arc<Vec<Vec<f32>>>> {
        let mut out = Vec::with_capacity(docs.len());
        for part in docs.chunks(2048) {
            let texts: Vec<String> = part.iter().map(|r| r.vector_text.clone()).collect();
            let values = self.vectors_internal(&texts, cfg, &cfg.document_prefix, true)?;
            for v in values {
                out.push(v.unwrap_or_default());
            }
        }
        Ok(Arc::new(out))
    }

    pub(crate) fn selection_vectors(
        &self,
        v: &QuerySelection,
        cfg: &EmbeddingConfig,
    ) -> StoreResult<Arc<Vec<Vec<f32>>>> {
        let key = vector_key("", cfg, &cfg.document_prefix);
        v.get_or_load_vectors(&key, self.cache().is_some(), || {
            self.load_selection_vectors(&v.docs, cfg)
        })
    }

    pub(crate) fn selection_cosines(
        &self,
        target: &[f32],
        v: &QuerySelection,
        cfg: &EmbeddingConfig,
    ) -> StoreResult<Vec<Scored>> {
        let values = self.selection_vectors(v, cfg)?;
        Ok(vector_scores(target, &v.docs, &values))
    }

    #[cfg(test)]
    pub(crate) fn selection_vector_rank(
        &self,
        query: &str,
        v: &QuerySelection,
        cfg: &EmbeddingConfig,
    ) -> StoreResult<Vec<String>> {
        let target = self.query_vector(query, cfg)?;
        let hits = self.selection_cosines(&target, v, cfg)?;
        Ok(rank(hits, 200))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::open_unified;
    use crate::types::{PutRequest, Upsert};
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn spawn_mock_embed_server(
        doc_calls: Arc<AtomicUsize>,
        query_calls: Arc<AtomicUsize>,
    ) -> (String, Arc<std::sync::atomic::AtomicBool>, std::thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock server");
        listener.set_nonblocking(false).expect("blocking");
        let addr = listener.local_addr().expect("addr");
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop_clone = Arc::clone(&stop);

        let handle = std::thread::spawn(move || {
            while !stop_clone.load(Ordering::Acquire) {
                let Ok((mut stream, _)) = listener.accept() else {
                    break;
                };
                if stop_clone.load(Ordering::Acquire) {
                    break;
                }
                let mut req_buf = Vec::new();
                let mut header_end = None;
                let mut tmp = [0u8; 4096];
                loop {
                    let Ok(n) = stream.read(&mut tmp) else {
                        break;
                    };
                    if n == 0 {
                        break;
                    }
                    req_buf.extend_from_slice(&tmp[..n]);
                    if header_end.is_none() {
                        if let Some(pos) = req_buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            header_end = Some(pos + 4);
                        }
                    }
                    if let Some(he) = header_end {
                        let headers = String::from_utf8_lossy(&req_buf[..he]);
                        let content_len = headers
                            .lines()
                            .find_map(|line| {
                                let low = line.to_ascii_lowercase();
                                low.strip_prefix("content-length:")
                                    .and_then(|v| v.trim().parse::<usize>().ok())
                            })
                            .unwrap_or(0);
                        if req_buf.len() >= he + content_len {
                            let body_slice = &req_buf[he..he + content_len];
                            let parsed: serde_json::Value =
                                serde_json::from_slice(body_slice).expect("valid json");
                            let inputs = parsed["input"].as_array().expect("input array");
                            assert!(inputs.len() <= 64);
                            assert_eq!(parsed["truncate"], serde_json::Value::Bool(true));

                            let mut embs = Vec::with_capacity(inputs.len());
                            for item in inputs {
                                let s = item.as_str().unwrap_or("");
                                if s.starts_with("q: ") {
                                    query_calls.fetch_add(1, Ordering::Relaxed);
                                    embs.push(vec![1.0, 0.0]);
                                } else {
                                    doc_calls.fetch_add(1, Ordering::Relaxed);
                                    let idx: usize = s
                                        .strip_prefix("d: ")
                                        .unwrap_or("0")
                                        .parse()
                                        .unwrap_or(0);
                                    embs.push(vec![1.0, (idx + 1) as f64]);
                                }
                            }
                            let reply = serde_json::json!({ "embeddings": embs }).to_string();
                            let resp = format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                                reply.len(),
                                reply
                            );
                            let _ = stream.write_all(resp.as_bytes());
                            break;
                        }
                    }
                }
            }
        });

        (format!("http://{addr}"), stop, handle)
    }

    #[test]
    fn test_vector_caching_embed_hook_and_tokio_runtime_safety() {
        let dir = std::env::temp_dir().join(format!("hz-vec-test-{}", uuid::Uuid::new_v4()));
        let store = open_unified(&dir, false).expect("open store");
        let doc_calls = Arc::new(AtomicUsize::new(0));
        let query_calls = Arc::new(AtomicUsize::new(0));
        let (url, stop, server_join) =
            spawn_mock_embed_server(Arc::clone(&doc_calls), Arc::clone(&query_calls));

        let hook_count = Arc::new(AtomicUsize::new(0));
        let hook_count_c = Arc::clone(&hook_count);
        store.set_embed_hook(Some(Arc::new(move |count, _model, call| {
            hook_count_c.fetch_add(count, Ordering::Relaxed);
            call()
        })));

        let cfg = EmbeddingConfig {
            url: url.clone(),
            model: "chunks".to_string(),
            query_prefix: "q: ".to_string(),
            document_prefix: "d: ".to_string(),
        };

        // Call while an outer reqwest::blocking::Client (which owns an internal tokio runtime)
        // is alive on the calling thread, proving our dedicated std::thread::spawn isolation works.
        let _outer_client = reqwest::blocking::Client::new();
        let qv = store.query_vector("needle", &cfg).expect("query_vector");
        assert_eq!(qv, vec![1.0f32, 0.0f32]);

        let texts = vec!["0".to_string(), "1".to_string(), "0".to_string()];
        let dv = store
            .derived_vectors(&texts, &cfg, true)
            .expect("derived_vectors");
        assert_eq!(dv.len(), 3);
        assert_eq!(dv[0], dv[2]);

        // 1 query + 2 unique docs embedded via HTTP; second derived_vectors hits SQLite cache (0 HTTP calls).
        assert_eq!(query_calls.load(Ordering::Relaxed), 1);
        assert_eq!(doc_calls.load(Ordering::Relaxed), 2);
        assert_eq!(hook_count.load(Ordering::Relaxed), 3);

        let texts = vec!["0".to_string(), "1".to_string()];
        let cached = store
            .cached_document_vectors(&texts, &cfg)
            .expect("cached vectors");
        assert!(cached[0].is_some() && cached[1].is_some());
        assert_eq!(doc_calls.load(Ordering::Relaxed), 2);

        // Test Store::embed status_only & backfill
        store
            .put(PutRequest {
                upsert: vec![Upsert {
                    record_json: r#"{"id":"r1","kind":"note","scope":"global","state":"active","createdAt":"2026-10-19T00:00:00Z","content":"2"}"#.to_string(),
                    search_text: "2".to_string(),
                    vector_text: "2".to_string(),
                }],
                ..Default::default()
            })
            .expect("put");
        let st_before = store
            .embed(
                EmbedRequest {
                    revision: String::new(),
                    embedding: cfg.clone(),
                },
                true,
            )
            .expect("status");
        assert_eq!(st_before.total, 1);
        assert_eq!(st_before.embedded, 0);

        let st_after = store
            .embed(
                EmbedRequest {
                    revision: String::new(),
                    embedding: cfg.clone(),
                },
                false,
            )
            .expect("backfill");
        assert_eq!(st_after.embedded, 1);
        assert_eq!(st_after.coverage, 1.0);

        // Verify selection_vector_rank ordering (closest to [1, 0] first, duplicates preserved).
        let sel = QuerySelection::new(vec![
            QueryDoc {
                rec: crate::schema::InternalRecord {
                    id: "doc-a".into(),
                    vector_text: "0".into(),
                    ..Default::default()
                },
                search_lower: None,
            },
            QueryDoc {
                rec: crate::schema::InternalRecord {
                    id: "doc-b".into(),
                    vector_text: "1".into(),
                    ..Default::default()
                },
                search_lower: None,
            },
            QueryDoc {
                rec: crate::schema::InternalRecord {
                    id: "doc-c".into(),
                    vector_text: "0".into(),
                    ..Default::default()
                },
                search_lower: None,
            },
        ]);
        let ranked = store
            .selection_vector_rank("needle", &sel, &cfg)
            .expect("selection_vector_rank");
        assert_eq!(ranked, vec!["doc-a", "doc-c", "doc-b"]);

        stop.store(true, Ordering::Release);
        let _ = std::net::TcpStream::connect(url.trim_start_matches("http://"));
        let _ = server_join.join();
        let _ = store.close();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
