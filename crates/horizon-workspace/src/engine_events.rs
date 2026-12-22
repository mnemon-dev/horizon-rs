use std::collections::{HashMap, HashSet};
use std::convert::Infallible;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use axum::response::sse::{Event as SseEvent, Sse};
use chrono::{SecondsFormat, Utc};
use futures_stream::ReceiverStream;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;

pub mod futures_stream {
    use std::pin::Pin;
    use std::task::{Context, Poll};
    use tokio::sync::mpsc::Receiver;
    use tokio_stream::Stream;

    pub struct ReceiverStream<T> {
        rx: Receiver<T>,
    }

    impl<T> ReceiverStream<T> {
        pub fn new(rx: Receiver<T>) -> Self {
            Self { rx }
        }
    }

    impl<T> Stream for ReceiverStream<T> {
        type Item = T;

        fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
            self.rx.poll_recv(cx)
        }
    }
}

pub const ENGINE_EVENT_SOURCE_UPDATED: &str = "source_updated";
pub const ENGINE_EVENT_CONSOLIDATED: &str = "consolidated";
pub const ENGINE_EVENT_VIEW_PUBLISHED: &str = "view_published";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineEvent {
    pub kind: String,
    pub at: String,
    #[serde(rename = "sourceId", skip_serializing_if = "String::is_empty", default)]
    pub source_id: String,
    #[serde(rename = "viewId", skip_serializing_if = "String::is_empty", default)]
    pub view_id: String,
    #[serde(rename = "rawRevision", skip_serializing_if = "String::is_empty", default)]
    pub raw_revision: String,
    #[serde(rename = "timelineToken", skip_serializing_if = "String::is_empty", default)]
    pub timeline_token: String,
    #[serde(rename = "viewVersion", skip_serializing_if = "String::is_empty", default)]
    pub view_version: String,
    #[serde(skip_serializing_if = "is_zero_i64", default)]
    pub generation: i64,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub pending: Option<usize>,
    #[serde(rename = "appendedLocators", skip_serializing_if = "Vec::is_empty", default)]
    pub appended_locators: Vec<String>,
    #[serde(rename = "consolidatedLocators", skip_serializing_if = "Vec::is_empty", default)]
    pub consolidated_locators: Vec<String>,
    #[serde(rename = "consolidatedRecordIds", skip_serializing_if = "Vec::is_empty", default)]
    pub consolidated_record_ids: Vec<String>,
}

fn is_zero_i64(v: &i64) -> bool {
    *v == 0
}

struct EngineEventSub {
    user_key: String,
    token_id: String,
    source_ids: Option<HashSet<String>>,
    view_ids: Option<HashSet<String>>,
    allow_sources: bool,
    allow_views: bool,
    tx: mpsc::Sender<Result<SseEvent, Infallible>>,
}

#[derive(Default)]
pub struct EngineEventHub {
    next_id: Mutex<u64>,
    subs: Mutex<HashMap<u64, EngineEventSub>>,
    sub_count: AtomicUsize,
}

impl EngineEventHub {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    #[inline]
    pub fn has_subscribers(&self) -> bool {
        self.sub_count.load(Ordering::Relaxed) > 0
    }

    pub fn subscribe(
        self: &Arc<Self>,
        user_key: String,
        token_id: String,
        source_ids: Option<HashSet<String>>,
        view_ids: Option<HashSet<String>>,
        allow_sources: bool,
        allow_views: bool,
    ) -> Sse<impl tokio_stream::Stream<Item = Result<SseEvent, Infallible>>> {
        let (tx, rx) = mpsc::channel(33);
        // Queue initial `: connected\n\n` comment frame immediately
        let _ = tx.try_send(Ok(SseEvent::default().comment("connected")));

        let id = {
            let mut g = self.next_id.lock();
            *g += 1;
            *g
        };
        {
            let mut g = self.subs.lock();
            g.insert(
                id,
                EngineEventSub {
                    user_key,
                    token_id,
                    source_ids,
                    view_ids,
                    allow_sources,
                    allow_views,
                    tx,
                },
            );
            self.sub_count.store(g.len(), Ordering::Relaxed);
        }

        struct CleanupStream {
            id: u64,
            hub: Arc<EngineEventHub>,
            inner: ReceiverStream<Result<SseEvent, Infallible>>,
        }

        impl Drop for CleanupStream {
            fn drop(&mut self) {
                let mut g = self.hub.subs.lock();
                g.remove(&self.id);
                self.hub.sub_count.store(g.len(), Ordering::Relaxed);
            }
        }

        impl tokio_stream::Stream for CleanupStream {
            type Item = Result<SseEvent, Infallible>;
            fn poll_next(
                mut self: std::pin::Pin<&mut Self>,
                cx: &mut std::task::Context<'_>,
            ) -> std::task::Poll<Option<Self::Item>> {
                std::pin::Pin::new(&mut self.inner).poll_next(cx)
            }
        }

        Sse::new(CleanupStream {
            id,
            hub: Arc::clone(self),
            inner: ReceiverStream::new(rx),
        })
    }

    pub fn close_token(&self, token_id: &str) {
        let tid = token_id.trim();
        if tid.is_empty() {
            return;
        }
        let mut g = self.subs.lock();
        g.retain(|_, sub| sub.token_id != tid);
        self.sub_count.store(g.len(), Ordering::Relaxed);
    }

    pub fn publish(&self, user_key: &str, mut ev: EngineEvent) {
        if user_key.is_empty() || !self.has_subscribers() {
            return;
        }
        if ev.at.is_empty() {
            ev.at = Utc::now().to_rfc3339_opts(SecondsFormat::Nanos, true);
        }
        let Ok(payload) = serde_json::to_string(&ev) else {
            return;
        };

        let mut subs = self.subs.lock();
        let mut to_remove = Vec::new();
        for (&id, sub) in subs.iter() {
            if sub.user_key != user_key {
                continue;
            }
            if (ev.kind == ENGINE_EVENT_SOURCE_UPDATED || ev.kind == ENGINE_EVENT_CONSOLIDATED)
                && !sub.allow_sources
            {
                continue;
            }
            if ev.kind == ENGINE_EVENT_VIEW_PUBLISHED && !sub.allow_views {
                continue;
            }
            if (ev.kind == ENGINE_EVENT_SOURCE_UPDATED
                || (ev.kind == ENGINE_EVENT_CONSOLIDATED && !ev.source_id.is_empty()))
                && sub
                    .source_ids
                    .as_ref()
                    .map(|set| !set.is_empty() && !set.contains(&ev.source_id))
                    .unwrap_or(false)
            {
                continue;
            }
            if ev.kind == ENGINE_EVENT_VIEW_PUBLISHED
                && sub
                    .view_ids
                    .as_ref()
                    .map(|set| !set.is_empty() && !set.contains(&ev.view_id))
                    .unwrap_or(false)
            {
                continue;
            }

            match sub.tx.try_send(Ok(SseEvent::default().data(payload.clone()))) {
                Ok(()) => {}
                Err(_) => {
                    // Slow subscriber buffer overflow or disconnected receiver
                    to_remove.push(id);
                }
            }
        }
        if !to_remove.is_empty() {
            for id in to_remove {
                subs.remove(&id);
            }
            self.sub_count.store(subs.len(), Ordering::Relaxed);
        }
    }
}

pub fn parse_event_filter_set(vals: &[String]) -> Option<HashSet<String>> {
    let mut out: Option<HashSet<String>> = None;
    for v in vals {
        for part in v.split(',') {
            let trimmed = part.trim();
            if trimmed.is_empty() {
                continue;
            }
            out.get_or_insert_with(HashSet::new)
                .insert(trimmed.to_string());
        }
    }
    out
}

pub fn parse_multi_query_params(raw_query: &str) -> HashMap<String, Vec<String>> {
    static EMPTY: OnceLock<HashMap<String, Vec<String>>> = OnceLock::new();
    if raw_query.is_empty() {
        return EMPTY.get_or_init(HashMap::new).clone();
    }
    let mut out: HashMap<String, Vec<String>> = HashMap::new();
    for pair in raw_query.split('&') {
        if pair.is_empty() || pair.contains(';') {
            continue;
        }
        let (k_raw, v_raw) = pair.split_once('=').unwrap_or((pair, ""));
        let (Ok(k), Ok(v)) = (
            crate::stores::percent_decode(k_raw),
            crate::stores::percent_decode(v_raw),
        ) else {
            continue;
        };
        out.entry(k).or_default().push(v);
    }
    out
}
