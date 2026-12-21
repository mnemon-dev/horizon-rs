use std::collections::{HashMap, VecDeque};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::Arc;

use horizon_llm::CallContext;
use horizon_store::{tenant_exists, views_exist, RuntimeHandle, Store};
use horizon_view::{open_views, ViewResult, ViewStore};
use parking_lot::{Condvar, Mutex, MutexGuard};

use crate::intel_bridge::Agent;
use crate::stores::user_key;

pub const ERR_CLOSING_MSG: &str = "server is shutting down";

pub type OpenUserFn =
    Arc<dyn Fn(&Path) -> Result<(Arc<Store>, Arc<Agent>, RuntimeHandle), String> + Send + Sync>;

struct EntryReadyState {
    ready: bool,
    result: Option<Result<(Arc<Store>, Arc<Agent>), String>>,
}

struct EntryLifecycle {
    refs: usize,
    evicted: bool,
}

pub struct UserEntry {
    key: String,
    dir: PathBuf,
    ready_mu: Mutex<EntryReadyState>,
    ready_cv: Condvar,
    stop_handle: Mutex<Option<RuntimeHandle>>,
    views: Mutex<Option<ViewStore>>,
    lifecycle: Mutex<EntryLifecycle>,
    closed: AtomicBool,
    pub writes: Mutex<()>,
    pub view_writes: Mutex<()>,
    pub waiting: AtomicI32,
}

impl UserEntry {
    fn new(key: String, dir: PathBuf) -> Arc<Self> {
        Arc::new(Self {
            key,
            dir,
            ready_mu: Mutex::new(EntryReadyState {
                ready: false,
                result: None,
            }),
            ready_cv: Condvar::new(),
            stop_handle: Mutex::new(None),
            views: Mutex::new(None),
            lifecycle: Mutex::new(EntryLifecycle {
                refs: 1,
                evicted: false,
            }),
            closed: AtomicBool::new(false),
            writes: Mutex::new(()),
            view_writes: Mutex::new(()),
            waiting: AtomicI32::new(0),
        })
    }

    pub fn key(&self) -> &str {
        &self.key
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn store(&self) -> Arc<Store> {
        let g = self.ready_mu.lock();
        g.result
            .as_ref()
            .and_then(|r| r.as_ref().ok())
            .map(|(st, _)| Arc::clone(st))
            .expect("UserEntry::store called on ready entry")
    }

    pub fn agent(&self) -> Arc<Agent> {
        let g = self.ready_mu.lock();
        g.result
            .as_ref()
            .and_then(|r| r.as_ref().ok())
            .map(|(_, ag)| Arc::clone(ag))
            .expect("UserEntry::agent called on ready entry")
    }

    pub fn lock_writes(&self) -> MutexGuard<'_, ()> {
        self.waiting.fetch_add(1, Ordering::SeqCst);
        let guard = self.writes.lock();
        self.waiting.fetch_sub(1, Ordering::SeqCst);
        guard
    }

    pub fn open_views(&self, create_if_missing: bool) -> ViewResult<Option<ViewStore>> {
        let mut vg = self.views.lock();
        if let Some(ref vs) = *vg {
            return Ok(Some(vs.clone()));
        }
        if !create_if_missing && !views_exist(&self.dir) {
            return Ok(None);
        }
        let store = self.store();
        let vs = open_views(&store, &self.dir, false)?;
        *vg = Some(vs.clone());
        Ok(Some(vs))
    }

    fn wait_ready(&self, ctx: &CallContext) -> Result<(), String> {
        let mut g = self.ready_mu.lock();
        while !g.ready {
            if let Some(err) = ctx.err() {
                return Err(err.to_string());
            }
            self.ready_cv
                .wait_for(&mut g, std::time::Duration::from_millis(20));
        }
        match &g.result {
            Some(Ok(_)) => Ok(()),
            Some(Err(e)) => Err(e.clone()),
            None => Err("store open did not produce a result".to_string()),
        }
    }

    fn close_resources(&self) {
        if self.closed.swap(true, Ordering::SeqCst) {
            return;
        }
        if let Some(stop) = self.stop_handle.lock().take() {
            stop.stop();
        }
        if let Some(vs) = self.views.lock().take() {
            let _ = vs.close();
        }
        let pair = {
            let g = self.ready_mu.lock();
            g.result.as_ref().and_then(|r| r.as_ref().ok()).cloned()
        };
        if let Some((store, agent)) = pair {
            let _ = agent.close();
            let _ = store.close();
        }
    }
}

impl Drop for UserEntry {
    fn drop(&mut self) {
        self.close_resources();
    }
}

struct RegistryInner {
    entries: HashMap<String, Arc<UserEntry>>,
    lru: VecDeque<String>, // front = most recently used
    closing: bool,
}

pub struct Registry {
    root: PathBuf,
    limit: usize,
    open_user: OpenUserFn,
    mu: Mutex<RegistryInner>,
}

impl Registry {
    pub fn new(root: PathBuf, limit: usize, open_user: OpenUserFn) -> Arc<Self> {
        Arc::new(Self {
            root,
            limit: limit.max(1),
            open_user,
            mu: Mutex::new(RegistryInner {
                entries: HashMap::new(),
                lru: VecDeque::new(),
                closing: false,
            }),
        })
    }

    pub fn dir(&self, key: &str) -> PathBuf {
        self.root.join("users").join(key)
    }

    pub fn acquire(
        &self,
        ctx: &CallContext,
        user_id: &str,
        create: bool,
    ) -> Result<Option<Arc<UserEntry>>, String> {
        self.acquire_key(ctx, &user_key(user_id), create)
    }

    pub fn acquire_key(
        &self,
        ctx: &CallContext,
        key: &str,
        create: bool,
    ) -> Result<Option<Arc<UserEntry>>, String> {
        if !create && !self.cached(key) && !tenant_exists(self.dir(key)) {
            return Ok(None);
        }

        let (entry, is_leader, victims) = {
            let mut g = self.mu.lock();
            if g.closing {
                return Err(ERR_CLOSING_MSG.to_string());
            }
            if let Some(existing) = g.entries.get(key) {
                let entry = Arc::clone(existing);
                entry.lifecycle.lock().refs += 1;
                Self::touch_lru(&mut g.lru, key);
                (entry, false, Vec::new())
            } else {
                let entry = UserEntry::new(key.to_string(), self.dir(key));
                g.lru.push_front(key.to_string());
                g.entries.insert(key.to_string(), Arc::clone(&entry));
                let victims = Self::evict_locked(&mut g, self.limit);
                (entry, true, victims)
            }
        };

        close_entries(victims);

        if !is_leader {
            if let Err(e) = entry.wait_ready(ctx) {
                self.release(&entry);
                return Err(e);
            }
            return Ok(Some(entry));
        }

        let open_res = self.open_key(key);
        let err_opt = match open_res {
            Ok((store, agent, stop)) => {
                *entry.stop_handle.lock() = Some(stop);
                let mut rg = entry.ready_mu.lock();
                rg.result = Some(Ok((store, agent)));
                rg.ready = true;
                entry.ready_cv.notify_all();
                None
            }
            Err(e) => {
                {
                    let mut g = self.mu.lock();
                    Self::remove_entry_locked(&mut g, &entry);
                }
                let mut rg = entry.ready_mu.lock();
                rg.result = Some(Err(e.clone()));
                rg.ready = true;
                entry.ready_cv.notify_all();
                Some(e)
            }
        };

        if let Some(e) = err_opt {
            self.release(&entry);
            return Err(e);
        }
        Ok(Some(entry))
    }

    fn open_key(&self, key: &str) -> Result<(Arc<Store>, Arc<Agent>, RuntimeHandle), String> {
        let dir = self.dir(key);
        match catch_unwind(AssertUnwindSafe(|| (self.open_user)(&dir))) {
            Ok(res) => res,
            Err(payload) => {
                let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                    (*s).to_string()
                } else if let Some(s) = payload.downcast_ref::<String>() {
                    s.clone()
                } else {
                    "unknown panic".to_string()
                };
                Err(format!("opening the store panicked: {msg}"))
            }
        }
    }

    pub fn release(&self, entry: &Arc<UserEntry>) {
        let victims = {
            let mut g = self.mu.lock();
            let should_close_evicted = {
                let mut lc = entry.lifecycle.lock();
                lc.refs = lc.refs.saturating_sub(1);
                lc.evicted && lc.refs == 0 && !entry.closed.load(Ordering::SeqCst)
            };
            let mut victims = Self::evict_locked(&mut g, self.limit);
            if should_close_evicted {
                victims.push(Arc::clone(entry));
            }
            victims
        };
        close_entries(victims);
    }

    fn touch_lru(lru: &mut VecDeque<String>, key: &str) {
        if let Some(pos) = lru.iter().position(|k| k == key) {
            lru.remove(pos);
        }
        lru.push_front(key.to_string());
    }

    fn remove_entry_locked(g: &mut RegistryInner, entry: &Arc<UserEntry>) {
        let mut lc = entry.lifecycle.lock();
        if lc.evicted {
            return;
        }
        lc.evicted = true;
        drop(lc);
        if g.entries
            .get(entry.key())
            .is_some_and(|cur| Arc::ptr_eq(cur, entry))
        {
            g.entries.remove(entry.key());
            if let Some(pos) = g.lru.iter().position(|k| k == entry.key()) {
                g.lru.remove(pos);
            }
        }
    }

    fn remove_key_locked(g: &mut RegistryInner, key: &str) -> Option<Arc<UserEntry>> {
        if let Some(pos) = g.lru.iter().position(|k| k == key) {
            g.lru.remove(pos);
        }
        if let Some(entry) = g.entries.remove(key) {
            entry.lifecycle.lock().evicted = true;
            Some(entry)
        } else {
            None
        }
    }

    fn evict_locked(g: &mut RegistryInner, limit: usize) -> Vec<Arc<UserEntry>> {
        let mut victims = Vec::new();
        if g.entries.len() <= limit {
            return victims;
        }
        let mut idx = g.lru.len();
        while idx > 0 && g.entries.len() > limit {
            idx -= 1;
            let key = g.lru[idx].clone();
            let idle = g
                .entries
                .get(&key)
                .is_some_and(|e| e.lifecycle.lock().refs == 0);
            if idle {
                if let Some(entry) = Self::remove_key_locked(g, &key) {
                    if !entry.closed.load(Ordering::SeqCst) {
                        victims.push(entry);
                    }
                }
            }
        }
        victims
    }

    pub fn cached(&self, key: &str) -> bool {
        self.mu.lock().entries.contains_key(key)
    }

    pub fn is_open(&self, key: &str) -> bool {
        self.cached(key)
    }

    pub fn open_count(&self) -> usize {
        self.mu.lock().entries.len()
    }

    pub fn close(&self) {
        let victims = {
            let mut g = self.mu.lock();
            g.closing = true;
            g.lru.clear();
            let mut victims = Vec::new();
            for (_, entry) in g.entries.drain() {
                let mut lc = entry.lifecycle.lock();
                lc.evicted = true;
                if lc.refs == 0 && !entry.closed.load(Ordering::SeqCst) {
                    drop(lc);
                    victims.push(entry);
                }
            }
            victims
        };
        close_entries(victims);
    }
}

pub struct UserHold {
    registry: Arc<Registry>,
    pub entry: Arc<UserEntry>,
}

impl UserHold {
    pub fn new(registry: Arc<Registry>, entry: Arc<UserEntry>) -> Self {
        Self { registry, entry }
    }
}

impl std::ops::Deref for UserHold {
    type Target = Arc<UserEntry>;
    fn deref(&self) -> &Self::Target {
        &self.entry
    }
}

impl Drop for UserHold {
    fn drop(&mut self) {
        self.registry.release(&self.entry);
    }
}

fn close_entries(entries: Vec<Arc<UserEntry>>) {
    for entry in entries {
        entry.close_resources();
    }
}
