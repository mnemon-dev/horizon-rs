use crate::error::{ViewError, ViewResult};
use crate::search::view_handle;
use crate::store::ViewStore;
use crate::types::{
    Composition, RegisterViewRequest, ViewSearchItem, ViewSearchSnapshot, ViewSpec, Witness,
    CURRENT_DELIVERY_POLICY_VERSION,
};
use horizon_store::{Reference, Scope};
use rusqlite::params;
use std::collections::BTreeSet;

impl ViewStore {
    pub fn composition(&self, id: &str) -> ViewResult<Composition> {
        if !id.starts_with("question-") || !horizon_safety::view_string(id, 128) {
            return Err(ViewError::Invalid);
        }
        let (state, token, _) = self.load_raw_arc(id)?;
        let Some(ref search) = state.search else {
            return Err(ViewError::Invalid);
        };
        if search.witnesses.is_empty() {
            return Err(ViewError::Invalid);
        }
        Ok(Composition {
            id: id.to_string(),
            task: state.spec.task.clone(),
            revision: token,
            generation: state.serial,
            evidence: search.witnesses.clone(),
        })
    }

    pub(crate) fn reference_items(
        &self,
        refs: &[Witness],
    ) -> ViewResult<(ViewSearchSnapshot, Vec<String>)> {
        let mut snap = ViewSearchSnapshot {
            witnesses: refs.to_vec(),
            ..Default::default()
        };
        let mut sources = BTreeSet::new();
        let mut seen = BTreeSet::new();
        let conn = self.read_conn()?;
        let mut stmt = conn.prepare_cached(
            "SELECT r.source_id,r.content_hash,c.start_byte,c.end_byte FROM hz_evidence e
             JOIN hz_chunks c ON e.chunk_id=c.chunk_id JOIN hz_records r ON r.record_id=c.record_id
             WHERE e.target_kind='thread' AND e.target_id=?1 AND e.chunk_id=?2 AND r.consolidated=1",
        )?;
        for w in refs {
            if !horizon_safety::view_string(&w.thread, 256)
                || !horizon_safety::view_string(&w.chunk, 512)
                || w.hash.len() != 32
            {
                return Err(ViewError::Invalid);
            }
            let row: Result<(String, String, i64, i64), rusqlite::Error> = stmt.query_row(
                params![w.thread, w.chunk],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
            );
            let Ok((src, hash, lo, hi)) = row else {
                return Err(ViewError::stale("source_replaced", ""));
            };
            if src.is_empty() || hash.len() < 32 || &hash[..32] != w.hash.as_str() {
                return Err(ViewError::stale("source_replaced", ""));
            }
            if lo < 0 || hi < 0 {
                return Err(ViewError::Invalid);
            }
            let lo_u = lo as usize;
            let hi_u = hi as usize;
            if (w.start != 0 || w.end != 0)
                && (w.start < lo_u || w.start >= w.end || w.end > hi_u)
            {
                return Err(ViewError::Invalid);
            }
            let id = view_handle("member", w);
            if !seen.insert(id.clone()) {
                return Err(ViewError::Invalid);
            }
            sources.insert(src);
            // Keep the snapshot opaque. The scoped projection supplies readable text.
            snap.items.push(ViewSearchItem {
                id: id.clone(),
                content: w.thread.clone(),
                score: 0.0,
                created_at: String::new(),
            });
            snap.sources.insert(
                id,
                vec![Reference {
                    id: w.chunk.clone(),
                    hash: String::new(),
                }],
            );
        }
        let ids: Vec<String> = sources.into_iter().collect();
        Ok((snap, ids))
    }

    pub fn compose(
        &self,
        mut c: Composition,
        policy: &str,
        mask: bool,
        signature: impl Fn(&ViewSpec) -> String,
    ) -> ViewResult<Composition> {
        if !self.raw.is_unified()
            || self.readonly
            || c.evidence.is_empty()
            || c.evidence.len() > 4096
        {
            return Err(ViewError::Invalid);
        }
        let before = match self.composition(&c.id) {
            Ok(b) => b,
            Err(ViewError::NotFound) => Composition::default(),
            Err(e) => return Err(e),
        };
        let (mut snap, ids) = self.reference_items(&c.evidence)?;
        if before.task == c.task && before.evidence == c.evidence && !before.id.is_empty() {
            return Ok(before);
        }
        if before.revision != c.revision {
            return Err(ViewError::Conflict);
        }
        let spec = ViewSpec {
            id: c.id.clone(),
            task: c.task.clone(),
            scope: Scope {
                source_ids: ids,
                ..Default::default()
            },
            source: "search".to_string(),
            ..Default::default()
        };
        snap.policy = policy.to_string();
        snap.delivery_policy_version = CURRENT_DELIVERY_POLICY_VERSION.to_string();
        snap.built_mask = mask;
        snap.build_signature = signature(&spec);
        let sv = self.stage_build_search(
            RegisterViewRequest {
                spec,
                expected_revision: c.revision.clone(),
                receipt: None,
            },
            true,
            |_spec| Ok(snap.clone()),
        )?;
        let mut conn = self.db.lock_conn()?;
        let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let rv = sv.commit_publish_tx(&tx, "", 32)?;
        tx.commit()?;
        c.generation = rv.generation;
        c.revision = rv.revision;
        Ok(c)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::open_views;
    use horizon_store::{encode_record, open_unified, PutRequest, RecordValue};
    use serde_json::Value as JsonValue;
    use std::fs;

    #[test]
    fn test_compose_shared_witness_cas_and_bounds() {
        let dir = std::env::temp_dir().join(format!("hz-view-compose-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let raw = open_unified(&dir, false).unwrap();
        let v = open_views(&raw, &dir, false).unwrap();

        let text = "a".repeat(120);
        let mut record = RecordValue {
            id: "c".to_string(),
            kind: "memory-record".to_string(),
            title: "record".to_string(),
            content: text[10..].to_string(),
            scope: "global".to_string(),
            state: "active".to_string(),
            signals: 1,
            version: 1,
            created_at: "2026-10-19T00:00:00Z".to_string(),
            updated_at: "2026-10-19T00:00:00Z".to_string(),
            ..Default::default()
        };
        record
            .data
            .insert("sourceId".to_string(), JsonValue::String("s".to_string()));
        record.data.insert(
            "source".to_string(),
            JsonValue::String("session://example".to_string()),
        );
        record
            .data
            .insert("role".to_string(), JsonValue::String("user".to_string()));
        record.data.insert(
            "documentID".to_string(),
            JsonValue::String("doc".to_string()),
        );
        record
            .data
            .insert("start".to_string(), JsonValue::Number(10.into()));
        record
            .data
            .insert("end".to_string(), JsonValue::Number(120.into()));

        let mut doc = record.clone();
        doc.id = "doc".to_string();
        doc.kind = "memory-document".to_string();
        doc.state = "archived".to_string();
        doc.content = text;
        doc.data.remove("documentID");
        doc.data.remove("start");
        doc.data.remove("end");

        raw.put(PutRequest {
            upsert: vec![
                encode_record(&doc, ""),
                encode_record(&record, &record.content),
            ],
            ..Default::default()
        })
        .unwrap();

        let sha = "0123456789abcdef0123456789abcdef";
        {
            let conn = raw.write_db().lock();
            conn.execute_batch(
                "INSERT INTO hz_records(record_id,source_id,content_hash,consolidated) VALUES('r','s','0123456789abcdef0123456789abcdef',1);
                 INSERT OR REPLACE INTO hz_chunks(chunk_id,record_id,start_byte,end_byte) VALUES('c','r',10,120);
                 INSERT INTO hz_evidence VALUES('thread','T1','c');",
            )
            .unwrap();
        }

        let save = |comp: Composition| {
            v.compose(comp, "policy", false, |_spec| "signature".to_string())
        };

        let mut c = Composition {
            id: "question-one".to_string(),
            task: "issue".to_string(),
            revision: String::new(),
            generation: 0,
            evidence: vec![Witness {
                thread: "T1".to_string(),
                chunk: "c".to_string(),
                hash: sha.to_string(),
                start: 12,
                end: 57,
            }],
        };

        let one = save(c.clone()).expect("first compose");
        assert!(!one.revision.is_empty());
        assert!(one.generation >= 1);

        // Idempotent no-op when task and evidence match.
        let retry = save(c.clone()).expect("idempotent retry");
        assert_eq!(one.generation, retry.generation);
        assert_eq!(one.revision, retry.revision);

        // Non-question-* prefix must be rejected.
        let mut bad_prefix = c.clone();
        bad_prefix.id = "other-one".to_string();
        assert!(save(bad_prefix).unwrap_err().is_invalid());

        // Shared witness on a second question-* View succeeds.
        c.id = "question-two".to_string();
        save(c.clone()).expect("second question view");

        // Updating question-one without revision fails with Conflict.
        c.id = one.id.clone();
        c.evidence[0].start = 18;
        assert!(save(c.clone()).unwrap_err().is_conflict());

        // Updating with expected revision succeeds and increments generation.
        c.revision = one.revision.clone();
        let two = save(c.clone()).expect("CAS update");
        assert!(two.generation > one.generation);

        // Out-of-bounds byte ranges -> Invalid; mismatched hash or unlinked thread -> Stale("source_replaced").
        let bad_lo = Witness {
            thread: "T1".to_string(),
            chunk: "c".to_string(),
            hash: sha.to_string(),
            start: 6,
            end: 29,
        };
        let bad_hi = Witness {
            thread: "T1".to_string(),
            chunk: "c".to_string(),
            hash: sha.to_string(),
            start: 10,
            end: 121,
        };
        let bad_hash = Witness {
            thread: "T1".to_string(),
            chunk: "c".to_string(),
            hash: "f".repeat(32),
            start: 12,
            end: 33,
        };
        let bad_thread = Witness {
            thread: "T2".to_string(),
            chunk: "c".to_string(),
            hash: sha.to_string(),
            start: 12,
            end: 33,
        };

        for bad in [bad_lo, bad_hi] {
            c.evidence = vec![bad];
            c.revision = two.revision.clone();
            assert!(save(c.clone()).unwrap_err().is_invalid());
        }
        for stale_w in [bad_hash, bad_thread] {
            c.evidence = vec![stale_w];
            c.revision = two.revision.clone();
            let err = save(c.clone()).unwrap_err();
            assert!(err.is_stale());
            assert_eq!(err.stale_reason(), Some("source_replaced"));
        }

        // Duplicate witness -> Invalid.
        let dup_w = Witness {
            thread: "T1".to_string(),
            chunk: "c".to_string(),
            hash: sha.to_string(),
            start: 18,
            end: 57,
        };
        c.evidence = vec![dup_w.clone(), dup_w];
        c.revision = two.revision.clone();
        assert!(save(c.clone()).unwrap_err().is_invalid());

        let saved = v.composition(&one.id).expect("read composition");
        assert_eq!(saved.generation, two.generation);
        assert_eq!(saved.evidence[0].start, 18);

        v.close().unwrap();
        raw.close().unwrap();
        let _ = fs::remove_dir_all(&dir);
    }
}
