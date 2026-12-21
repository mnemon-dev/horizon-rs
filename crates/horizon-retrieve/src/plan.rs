use crate::agent::{Message, Need, SEARCH_MODE_GROUNDED};
use crate::simple::SimpleRun;
use crate::{CallContext, RetrieveError};
use horizon_llm::count_word;
use horizon_safety::{is_js_space, js_len, js_slice};
use regex::Regex;
use std::sync::LazyLock;

pub(crate) const CUE_PLAN_TOKENS: usize = 400;
pub(crate) const NEED_PLAN_TOKENS: usize = 200;
pub(crate) const REWRITE_TOKENS: usize = 200;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Cue {
    pub text: String,
    pub kind: String,
}

const JS_SPACE: &str =
    r"[\t\n\x0B\x0C\r \u{a0}\u{1680}\u{2000}-\u{200a}\u{2028}\u{2029}\u{202f}\u{205f}\u{3000}\u{feff}]";
const JS_DOT: &str = r"[^\n\r\u{2028}\u{2029}]";

static DATE_LINE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(&format!(
        r"(?i)^{JS_SPACE}*(?:current{JS_SPACE}+)?(?:date|time)(?-u:\b)([^:\n]*):[^\n]*\n"
    ))
    .unwrap()
});

static LIST_MARK: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(&format!(r"^(?:[-*•]|[0-9]+[.)]){JS_SPACE}*")).unwrap());

static NEED_LINE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(&format!(
        r"(?i)^{JS_SPACE}*(?:[-*•]{JS_SPACE}*)?(NEED|ALL){JS_SPACE}*:{JS_SPACE}*({JS_DOT}+)$"
    ))
    .unwrap()
});

pub(crate) fn trim_js(s: &str) -> &str {
    s.trim_matches(is_js_space)
}

pub(crate) fn last_message(dialogue: &[Message]) -> String {
    let mut text = dialogue
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .map(|m| m.text.as_str())
        .unwrap_or("");
    if let Some(caps) = DATE_LINE.captures(text) {
        let m0 = caps.get(0).unwrap();
        let m1 = caps.get(1).unwrap();
        if js_len(m1.as_str()) <= 20 {
            text = &text[m0.end()..];
        }
    }
    trim_js(text).to_string()
}

pub(crate) fn conversation_text(dialogue: &[Message]) -> String {
    let start = dialogue.len().saturating_sub(6);
    dialogue[start..]
        .iter()
        .map(|m| format!("{}: {}", m.role, js_slice(&m.text, 0, 600)))
        .collect::<Vec<_>>()
        .join("\n")
}

fn search_text(mut line: &str) -> String {
    if let Some(m) = LIST_MARK.find(line) {
        line = &line[m.end()..];
    }
    if let Some(first) = line.chars().next() {
        if matches!(first, '"' | '“' | '\'') {
            line = &line[first.len_utf8()..];
        }
    }
    if let Some(last) = line.chars().next_back() {
        if matches!(last, '"' | '”' | '\'') {
            line = &line[..line.len() - last.len_utf8()];
        }
    }
    trim_js(line).to_string()
}

fn fold_prefix<'a>(s: &str, prefixes: &[&'a str]) -> &'a str {
    for &prefix in prefixes {
        if s.len() >= prefix.len()
            && s.as_bytes()[..prefix.len()].eq_ignore_ascii_case(prefix.as_bytes())
        {
            return prefix;
        }
    }
    ""
}

impl SimpleRun {
    pub fn plan(&mut self, ctx: &CallContext) -> Result<Vec<Cue>, RetrieveError> {
        if self
            .agent
            .config
            .view
            .as_ref()
            .is_some_and(|v| v.search_mode == SEARCH_MODE_GROUNDED)
        {
            return self.plan_joint(ctx);
        }
        let (child_ctx, cancel) = ctx.with_cancel();
        let (cues_res, needs_res) = std::thread::scope(|scope| {
            let ctx1 = &child_ctx;
            let cancel1 = &cancel;
            let s1 = &*self;
            let h1 = scope.spawn(move || {
                let res = s1.plan_cues(ctx1);
                if res.is_err() {
                    cancel1.cancel();
                }
                res
            });
            let ctx2 = &child_ctx;
            let cancel2 = &cancel;
            let s2 = &*self;
            let h2 = scope.spawn(move || {
                let res = s2.plan_needs(ctx2);
                if res.is_err() {
                    cancel2.cancel();
                }
                res
            });
            let r1 = h1.join().unwrap_or_else(|_| {
                Err(RetrieveError::Invalid("cue planner panicked".to_string()))
            });
            let r2 = h2.join().unwrap_or_else(|_| {
                Err(RetrieveError::Invalid("need planner panicked".to_string()))
            });
            (r1, r2)
        });
        cancel.cancel();

        if let Err(ref ce) = cues_res {
            if ce.is_canceled() {
                if let Err(ne) = needs_res {
                    return Err(ne);
                }
            }
        }
        let cues = cues_res?;
        let (needs, needless) = needs_res?;
        self.needs = needs;
        self.needless = needless;
        self.tried = cues.iter().map(|c| c.text.clone()).collect();
        Ok(cues)
    }

    pub fn plan_cues(&self, ctx: &CallContext) -> Result<Vec<Cue>, RetrieveError> {
        let mut cues = Vec::new();
        let last = last_message(&self.dialogue);
        if !last.is_empty() {
            cues.push(Cue {
                text: js_slice(&last, 0, 1000).to_string(),
                kind: "message".to_string(),
            });
        }
        let texts = self.agent.prompts();
        let count = texts.number("planner.cues.count").max(0) as usize;
        let count_str = count.to_string();
        let task = texts.text("planner.cues.task", &[("count", count_str.as_str())]);
        let prompt = format!(
            "CONVERSATION:\n{}\n\n{}",
            conversation_text(&self.dialogue),
            task
        );
        let text = self.complete(
            ctx,
            &texts.text("planner.cues.system", &[]),
            &prompt,
            CUE_PLAN_TOKENS,
        )?;
        let lines: Vec<&str> = text
            .split('\n')
            .map(trim_js)
            .filter(|l| !l.is_empty())
            .collect();
        for &line in &lines {
            let prefix = fold_prefix(line, &["NOTE:", "MEMORY:"]);
            if !prefix.is_empty() {
                let note = trim_js(&line[prefix.len()..]);
                if !note.is_empty() {
                    cues.push(Cue {
                        text: js_slice(note, 0, 300).to_string(),
                        kind: "note".to_string(),
                    });
                }
                break;
            }
        }
        let mut searches = 0usize;
        for &line in &lines {
            if searches == count {
                break;
            }
            if !fold_prefix(line, &["NOTE:", "MEMORY:", "KIND:"]).is_empty() {
                continue;
            }
            let word = search_text(line);
            let wlen = js_len(&word);
            if (2..=120).contains(&wlen) {
                cues.push(Cue {
                    text: word,
                    kind: "search".to_string(),
                });
                searches += 1;
            }
        }
        Ok(cues)
    }

    pub fn plan_needs(&self, ctx: &CallContext) -> Result<(Vec<Need>, bool), RetrieveError> {
        let texts = self.agent.prompts();
        let count = texts.number("planner.needs.count");
        let word = count_word(count);
        let task = texts.text("planner.needs.task", &[("count", word.as_str())]);
        let prompt = format!(
            "CONVERSATION:\n{}\n\n{}",
            conversation_text(&self.dialogue),
            task
        );
        let text = self.complete(
            ctx,
            &texts.text("planner.needs.system", &[]),
            &prompt,
            NEED_PLAN_TOKENS,
        )?;
        let max_count = count.max(0) as usize;
        let mut needs = Vec::new();
        for line in text.split('\n') {
            if needs.len() >= max_count {
                break;
            }
            if let Some(caps) = NEED_LINE.captures(line) {
                needs.push(Need {
                    text: js_slice(trim_js(&caps[2]), 0, 200).to_string(),
                    all: caps[1].eq_ignore_ascii_case("ALL"),
                    covered: false,
                    has_evidence: false,
                    evaluated: false,
                });
            }
        }
        if needs.is_empty() {
            Ok((
                vec![Need {
                    text: js_slice(&last_message(&self.dialogue), 0, 200).to_string(),
                    all: false,
                    covered: false,
                    has_evidence: false,
                    evaluated: false,
                }],
                true,
            ))
        } else {
            Ok((needs, false))
        }
    }

    pub fn rewrite(&mut self, ctx: &CallContext, lost: &[Need]) -> Result<Vec<Cue>, RetrieveError> {
        let tried: Vec<String> = self
            .tried
            .iter()
            .map(|t| format!("- {}", js_slice(t, 0, 200)))
            .collect();
        let missing: Vec<String> = lost.iter().map(|n| format!("- {}", n.text)).collect();
        let texts = self.agent.prompts();
        let prompt = format!(
            "CONVERSATION:\n{}\n\nSEARCHES ALREADY RUN:\n{}\n\nNOT FOUND YET:\n{}\n\n{}",
            conversation_text(&self.dialogue),
            tried.join("\n"),
            missing.join("\n"),
            texts.text("planner.rewrite.task", &[])
        );
        let text = self.complete(
            ctx,
            &texts.text("planner.rewrite.system", &[]),
            &prompt,
            REWRITE_TOKENS,
        )?;
        let mut cues = Vec::new();
        for line in text.split('\n') {
            if cues.len() >= lost.len() {
                break;
            }
            let word = search_text(trim_js(line));
            let n = js_len(&word);
            if (2..=120).contains(&n) && fold_prefix(&word, &["NOT FOUND", "SEARCHES"]).is_empty()
            {
                self.tried.push(word.clone());
                cues.push(Cue {
                    text: word,
                    kind: "search".to_string(),
                });
            }
        }
        Ok(cues)
    }
}
