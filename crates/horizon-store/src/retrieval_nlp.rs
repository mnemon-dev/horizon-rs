use crate::bm25::is_han_rune;
use crate::error::{StoreError, StoreResult};
use crate::types::{EntityMode, Intent};
use regex::Regex;
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

pub fn valid_entity_mode(mode: &str) -> bool {
    EntityMode::parse(mode).is_some()
}

fn is_stopword(w: &str) -> bool {
    matches!(
        w,
        "a" | "an"
            | "the"
            | "is"
            | "are"
            | "was"
            | "were"
            | "be"
            | "been"
            | "being"
            | "have"
            | "has"
            | "had"
            | "do"
            | "does"
            | "did"
            | "will"
            | "would"
            | "could"
            | "should"
            | "may"
            | "might"
            | "shall"
            | "can"
            | "to"
            | "of"
            | "in"
            | "for"
            | "on"
            | "with"
            | "at"
            | "by"
            | "from"
            | "as"
            | "into"
            | "about"
            | "that"
            | "this"
            | "it"
            | "its"
            | "or"
            | "and"
            | "but"
            | "if"
            | "not"
            | "no"
            | "so"
            | "up"
            | "out"
            | "than"
            | "then"
            | "too"
            | "very"
            | "just"
            | "also"
            | "more"
            | "some"
            | "any"
            | "all"
            | "each"
            | "i"
            | "me"
            | "my"
            | "we"
            | "you"
            | "your"
            | "he"
            | "she"
            | "they"
            | "them"
            | "his"
            | "her"
            | "our"
            | "their"
            | "what"
            | "which"
            | "who"
            | "how"
            | "when"
            | "where"
    )
}

fn unicode_letter_or_digit_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^[\p{L}\p{Nd}]$").expect("valid unicode letter/digit regex"))
}

fn is_unicode_letter_or_digit(r: char) -> bool {
    if r.is_ascii() {
        return r.is_ascii_alphanumeric();
    }
    let mut buf = [0u8; 4];
    unicode_letter_or_digit_re().is_match(r.encode_utf8(&mut buf))
}

#[inline]
fn push_go_lower_char(out: &mut String, r: char) {
    if r == '\u{0130}' {
        out.push('i');
    } else {
        for lc in r.to_lowercase() {
            out.push(lc);
        }
    }
}

fn emit_word(tokens: &mut HashSet<String>, word: &str) {
    if !word.is_empty() && !is_stopword(word) && !tokens.contains(word) {
        tokens.insert(word.to_string());
    }
}

pub fn tokenize(text: &str) -> HashSet<String> {
    let mut tokens = HashSet::with_capacity((text.len() / 6 + 4).min(64));
    add_tokens(&mut tokens, text);
    tokens
}

pub fn add_tokens(tokens: &mut HashSet<String>, text: &str) {
    let bytes = text.as_bytes();
    let n = bytes.len();
    if n == 0 {
        return;
    }
    let mut mixed = String::new();
    let mut i = 0;

    while i < n {
        let b = bytes[i];
        if b < 0x80 {
            if b.is_ascii_alphanumeric() {
                let start = i;
                let mut has_upper = b.is_ascii_uppercase();
                i += 1;
                while i < n && bytes[i] < 0x80 {
                    let c = bytes[i];
                    if c.is_ascii_lowercase() || c.is_ascii_digit() {
                        i += 1;
                    } else if c.is_ascii_uppercase() {
                        has_upper = true;
                        i += 1;
                    } else {
                        break;
                    }
                }
                if i < n && bytes[i] >= 0x80 {
                    let r = text[i..].chars().next().expect("valid utf8");
                    if !is_han_rune(r) && is_unicode_letter_or_digit(r) {
                        mixed.clear();
                        for &c in &bytes[start..i] {
                            mixed.push(c.to_ascii_lowercase() as char);
                        }
                        push_go_lower_char(&mut mixed, r);
                        i += r.len_utf8();
                        i = scan_mixed_unicode_word(text, i, &mut mixed, tokens);
                        continue;
                    }
                }
                if !has_upper {
                    emit_word(tokens, &text[start..i]);
                } else {
                    mixed.clear();
                    for &c in &bytes[start..i] {
                        mixed.push(c.to_ascii_lowercase() as char);
                    }
                    emit_word(tokens, &mixed);
                }
                continue;
            }
            i += 1;
            continue;
        }

        let r = text[i..].chars().next().expect("valid utf8");
        let w = r.len_utf8();
        if is_han_rune(r) {
            let first_start = i;
            let mut prev_start = i;
            i += w;
            let first_end = i;
            let mut run_len = 1usize;
            while i < n {
                if bytes[i] < 0xE2 {
                    break;
                }
                let nr = text[i..].chars().next().expect("valid utf8");
                if !is_han_rune(nr) {
                    break;
                }
                let cur_start = i;
                i += nr.len_utf8();
                let bigram = &text[prev_start..i];
                if !tokens.contains(bigram) {
                    tokens.insert(bigram.to_string());
                }
                prev_start = cur_start;
                run_len += 1;
            }
            if run_len == 1 {
                let single = &text[first_start..first_end];
                if !tokens.contains(single) {
                    tokens.insert(single.to_string());
                }
            }
            continue;
        }

        if is_unicode_letter_or_digit(r) {
            mixed.clear();
            push_go_lower_char(&mut mixed, r);
            i += w;
            i = scan_mixed_unicode_word(text, i, &mut mixed, tokens);
            continue;
        }
        i += w;
    }
}

fn scan_mixed_unicode_word(
    text: &str,
    mut i: usize,
    mb: &mut String,
    tokens: &mut HashSet<String>,
) -> usize {
    let bytes = text.as_bytes();
    let n = bytes.len();
    while i < n {
        let b = bytes[i];
        if b < 0x80 {
            if b.is_ascii_lowercase() || b.is_ascii_digit() {
                mb.push(b as char);
                i += 1;
                continue;
            }
            if b.is_ascii_uppercase() {
                mb.push((b + (b'a' - b'A')) as char);
                i += 1;
                continue;
            }
            break;
        }
        let r = text[i..].chars().next().expect("valid utf8");
        if is_han_rune(r) || !is_unicode_letter_or_digit(r) {
            break;
        }
        push_go_lower_char(mb, r);
        i += r.len_utf8();
    }
    emit_word(tokens, mb);
    i
}

fn is_tech_dict_word(w: &str) -> bool {
    matches!(
        w,
        "Go" | "Rust"
            | "Python"
            | "Java"
            | "Kotlin"
            | "Swift"
            | "Ruby"
            | "Elixir"
            | "Zig"
            | "Lua"
            | "Dart"
            | "Scala"
            | "Perl"
            | "Haskell"
            | "OCaml"
            | "Julia"
            | "Clojure"
            | "JavaScript"
            | "TypeScript"
            | "React"
            | "Vue"
            | "Angular"
            | "Svelte"
            | "Next"
            | "Nuxt"
            | "Node"
            | "Deno"
            | "Bun"
            | "Vite"
            | "Webpack"
            | "SQLite"
            | "PostgreSQL"
            | "Postgres"
            | "MySQL"
            | "Redis"
            | "MongoDB"
            | "DynamoDB"
            | "Cassandra"
            | "Qdrant"
            | "Milvus"
            | "Chroma"
            | "Pinecone"
            | "Neo4j"
            | "Weaviate"
            | "Elasticsearch"
            | "Docker"
            | "Kubernetes"
            | "Terraform"
            | "Ansible"
            | "Nginx"
            | "Caddy"
            | "Kafka"
            | "RabbitMQ"
            | "AWS"
            | "GCP"
            | "Azure"
            | "Vercel"
            | "Netlify"
            | "Cloudflare"
            | "Supabase"
            | "Firebase"
            | "Ollama"
            | "OpenAI"
            | "Claude"
            | "Anthropic"
            | "PyTorch"
            | "TensorFlow"
            | "LangChain"
            | "LlamaIndex"
            | "FAISS"
            | "Hugging"
            | "Git"
            | "GitHub"
            | "GitLab"
            | "Cobra"
            | "FastAPI"
            | "Flask"
            | "Django"
            | "Rails"
            | "Spring"
            | "Express"
            | "Gin"
            | "Echo"
            | "Fiber"
            | "Pytest"
            | "Jest"
            | "Vitest"
            | "gRPC"
            | "GraphQL"
            | "WebSocket"
            | "OAuth"
            | "JWT"
            | "YAML"
            | "TOML"
            | "Protobuf"
            | "MAGMA"
            | "MCP"
            | "RLM"
    )
}

fn is_acronym_stopword(w: &str) -> bool {
    matches!(
        w,
        "IN" | "ON"
            | "AT"
            | "TO"
            | "BY"
            | "OR"
            | "AN"
            | "IF"
            | "IS"
            | "IT"
            | "OF"
            | "AS"
            | "DO"
            | "NO"
            | "SO"
            | "UP"
            | "WE"
            | "HE"
            | "MY"
            | "BE"
            | "GO"
            | "THE"
            | "AND"
            | "FOR"
            | "ARE"
            | "BUT"
            | "NOT"
            | "YOU"
            | "ALL"
            | "CAN"
            | "HER"
            | "WAS"
            | "ONE"
            | "OUR"
            | "OUT"
            | "HAS"
            | "HAD"
            | "HOW"
            | "MAN"
            | "NEW"
            | "NOW"
            | "OLD"
            | "SEE"
            | "WAY"
            | "MAY"
            | "SAY"
            | "SHE"
            | "TWO"
            | "USE"
            | "BOY"
            | "DID"
            | "GET"
            | "HIM"
            | "HIS"
            | "LET"
            | "PUT"
            | "TOP"
            | "TOO"
            | "ANY"
    )
}

#[inline]
fn is_regex_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

#[inline]
fn is_path_body_byte(b: u8) -> bool {
    is_regex_word_byte(b) || b == b'.' || b == b'/' || b == b'-'
}

fn is_camel_case_word(tok: &str) -> bool {
    let b = tok.as_bytes();
    if b.len() < 4 || !b[0].is_ascii_uppercase() || !b[1].is_ascii_lowercase() {
        return false;
    }
    let mut segs = 1usize;
    let mut i = 2;
    while i < b.len() {
        let c = b[i];
        if c.is_ascii_lowercase() {
            i += 1;
            continue;
        }
        if c.is_ascii_uppercase() {
            if i + 1 >= b.len() || !b[i + 1].is_ascii_lowercase() {
                return false;
            }
            segs += 1;
            i += 2;
            continue;
        }
        return false;
    }
    segs >= 2
}

fn is_all_caps_2_to_6(tok: &str) -> bool {
    let b = tok.as_bytes();
    (2..=6).contains(&b.len()) && b.iter().all(|c| c.is_ascii_uppercase())
}

fn is_wide_cap_token(tok: &str) -> bool {
    let b = tok.as_bytes();
    b.len() >= 2 && b[0].is_ascii_uppercase() && b[1..].iter().all(|c| c.is_ascii_alphanumeric())
}

#[inline]
fn is_url_stop_byte(b: u8) -> bool {
    matches!(
        b,
        b'\t' | b'\n' | b'\x0c' | b'\r' | b' ' | b'"' | b'\'' | b'<' | b'>' | b')'
    )
}

fn file_path_entity_pattern() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    // `(?-u)` ensures `\w` and `\s` match Go `regexp`'s ASCII `\w` and `\s` 1:1.
    RE.get_or_init(|| {
        Regex::new(r#"(?-u)(?:^|[\s"'(])([.\w/-]+\.\w{1,10})(?:[\s"'),.]|$)"#)
            .expect("valid file path regex")
    })
}

pub fn extract_entities(text: &str) -> Vec<String> {
    extract_entities_core(text, None)
}

pub fn extract_entities_indexed(text: &str, known_entities: &HashMap<String, bool>) -> Vec<String> {
    extract_entities_core(text, Some(known_entities))
}

fn extract_entities_core(
    text: &str,
    known_entities: Option<&HashMap<String, bool>>,
) -> Vec<String> {
    let bytes = text.as_bytes();
    let n = bytes.len();
    if n == 0 {
        return Vec::new();
    }
    let known = known_entities.filter(|m| !m.is_empty());

    let mut camels: Vec<&str> = Vec::new();
    let mut caps: Vec<&str> = Vec::new();
    let mut dicts: Vec<&str> = Vec::new();
    let mut wides: Vec<&str> = Vec::new();
    let mut known_words: Vec<&str> = Vec::new();

    let mut has_dot_word = false;
    let mut has_http = false;
    let mut has_at_word = false;
    let mut has_cjk_quote = false;

    let mut i = 0;
    while i < n {
        let b = bytes[i];
        if is_regex_word_byte(b) {
            if b == b'h' && !has_http && i + 8 <= n {
                if text[i..].starts_with("http://") && !is_url_stop_byte(bytes[i + 7]) {
                    has_http = true;
                } else if i + 9 <= n
                    && text[i..].starts_with("https://")
                    && !is_url_stop_byte(bytes[i + 8])
                {
                    has_http = true;
                }
            }
            let w_start = i;
            let mut has_underscore = b == b'_';
            i += 1;
            while i < n && is_regex_word_byte(bytes[i]) {
                if bytes[i] == b'_' {
                    has_underscore = true;
                }
                if bytes[i] == b'h' && !has_http && i + 8 <= n {
                    if text[i..].starts_with("http://") && !is_url_stop_byte(bytes[i + 7]) {
                        has_http = true;
                    } else if i + 9 <= n
                        && text[i..].starts_with("https://")
                        && !is_url_stop_byte(bytes[i + 8])
                    {
                        has_http = true;
                    }
                }
                i += 1;
            }
            let tok = &text[w_start..i];
            if !has_underscore {
                if is_camel_case_word(tok) {
                    camels.push(tok);
                } else if is_all_caps_2_to_6(tok) && !is_acronym_stopword(tok) {
                    caps.push(tok);
                }
                if is_tech_dict_word(tok) {
                    dicts.push(tok);
                }
                if let Some(km) = known {
                    if is_wide_cap_token(tok)
                        && !is_acronym_stopword(tok)
                        && km.get(tok).copied().unwrap_or(false)
                    {
                        wides.push(tok);
                    }
                    if !is_acronym_stopword(tok) && km.get(tok).copied().unwrap_or(false) {
                        known_words.push(tok);
                    }
                }
            } else {
                let mut sub_start = w_start;
                for k in w_start..=i {
                    if k == i || bytes[k] == b'_' {
                        if k > sub_start {
                            let sub = &text[sub_start..k];
                            if is_tech_dict_word(sub) {
                                dicts.push(sub);
                            }
                            if let Some(km) = known {
                                if !is_acronym_stopword(sub)
                                    && km.get(sub).copied().unwrap_or(false)
                                {
                                    known_words.push(sub);
                                }
                            }
                        }
                        sub_start = k + 1;
                    }
                }
            }
            continue;
        }

        match b {
            b'.' => {
                if !has_dot_word
                    && i > 0
                    && is_path_body_byte(bytes[i - 1])
                    && i + 1 < n
                    && is_regex_word_byte(bytes[i + 1])
                {
                    has_dot_word = true;
                }
            }
            b'@' => {
                if !has_at_word && i + 2 < n {
                    let c1 = bytes[i + 1];
                    if (c1.is_ascii_alphabetic() || c1 == b'_') && is_regex_word_byte(bytes[i + 2])
                    {
                        has_at_word = true;
                    }
                }
            }
            0xE3 => {
                if !has_cjk_quote
                    && i + 2 < n
                    && bytes[i + 1] == 0x80
                    && (bytes[i + 2] == 0x8A || bytes[i + 2] == 0x8C)
                {
                    has_cjk_quote = true;
                }
            }
            _ => {}
        }
        i += 1;
    }

    let total_cand = camels.len() + caps.len() + dicts.len() + wides.len() + known_words.len();
    if total_cand == 0 && !has_dot_word && !has_http && !has_at_word && !has_cjk_quote {
        return Vec::new();
    }

    let mut seen: HashSet<String> = HashSet::with_capacity(total_cand + 4);
    let mut entities: Vec<String> = Vec::with_capacity(total_cand + 4);
    fn push_entity(e: &str, seen: &mut HashSet<String>, entities: &mut Vec<String>) {
        if e.is_empty() || is_acronym_stopword(e) || seen.contains(e) {
            return;
        }
        seen.insert(e.to_string());
        entities.push(e.to_string());
    }

    for e in camels {
        push_entity(e, &mut seen, &mut entities);
    }
    for e in caps {
        push_entity(e, &mut seen, &mut entities);
    }
    if has_dot_word {
        for cap in file_path_entity_pattern().captures_iter(text) {
            if let Some(m) = cap.get(1) {
                push_entity(m.as_str(), &mut seen, &mut entities);
            }
        }
    }
    if has_http {
        scan_url_entities(text, &mut |e| push_entity(e, &mut seen, &mut entities));
    }
    if has_at_word {
        scan_mention_entities(text, &mut |e| push_entity(e, &mut seen, &mut entities));
    }
    if has_cjk_quote {
        scan_cjk_quote_entities(text, &mut |e| push_entity(e, &mut seen, &mut entities));
    }
    for word in dicts {
        if !seen.contains(word) {
            seen.insert(word.to_string());
            entities.push(word.to_string());
        }
    }
    if known.is_some() {
        for cand in wides {
            push_entity(cand, &mut seen, &mut entities);
        }
        for word in known_words {
            push_entity(word, &mut seen, &mut entities);
        }
    }
    entities
}

fn scan_url_entities(text: &str, add: &mut impl FnMut(&str)) {
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut i = 0;
    while i < n {
        let Some(rel) = text[i..].find("http") else {
            return;
        };
        let start = i + rel;
        let body_start = if start + 7 < n
            && text[start..].starts_with("http://")
            && !is_url_stop_byte(bytes[start + 7])
        {
            Some(start + 7)
        } else if start + 8 < n
            && text[start..].starts_with("https://")
            && !is_url_stop_byte(bytes[start + 8])
        {
            Some(start + 8)
        } else {
            None
        };
        let Some(bs) = body_start else {
            i = start + 4;
            continue;
        };
        let mut end = bs + 1;
        while end < n && !is_url_stop_byte(bytes[end]) {
            end += 1;
        }
        add(&text[start..end]);
        i = end;
    }
}

fn scan_mention_entities(text: &str, add: &mut impl FnMut(&str)) {
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut i = 0;
    while i < n {
        let Some(rel) = text[i..].find('@') else {
            return;
        };
        let at = i + rel;
        if at + 2 < n {
            let c1 = bytes[at + 1];
            if (c1.is_ascii_alphabetic() || c1 == b'_') && is_regex_word_byte(bytes[at + 2]) {
                let mut end = at + 3;
                while end < n && is_regex_word_byte(bytes[end]) {
                    end += 1;
                }
                add(&text[at + 1..end]);
                i = end;
                continue;
            }
        }
        i = at + 1;
    }
}

fn scan_cjk_quote_entities(text: &str, add: &mut impl FnMut(&str)) {
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut i = 0;
    while i + 5 < n {
        if bytes[i] == 0xE3 && bytes[i + 1] == 0x80 && (bytes[i + 2] == 0x8A || bytes[i + 2] == 0x8C)
        {
            let content_start = i + 3;
            let mut close_pos = None;
            let mut j = content_start;
            while j + 2 < n {
                if bytes[j] == 0xE3
                    && bytes[j + 1] == 0x80
                    && (bytes[j + 2] == 0x8B || bytes[j + 2] == 0x8D)
                {
                    close_pos = Some(j);
                    break;
                }
                j += 1;
            }
            let Some(cp) = close_pos else {
                return;
            };
            if cp > content_start {
                add(&text[content_start..cp]);
            }
            i = cp + 3;
            continue;
        }
        i += 1;
    }
}

pub fn split_words(text: &str) -> Vec<String> {
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut out = Vec::with_capacity((n / 5 + 1).min(64));
    let mut i = 0;
    while i < n {
        if bytes[i].is_ascii_alphanumeric() {
            let start = i;
            i += 1;
            while i < n && bytes[i].is_ascii_alphanumeric() {
                i += 1;
            }
            out.push(text[start..i].to_string());
        } else {
            i += 1;
        }
    }
    out
}

pub fn merge_entities(provided: &[String], extracted: &[String]) -> Vec<String> {
    let cap_hint = provided.len() + extracted.len();
    if cap_hint == 0 {
        return Vec::new();
    }
    let mut seen = HashSet::with_capacity(cap_hint);
    let mut merged = Vec::with_capacity(cap_hint);
    for e in provided.iter().chain(extracted.iter()) {
        if !e.is_empty() && seen.insert(e.clone()) {
            merged.push(e.clone());
        }
    }
    merged
}

pub fn resolve_entities(content: &str, provided: &[String], mode: EntityMode) -> Vec<String> {
    resolve_entities_indexed(content, provided, mode, &HashMap::new())
}

pub fn resolve_entities_indexed(
    content: &str,
    provided: &[String],
    mode: EntityMode,
    known_entities: &HashMap<String, bool>,
) -> Vec<String> {
    match mode {
        EntityMode::Provided => merge_entities(provided, &[]),
        EntityMode::Auto => merge_entities(&[], &extract_entities_indexed(content, known_entities)),
        EntityMode::Merge => {
            merge_entities(provided, &extract_entities_indexed(content, known_entities))
        }
    }
}

pub fn intent_from_str(s: &str) -> StoreResult<Intent> {
    match s.trim().to_ascii_uppercase().as_str() {
        "WHY" => Ok(Intent::Why),
        "WHEN" => Ok(Intent::When),
        "ENTITY" => Ok(Intent::Entity),
        "GENERAL" => Ok(Intent::General),
        _ => Err(StoreError::other(format!(
            "unknown intent {:?}; valid: WHY, WHEN, ENTITY, GENERAL",
            s
        ))),
    }
}

const INTENT_WORD_CHARS: &str = r"\p{L}\p{M}\p{N}_\x{200c}\x{200d}";

fn intent_words(pattern: &str) -> Regex {
    let pat = pattern.replace(' ', r"[\t\n\x0c\r \p{Z}]+");
    Regex::new(&format!(
        "(?i)(^|[^{INTENT_WORD_CHARS}])(?:{pat})($|[^{INTENT_WORD_CHARS}])"
    ))
    .expect("valid multilingual intent regex")
}

fn multilingual_patterns() -> &'static [(Intent, Regex)] {
    static PATS: OnceLock<Vec<(Intent, Regex)>> = OnceLock::new();
    PATS.get_or_init(|| {
        vec![
            // Hindi (Devanagari).
            (Intent::Why, intent_words("क्यों|क्यूँ|किसलिए")),
            (Intent::When, intent_words("कब")),
            (Intent::Entity, intent_words("(?:क्या|कौन) (?:है|हैं)")),
            // Spanish.
            (Intent::Why, intent_words(r"por qu(?:é|e\x{0301})")),
            (Intent::When, intent_words(r"cu(?:á|a\x{0301})ndo")),
            (
                Intent::Entity,
                intent_words(r"qu(?:é|e\x{0301}) es|qui(?:é|e\x{0301})n es"),
            ),
            // Modern Standard Arabic.
            (Intent::Why, intent_words("لماذا")),
            (Intent::When, intent_words("متى")),
            (Intent::Entity, intent_words("(?:ما|من) (?:هو|هي)")),
            // French.
            (Intent::Why, intent_words("pourquoi")),
            (Intent::When, intent_words("quand")),
            (
                Intent::Entity,
                intent_words("qu['’]est(?:-| )ce que|qui est|c['’]est quoi"),
            ),
            // Bengali.
            (Intent::Why, intent_words("কেন")),
            (Intent::When, intent_words("কখন|কবে")),
            (
                Intent::Entity,
                intent_words(r"(?:কী|কি|কে)[\t\n\x0c\r \p{Z}]*[?？]?$"),
            ),
            // Portuguese.
            (Intent::Why, intent_words(r"por qu(?:e|ê|e\x{0302})")),
            (Intent::When, intent_words("quando")),
            (
                Intent::Entity,
                intent_words(r"(?:o que|quem) (?:é|e\x{0301})"),
            ),
            // Indonesian.
            (Intent::Why, intent_words("mengapa|kenapa")),
            (Intent::When, intent_words("kapan")),
            (Intent::Entity, intent_words("(?:apa|siapa) itu")),
            // Russian.
            (Intent::Why, intent_words("почему|зачем")),
            (Intent::When, intent_words("когда")),
            (
                Intent::Entity,
                intent_words("что такое|кто (?:такой|такая|такие)"),
            ),
            // German.
            (Intent::Why, intent_words("warum|wieso|weshalb")),
            (Intent::When, intent_words("wann")),
            (Intent::Entity, intent_words("(?:was|wer) (?:ist|sind)")),
        ]
    })
}

fn quoted_intent_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(&format!(
            r#"(?s)"[^"]*"|“[^”]*”|«[^»]*»|`[^`]*`|(^|[^{INTENT_WORD_CHARS}])'[^']*'"#
        ))
        .expect("valid quoted intent regex")
    })
}

fn intent_word_rune_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(&format!("^[{INTENT_WORD_CHARS}]$")).expect("valid intent word rune regex")
    })
}

fn is_intent_word_rune(r: char) -> bool {
    if r.is_ascii() {
        return r.is_ascii_alphanumeric() || r == '_';
    }
    let mut buf = [0u8; 4];
    intent_word_rune_re().is_match(r.encode_utf8(&mut buf))
}

fn why_legacy_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)(why|reason|because|cause|motivation|rationale)|(为什么|為什麼|為甚麼|原因|理由)")
            .expect("valid why regex")
    })
}

fn when_legacy_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)(when|timeline|time|date|before|after|during|history|sequence)|(什么时候|什麼時候|甚麼時候|何时|何時|时间|時間|之前|之后|之後)",
        )
        .expect("valid when regex")
    })
}

fn entity_legacy_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)(what is|who is|tell me about|describe|about)|(是什么|是什麼|是甚麼|谁是|誰是|关于|關於|介绍|介紹)",
        )
        .expect("valid entity regex")
    })
}

fn multilingual_question_intent(query: &str) -> (Intent, bool) {
    let stripped = quoted_intent_re().replace_all(query, " ");
    let trimmed = stripped.trim();
    let mut cleaned = String::with_capacity(trimmed.len());
    for r in trimmed.chars() {
        if r == '\u{0640}' || ('\u{064b}'..='\u{0652}').contains(&r) || r == '\u{0670}' {
            continue;
        }
        cleaned.push(r);
    }
    let mut intent = Intent::General;
    for (cue_intent, pat) in multilingual_patterns() {
        if !pat.is_match(&cleaned) {
            continue;
        }
        if intent != Intent::General && intent != *cue_intent {
            return (Intent::General, true);
        }
        intent = *cue_intent;
    }
    (intent, false)
}

fn legacy_intent_score(pattern: &Regex, query: &str) -> usize {
    let mut score = 0usize;
    let mut offset = 0usize;
    while offset < query.len() {
        let Some(m) = pattern.find(&query[offset..]) else {
            break;
        };
        let start = offset + m.start();
        let end = offset + m.end();
        let first = query[start..end].chars().next().expect("non-empty match");
        let size = first.len_utf8();
        offset = end;
        if is_han_rune(first) {
            score += 1;
            continue;
        }
        let before_ok = query[..start]
            .chars()
            .next_back()
            .is_some_and(is_intent_word_rune);
        let after_ok = query[end..].chars().next().is_some_and(is_intent_word_rune);
        if !before_ok && !after_ok {
            score += 1;
            continue;
        }
        offset = start + size;
    }
    score
}

pub fn detect_intent(query: &str) -> Intent {
    let why_score = legacy_intent_score(why_legacy_re(), query);
    let when_score = legacy_intent_score(when_legacy_re(), query);
    let entity_score = legacy_intent_score(entity_legacy_re(), query);

    let (question_intent, conflict) = multilingual_question_intent(query);
    if conflict {
        return Intent::General;
    }
    if question_intent != Intent::General {
        if (why_score > 0 && question_intent != Intent::Why)
            || (when_score > 0 && question_intent != Intent::When)
            || (entity_score > 0 && question_intent != Intent::Entity)
        {
            return Intent::General;
        }
        return question_intent;
    }

    if why_score > when_score && why_score > entity_score && why_score > 0 {
        return Intent::Why;
    }
    if when_score > why_score && when_score > entity_score && when_score > 0 {
        return Intent::When;
    }
    if entity_score > 0 {
        return Intent::Entity;
    }
    Intent::General
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_entity_extraction_and_resolution() {
        let sample = "HttpServer HTTPServer FastAPI gRPC SQL IN THE ./cmd/root.go a.go b.go  /etc/config.yml https://a.co/x?y=1) @alice_1 @a 《书名》 「引用《内嵌》」";
        let got = extract_entities(sample);
        assert_eq!(
            got,
            vec![
                "HttpServer",
                "SQL",
                "./cmd/root.go",
                "b.go",
                "/etc/config.yml",
                "https://a.co/x?y=1",
                "alice_1",
                "书名",
                "引用《内嵌",
                "FastAPI",
                "gRPC",
            ]
        );

        let mut known = HashMap::new();
        known.insert("Athena".to_string(), true);
        known.insert("canarytoken".to_string(), true);
        let indexed = extract_entities_indexed("Deployed Athena with my_canarytoken_v1", &known);
        assert_eq!(indexed, vec!["Athena", "canarytoken"]);

        assert_eq!(
            merge_entities(&["Athena".into()], &["athena".into(), "Athena".into()]),
            vec!["Athena", "athena"]
        );
    }

    #[test]
    fn test_multilingual_tokenize() {
        let toks = tokenize("Αθήνα πόλη the quick_fox 汉字测试 猫");
        assert!(toks.contains("αθήνα"));
        assert!(toks.contains("πόλη"));
        assert!(!toks.contains("the"));
        assert!(toks.contains("quick"));
        assert!(toks.contains("fox"));
        assert!(toks.contains("汉字"));
        assert!(toks.contains("字测"));
        assert!(toks.contains("测试"));
        assert!(toks.contains("猫"));
    }

    #[test]
    fn test_multilingual_detect_intent_and_conflicts() {
        assert_eq!(detect_intent("Why did the outage happen?"), Intent::Why);
        assert_eq!(detect_intent("什么时候发布版本？"), Intent::When);
        assert_eq!(detect_intent("retell me about Athena"), Intent::Entity);
        assert_eq!(detect_intent("why中文"), Intent::General);

        // Multilingual cues:
        assert_eq!(detect_intent("¿Por qué falló el servidor?"), Intent::Why);
        assert_eq!(detect_intent("Cuándo salió la versión"), Intent::When);
        assert_eq!(detect_intent("Qu'est-ce que Horizon ?"), Intent::Entity);
        assert_eq!(detect_intent("Warum ist der Dienst langsam?"), Intent::Why);
        assert_eq!(detect_intent("Quando foi lançado?"), Intent::When);
        assert_eq!(detect_intent("Что такое индекс?"), Intent::Entity);
        assert_eq!(detect_intent("لِمَاذَا حدث العطل؟"), Intent::Why);
        assert_eq!(detect_intent("कब हुआ था?"), Intent::When);
        assert_eq!(detect_intent("Horizon কী?"), Intent::Entity);
        assert_eq!(detect_intent("Mengapa sistem berhenti?"), Intent::Why);

        //Quoted spans ignored for multilingual cues:
        assert_eq!(detect_intent("He asked \"pourquoi\" yesterday"), Intent::General);

        // Conflicting intents fall back to GENERAL:
        assert_eq!(detect_intent("pourquoi et quand"), Intent::General);
        assert_eq!(detect_intent("pourquoi did it happen when"), Intent::General);
    }
}
