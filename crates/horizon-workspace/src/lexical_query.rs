use std::collections::HashSet;
use std::sync::OnceLock;

use regex::Regex;
use serde::{Deserialize, Serialize};

pub const ZH_NOISE_PHRASES: &[&str] = &[
    "帮我查一下", "帮我看一下", "帮我找一下", "帮我搜一下", "帮我问一下",
    "麻烦查一下", "麻烦看一下", "麻烦找一下",
    "请问一下", "我想知道", "能告诉我", "可以告诉我",
    "是多少钱", "什么时候", "什么地方",
    "查一下", "看一下", "找一下", "搜一下",
    "是多少", "多少钱", "是什么", "有哪些", "有啥",
    "在哪里", "在哪儿", "在哪", "怎么样", "怎么弄", "怎么办", "为什么",
    "现在的", "目前的", "上次定的", "之前定的", "刚才说的", "上次说的",
    "那就按", "那就", "那现在", "请问", "告诉我",
    "我们的", "你们的", "他们的", "我的", "你的",
    "哪些", "哪个", "什么", "多少", "怎么", "哪里",
];

pub const ZH_ANAPHORA_MARKERS: &[&str] = &[
    "上次", "刚才", "之前", "先前", "那个", "这个", "那里", "这儿", "那儿",
    "那就", "那现在", "按原", "继续", "同样", "照旧", "它", "它们", "他", "她", "他们",
];

fn en_lexical_stop_words() -> &'static HashSet<&'static str> {
    static SET: OnceLock<HashSet<&'static str>> = OnceLock::new();
    SET.get_or_init(|| {
        [
            "a", "about", "actually", "again", "all",
            "also", "am", "an", "and", "any", "are",
            "as", "at", "be", "been", "being", "both",
            "but", "by", "can", "could", "current",
            "currently", "did", "do", "does", "doing",
            "for", "from", "had", "has", "have",
            "having", "he", "her", "here", "hers",
            "him", "his", "how", "i", "if", "in",
            "into", "is", "it", "its", "just", "know",
            "let", "like", "many", "may", "me", "might",
            "much", "my", "now", "of", "on", "or",
            "our", "ours", "out", "please", "really",
            "search", "she", "should", "show", "so",
            "some", "tell", "than", "that", "the",
            "their", "theirs", "them", "then", "there",
            "these", "they", "this", "those", "through",
            "to", "too", "up", "us", "very", "was",
            "we", "were", "what", "whats", "when",
            "where", "which", "while", "who", "whom",
            "why", "will", "with", "would", "you",
            "your", "yours",
        ]
        .into_iter()
        .collect()
    })
}

fn en_anaphora_words() -> &'static HashSet<&'static str> {
    static SET: OnceLock<HashSet<&'static str>> = OnceLock::new();
    SET.get_or_init(|| {
        [
            "it", "its", "that", "this", "those", "these",
            "they", "them", "there", "same", "previous",
            "previously", "earlier", "agreed", "last",
        ]
        .into_iter()
        .collect()
    })
}

fn zh_trailing_modal_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"([吗呢吧啊呀哦嘛])(\s|$|[？?！!。，,；;：:])").unwrap())
}

pub fn is_han_char(c: char) -> bool {
    let u = c as u32;
    (0x4E00..=0x9FFF).contains(&u)
        || (0x3400..=0x4DBF).contains(&u)
        || (0x20000..=0x2A6DF).contains(&u)
        || (0x2A700..=0x2B73F).contains(&u)
        || (0x2B740..=0x2B81F).contains(&u)
        || (0x2B820..=0x2CEAF).contains(&u)
        || (0x2CEB0..=0x2EBEF).contains(&u)
        || (0x30000..=0x3134F).contains(&u)
        || (0xF900..=0xFAFF).contains(&u)
        || (0x2F800..=0x2FA1F).contains(&u)
        || u == 0x3007
}

fn is_latin_token_char(c: char) -> bool {
    c.is_ascii_alphanumeric()
}

/// Tokenizes text matching `horizon_store::tokens` (Latin words with `-`/`_`/`:` separators + Han 1-char or bigrams).
pub fn basic_lexical_tokens(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut latin = Vec::new();
    let mut han = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if is_latin_token_char(c) {
            let mut word = String::new();
            while i < chars.len() {
                let ch = chars[i];
                if is_latin_token_char(ch) {
                    word.push(ch.to_ascii_lowercase());
                    i += 1;
                } else if (ch == '-' || ch == '_' || ch == ':')
                    && i + 1 < chars.len()
                    && is_latin_token_char(chars[i + 1])
                {
                    word.push(ch);
                    i += 1;
                } else {
                    break;
                }
            }
            if !word.is_empty() {
                latin.push(word);
            }
            continue;
        }
        if is_han_char(c) {
            let start = i;
            while i < chars.len() && is_han_char(chars[i]) {
                i += 1;
            }
            let run = &chars[start..i];
            if run.len() == 1 {
                han.push(run[0].to_string());
            } else {
                for w in run.windows(2) {
                    let mut bg = String::new();
                    bg.push(w[0]);
                    bg.push(w[1]);
                    han.push(bg);
                }
            }
            continue;
        }
        i += 1;
    }
    latin.extend(han);
    latin
}

pub fn sanitize_lexical_query(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let mut s = zh_trailing_modal_re()
        .replace_all(trimmed, " $2")
        .into_owned();
    for &phrase in ZH_NOISE_PHRASES {
        if s.contains(phrase) {
            s = s.replace(phrase, " ");
        }
    }

    let stopwords = en_lexical_stop_words();
    let runes: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < runes.len() {
        let r = runes[i];
        if is_han_char(r) {
            let start = i;
            while i < runes.len() && is_han_char(runes[i]) {
                i += 1;
            }
            if !out.is_empty() {
                out.push(' ');
            }
            for &ch in &runes[start..i] {
                out.push(ch);
            }
            continue;
        }
        if is_latin_token_char(r) {
            let start = i;
            while i < runes.len()
                && (is_latin_token_char(runes[i])
                    || (i > start
                        && matches!(runes[i], '-' | '_' | ':')
                        && i + 1 < runes.len()
                        && is_latin_token_char(runes[i + 1])))
            {
                i += 1;
            }
            let word: String = runes[start..i]
                .iter()
                .map(|c| c.to_ascii_lowercase())
                .collect();
            if !stopwords.contains(word.as_str()) {
                if !out.is_empty() {
                    out.push(' ');
                }
                out.push_str(&word);
            }
            continue;
        }
        i += 1;
    }

    let cleaned = out.trim().to_string();
    if basic_lexical_tokens(&cleaned).is_empty() {
        trimmed.to_string()
    } else {
        cleaned
    }
}

pub fn is_anaphoric_query(raw: &str) -> bool {
    for &marker in ZH_ANAPHORA_MARKERS {
        if raw.contains(marker) {
            return true;
        }
    }
    let anaphora = en_anaphora_words();
    let lower = raw.to_ascii_lowercase();
    let mut word = String::new();
    for ch in lower.chars() {
        if ch.is_ascii_lowercase() {
            word.push(ch);
        } else if !word.is_empty() {
            if anaphora.contains(word.as_str()) {
                return true;
            }
            word.clear();
        }
    }
    !word.is_empty() && anaphora.contains(word.as_str())
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecentTurn {
    pub role: String,
    pub text: String,
}

pub fn extract_recent_lexical_context(recent: &[RecentTurn]) -> String {
    if recent.is_empty() {
        return String::new();
    }
    let mut parts = Vec::new();
    for m in recent.iter().rev() {
        if parts.len() >= 2 {
            break;
        }
        if m.role.trim() == "user" {
            let c = sanitize_lexical_query(&m.text);
            if !c.is_empty() {
                parts.push(c);
            }
        }
    }
    if parts.is_empty() {
        for m in recent.iter().rev() {
            let c = sanitize_lexical_query(&m.text);
            if !c.is_empty() {
                parts.push(c);
                break;
            }
        }
    }
    if parts.is_empty() {
        return String::new();
    }
    let joined = parts.join(" ");
    let tokens = basic_lexical_tokens(&joined);
    if tokens.len() <= 16 {
        return joined;
    }
    let mut seen = HashSet::with_capacity(16);
    let mut capped = Vec::with_capacity(16);
    for tok in tokens {
        if seen.insert(tok.clone()) {
            capped.push(tok);
            if capped.len() == 16 {
                break;
            }
        }
    }
    capped.join(" ")
}
