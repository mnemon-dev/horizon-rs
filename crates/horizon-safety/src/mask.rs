use regex::{Captures, Regex};
use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::OnceLock;

pub const KIND_CARD: &str = "card";
pub const KIND_SSN: &str = "ssn";
pub const KIND_IBAN: &str = "iban";
pub const KIND_SECRET: &str = "secret";
pub const KIND_PASSWORD: &str = "password";
pub const KIND_EMAIL: &str = "email";
pub const KIND_PHONE: &str = "phone";
pub const KIND_ACCOUNT: &str = "account";
pub const KIND_PASSPORT: &str = "passport";
pub const KIND_LICENSE: &str = "license";

const FLAG_SECRET: u16 = 1 << 0;
const FLAG_PASSWORD: u16 = 1 << 1;
const FLAG_IBAN: u16 = 1 << 2;
const FLAG_SSN: u16 = 1 << 3;
const FLAG_EMAIL: u16 = 1 << 4;
const FLAG_ACCOUNT: u16 = 1 << 5;
const FLAG_PASSPORT: u16 = 1 << 6;
const FLAG_LICENSE: u16 = 1 << 7;
const FLAG_CARD: u16 = 1 << 8;
const FLAG_PHONE: u16 = 1 << 9;

struct Patterns {
    card: Regex,
    ssn: Regex,
    iban: Regex,
    secret: Regex,
    password: Regex,
    password_value: Regex,
    email: Regex,
    phone: Regex,
    account: Regex,
    passport: Regex,
    license: Regex,
}

fn patterns() -> &'static Patterns {
    static PATTERNS: OnceLock<Patterns> = OnceLock::new();
    PATTERNS.get_or_init(|| Patterns {
        card: Regex::new(r"(?-u:\b)[0-9](?:[ -]?[0-9]){12,18}(?-u:\b)").unwrap(),
        ssn: Regex::new(r"(?-u:\b)([0-9]{3})-([0-9]{2})-([0-9]{4})(?-u:\b)").unwrap(),
        iban: Regex::new(
            r"(?-u:\b)[A-Z]{2}[0-9]{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,4})?(?-u:\b)",
        )
        .unwrap(),
        secret: Regex::new(
            r"(?-u:\b)sk-[A-Za-z0-9_-]{20,}|(?-u:\b)AKIA[0-9A-Z]{16}(?-u:\b)|(?-u:\b)gh[pousr]_[A-Za-z0-9]{36,}(?-u:\b)|(?-u:\b)xox[abprs]-[0-9]+-[A-Za-z0-9-]{10,}|(?-u:\b)eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}|-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z ]*PRIVATE KEY-----|$)",
        )
        .unwrap(),
        password: Regex::new(
            r#"(?i)(?-u:\b)(password|passwd|passcode|pin(?: code)?)([\t\n\f\r ]*(?:is|:|=)[\t\n\f\r ]*)([^\t\n\f\r "'.,;\[\]<>{}()]{4,})"#,
        )
        .unwrap(),
        password_value: Regex::new(r"[0-9!@#$%^&*+=?~-]").unwrap(),
        email: Regex::new(r"(?-u:\b)[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?-u:\b)")
            .unwrap(),
        phone: Regex::new(
            r"(?:\+[0-9]{1,3}[ .-]?)?(?:\([0-9]{3}\)|(?-u:\b)[0-9]{3})[ .-][0-9]{3}[ .-][0-9]{4}(?-u:\b)",
        )
        .unwrap(),
        account: Regex::new(
            r"(?i)((?-u:\b)(?:bank[\t\n\f\r ]+)?(?:account|acct)(?:[\t\n\f\r ]+(?:number|no\.?|#))?[\t\n\f\r ]*(?:is[\t\n\f\r ]+|:[\t\n\f\r ]*|=[\t\n\f\r ]*|#[\t\n\f\r ]*)?)([0-9](?:[ -]?[0-9]){7,16})(?-u:\b)",
        )
        .unwrap(),
        passport: Regex::new(
            r"(?i)((?-u:\b)passport(?:[\t\n\f\r ]+(?:number|no\.?|#))?[\t\n\f\r ]*(?:is[\t\n\f\r ]+|:[\t\n\f\r ]*|=[\t\n\f\r ]*|#[\t\n\f\r ]*)?)([A-Z0-9]{6,15})(?-u:\b)",
        )
        .unwrap(),
        license: Regex::new(
            r"(?i)((?-u:\b)(?:driver'?s?[\t\n\f\r ]+)?licen[cs]e(?:[\t\n\f\r ]+(?:number|no\.?|#))?[\t\n\f\r ]*(?:is[\t\n\f\r ]+|:[\t\n\f\r ]*|=[\t\n\f\r ]*|#[\t\n\f\r ]*)?)([A-Z0-9][A-Z0-9-]{4,19})(?-u:\b)",
        )
        .unwrap(),
    })
}

/// Fast single-pass sound over-approximation of which PII/secret rules can possibly match `text`.
/// Guarantees zero false negatives across all UTF-8 inputs (including Unicode case-folding).
#[inline]
fn candidate_flags(text: &str) -> u16 {
    let bytes = text.as_bytes();
    if bytes.len() < 6 {
        return 0;
    }
    let mut total_digits: usize = 0;
    let mut cur_card_digits: usize = 0;
    let mut max_card_digits: usize = 0;
    let mut cur_ssn_digits: usize = 0;
    let mut max_ssn_digits: usize = 0;
    let mut cur_phone_digits: usize = 0;
    let mut max_phone_digits: usize = 0;
    let mut cur_iban_alnum: usize = 0;
    let mut cur_iban_upper: usize = 0;
    let mut cur_iban_digits: usize = 0;
    let mut has_iban_cluster = false;

    let mut has_secret_pair = false;
    let mut has_pw_kw = false;
    let mut has_pw_sep = false;
    let mut has_pw_sym = false;
    let mut has_dash = false;
    let mut has_at = false;
    let mut has_dot = false;
    let mut has_acc_kw = false;
    let mut has_pass_kw = false;
    let mut has_lic_kw = false;

    let mut prev: u8 = 0;
    let mut win: u32 = 0;
    for &b in bytes {
        match b {
            b'0'..=b'9' => {
                win = 0;
                total_digits += 1;
                cur_card_digits += 1;
                if cur_card_digits > max_card_digits {
                    max_card_digits = cur_card_digits;
                }
                cur_ssn_digits += 1;
                if cur_ssn_digits > max_ssn_digits {
                    max_ssn_digits = cur_ssn_digits;
                }
                cur_phone_digits += 1;
                if cur_phone_digits > max_phone_digits {
                    max_phone_digits = cur_phone_digits;
                }
                cur_iban_alnum += 1;
                cur_iban_digits += 1;
                if cur_iban_alnum >= 15 && cur_iban_upper >= 2 && cur_iban_digits >= 2 {
                    has_iban_cluster = true;
                }
            }
            b'A'..=b'Z' => {
                cur_card_digits = 0;
                cur_ssn_digits = 0;
                cur_phone_digits = 0;
                cur_iban_alnum += 1;
                cur_iban_upper += 1;
                if cur_iban_alnum >= 15 && cur_iban_upper >= 2 && cur_iban_digits >= 2 {
                    has_iban_cluster = true;
                }
                if prev == b'A' && b == b'K' {
                    has_secret_pair = true;
                } else if prev == b'y' && b == b'J' {
                    has_secret_pair = true;
                }
                let bl = b | 0x20;
                win = (win << 8) | (bl as u32);
                if bl == b'i' {
                    has_pw_sep = true;
                }
                if (win & 0xFFFF) == 0x7061 || (win & 0x00FF_FFFF) == 0x0070_696e {
                    has_pw_kw = true;
                }
                if win == 0x6163_636f || win == 0x6163_6374 {
                    has_acc_kw = true;
                } else if win == 0x706f_7274 {
                    has_pass_kw = true;
                } else if win == 0x6c69_6365 {
                    has_lic_kw = true;
                }
            }
            b'a'..=b'z' => {
                cur_card_digits = 0;
                cur_ssn_digits = 0;
                cur_phone_digits = 0;
                cur_iban_alnum = 0;
                cur_iban_upper = 0;
                cur_iban_digits = 0;
                if prev == b'x' && b == b'o' {
                    has_secret_pair = true;
                }
                win = (win << 8) | (b as u32);
                if b == b'i' {
                    has_pw_sep = true;
                }
                if (win & 0xFFFF) == 0x7061 || (win & 0x00FF_FFFF) == 0x0070_696e {
                    has_pw_kw = true;
                }
                if win == 0x6163_636f || win == 0x6163_6374 {
                    has_acc_kw = true;
                } else if win == 0x706f_7274 {
                    has_pass_kw = true;
                } else if win == 0x6c69_6365 {
                    has_lic_kw = true;
                }
            }
            b' ' => {
                win = 0;
                cur_ssn_digits = 0;
            }
            b'-' => {
                win = 0;
                has_dash = true;
                has_pw_sym = true;
                cur_iban_alnum = 0;
                cur_iban_upper = 0;
                cur_iban_digits = 0;
                if prev == b'k' || prev == b'-' {
                    has_secret_pair = true;
                }
            }
            b'.' => {
                win = 0;
                has_dot = true;
                cur_card_digits = 0;
                cur_ssn_digits = 0;
                cur_iban_alnum = 0;
                cur_iban_upper = 0;
                cur_iban_digits = 0;
            }
            b'+' => {
                win = 0;
                has_pw_sym = true;
                cur_card_digits = 0;
                cur_ssn_digits = 0;
                cur_iban_alnum = 0;
                cur_iban_upper = 0;
                cur_iban_digits = 0;
            }
            b'(' | b')' => {
                win = 0;
                cur_card_digits = 0;
                cur_ssn_digits = 0;
                cur_iban_alnum = 0;
                cur_iban_upper = 0;
                cur_iban_digits = 0;
            }
            b'_' => {
                win = 0;
                cur_card_digits = 0;
                cur_ssn_digits = 0;
                cur_phone_digits = 0;
                cur_iban_alnum = 0;
                cur_iban_upper = 0;
                cur_iban_digits = 0;
                if matches!(prev, b'p' | b'o' | b'u' | b's' | b'r') {
                    has_secret_pair = true;
                }
            }
            b'@' => {
                win = 0;
                has_at = true;
                has_pw_sym = true;
                cur_card_digits = 0;
                cur_ssn_digits = 0;
                cur_phone_digits = 0;
                cur_iban_alnum = 0;
                cur_iban_upper = 0;
                cur_iban_digits = 0;
            }
            b':' => {
                win = 0;
                has_pw_sep = true;
                cur_card_digits = 0;
                cur_ssn_digits = 0;
                cur_phone_digits = 0;
                cur_iban_alnum = 0;
                cur_iban_upper = 0;
                cur_iban_digits = 0;
            }
            b'=' => {
                win = 0;
                has_pw_sep = true;
                has_pw_sym = true;
                cur_card_digits = 0;
                cur_ssn_digits = 0;
                cur_phone_digits = 0;
                cur_iban_alnum = 0;
                cur_iban_upper = 0;
                cur_iban_digits = 0;
            }
            b'!' | b'#' | b'$' | b'%' | b'^' | b'&' | b'*' | b'?' | b'~' => {
                win = 0;
                has_pw_sym = true;
                cur_card_digits = 0;
                cur_ssn_digits = 0;
                cur_phone_digits = 0;
                cur_iban_alnum = 0;
                cur_iban_upper = 0;
                cur_iban_digits = 0;
            }
            _ => {
                win = 0;
                cur_card_digits = 0;
                cur_ssn_digits = 0;
                cur_phone_digits = 0;
                cur_iban_alnum = 0;
                cur_iban_upper = 0;
                cur_iban_digits = 0;
            }
        }
        prev = b;
    }

    let mut flags: u16 = 0;
    if has_secret_pair {
        flags |= FLAG_SECRET;
    }
    if has_pw_kw && has_pw_sep && (total_digits > 0 || has_pw_sym) {
        flags |= FLAG_PASSWORD;
    }
    if has_iban_cluster {
        flags |= FLAG_IBAN;
    }
    if max_ssn_digits >= 9 && has_dash {
        flags |= FLAG_SSN;
    }
    if has_at && has_dot {
        flags |= FLAG_EMAIL;
    }
    if max_card_digits >= 8 && has_acc_kw {
        flags |= FLAG_ACCOUNT;
    }
    if total_digits >= 1 && has_pass_kw {
        flags |= FLAG_PASSPORT;
    }
    if total_digits >= 1 && has_lic_kw {
        flags |= FLAG_LICENSE;
    }
    if max_card_digits >= 13 {
        flags |= FLAG_CARD;
    }
    if max_phone_digits >= 10 {
        flags |= FLAG_PHONE;
    }
    flags
}

#[inline]
fn apply_stage<'a, F>(current: Cow<'a, str>, rule: &Regex, rep: F) -> Cow<'a, str>
where
    F: FnMut(&Captures<'_>) -> String,
{
    match rule.replace_all(&current, rep) {
        Cow::Borrowed(_) => current,
        Cow::Owned(changed) => Cow::Owned(changed),
    }
}

/// Mask returns text with every sensitive value of a recognized kind hidden,
/// and how many of each kind it hid.
pub fn mask(text: &str) -> (String, HashMap<String, usize>) {
    let flags = candidate_flags(text);
    if flags == 0 {
        return (text.to_string(), HashMap::new());
    }
    mask_with_flags(text, flags)
}

fn mask_with_flags(text: &str, flags: u16) -> (String, HashMap<String, usize>) {
    let p = patterns();
    let mut counts: HashMap<String, usize> = HashMap::new();
    let mut cur: Cow<'_, str> = Cow::Borrowed(text);

    if (flags & FLAG_SECRET) != 0 {
        cur = apply_stage(cur, &p.secret, |_caps: &Captures| {
            *counts.entry(KIND_SECRET.to_string()).or_insert(0) += 1;
            "[secret]".to_string()
        });
    }

    if (flags & FLAG_PASSWORD) != 0 {
        cur = apply_stage(cur, &p.password, |caps: &Captures| {
            if !p.password_value.is_match(&caps[3]) {
                return caps[0].to_string();
            }
            *counts.entry(KIND_PASSWORD.to_string()).or_insert(0) += 1;
            format!("{}{}[hidden]", &caps[1], &caps[2])
        });
    }

    if (flags & FLAG_IBAN) != 0 {
        cur = apply_stage(cur, &p.iban, |caps: &Captures| {
            let compact = caps[0].replace(' ', "");
            if !iban_valid(&compact) {
                return caps[0].to_string();
            }
            *counts.entry(KIND_IBAN.to_string()).or_insert(0) += 1;
            format!("[IBAN ending {}]", &compact[compact.len() - 4..])
        });
    }

    if (flags & FLAG_SSN) != 0 {
        cur = apply_stage(cur, &p.ssn, |caps: &Captures| {
            let (area, group, serial) = (&caps[1], &caps[2], &caps[3]);
            if area == "000"
                || area == "666"
                || area.starts_with('9')
                || group == "00"
                || serial == "0000"
            {
                return caps[0].to_string();
            }
            *counts.entry(KIND_SSN.to_string()).or_insert(0) += 1;
            format!("[SSN ending {}]", serial)
        });
    }

    if (flags & FLAG_EMAIL) != 0 {
        cur = apply_stage(cur, &p.email, |_caps: &Captures| {
            *counts.entry(KIND_EMAIL.to_string()).or_insert(0) += 1;
            "[email]".to_string()
        });
    }

    for (flag, kind, rule) in [
        (FLAG_ACCOUNT, KIND_ACCOUNT, &p.account),
        (FLAG_PASSPORT, KIND_PASSPORT, &p.passport),
        (FLAG_LICENSE, KIND_LICENSE, &p.license),
    ] {
        if (flags & flag) != 0 {
            cur = apply_stage(cur, rule, |caps: &Captures| {
                let value: String = caps[2]
                    .chars()
                    .filter(|&c| c != ' ' && c != '-')
                    .collect();
                if !value.bytes().any(|b| b.is_ascii_digit()) || value.len() < 4 {
                    return caps[0].to_string();
                }
                *counts.entry(kind.to_string()).or_insert(0) += 1;
                format!("{}[{} ending {}]", &caps[1], kind, tail_four(&value))
            });
        }
    }

    if (flags & FLAG_CARD) != 0 {
        cur = apply_stage(cur, &p.card, |caps: &Captures| {
            let m = &caps[0];
            let digits: String = m.chars().filter(|&c| c != ' ' && c != '-').collect();
            if !luhn_valid(&digits) || !consistent_groups(m) {
                return m.to_string();
            }
            *counts.entry(KIND_CARD.to_string()).or_insert(0) += 1;
            format!("[card ending {}]", &digits[digits.len() - 4..])
        });
    }

    if (flags & FLAG_PHONE) != 0 {
        cur = apply_stage(cur, &p.phone, |caps: &Captures| {
            let digits: String = caps[0].chars().filter(|c| c.is_ascii_digit()).collect();
            *counts.entry(KIND_PHONE.to_string()).or_insert(0) += 1;
            format!("[phone ending {}]", &digits[digits.len() - 4..])
        });
    }

    (cur.into_owned(), counts)
}

fn tail_four(value: &str) -> std::borrow::Cow<'_, str> {
    String::from_utf8_lossy(&value.as_bytes()[value.len() - 4..])
}

fn luhn_valid(digits: &str) -> bool {
    let bytes = digits.as_bytes();
    let mut sum: u32 = 0;
    for (idx, &b) in bytes.iter().rev().enumerate() {
        if !b.is_ascii_digit() {
            return false;
        }
        let mut d = (b - b'0') as u32;
        if idx % 2 == 1 {
            d *= 2;
            if d > 9 {
                d -= 9;
            }
        }
        sum += d;
    }
    sum % 10 == 0
}

fn consistent_groups(m: &str) -> bool {
    !(m.contains(' ') && m.contains('-'))
}

fn iban_valid(iban: &str) -> bool {
    if iban.len() < 15 || iban.len() > 34 {
        return false;
    }
    let rearranged = format!("{}{}", &iban[4..], &iban[..4]);
    let mut remainder: u32 = 0;
    for c in rearranged.bytes() {
        match c {
            b'0'..=b'9' => remainder = (remainder * 10 + (c - b'0') as u32) % 97,
            b'A'..=b'Z' => remainder = (remainder * 100 + (c - b'A' + 10) as u32) % 97,
            _ => return false,
        }
    }
    remainder == 1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mask_hides_what_it_should() {
        let cases: Vec<(&str, &str, Vec<(&str, usize)>)> = vec![
            (
                "my card is 4242 4242 4242 4242, exp 12/27",
                "my card is [card ending 4242], exp 12/27",
                vec![(KIND_CARD, 1)],
            ),
            (
                "card 4111-1111-1111-1111 and 5500005555555559",
                "card [card ending 1111] and [card ending 5559]",
                vec![(KIND_CARD, 2)],
            ),
            (
                "order 1234 5678 9012 3456 shipped",
                "order 1234 5678 9012 3456 shipped",
                vec![],
            ),
            (
                "call me at +1 415-555-0132 or 2024-05-11",
                "call me at [phone ending 0132] or 2024-05-11",
                vec![(KIND_PHONE, 1)],
            ),
            (
                "SSN 123-45-6789; not 000-12-3456 nor 912-34-5678",
                "SSN [SSN ending 6789]; not 000-12-3456 nor 912-34-5678",
                vec![(KIND_SSN, 1)],
            ),
            (
                "IBAN GB82 WEST 1234 5698 7654 32 please",
                "IBAN [IBAN ending 5432] please",
                vec![(KIND_IBAN, 1)],
            ),
            (
                "IBAN GB82 WEST 1234 5698 7654 33 is wrong",
                "IBAN GB82 WEST 1234 5698 7654 33 is wrong",
                vec![],
            ),
            (
                "key sk-abcdefghijklmnopqrstuvwxyz123456 and AKIAIOSFODNN7EXAMPLE",
                "key [secret] and [secret]",
                vec![(KIND_SECRET, 2)],
            ),
            (
                "-----BEGIN RSA PRIVATE KEY-----\nMIIEpAIB\n-----END RSA PRIVATE KEY----- done",
                "[secret] done",
                vec![(KIND_SECRET, 1)],
            ),
            (
                "My password is Hunter2!x and my PIN: 4821.",
                "My password is [hidden] and my PIN: [hidden].",
                vec![(KIND_PASSWORD, 2)],
            ),
            ("I forgot my password again", "I forgot my password again", vec![]),
            (
                "make sure the password is strong; Password: [Your password]",
                "make sure the password is strong; Password: [Your password]",
                vec![],
            ),
            ("User(password=hashed_password)", "User(password=hashed_password)", vec![]),
            (
                "SLACK_TOKEN=xoxb-your-slack-token, real xoxb-123456789012-1234567890123-AbCdEfGhIjKl",
                "SLACK_TOKEN=xoxb-your-slack-token, real [secret]",
                vec![(KIND_SECRET, 1)],
            ),
            (
                "mail elena.marconi23@examplemail.com",
                "mail [email]",
                vec![(KIND_EMAIL, 1)],
            ),
            (
                "call +1-613-742-5893 or (415) 555-0132 today",
                "call [phone ending 5893] or [phone ending 0132] today",
                vec![(KIND_PHONE, 2)],
            ),
            (
                "account number 321958742659; acct: 0039-2861-7492",
                "account number [account ending 2659]; acct: [account ending 7492]",
                vec![(KIND_ACCOUNT, 2)],
            ),
            (
                "my passport number is YA9237614",
                "my passport number is [passport ending 7614]",
                vec![(KIND_PASSPORT, 1)],
            ),
            (
                "driver's license: MAN-49382057-OK, license D63572849",
                "driver's license: [license ending 57OK], license [license ending 2849]",
                vec![(KIND_LICENSE, 2)],
            ),
            (
                "the MIT license and a passport photo; account settings",
                "the MIT license and a passport photo; account settings",
                vec![],
            ),
            (
                "version 1.24.6 of 2024-05-11, port 8080, id 4242",
                "version 1.24.6 of 2024-05-11, port 8080, id 4242",
                vec![],
            ),
            ("nothing sensitive here", "nothing sensitive here", vec![]),
        ];

        for (input, want_text, want_counts) in cases {
            let (got_text, got_counts) = mask(input);
            let expected: HashMap<String, usize> = want_counts
                .into_iter()
                .map(|(k, v)| (k.to_string(), v))
                .collect();
            assert_eq!(got_text, want_text, "mask({input:?}) text mismatch");
            assert_eq!(got_counts, expected, "mask({input:?}) counts mismatch");
        }
    }

    #[test]
    fn test_mask_unicode_case_fold_unclosed_pem_and_overlaps() {
        // Multi-byte Unicode characters that case-fold to ASCII ('K' U+212A -> 'K', 'ſ' U+017F -> 'S')
        // match Go RE2 `(?i)` and replace split UTF-8 tail bytes with U+FFFD without panicking.
        let (m1, c1) = mask("passport: YA9237\u{212A}12");
        assert_eq!(m1, "passport: [passport ending \u{FFFD}\u{FFFD}12]");
        assert_eq!(c1.get(KIND_PASSPORT), Some(&1));

        let (m2, c2) = mask("passport: YA9237\u{017F}12");
        assert_eq!(m2, "passport: [passport ending \u{017F}12]");
        assert_eq!(c2.get(KIND_PASSPORT), Some(&1));

        let (m3, c3) = mask("license: AB123\u{212A}45");
        assert_eq!(m3, "license: [license ending \u{FFFD}\u{FFFD}45]");
        assert_eq!(c3.get(KIND_LICENSE), Some(&1));

        let (m4, c4) = mask("passport: YA923\u{017F}123");
        assert_eq!(m4, "passport: [passport ending \u{FFFD}123]");
        assert_eq!(c4.get(KIND_PASSPORT), Some(&1));

        let (m5, c5) = mask("pa\u{017F}\u{017F}word: Hunter2!x");
        assert_eq!(m5, "pa\u{017F}\u{017F}word: [hidden]");
        assert_eq!(c5.get(KIND_PASSWORD), Some(&1));

        // Unclosed PEM private key hides everything from BEGIN marker to EOF.
        let unclosed_pem = "prefix -----BEGIN EC PRIVATE KEY-----\nMHcCAQEEIG...\nstill secret at eof";
        let (got_pem, pem_counts) = mask(unclosed_pem);
        assert_eq!(got_pem, "prefix [secret]");
        assert_eq!(pem_counts.get(KIND_SECRET), Some(&1));

        // Overlapping / combined sensitive items in one payload (secret, email, card, SSN, phone, GitHub/JWT tokens)
        let combined = concat!(
            "token ghp_1234567890abcdefghijklmnopqrstuvwxyzABCD ",
            "jwt eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.c2lnbmF0dXJlMTIz ",
            "contact alice@example.org or +1 415 555 0199 ",
            "pay 4242-4242-4242-4242 ssn 123-45-6789"
        );
        let (got_comb, comb_counts) = mask(combined);
        assert_eq!(
            got_comb,
            "token [secret] jwt [secret] contact [email] or [phone ending 0199] pay [card ending 4242] ssn [SSN ending 6789]"
        );
        assert_eq!(comb_counts.get(KIND_SECRET), Some(&2));
        assert_eq!(comb_counts.get(KIND_EMAIL), Some(&1));
        assert_eq!(comb_counts.get(KIND_PHONE), Some(&1));
        assert_eq!(comb_counts.get(KIND_CARD), Some(&1));
        assert_eq!(comb_counts.get(KIND_SSN), Some(&1));
    }

    #[test]
    fn test_mask_prefilter_unicode_folding_and_differential_fuzz() {
        // 1. Exhaustively check all Unicode code points against `(?i)` letters relied on by `candidate_flags`.
        let re_p = Regex::new("(?i)^p$").unwrap();
        let re_a = Regex::new("(?i)^a$").unwrap();
        let re_c = Regex::new("(?i)^c$").unwrap();
        let re_l = Regex::new("(?i)^l$").unwrap();
        let re_i = Regex::new("(?i)^i$").unwrap();
        let mut buf = [0u8; 4];
        for cp in 0u32..=0x10FFFF {
            let Some(ch) = char::from_u32(cp) else {
                continue;
            };
            if ch.is_ascii() {
                continue;
            }
            let s = ch.encode_utf8(&mut buf);
            assert!(!re_p.is_match(s), "unexpected non-ASCII fold for p: U+{cp:04X}");
            assert!(!re_a.is_match(s), "unexpected non-ASCII fold for a: U+{cp:04X}");
            assert!(!re_c.is_match(s), "unexpected non-ASCII fold for c: U+{cp:04X}");
            assert!(!re_l.is_match(s), "unexpected non-ASCII fold for l: U+{cp:04X}");
            assert!(!re_i.is_match(s), "unexpected non-ASCII fold for i: U+{cp:04X}");
        }

        // 2. Clean prose / dates / timestamps must fast-exit with `candidate_flags == 0`.
        for clean in [
            "",
            "short",
            "2026-10-18T00:00:00Z memory chunk about architecture and latency",
            "周五下午拍板灰度比例 10%，基础架构保持 SQLite WAL 模式不变。",
            "Record doc-0042 updated at 2026-12-05 with p95=4ms and zero regression.",
        ] {
            assert_eq!(
                candidate_flags(clean),
                0,
                "expected zero candidate flags for clean text: {clean:?}"
            );
            assert_eq!(mask(clean), mask_with_flags(clean, u16::MAX));
        }

        // 3. Differential fuzzing: 2,000 pseudo-random combinations of PII tokens, Unicode folds,
        //    near-misses, digits, punctuation, and prose against `mask_with_flags(text, u16::MAX)`.
        let fragments = [
            "hello world ",
            "2026-10-18 ",
            "sk-abcdefghijklmnopqrstuvwxyz123456 ",
            "AKIAIOSFODNN7EXAMPLE ",
            "ghp_1234567890abcdefghijklmnopqrstuvwxyzABCD ",
            "xoxb-123456789012-1234567890123-AbCdEfGhIjKl ",
            "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.c2lnbmF0dXJlMTIz ",
            "-----BEGIN PRIVATE KEY-----\nabc\n-----END PRIVATE KEY----- ",
            "password: Hunter2! ",
            "pa\u{017F}\u{017F}word = p@ssw0rd ",
            "PIN is 9876 ",
            "IBAN GB82 WEST 1234 5698 7654 32 ",
            "123-45-6789 ",
            "000-12-3456 ",
            "alice.bob+tag@sub.example.co.uk ",
            "acct # 0039-2861-7492 ",
            "bank account is 1234567890 ",
            "passport YA9237\u{212A}12 ",
            "pa\u{017F}\u{017F}port: AB123456 ",
            "driver'\u{017F} licen\u{017F}e D63572849 ",
            "4242 4242 4242 4242 ",
            "+1 (415) 555-0132 ",
            "中文内容测试 99% ",
            "random-symbols !@#$%^&*+=?~-_.: ",
        ];
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        for _ in 0..2_000 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let count = ((state >> 32) as usize % 6) + 1;
            let mut s = String::new();
            for _ in 0..count {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                let idx = (state >> 40) as usize % fragments.len();
                s.push_str(fragments[idx]);
                if (state & 7) == 0 {
                    // Inject random ASCII chars
                    for shift in [8, 16, 24, 32] {
                        let ch = (((state >> shift) as u8) % 95 + 32) as char;
                        s.push(ch);
                    }
                }
            }
            let fast = mask(&s);
            let full = mask_with_flags(&s, u16::MAX);
            assert_eq!(fast, full, "differential mismatch on input: {s:?}");
        }
    }

    #[test]
    fn test_mask_n_1_10_100_scaling_benchmark() {
        let _ = patterns();
        let max_n = if cfg!(debug_assertions) { 1_000 } else { 10_000 };
        for n in [100usize, 1_000, max_n] {
            let docs: Vec<String> = (0..n)
                .map(|i| {
                    if i % 50 == 0 {
                        format!(
                            "Incident #{i}: contact oncall.eng{i}@mnemon.dev or rotate key sk-abcdefghijklmnopqrstuvwxyz123456 immediately."
                        )
                    } else {
                        format!(
                            "Architecture note #{i}: SQLite WAL synchronous=NORMAL with incremental O(Delta) derived index and 2026-10-18 snapshot digest."
                        )
                    }
                })
                .collect();

            let t_fast = std::time::Instant::now();
            let mut fast_hits = 0usize;
            for d in &docs {
                let (_, m) = mask(d);
                fast_hits += m.len();
            }
            let fast_us = t_fast.elapsed().as_nanos() as f64 / 1_000.0;

            let t_full = std::time::Instant::now();
            let mut full_hits = 0usize;
            for d in &docs {
                let (_, m) = mask_with_flags(d, u16::MAX);
                full_hits += m.len();
            }
            let full_us = t_full.elapsed().as_nanos() as f64 / 1_000.0;
            assert_eq!(fast_hits, full_hits);
            eprintln!(
                "[perf-hz-store mask N={n:>5}] fast_prefilter={fast_us:.1}us | full_10_regex={full_us:.1}us | speedup={:.1}x",
                full_us / fast_us.max(0.1)
            );
        }
    }
}
