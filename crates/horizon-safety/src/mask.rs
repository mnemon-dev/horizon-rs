use regex::{Captures, Regex};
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

/// Mask returns text with every sensitive value of a recognized kind hidden,
/// and how many of each kind it hid.
pub fn mask(text: &str) -> (String, HashMap<String, usize>) {
    let p = patterns();
    let mut counts: HashMap<String, usize> = HashMap::new();

    let text = p
        .secret
        .replace_all(text, |_caps: &Captures| {
            *counts.entry(KIND_SECRET.to_string()).or_insert(0) += 1;
            "[secret]".to_string()
        })
        .into_owned();

    let text = p
        .password
        .replace_all(&text, |caps: &Captures| {
            if !p.password_value.is_match(&caps[3]) {
                return caps[0].to_string();
            }
            *counts.entry(KIND_PASSWORD.to_string()).or_insert(0) += 1;
            format!("{}{}[hidden]", &caps[1], &caps[2])
        })
        .into_owned();

    let text = p
        .iban
        .replace_all(&text, |caps: &Captures| {
            let compact = caps[0].replace(' ', "");
            if !iban_valid(&compact) {
                return caps[0].to_string();
            }
            *counts.entry(KIND_IBAN.to_string()).or_insert(0) += 1;
            format!("[IBAN ending {}]", &compact[compact.len() - 4..])
        })
        .into_owned();

    let text = p
        .ssn
        .replace_all(&text, |caps: &Captures| {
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
        })
        .into_owned();

    let mut text = p
        .email
        .replace_all(&text, |_caps: &Captures| {
            *counts.entry(KIND_EMAIL.to_string()).or_insert(0) += 1;
            "[email]".to_string()
        })
        .into_owned();

    for (kind, rule) in [
        (KIND_ACCOUNT, &p.account),
        (KIND_PASSPORT, &p.passport),
        (KIND_LICENSE, &p.license),
    ] {
        text = rule
            .replace_all(&text, |caps: &Captures| {
                let value: String = caps[2]
                    .chars()
                    .filter(|&c| c != ' ' && c != '-')
                    .collect();
                if !value.bytes().any(|b| b.is_ascii_digit()) || value.len() < 4 {
                    return caps[0].to_string();
                }
                *counts.entry(kind.to_string()).or_insert(0) += 1;
                format!("{}[{} ending {}]", &caps[1], kind, tail_four(&value))
            })
            .into_owned();
    }

    let text = p
        .card
        .replace_all(&text, |caps: &Captures| {
            let m = &caps[0];
            let digits: String = m.chars().filter(|&c| c != ' ' && c != '-').collect();
            if !luhn_valid(&digits) || !consistent_groups(m) {
                return m.to_string();
            }
            *counts.entry(KIND_CARD.to_string()).or_insert(0) += 1;
            format!("[card ending {}]", &digits[digits.len() - 4..])
        })
        .into_owned();

    let text = p
        .phone
        .replace_all(&text, |caps: &Captures| {
            let digits: String = caps[0].chars().filter(|c| c.is_ascii_digit()).collect();
            *counts.entry(KIND_PHONE.to_string()).or_insert(0) += 1;
            format!("[phone ending {}]", &digits[digits.len() - 4..])
        })
        .into_owned();

    (text, counts)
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
}
