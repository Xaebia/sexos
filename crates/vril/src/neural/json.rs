//! Zero-dependency recursive-descent JSON parser for `.nam`, `.aidax`, and RTNeural model files.

/// Dynamic JSON value representation.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    /// Look up a field by key on a JSON object.
    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        match self {
            JsonValue::Object(entries) => {
                for (k, v) in entries {
                    if k == key {
                        return Some(v);
                    }
                }
                None
            }
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            JsonValue::Number(n) => Some(*n),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        self.as_f64().map(|n| n as f32)
    }

    /// Look up a finite `f32` field by key on a JSON object (returns `None` for missing, `null`, or non-finite).
    pub fn get_f32(&self, key: &str) -> Option<f32> {
        self.get(key)
            .and_then(JsonValue::as_f32)
            .filter(|v| v.is_finite())
    }

    pub fn as_usize(&self) -> Option<usize> {
        self.as_f64().and_then(|n| {
            if n >= 0.0 && n.is_finite() {
                Some(n as usize)
            } else {
                None
            }
        })
    }

    pub fn as_i64(&self) -> Option<i64> {
        self.as_f64().and_then(|n| {
            if n.is_finite() {
                Some(n as i64)
            } else {
                None
            }
        })
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            JsonValue::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            JsonValue::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            JsonValue::Array(arr) => Some(arr.as_slice()),
            _ => None,
        }
    }

    pub fn as_object(&self) -> Option<&[(String, JsonValue)]> {
        match self {
            JsonValue::Object(entries) => Some(entries.as_slice()),
            _ => None,
        }
    }

    pub fn is_null(&self) -> bool {
        matches!(self, JsonValue::Null)
    }
}

/// Parse a UTF-8 JSON string into a [`JsonValue`].
pub fn parse_json(input: &str) -> Result<JsonValue, String> {
    let mut parser = Parser {
        bytes: input.as_bytes(),
        pos: 0,
    };
    let val = parser.parse_value()?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(format!(
            "JSON trailing characters at byte {}",
            parser.pos
        ));
    }
    Ok(val)
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    #[inline]
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    #[inline]
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> Result<JsonValue, String> {
        self.skip_ws();
        let b = self
            .peek()
            .ok_or_else(|| format!("Unexpected EOF at byte {}", self.pos))?;
        match b {
            b'{' => self.parse_object(),
            b'[' => self.parse_array(),
            b'"' => self.parse_string().map(JsonValue::String),
            b't' => self.parse_literal(b"true", JsonValue::Bool(true)),
            b'f' => self.parse_literal(b"false", JsonValue::Bool(false)),
            b'n' => self.parse_literal(b"null", JsonValue::Null),
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => Err(format!(
                "Unexpected byte 0x{:02x} at position {}",
                b, self.pos
            )),
        }
    }

    fn parse_literal(&mut self, expected: &[u8], value: JsonValue) -> Result<JsonValue, String> {
        if self.bytes.len() >= self.pos + expected.len()
            && &self.bytes[self.pos..self.pos + expected.len()] == expected
        {
            self.pos += expected.len();
            Ok(value)
        } else {
            Err(format!("Invalid literal at byte {}", self.pos))
        }
    }

    fn parse_object(&mut self) -> Result<JsonValue, String> {
        self.pos += 1; // skip '{'
        let mut entries = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(entries));
        }

        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(format!("Expected string key at byte {}", self.pos));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(format!("Expected ':' after key at byte {}", self.pos));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            entries.push((key, val));
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(entries));
                }
                _ => {
                    return Err(format!(
                        "Expected ',' or '}}' in object at byte {}",
                        self.pos
                    ));
                }
            }
        }
    }

    fn parse_array(&mut self) -> Result<JsonValue, String> {
        self.pos += 1; // skip '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }

        loop {
            let val = self.parse_value()?;
            items.push(val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => {
                    return Err(format!(
                        "Expected ',' or ']' in array at byte {}",
                        self.pos
                    ));
                }
            }
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.pos += 1; // skip opening '"'
        let mut out = String::new();
        let mut chunk_start = self.pos;

        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                if chunk_start < self.pos {
                    let s = core::str::from_utf8(&self.bytes[chunk_start..self.pos])
                        .map_err(|_| format!("Invalid UTF-8 in string at byte {}", chunk_start))?;
                    out.push_str(s);
                }
                self.pos += 1;
                return Ok(out);
            } else if b == b'\\' {
                if chunk_start < self.pos {
                    let s = core::str::from_utf8(&self.bytes[chunk_start..self.pos])
                        .map_err(|_| format!("Invalid UTF-8 in string at byte {}", chunk_start))?;
                    out.push_str(s);
                }
                self.pos += 1;
                let esc = self
                    .peek()
                    .ok_or_else(|| format!("Unterminated escape at byte {}", self.pos))?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            // High surrogate, expect low surrogate \uXXXX
                            if self.pos + 2 <= self.bytes.len()
                                && self.bytes[self.pos] == b'\\'
                                && self.bytes[self.pos + 1] == b'u'
                            {
                                self.pos += 2;
                                let low = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err(format!(
                                        "Invalid low surrogate 0x{:04x} at byte {}",
                                        low, self.pos
                                    ));
                                }
                                let cp = 0x10000
                                    + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                                let ch = char::from_u32(cp)
                                    .ok_or_else(|| "Invalid surrogate codepoint".to_string())?;
                                out.push(ch);
                            } else {
                                return Err(format!(
                                    "Unpaired high surrogate at byte {}",
                                    self.pos
                                ));
                            }
                        } else {
                            let ch = char::from_u32(code as u32).ok_or_else(|| {
                                format!("Invalid unicode escape 0x{:04x}", code)
                            })?;
                            out.push(ch);
                        }
                    }
                    _ => {
                        return Err(format!(
                            "Invalid escape character '{}' at byte {}",
                            esc as char, self.pos
                        ));
                    }
                }
                chunk_start = self.pos;
            } else if b < 0x20 {
                return Err(format!(
                    "Unescaped control char 0x{:02x} in string at byte {}",
                    b, self.pos
                ));
            } else {
                self.pos += 1;
            }
        }

        Err("Unterminated JSON string".to_string())
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        if self.pos + 4 > self.bytes.len() {
            return Err(format!("Incomplete \\u escape at byte {}", self.pos));
        }
        let mut val: u16 = 0;
        for _ in 0..4 {
            let b = self.bytes[self.pos];
            self.pos += 1;
            let digit = match b {
                b'0'..=b'9' => (b - b'0') as u16,
                b'a'..=b'f' => (b - b'a' + 10) as u16,
                b'A'..=b'F' => (b - b'A' + 10) as u16,
                _ => {
                    return Err(format!(
                        "Invalid hex digit '{}' at byte {}",
                        b as char, self.pos
                    ));
                }
            };
            val = (val << 4) | digit;
        }
        Ok(val)
    }

    fn parse_number(&mut self) -> Result<JsonValue, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(format!("Invalid number at byte {}", start)),
        }

        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(format!("Expected digit after '.' at byte {}", self.pos));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }

        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(format!("Expected digit in exponent at byte {}", self.pos));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }

        let num_str = core::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| format!("Invalid UTF-8 in number at byte {}", start))?;
        let n: f64 = num_str
            .parse()
            .map_err(|_| format!("Failed to parse float '{}' at byte {}", num_str, start))?;
        Ok(JsonValue::Number(n))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_primitives_and_nested() {
        let src = r#"{
            "name": "British \"Crunch\"\nAmp",
            "version": "0.5.4",
            "gated": true,
            "head": null,
            "head_scale": 0.025,
            "weights": [-1.5e-3, 0, 42, 3.14159E+2],
            "nested": { "ok": false, "empty": [] }
        }"#;
        let v = parse_json(src).expect("valid json");
        assert_eq!(v.get("name").and_then(JsonValue::as_str), Some("British \"Crunch\"\nAmp"));
        assert_eq!(v.get("gated").and_then(JsonValue::as_bool), Some(true));
        assert!(v.get("head").unwrap().is_null());
        assert!((v.get("head_scale").and_then(JsonValue::as_f32).unwrap() - 0.025).abs() < 1e-6);

        let w = v.get("weights").and_then(JsonValue::as_array).unwrap();
        assert_eq!(w.len(), 4);
        assert!((w[0].as_f64().unwrap() + 0.0015).abs() < 1e-9);
        assert_eq!(w[1].as_usize(), Some(0));
        assert_eq!(w[2].as_i64(), Some(42));
        assert!((w[3].as_f64().unwrap() - 314.159).abs() < 1e-6);

        let nested = v.get("nested").unwrap();
        assert_eq!(nested.get("ok").and_then(JsonValue::as_bool), Some(false));
        assert_eq!(nested.get("empty").and_then(JsonValue::as_array).unwrap().len(), 0);
    }

    #[test]
    fn parse_unicode_escapes() {
        let v = parse_json(r#"{"s": "A\u0042\uD83C\uDFB8"}"#).unwrap();
        assert_eq!(v.get("s").and_then(JsonValue::as_str), Some("AB🎸"));
    }

    #[test]
    fn reject_malformed_json() {
        assert!(parse_json("{1: 2}").is_err());
        assert!(parse_json("[1, 2,]").is_err());
        assert!(parse_json("123 trailing").is_err());
        assert!(parse_json("\"unterminated").is_err());
    }
}
