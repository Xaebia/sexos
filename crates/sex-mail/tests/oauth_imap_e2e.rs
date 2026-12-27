// SPDX-License-Identifier: GPL-3.0-only
//! End-to-end Gmail & Outlook OAuth2 PKCE + SASL XOAUTH2 + refresh-token rotation
//! (stored ONLY in Leeloo Keychain) + IDLE reconnect host integration tests.
use leeloo_keychain::{fill, host_list_matches, Entry, Kind as KcKind, Store as KeychainStore};
use sex_mail::fixture::{FixtureConn, Store as MailBoxStore};
use sex_mail::oauth::{
    access_entry_name, exchange_code_into_vault, is_xoauth2_auth_error, provider_for_email,
    refresh_entry_name, refresh_into_vault, OAuthError, OAuthMetaStore, OAuthVault, PkceSession,
    GOOGLE_OAUTH, LOOPBACK_REDIRECT_URI, MICROSOFT_OAUTH,
};
use sex_mail::store::{Account, Mailstore, Role, SignIn};
use sex_mail::sync::{self, MemoryBodies};
use sex_mail::{imap, Auth, Conn, Error, Mech, Result as MailResult};
use std::collections::BTreeMap;

struct MockOAuthServer {
    expected_client_id: String,
    expected_code: String,
    valid_refresh_token: String,
    access_seq: u32,
    refresh_seq: u32,
    mail_store: sex_mail::fixture::Shared,
    user: String,
}

impl MockOAuthServer {
    fn handle_post(&mut self, url: &str, body: &str) -> Result<Vec<u8>, String> {
        let mut params = BTreeMap::new();
        for pair in body.split('&').filter(|p| !p.is_empty()) {
            let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
            params.insert(k.to_string(), sex_mail::oauth::pct_decode(v));
        }
        assert_eq!(
            params.get("client_id").map(String::as_str),
            Some(self.expected_client_id.as_str())
        );
        match params.get("grant_type").map(String::as_str) {
            Some("authorization_code") => {
                if params.get("code").map(String::as_str) != Some(self.expected_code.as_str()) {
                    return Ok(br#"{"error":"invalid_grant"}"#.to_vec());
                }
                self.access_seq += 1;
                self.refresh_seq += 1;
                let access = format!("acc_{}_{}", url.len(), self.access_seq);
                let refresh = format!("ref_{}", self.refresh_seq);
                self.valid_refresh_token = refresh.clone();
                self.mail_store.borrow_mut().add_user(&self.user, &access);
                Ok(format!(
                    r#"{{"access_token":"{access}","refresh_token":"{refresh}","expires_in":3600,"token_type":"Bearer"}}"#
                )
                .into_bytes())
            }
            Some("refresh_token") => {
                let got_rt = params.get("refresh_token").cloned().unwrap_or_default();
                if got_rt != self.valid_refresh_token {
                    return Ok(br#"{"error":"invalid_grant","error_description":"rotated or revoked"}"#.to_vec());
                }
                self.access_seq += 1;
                self.refresh_seq += 1;
                let access = format!("acc_{}_{}", url.len(), self.access_seq);
                let refresh = format!("ref_{}", self.refresh_seq);
                self.valid_refresh_token = refresh.clone();
                self.mail_store.borrow_mut().add_user(&self.user, &access);
                Ok(format!(
                    r#"{{"access_token":"{access}","refresh_token":"{refresh}","expires_in":3600,"token_type":"Bearer"}}"#
                )
                .into_bytes())
            }
            _ => Err("unsupported grant_type".into()),
        }
    }
}

struct MockKeychainVault<'a> {
    keychain: KeychainStore,
    oauth: &'a mut MockOAuthServer,
}

impl OAuthVault for MockKeychainVault<'_> {
    fn store_secret(&mut self, name: &str, hosts: &str, note: &str, value: &str) -> Result<(), String> {
        self.keychain
            .put(Entry {
                name: name.into(),
                kind: KcKind::Token,
                hosts: hosts.split(',').map(String::from).collect(),
                programs: vec!["valentine".into()],
                note: note.into(),
                value: value.as_bytes().to_vec(),
                created: 1_800_000_000,
                last_used: 0,
            })
            .map_err(|e| format!("keychain invalid: {e:?}"))
    }

    fn post_form(&mut self, url: &str, form_body: &str) -> Result<Vec<u8>, String> {
        assert!(!form_body.contains("{{secret"));
        self.oauth.handle_post(url, form_body)
    }

    fn post_form_secret(&mut self, url: &str, form_body: &str, secret_entry: &str) -> Result<Vec<u8>, String> {
        let host = sex_mail::oauth::token_host(url).ok_or_else(|| "bad url".to_string())?;
        let entry = self
            .keychain
            .get(secret_entry.as_bytes())
            .ok_or_else(|| "missing keychain entry".to_string())?;
        assert!(entry.allows_program(b"valentine"));
        assert!(host_list_matches(entry.host_list().as_bytes(), host.as_bytes()));
        let filled = fill(form_body.as_bytes(), entry.name.as_bytes(), &entry.value, 8192)
            .map_err(|e| format!("fill error: {e:?}"))?;
        let body = String::from_utf8(filled).map_err(|_| "utf8".to_string())?;
        self.oauth.handle_post(url, &body)
    }
}

/// Wraps `FixtureConn` to simulate `sexnet` filling `{{secret ... xoauth2 ...}}`
/// from `leeloo_keychain::Store` without the mail client ever seeing the token.
struct KeychainConn<'a> {
    inner: FixtureConn,
    keychain: &'a KeychainStore,
    tls_host: String,
    drop_on_nonblocking: bool,
}

impl Conn for KeychainConn<'_> {
    fn write_all(&mut self, data: &[u8]) -> MailResult<()> {
        self.inner.write_all(data)
    }
    fn read(&mut self, buf: &mut [u8]) -> MailResult<usize> {
        self.inner.read(buf)
    }
    fn read_nonblocking(&mut self, buf: &mut [u8]) -> MailResult<Option<usize>> {
        if self.drop_on_nonblocking {
            return Err(Error::Io);
        }
        self.inner.read_nonblocking(buf)
    }
    fn start_tls(&mut self) -> MailResult<()> {
        self.inner.start_tls()
    }
    fn write_secret(&mut self, data: &[u8]) -> MailResult<()> {
        // Extract entry name inside `{{secret <name> ...}}` just like SexOS `authorize`.
        let s = core::str::from_utf8(data).map_err(|_| Error::Io)?;
        let start = s.find("{{secret ").ok_or(Error::Io)? + "{{secret ".len();
        let end = s[start..].find("}}").ok_or(Error::Io)? + start;
        let entry_name = s[start..end].split(' ').next().ok_or(Error::Io)?;
        let entry = self
            .keychain
            .get(entry_name.as_bytes())
            .ok_or_else(|| Error::Refused("missing keychain entry".into()))?;
        if !entry.allows_program(b"valentine") || !entry.allows_host(self.tls_host.as_bytes()) {
            return Err(Error::Refused("keychain policy denied".into()));
        }
        let filled = fill(data, entry.name.as_bytes(), &entry.value, 8192)
            .map_err(|_| Error::Refused("keychain fill failed".into()))?;
        self.inner.write_all(&filled)
    }
}

fn run_provider_oauth_e2e(email: &str, imap_host: &str, smtp_host: &str, expected_token_url: &str, sasl_ir: bool) {
    let provider = provider_for_email(email).unwrap();
    assert_eq!(provider.token_url, expected_token_url);
    assert!(provider.default_client_id.is_empty()); // Rule 4: never hardcoded in source.

    // Config-only client ID enforced.
    assert_eq!(
        PkceSession::try_start(provider, email, LOOPBACK_REDIRECT_URI, None, [9u8; 48]),
        Err(OAuthError::MissingClientId)
    );
    let sess = PkceSession::try_start(
        provider,
        email,
        LOOPBACK_REDIRECT_URI,
        Some("cfg-client-123"),
        [9u8; 48],
    )
    .unwrap();
    let cb = format!("{LOOPBACK_REDIRECT_URI}?code=code_ok_1&state={}", sess.state);
    let code = sess.extract_code(&cb).unwrap();

    let mail_srv = MailBoxStore::shared();
    let mut oauth_srv = MockOAuthServer {
        expected_client_id: "cfg-client-123".into(),
        expected_code: "code_ok_1".into(),
        valid_refresh_token: String::new(),
        access_seq: 0,
        refresh_seq: 0,
        mail_store: mail_srv.clone(),
        user: email.into(),
    };
    let mut vault = MockKeychainVault {
        keychain: KeychainStore::new([42u8; 32]),
        oauth: &mut oauth_srv,
    };

    let acc = Account {
        id: sex_mail::store::entry_name(email),
        name: "Alice".into(),
        email: email.into(),
        user: email.into(),
        imap_host: imap_host.into(),
        imap_port: 993,
        smtp_host: smtp_host.into(),
        smtp_port: 465,
        sign_in: SignIn::OAuth,
        entry: sex_mail::store::entry_name(email),
        signature: String::new(),
    };

    let mut meta_store = OAuthMetaStore::default();
    let meta = exchange_code_into_vault(&mut vault, &acc.id, &acc.hosts(), &sess, &code, 1_000_000)
        .unwrap();
    assert!(meta.has_refresh);
    meta_store.upsert(meta.clone());

    let access_entry = access_entry_name(&acc.id);
    let refresh_entry = refresh_entry_name(&acc.id);
    assert_eq!(
        vault.keychain.get(access_entry.as_bytes()).unwrap().value,
        format!("acc_{}_1", expected_token_url.len()).as_bytes()
    );
    assert_eq!(
        vault.keychain.get(refresh_entry.as_bytes()).unwrap().value,
        b"ref_1"
    );

    // Expire access token on server while keeping refresh token valid:
    // IMAP AUTH=XOAUTH2 must fail with `+ <base64 401 challenge>`, be detected by
    // `is_xoauth2_auth_error`, trigger `refresh_into_vault` (rotating refresh token ref_1 -> ref_2),
    // and then succeed on retry!
    vault.oauth.mail_store.borrow_mut().add_user(email, "acc_expired_on_server");
    let kc_conn = KeychainConn {
        inner: FixtureConn::imap_xoauth2_challenge(&mail_srv, sasl_ir),
        keychain: &vault.keychain,
        tls_host: imap_host.into(),
        drop_on_nonblocking: false,
    };
    let mut c = imap::Client::connect(kc_conn).unwrap();
    let err = c
        .authenticate(&Auth::Keychain {
            mech: Mech::XOAuth2,
            user: &acc.user,
            entry: &access_entry,
        })
        .unwrap_err();
    assert!(is_xoauth2_auth_error(&err), "unexpected err: {err:?}");

    // Rotate token via Leeloo Keychain (`{{secret refresh_entry url}}`).
    let rotated = refresh_into_vault(&mut vault, &meta, &acc.hosts(), 4_600_000).unwrap();
    meta_store.upsert(rotated);
    assert_eq!(
        vault.keychain.get(refresh_entry.as_bytes()).unwrap().value,
        b"ref_2"
    );
    assert_eq!(
        vault.keychain.get(access_entry.as_bytes()).unwrap().value,
        format!("acc_{}_2", expected_token_url.len()).as_bytes()
    );

    // Reconnect and authenticate with rotated Keychain token; deliver a message & sync.
    mail_srv.borrow_mut().deliver(
        email,
        "INBOX",
        vec![],
        b"From: sender@example.org\r\nTo: alice@example.org\r\nSubject: OAuth2 Ready\r\nMessage-ID: <oauth-1@x>\r\n\r\nHello via XOAUTH2!\r\n".to_vec(),
    );
    let mut c2 = imap::Client::connect(KeychainConn {
        inner: FixtureConn::imap_xoauth2_challenge(&mail_srv, sasl_ir),
        keychain: &vault.keychain,
        tls_host: imap_host.into(),
        drop_on_nonblocking: false,
    })
    .unwrap();
    c2.authenticate(&Auth::Keychain {
        mech: Mech::XOAuth2,
        user: &acc.user,
        entry: &access_entry,
    })
    .unwrap();
    let mut store = Mailstore::default();
    store.put_account(acc.clone());
    let mut bodies = MemoryBodies::default();
    for f in sync::folders(&mut c2, &mut store, &acc.id, &mut bodies).unwrap() {
        sync::folder(&mut c2, &mut store, &acc.id, &f, 50, &mut bodies).unwrap();
    }
    assert_eq!(store.folder(&acc.id, "INBOX").unwrap().mail.len(), 1);

    // Enter IDLE, simulate dropped connection, then reconnect & catch new message.
    c2.select("INBOX").unwrap();
    let _tag = c2.idle_start().unwrap();
    let mut dropped = KeychainConn {
        inner: FixtureConn::imap_xoauth2_challenge(&mail_srv, sasl_ir),
        keychain: &vault.keychain,
        tls_host: imap_host.into(),
        drop_on_nonblocking: true,
    };
    assert_eq!(dropped.read_nonblocking(&mut [0u8; 64]), Err(Error::Io));

    mail_srv.borrow_mut().deliver(
        email,
        "INBOX",
        vec![],
        b"From: sender@example.org\r\nTo: alice@example.org\r\nSubject: After Reconnect\r\nMessage-ID: <oauth-2@x>\r\n\r\nCaught up after IDLE drop.\r\n".to_vec(),
    );
    let mut c3 = imap::Client::connect(KeychainConn {
        inner: FixtureConn::imap_xoauth2_challenge(&mail_srv, sasl_ir),
        keychain: &vault.keychain,
        tls_host: imap_host.into(),
        drop_on_nonblocking: false,
    })
    .unwrap();
    c3.authenticate(&Auth::Keychain {
        mech: Mech::XOAuth2,
        user: &acc.user,
        entry: &access_entry,
    })
    .unwrap();
    sync::folder(&mut c3, &mut store, &acc.id, "INBOX", 50, &mut bodies).unwrap();
    assert_eq!(store.folder(&acc.id, "INBOX").unwrap().mail.len(), 2);
}

#[test]
fn gmail_oauth2_pkce_xoauth2_rotation_and_idle_reconnect() {
    run_provider_oauth_e2e(
        "alice@gmail.com",
        "imap.gmail.com",
        "smtp.gmail.com",
        GOOGLE_OAUTH.token_url,
        true,
    );
}

#[test]
fn outlook_oauth2_pkce_two_step_xoauth2_rotation_and_idle_reconnect() {
    run_provider_oauth_e2e(
        "alice@outlook.com",
        "outlook.office365.com",
        "smtp-mail.outlook.com",
        MICROSOFT_OAUTH.token_url,
        false, // Exercises two-step `+ ` SASL challenge/response without SASL-IR
    );
}

#[test]
fn rule1_upgraded_machine_valentine_store_preserved() {
    let legacy = "account\tmail.bob.at.fastmail.com\tBob\tbob@fastmail.com\tbob@fastmail.com\timap.fastmail.com\t993\tsmtp.fastmail.com\t465\tpassword\tmail.bob.at.fastmail.com\t--\n\
        folder\tmail.bob.at.fastmail.com\tINBOX\tinbox\t1700000000\t12\n";
    let s = Mailstore::parse(legacy);
    assert_eq!(s.accounts.len(), 1);
    assert_eq!(s.accounts[0].sign_in, SignIn::Password);
    assert_eq!(s.folder("mail.bob.at.fastmail.com", "INBOX").unwrap().role(), Role::Inbox);
    assert_eq!(Mailstore::parse(&s.to_text()), s);
}
