# Megawave web port: the two Codex review fixes that missed master

The megawave web modules from #1050 reached master without their review-fix
commit (0b6551d3). This lands it.

- `sex-webaudio::audio_worklet::SpscQueue` was `Sync` with `push`/`pop` on
  `&self`, so two threads could pop the same slot (double drop). The queue is no
  longer `Sync`; `push`/`pop` take `&mut self`, and `split` gives one `Producer`
  and one `Consumer` (each `Send`, neither `Clone` nor `Sync`). `MessagePort`
  methods and `AudioWorkletProcessor::process`'s port take `&mut`; the node gains
  `port_mut`. A test moves boxed items across threads through the split ends.
- `sex-web::oauth_auth_flow`: a code-flow callback carries no ID token, so the
  nonce check rejected every valid OIDC callback and burned its state. The
  callback now checks a nonce only when an ID token came on the redirect;
  `VerifiedOAuthSession` carries the expected nonce and `verify_id_token_nonce`
  checks the token-exchange ID token. Test.

No program uses either API yet (only the crates' own tests), so nothing on the
x17 changes. Checked: `cargo test -p sex-webaudio -p sex-web` passes.
