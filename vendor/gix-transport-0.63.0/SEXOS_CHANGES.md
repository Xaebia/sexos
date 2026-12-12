# gix-transport 0.63.0 on SexOS

Vendored for git on gitoxide (apps/git, lane L20). gitoxide's HTTP back ends are curl (C)
and reqwest (tokio, hyper, its own TLS). This adds a third, feature `http-client-sexos`:
`src/client/blocking_io/http/sexos.rs`, a small blocking HTTP/1.1 client on std's
`TcpStream` for git's smart protocol (GET and POST, Content-Length, chunked or
until-close bodies, git's redirect rules, the new base URL reported back).

On std's Hermit target `https://` turns the connected socket into TLS with sex-std's
`sys_tls_start`: SexOS's network service runs the session and checks the certificate.
Elsewhere only `http://` works (used against a local `git http-backend` in tests).

Also: `connect.rs` picks the back end when neither curl nor reqwest is built in;
`Transport::new` and `http::connect` accept it; `lib.rs` is `deny(unsafe_code)` instead of
`forbid` for the one marked call. Tests are not vendored. Changes are marked `SexOS:`.
