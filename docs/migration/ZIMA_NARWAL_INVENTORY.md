# `zima` & `narwal` Live Read-Only Infrastructure Inventory

**Collected:** 2026-12-09 (strictly read-only over SSH: `ssh -o BatchMode=yes narwal` and `ssh -o BatchMode=yes -J narwal zima`)  
**Secret Hygiene:** All passwords, API keys, private keys, session secrets, passphrases, PBKDF2 hashes, and tokens are **redacted** (`<REDACTED>`). Only exact file paths, schema keys, ports, mounts, container/unit definitions, routes, and service mappings are recorded.

---

## 1. Host Overview & Cross-Host Topology

| Host | Hostname | SSH Access | Tailnet IPv4 / IPv6 | Public IP | OS / Kernel / Shell | RAM / Swap | Storage Summary | Primary Role |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`zima`** | `zimaebian` | `ssh -J narwal zima` (`100.64.0.6`) | `100.64.0.6` / `fd7a:115c:a1e0::6` | Behind NAT (`98.35.55.75:41641`) | Debian 13 (`6.12.90+deb13.1-amd64`), `fish` | 15 GiB RAM (2.7 GiB used), 0 swap | `nvme0n1` 238.5G ext4 (`/`), `sdb` 18.2T Btrfs (`/srv/photos`), `sdc` 18.2T Btrfs (`/srv/media`), `sda` 7.3T unmounted | Primary NAS, Media/Books/Audio/IPTV, AdGuard LAN DNS, NFS+SMB server, Homarr `Xaebia`, dormant *Arr/Immich/Dograh/Radicle/CI |
| **`narwal`** | `vps3414490` | `ssh narwal` (`153.75.251.202`) | `100.64.0.3` / `fd7a:115c:a1e0::3` | `153.75.251.202` | Debian 13 (`6.12.90+deb13.1-amd64`), `fish` | 15 GiB RAM (6.6 GiB used), 953 MiB swap | `sda` 320G (`sda4` 313G ext4 `/`, `sda2` 954M `/boot`, `sda3` 954M swap) + NFS `/srv/media/zima` | Public Edge (Caddy TLS proxy, dual Headscale + Headplane, AdGuard DNS, RustDesk), *Arr+Gluetun, Nextcloud+Collabora, Media mirror, XMetaspace (Matrix/MAS/Passport), Homarr `Narwallagram`, Dresby staging, Narhorn/crons |

### Cross-Host Interconnections
- **NFS Export (`zima` -> `narwal`):** `zima` `/etc/exports` exports `/srv/media 100.64.0.3(rw,sync,no_subtree_check,no_root_squash)`.
- **NFS/SSHFS Mount & Hot Cache (`narwal` <- `zima`):** `narwal` mounts `100.64.0.6:/srv/media` at `/srv/media/zima` (NFSv3 in `/etc/fstab` + `narwal-autoheal.sh`; NFSv4.2 in `nfs-health-check.sh`; SSHFS in `zima-mount.sh`) and runs `/usr/local/bin/narwal-sync.sh` hourly via cron to maintain a 100 GiB LRU-evicted local cache under `/srv/media/{videos,music,audiobooks}` (with `vps-cache-cleanup.timer` moving aged/large files back to `/srv/media/zima`).
- **Reverse SSHFS Mount (`zima` <- `narwal`):** `zima` defines `srv-media-vps.automount` / `.mount` for `root@100.64.0.3:/srv/media -> /srv/media/vps`.
- **Tailscale Proxy Routing (`narwal` -> `zima`):** `narwal` Caddy (`*.z.narwallagram.com`) proxies over Tailscale (`100.64.0.6`) to `zima` services (18 subdomains; `watch.z` & `music.z` public, remaining 16 tailnet-gated via `@blocked`).

---

## 2. `zima` (`zimaebian`) Complete Inventory

### 2.1 Storage, Filesystems, Exports, Samba & GPUs
- **Block Devices & `/etc/fstab`:**
  - `/dev/nvme0n1p2` (237.5G `ext4`, `errors=remount-ro`) -> `/`
  - `/dev/nvme0n1p1` (1G `vfat`, `umask=0077`) -> `/boot/efi`
  - `/dev/sdb` (18.2T `btrfs`, `UUID=74110920-...`, 0 subvolumes) -> `/srv/photos` (`library/`, `external/`, `encoded-video/`, `thumbs/`, `upload/`, `profile/`, `backups/`, `archive/`, `_review/`)
  - `/dev/sdc` (18.2T `btrfs`, `UUID=cfb18c61-...`, 0 subvolumes) -> `/srv/media` (`videos/`, `tv -> /srv/media/videos/Series`, `music/`, `books/`, `audiobooks/`, `downloads/`, `radicle/`, `_archive/`, `_originals/`, `vps/`)
  - `/dev/sda` (7.3T `ST8000DM004`) -> unmounted
- **NFS Exports (`/etc/exports`):**
  - `/srv/media 100.64.0.3(rw,sync,no_subtree_check,no_root_squash)`
- **Samba (`/etc/samba/smb.conf`):**
  - `[global]`: `workgroup = WORKGROUP`, `server role = standalone server`, `map to guest = bad user`, `obey pam restrictions = yes`, `pam password change = yes`
  - Shares: `[homes]`, `[printers]`, `[print$]` (served via `smbd.service`, `nmbd.service`, `winbind.service` on `:445`, `:139`, `:137-138`)
- **GPUs:**
  - `00:02.0` Intel Alder Lake-UP3 GT2 (Iris Xe): `/dev/dri` passed into `jellyfin` (`--device /dev/dri:/dev/dri --group-add=44 --group-add=992`)
  - `07:00.0` NVIDIA AD107GL (RTX 2000 / 2000E Ada Generation): `/opt/enable-gpu.sh` generates `/etc/cdi/nvidia.yaml` via `nvidia-ctk` (`nvidia-cdi-refresh`/`nvidia-persistenced` masked)

### 2.2 Podman Containers on `zima` (30 Total: 11 Running, 19 Exited across 3 Pods + 1 Standalone)

#### A. Active Running Containers (11 — 1 Quadlet + 10 `container-*.service`)
All running containers attach to Podman network `headscale-net` (`10.89.0.0/24`, gw `10.89.0.1`, `dns_enabled=true`).

| Container | Image | Unit File | Host Ports | Env Keys (Redacted) | Mounts / Devices / Limits |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `adguard` | `docker.io/adguard/adguardhome:latest` | Quadlet `/etc/containers/systemd/adguard.container` (`adguard.service`) | `0.0.0.0:3000->80/tcp` (53, 443, 853, 5443, 6060 exposed) | — | IP `10.89.0.52`; `/opt/adguard/conf:/opt/adguardhome/conf`, `/opt/adguard/work:/opt/adguardhome/work` |
| `jellyfin` | `docker.io/jellyfin/jellyfin:latest` | `/etc/systemd/system/container-jellyfin.service` | `0.0.0.0:8096->8096/tcp` | — | `/var/lib/jellyfin/{config,cache,web}`, `/srv/media:/media:Z`, `/dev/dri:/dev/dri` |
| `jellyfin-proxy` | `localhost/jellyfin-proxy:latest` | `/etc/systemd/system/container-jellyfin-proxy.service` | `0.0.0.0:8097->8097/tcp` | — | `/opt/jellyfin-proxy/proxy.py:/proxy.py:ro,Z` |
| `navidrome` | `docker.io/deluan/navidrome:latest` | `/etc/systemd/system/container-navidrome.service` | `0.0.0.0:4533->4533/tcp` | `ND_DATAFOLDER=/data`, `ND_MUSICFOLDER=/music`, `ND_PORT=4533`, `ND_LOGLEVEL=info`, `ND_SESSIONTIMEOUT=24h`, `ND_BASEURL=""`, `ND_ENABLETRANSCODINGCONFIG=true`, `ND_LISTENBRAINZ_ENABLED=false`, `ND_LISTENBRAINZ_BASEURL=http://koito:4110/apis/listenbrainz`, `ND_LISTENBRAINZ_TOKEN=<REDACTED>` | `/var/lib/navidrome/data:/data:Z`, `/srv/media/music:/music:Z` |
| `navidrome-proxy` | `localhost/navidrome-proxy:latest` | `/etc/systemd/system/container-navidrome-proxy.service` | `0.0.0.0:4534->4534/tcp` | — | `/opt/navidrome-proxy/proxy.py:/proxy.py:ro,Z` |
| `koito` | `docker.io/gabehf/koito:latest` | `/etc/systemd/system/container-koito.service` | `0.0.0.0:4110->4110/tcp` | `KOITO_DEFAULT_USERNAME=admin`, `KOITO_DEFAULT_PASSWORD=<REDACTED>`, `KOITO_LISTEN_PORT=4110`, `KOITO_LOGIN_GATE=false`, `KOITO_ENABLE_STRUCTURED_LOGGING=false` | `/var/lib/koito:/etc/koito:Z`, `Type=simple`, `--sdnotify=ignore` |
| `kavita` | `docker.io/jvmilazz0/kavita:latest` | `/etc/systemd/system/container-kavita.service` | `0.0.0.0:5000->5000/tcp` | `TZ=America/New_York` | `/var/lib/kavita/config:/kavita/config:Z`, `/srv/media/books:/books:Z` |
| `audiobookshelf` | `ghcr.io/advplyr/audiobookshelf:latest` | `/etc/systemd/system/container-audiobookshelf.service` | `0.0.0.0:13378->80/tcp` | `TZ=America/New_York`, `AUDIOBOOKSHELF_UID=1000`, `AUDIOBOOKSHELF_GID=1000` | `/var/lib/audiobookshelf/{config,metadata}`, `/srv/media/audiobooks:/audiobooks:Z` |
| `dispatcharr` | `ghcr.io/dispatcharr/dispatcharr:latest` | `/etc/systemd/system/container-dispatcharr.service` (`/opt/dispatcharr/docker-compose.yml`) | `0.0.0.0:9191->9191/tcp` | `DISPATCHARR_ENV=aio`, `REDIS_HOST=localhost`, `CELERY_BROKER_URL=redis://localhost:6379/0`, `DISPATCHARR_LOG_LEVEL=info` | `/opt/dispatcharr/data:/data`, `/opt/TVPass.m3u:/data/playlists/TVPass.m3u:ro`, `/opt/dispatcharr/theme:/app/theme:ro`, `nginx-default.conf`, `uwsgi.ini` |
| `homarr` | `ghcr.io/homarr-labs/homarr:latest` | `/etc/systemd/system/container-homarr.service` | `0.0.0.0:7575->7575/tcp` | `SECRET_ENCRYPTION_KEY=<REDACTED>` | `--memory=2048m`, `/opt/homarr:/appdata:Z`, `/run/podman/podman.sock:/var/run/docker.sock:Z` |
| `dashdot` | `ghcr.io/mauricenino/dashdot:latest` | `/etc/systemd/system/container-dashdot.service` | `0.0.0.0:3001->3001/tcp` | — | `--privileged`, `/:/mnt/host:ro`, `/run/podman/podman.sock:/var/run/docker.sock:ro` |

*(Also on disk disabled: `/etc/systemd/system/container-homarr-proxy.service` -> `localhost/homarr-proxy:latest`, `:61210`.)*

#### B. Exited Pods & Standalone Containers on `zima` (19 Containers across 3 Pods + 1 Standalone)
1. **`pod_media` (`/opt/media/compose.yaml`, `servarrnetwork` `172.39.0.0/24`) — 7 Exited (9 services defined in compose):**
   - `gluetun` (`qmcgaw/gluetun:latest`, PIA OpenVPN/WireGuard, ports `6881`, `8000`, `8081`, `8191`, `9696`, `/opt/media/gluetun:/gluetun`, `/dev/net/tun`, `NET_ADMIN`/`NET_RAW`)
   - `qbittorrent` (`linuxserver/qbittorrent:latest`, `network_mode: service:gluetun`, `/opt/media/qbittorrent:/config`, `/srv/media:/data`, WebUI `:8081`)
   - *(Defined in compose: `prowlarr` `:9696`, `flaresolverr` `:8191` — also under `gluetun`)*
   - `sonarr` (`linuxserver/sonarr:latest`, `:8989`, `/opt/media/sonarr:/config`, `/srv/media:/data`)
   - `radarr` (`linuxserver/radarr:latest`, `:7878`, `/opt/media/radarr:/config`, `/srv/media:/data`)
   - `lidarr` (`linuxserver/lidarr:latest`, `:8686`, `/opt/media/lidarr:/config`, `/srv/media:/data`)
   - `bazarr` (`linuxserver/bazarr:latest`, `:6767`, `/opt/media/bazarr:/config`, `/srv/media:/data`)
   - `seerr` (`seerr/seerr:latest`, `:5055`, `/opt/media/seerr:/app/config`)
2. **`pod_immich` (`/opt/immich/compose.yaml`, `immich.service`, `immich-net` `172.40.0.0/24`) — 4 Exited:**
   - `immich_postgres` (`pgvectors`, `/opt/immich/postgres:/var/lib/postgresql/data`)
   - `immich_redis` (`valkey:9`, `/opt/immich/redis:/data`)
   - `immich_server` (`ghcr.io/immich-app/immich-server:release`, `:2283`, `/srv/photos:/data`, `/srv/photos/external:/external-media`)
   - `immich_ml` (`ghcr.io/immich-app/immich-machine-learning:release`, `/opt/immich/ml-cache:/cache`)
3. **`pod_dograh` (`/root/dograh/podman-compose.yaml`, `dograh_app-network`) — 7 Exited:**
   - `dograh_postgres_1` (`pgvector:pg17`, vol `dograh_postgres_data`)
   - `dograh_redis_1` (`redis:7`, vol `dograh_redis_data`)
   - `minio` (`minio/minio:latest`, `:9000-9001`, vol `dograh_minio-data`)
   - `dograh-voice` (`python:3.12-slim`, `127.0.0.1:5800`, vol `dograh_voice-venv`, `/root/dograh/{local_voice_server.py,vibe_voices,deploy/voice-entrypoint.sh}`)
   - `dograh_api_1` (`dograh-api:latest`, `:8000`, vol `dograh_shared-tmp`, `/root/dograh/docker-patches/*`)
   - `dograh_ui_1` (`dograh-ui:latest`, `:3010`)
   - `eliza-gateway` (`nginx:alpine`, `0.0.0.0:3010->3010`, `/root/dograh/nginx-proxy/default.conf`)
4. **Standalone Exited (1):**
   - `coturn` (`coturn/coturn:4.8.0`, `:3477/tcp+udp`, `49152-49200/udp`)

### 2.3 Native Services, Mount/Template Units & Cron on `zima`
- **Active Native Units:**
  - `qui.service` (`/opt/qui/qui serve --config-dir /opt/qui`, `QUI__HOST=0.0.0.0`, `QUI__PORT=7476`)
  - `smbd.service`, `nmbd.service`, `winbind.service` (`:445`, `:139`, `:137-138`)
  - `nfs-server.service`, `nfs-mountd.service`, `rpcbind.service` (`:2049`, `:4000`, `:4002`, `:111`)
  - `tailscaled.service` (`100.64.0.6`, `:41641/udp`)
  - `cockpit.socket` (`:9090`)
  - `smartmontools.service`
- **Enabled-but-Inactive / Template / Automount Units:**
  - `caddy-zima.service` (enabled, inactive) — `/etc/caddy/Caddyfile.zima` (`CADDYPATH=<REDACTED>`)
  - `immich.service` (enabled, inactive) — `/usr/bin/podman-compose -f /opt/immich/compose.yaml up -d`
  - `radicle-node.service` (enabled, activating) — `/root/.radicle/bin/radicle-node --listen 0.0.0.0:8776`, `RAD_HOME=/srv/media/radicle/.radicle`, `RAD_PASSPHRASE=<REDACTED>`
  - `sexos-runner@.service` (disabled template) — `User=ghrunner`, `/usr/local/bin/sexos-runner-slot %i`, `/etc/sexos-runner/{runner.env,pat}` (`RUNNER_REPO=Xaebia/sexos`, `RUNNER_LABELS=self-hosted,linux,x64,kvm,pku,sexos-zima`, `--device /dev/kvm`)
  - `srv-media-vps.automount` & `srv-media-vps.mount` (automount enabled) — SSHFS `root@100.64.0.3:/srv/media -> /srv/media/vps`
- **Root Cron (`crontab -l`):**
  - `*/2 * * * * /opt/media/pf-sync.sh` (reads forwarded port from `gluetun:/tmp/gluetun/forwarded_port` and updates qBittorrent `listen_port`)
- **Dormant On-Disk Directories:** `/opt/speedtest`, `/opt/weathr`, `/opt/tracearr/data`, `/opt/narwal`.

### 2.4 Caddyfiles & Themes on `zima`
1. **`/etc/caddy/Caddyfile.zima`** (14 HTTP LAN site blocks): `http://{home,dash,watch,music,books,audiobooks,listen,shows,movies,tunes,subs,index,requests,dl}.z.narwallagram.com` -> `localhost:{7575,3001,8097,4534,5000,13378,4110,8989,7878,8686,6767,9696,5055,8081}` *(backup `/etc/caddy/Caddyfile.zima.bak.20260607_171459` exists on disk — excluded from active sites)*.
2. **`/etc/caddy/Caddyfile`** (15 HTTP LAN site blocks): Same 14 blocks + `http://tv.z.narwallagram.com` -> `localhost:9191`.
3. **`/opt/caddy-zima/Caddyfile`** (18 site blocks + `{ local_certs }` global block): Adds `sys.z` (`:3001`), `qui.z` (`:7476`), `im.z.narwallagram.com:80` (`127.0.0.1:2283` with `{ flush_interval -1 }`), `dns.z` (`10.89.0.51:80`), plus `redir / /web/ 308` (`watch.z`) and `redir / /app/ 308` (`music.z`); `/opt/caddy-zima/data/caddy/` stores local CA PKI (`pki/authorities/local/{root,intermediate}.{crt,key}` `<REDACTED>`), ACME accounts, and 16 local `*.z.narwallagram.com` cert bundles (17 `tls_certs` total).
4. **`/var/lib/caddy/`:** Contains `{jellyfin,navidrome,}-theme.{css,js}`, `airi/` static PWA, `autosave.json`, and local PKI `.local/share/caddy/pki/authorities/local/{root,intermediate}.{crt,key}` (`<REDACTED>`).

### 2.5 Application Configs & Homarr `Xaebia` on `zima`
- **AdGuardHome (`/opt/adguard/conf/AdGuardHome.yaml`):** `schema_version: 34`, `http.address: 0.0.0.0:80`, `dns.port: 53`, `upstream_dns: [https://dns10.quad9.net/dns-query]`, `enable_dnssec: true`, 2 filters, rewrite `requests.narwallagram.com -> 153.75.251.202`, `users[0].password: <REDACTED>`.
- **Gluetun (`/opt/media/.env`, `/opt/media/gluetun/`):** PIA OpenVPN (`OPENVPN_USER=<REDACTED>`, `OPENVPN_PASSWORD=<REDACTED>`, `SERVER_REGIONS=CA Montreal`, `HTTP_CONTROL_API_KEY=<REDACTED>`, `VPN_PORT_FORWARDING=on`), `dedicated_ip_token` (`<REDACTED>`), `piaportforward.json` (`port`, `token`, `signature`, `expires_at` — `<REDACTED>`).
- **qBittorrent (`/opt/media/qbittorrent/qBittorrent/qBittorrent.conf`):** `WebUI\Port=8081`, `Downloads\SavePath=/data/downloads/`, `Session\Port=31922`, `WebUI\Password_PBKDF2=<REDACTED>` *(nested stub `/opt/media/qbittorrent/qBittorrent/config/qBittorrent.conf` also exists; main file preferred)*.
- ***Arr (`config.xml` / `config.yaml` / `settings.json`):**
  - Sonarr (`:8989`), Radarr (`:7878`), Lidarr (`:8686`), Prowlarr (`:9696`) XML `<Config>` (`ApiKey=<REDACTED>`)
  - Bazarr (`/opt/media/bazarr/config/config.yaml`, YAML): `:6767`, `auth.apikey=<REDACTED>`, `flask_secret_key=<REDACTED>`, `translator.gemini_key=<REDACTED>`, `opensubtitlescom.password=<REDACTED>`
  - Seerr (`/opt/media/seerr/settings.json`, JSON): `main.apiKey=<REDACTED>`, `sessionSecret=<REDACTED>`, `vapidPrivate=<REDACTED>`, `jellyfin` (`172.39.0.1:8096`), `radarr` (`172.39.0.4:7878`), `sonarr` (`172.39.0.3:8989`)
- **qui (`/opt/qui/config.toml`):** `host="localhost"`, `port=7476`, `sessionSecret=<REDACTED>`, `logLevel="INFO"`, SQLite `/opt/qui/qui.db`.
- **Immich (`/opt/immich/{compose.yaml,.env}`):** `UPLOAD_LOCATION=/srv/photos`, `DB_DATABASE_NAME=immich`, `DB_PASSWORD=<REDACTED>`, `IMMICH_SERVER_URL=https://im.z.narwallagram.com`.
- **Dispatcharr + IPTV (`/opt/dispatcharr/*`, `/opt/TVPass.m3u`):** `:9191`, Nginx `sub_filter` branding `tv.narwallagram`, `/opt/TVPass.m3u` (1,111 lines, 555 `#EXTINF` channels).
- **Jellyfin (`/var/lib/jellyfin/config/config/{system,network,encoding,branding}.xml` + `proxy.py`):** `ServerName=watch.narwallagram`, `InternalHttpPort=8096`, `HardwareAccelerationType=qsv` (`/dev/dri/renderD128`), custom CSS/splashscreen; `proxy.py` on `:8097`.
- **Navidrome + Kavita + Audiobookshelf + Koito:** Navidrome configured via `ND_*` env vars (`ND_LISTENBRAINZ_TOKEN=<REDACTED>`) + `proxy.py` on `:4534`; Kavita `/var/lib/kavita/config/appsettings.json` (`Port=5000`, `TokenKey=<REDACTED>`); Audiobookshelf (`:13378`, `absdatabase.sqlite`); Koito (`:4110`, `koito.db`, `KOITO_DEFAULT_PASSWORD=<REDACTED>`).
- **Radicle (`/srv/media/radicle/.radicle/config.json`, `keys/radicle`):** `node.alias="xirtus"`, `node.network="main"`, private key `<REDACTED>`.
- **Homarr (`/opt/homarr/db/db.sqlite` — 35 Drizzle tables):**
  - Board: `id='a6q295n4n0dssaaygzerxnqk'`, `name='Xaebia'`, `page_title='Xaebia'`, `logo_image_url='/api/user-medias/nv9u1eaer6cda5wpep4gwvpq'`, `background_image_url='/api/user-medias/be95ixfl21nvy90dubyxizsa'`, `primary_color='#0fc0d9'`, `secondary_color='#40c057'`, `opacity=100`, `item_radius='lg'`, `custom_css` (~16,125 B frosted-glass cards + neon health rings `#00e5ff`/`#ff00ff`/`#ff9100`/`#00ff88`).
  - Media blobs (4): `nv9u1eaer6cda5wpep4gwvpq` (`qrbtc.png`, `image/png`, 206,299 B), `l2fek56yvp7kvbu35np9rq0x` (`img.webp`, `image/webp`, 123,496 B), `dcf5pgzxmjav1tctv7cj1kt3` (`Copilot_20251205_031033.png`, `image/png`, 3,944,222 B), `be95ixfl21nvy90dubyxizsa` (`homearr.webp`, `image/webp`, 92,410 B).
  - Apps: 17; Items: 19; Integrations: 12 (`integrationSecret`: 9 `<REDACTED>`); Search engines: 3 (`g`, `yt`, `docs`).

---

## 3. `narwal` (`vps3414490`) Complete Inventory

### 3.1 Storage, Mounts & Firewall
- **`/etc/fstab`:**
  - `/dev/sda4` (313G `ext4`) -> `/`
  - `/dev/sda2` (954M `ext4`) -> `/boot`
  - `/dev/sda3` (954M swap) -> `[SWAP]`
  - 5 bind mounts: `nextcloud_html/_data/data/admin/files/Music -> /srv/media/music/Nextcloud`, `/data/media/downloads -> /srv/media/downloads`, `/srv/media/videos -> /data/media/videos`, `/data/media/tv -> /srv/media/tv`, `/data/media/movies -> /srv/media/movies`
  - NFSv3 mount: `100.64.0.6:/srv/media -> /srv/media/zima` (`soft,timeo=50,retrans=2,bg,noatime,nfsvers=3`)
- **Firewall (`/etc/narwal/guard.nft`, `narwal-guard.service`):**
  - `table inet narwal_guard`, `chain pre` (`prerouting`, priority `-150`): drops new TCP on `eth0` outside `{22, 53, 80, 443, 21115-21119}` and drops new UDP on `eth0` port `6881`.

### 3.2 Podman Containers on `narwal` (56 Total: 44 Running, 10 Exited, 2 Stopped)

#### A. Standalone & Infrastructure Services (`container-*.service` — 21 Unit Files + `podman-compose-media.service` + `seerr-capped.service`)
- **Edge & Core (3 running):**
  - `caddy` (`docker.io/library/caddy:latest`, `container-caddy.service`, standalone on `headscale-net` + `xmeta`, `:80/tcp`, `:443/tcp+udp`, `/etc/caddy/Caddyfile`, `/etc/caddy/config`, `/var/lib/caddy:/data`)
  - `adguard` (`docker.io/adguard/adguardhome:latest`, `container-adguard.service`, `100.64.0.3:53/tcp+udp`, `153.75.251.202:53/tcp+udp`, `3002:3000/tcp`, `/opt/adguard/{conf,work}`)
  - `headplane` (`ghcr.io/tale/headplane:latest-shell`, `container-headplane.service`, `:3000`, `/etc/headplane/config.yaml`, `/etc/headscale/config.yaml`)
- **Nextcloud + Collabora (4 running):**
  - `nextcloud` (`nextcloud:31-apache`, `container-nextcloud.service`, `:80` internal, vol `nextcloud_html`, `/srv/media/videos:/mnt/videos`, `POSTGRES_PASSWORD=<REDACTED>`, `NEXTCLOUD_ADMIN_PASSWORD=<REDACTED>`)
  - `nextcloud-db` (`postgres:17-alpine`, `container-nextcloud-db.service`, `:5432` internal, vol `nextcloud_db`, `POSTGRES_PASSWORD=<REDACTED>`)
  - `nextcloud-redis` (`redis:7-alpine`, `container-nextcloud-redis.service`, `:6379` internal)
  - `collabora` (`collabora/code:latest`, `container-collabora.service`, `:9980` internal, `SYS_ADMIN`)
- **Media, Books, Music, Dashboard & Telemetry (12 running + 1 failed unit):**
  - `jellyfin2` (`jellyfin/jellyfin:latest`, `container-jellyfin.service`, `:8096`, `Wants=srv-media-zima.mount`, `/var/lib/jellyfin/{config,cache,web}`, `/srv/media:/media:Z`)
  - `jellyfin-proxy` (`jellyfin-proxy:latest`, `container-jellyfin-proxy.service`, `:8097` internal)
  - `navidrome` (`deluan/navidrome:latest`, `container-navidrome.service`, `:4533`, `ND_*` envs incl. `ND_LISTENBRAINZ_TOKEN=<REDACTED>`)
  - `navidrome-proxy` (`navidrome-proxy:latest`, `container-navidrome-proxy.service`, `:4534` internal)
  - `koito` (`gabehf/koito:latest`, `container-koito.service`, `:4110`, `KOITO_DEFAULT_PASSWORD=<REDACTED>`)
  - `kavita` (`jvmilazz0/kavita:latest`, `container-kavita.service`, `:5000`, `/var/lib/kavita/config`, `/srv/media/books`, `nextcloud_html/.../books:/books/nextcloud:ro`)
  - `audiobookshelf` (`ghcr.io/advplyr/audiobookshelf:latest`, `container-audiobookshelf.service`, `:13378`, `/var/lib/audiobookshelf/{config,metadata}`)
  - `tracearr` (`darkalchemy2137/distracearr:latest`, `container-tracearr.service`, `:3030->3000`, `--memory=512m`, `/opt/tracearr/data` + 4 volumes)
  - `homarr` (`ghcr.io/homarr-labs/homarr:latest`, `container-homarr.service`, `:7575` internal, `SECRET_ENCRYPTION_KEY=<REDACTED>`, `/opt/homarr:/appdata:Z`)
  - `homarr-proxy` (`localhost/homarr-proxy:latest`, `container-homarr-proxy.service`, `:61210`)
  - `dashdot` (`ghcr.io/mauricenino/dashdot:latest`, `container-dashdot.service`, `:3001`, `--privileged`)
  - `glances` (`nicolargo/glances:latest`, `container-glances.service`, `:61208`)
  - `dispatcharr` (`container-dispatcharr.service` — **`loaded failed failed`** on `narwal`; `/opt/dispatcharr`, `/opt/TVPass.m3u`)
  - *(Legacy unit on disk: `container-headscale.service`, superseded by native `headscale.service`.)*

#### B. 4 Pods + Legacy Exited Stack on `narwal`
1. **`pod_media` (`/opt/compose/media/compose.yaml`, `servarrnetwork` `172.39.0.0/24`) — 10 Running + 1 Exited (`flaresolverr`):**
   - `gluetun` (`172.39.0.2`, PIA VPN, ports `6881/tcp+udp`, `8000`, `8081`, `8191`, `9117`, `9696`, `/opt/compose/media/gluetun`)
   - `qbittorrent`, `prowlarr` (`:9696`), `jackett` (`:9117`), `flaresolverr` (`:8191`, exited) — all `network_mode: service:gluetun`
   - `sonarr` (`172.39.0.3:8989`), `radarr` (`172.39.0.4:7878`), `lidarr` (`172.39.0.5:8686`), `bazarr` (`172.39.0.6:6767`), `seerr` (`172.39.0.7:5055`, `seerr-capped.service` `MemoryMax=384M`), `whisparr` (`172.39.0.9:6969`, `ghcr.io/hotio/whisparr:v3`)
2. **`pod_rustdesk` (`/opt/rustdesk/compose.yaml`, `headscale-net`) — 3 Running:**
   - `rustdesk-hbbs` (`21115/tcp`, `21116/tcp+udp`, `21118/tcp`), `rustdesk-hbbr` (`21117/tcp`, `21119/tcp`), `rustdesk-api` (`21114/tcp`, `RUSTDESK_API_KEY=<REDACTED>`, `RUSTDESK_API_SECRET_KEY=<REDACTED>`, `/opt/rustdesk/api-db`); keys `id_ed25519` (`<REDACTED>`) / `id_ed25519.pub`
3. **`pod_narwal` (XMetaspace + Matrix — `/opt/xmeta/deploy/narwal/docker-compose.yml`, `xmeta` + `headscale-net`) — 7 Running:**
   - `xmeta-postgres` (`postgres:17-alpine`, `127.0.0.1:55433->5432`)
   - `xmeta-synapse` (`matrixdotorg/synapse:latest`, `127.0.0.1:8008->8008`, `8448`, `19090`)
   - `xmeta-mas` (`matrix-authentication-service:latest`, `127.0.0.1:8083->8080`, `/opt/xmeta/runtime/mas`)
   - `xmeta-passport` (`127.0.0.1:8091`), `xmeta-realtime` (`127.0.0.1:8092`), `xmeta-world` (`127.0.0.1:8093`), `xmeta-private-passage` (`127.0.0.1:8094`)
4. **`dresby-staging` (`3c9923eba33d`, Degraded: 5 Running incl. infra + 2 Stopped; `/opt/dresby/repo/infra/container-hardening/podman-pods/dresby-pod.narwal-staging.yaml`):**
   - Running: `3c9923eba33d-infra` (`127.0.0.1:3010->3002`), `dresby-staging-postgres` (`pgvector:pg16`), `dresby-staging-redis` (`redis:7-alpine`), `dresby-staging-worker` (`dresby-api:latest`), `dresby-staging-scheduler` (`ofelia:latest`, `/opt/dresby/shared/staging/ofelia/config.ini`)
   - Stopped: `dresby-staging-minio`, `dresby-staging-api`
5. **Legacy Exited `dograh` / `coturn` Stack (9 Exited):**
   - `dograh-postgres-1`, `dograh-redis-1`, `dograh-voice`, `dograh-api-1`, `dograh-ui-1`, `dograh_init`, `minio`, `nginx_https` (`:8888`), `coturn` (`:3479`, `:5350`, `49152-49200/udp`)

### 3.3 Native Services, Dual Headscale, Crons & Timers on `narwal`
- **8 Native Services (+ 4 Auxiliary Proxy / Health Units & `/lib/systemd/system/headscale.service`):**
  1. `headscale.service` (`/lib/systemd/system/headscale.service`, `/etc/headscale/config.yaml`, `0.0.0.0:8080`, grpc `127.0.0.1:50443`, metrics `127.0.0.1:9090`, embedded DERP `region_id=999` + STUN `:3478/udp`, `server_url: https://vpn.narwallagram.com`, `base_domain: net.narwallagram.com`, `100.64.0.0/10` + `fd7a:115c:a1e0::/48`, split DNS `narwallagram.com -> 100.64.0.3`, 39 `extra_records`, `noise_private.key=<REDACTED>`, `derp_server_private.key=<REDACTED>`)
  2. `headscale-sexos.service` (`/etc/headscale-sexos/config.yaml`, `10.89.0.1:8088`, grpc `127.0.0.1:50444`, `server_url: https://sexos-vpn.narwallagram.com`, `base_domain: sexos-net.narwallagram.com`, `100.85.0.0/16` + `fd7a:115c:a1e0:62::/64`, `noise.key=<REDACTED>`)
  3. `qui.service` (`/opt/qui/qui serve --config-dir /opt/qui`, `:7476`, `sessionSecret=<REDACTED>`)
  4. `glances-proxy.service` (`/usr/bin/python3 /opt/sys-monitor/proxy.py`, `:61209 -> glances:61208`)
  5. `vpn-widget.service` (`/usr/bin/python3 /opt/media/vpn-widget.py`, `:8880`, 29 PIA regions)
  6. `narhorn-bridge.service` (`/usr/bin/node /opt/narhorn/bridge/server.js`, `/etc/narhorn/bridge.env` `<REDACTED>`, `:4000`)
  7. `narwal-guard.service` (`/usr/sbin/nft -f /etc/narwal/guard.nft`)
  8. `zima-mount.service` (`/usr/local/bin/zima-mount.sh`)
  - Auxiliary `/etc/systemd/system/*.service` units: `health-server.service` (`/opt/sys-monitor/health-server.py`), `homarr-proxy.service` (`/opt/sys-monitor/homarr-proxy.py`), `navidrome-proxy.service` (`/opt/navidrome-proxy/proxy.py`), `qui-proxy.service` (`/opt/qui/rename-proxy.py`).
- **6 Custom Systemd Timers (+ 16 transient podman healthcheck timers):**
  - `narwal-autoheal.timer` (5m, `/usr/local/bin/narwal-autoheal.sh`)
  - `navidrome-cleanup.timer` (2m, `/opt/navidrome-cleanup/cleanup.sh`)
  - `xmeta-mas-watchdog.timer` (2m, `/opt/xmeta/deploy/narwal/systemd/xmeta-mas-watchdog.sh`)
  - `nfs-health-check.timer` (5m, `/usr/local/bin/nfs-health-check.sh`)
  - `vps-cache-cleanup.timer` (daily, `/usr/local/bin/vps-cache-cleanup.sh`)
  - `collabora-idle-check.timer` (5m, `/usr/local/bin/collabora-idle-check.sh`)
- **Cron Jobs (10 entries: 7 root `crontab -l` incl. `@reboot` + 1 `/etc/cron.d/nextcloud` + 2 `/etc/cron.d/e2scrub_all`):**
  - `*/5 * * * * /opt/tweet-fetcher.py` (uses `/etc/narwal/x.env`, `<REDACTED>`)
  - `*/5 * * * * /opt/cf-proxy.py`
  - `*/2 * * * * /opt/iss-proxy.py`
  - `0 * * * * /usr/local/bin/narwal-sync.sh`
  - `* * * * * /opt/dresby/shared/staging/monitoring/health-check.sh`
  - `*/20 * * * * /opt/network-feed.py`
  - `@reboot` `firstbootkvm`
  - `/etc/cron.d/nextcloud`: `*/1 * * * * root podman exec -u www-data nextcloud php -f /var/www/html/cron.php`
  - `/etc/cron.d/e2scrub_all`: `30 3 * * 0 root test -e /run/systemd/system || SERVICE_MODE=1 /usr/libexec/e2fsprogs/e2scrub_all_cron` and `10 3 * * * root test -e /run/systemd/system || SERVICE_MODE=1 /sbin/e2scrub_all -A -r`

### 3.4 All 62 Caddy Reverse Proxy Blocks on `narwal` (`/etc/caddy/Caddyfile` + `/etc/caddy/config/xmeta.caddy`)
- **Global & Include:** `{ servers { protocols h1 h2 } }`; `import /config/xmeta.caddy`; 189 files (1.3 MiB, 60 Let's Encrypt cert bundles incl. `narhorn.narwallagram.com`) under `/var/lib/caddy/caddy/`.
- **Public `narwallagram.com` & `latterwave.com` Sites (17):**
  - `vpn.narwallagram.com` -> `10.89.0.1:8080` (Headscale)
  - `sexos-vpn.narwallagram.com` -> `10.89.0.1:8088` (Headscale-SexOS)
  - `cloud.narwallagram.com` -> `nextcloud:80`; `www.cloud.narwallagram.com` -> redir `301`
  - `docs.narwallagram.com` -> `collabora:9980` (`max_size 100MB`); `office.narwallagram.com` -> redir `301` to `https://cloud.narwallagram.com`
  - `watch.narwallagram.com` -> `jellyfin-proxy:8097` + `/jellyfin-theme.{css,js}`, `/fonts/*`; `x.narwallagram.com`, `www.x.narwallagram.com` -> redir `301`
  - `music.narwallagram.com` -> `navidrome-proxy:4534` + `/theme.{css,js}`, `/fonts/*`
  - `tv.narwallagram.com` -> `10.89.0.1:9191`
  - `kawai.narwallagram.com` -> static `/data/airi` (`file_server`)
  - `data.narwallagram.com` -> static `/data/narwallagram` (`/cf-trace.json`, `/iss.json`, `/latest-tweet.json`, `/network.json`)
  - `narhorn.narwallagram.com` -> `10.89.0.1:4000`
  - `watch.z.narwallagram.com` -> `100.64.0.6:8097`
  - `music.z.narwallagram.com` -> `100.64.0.6:4534`
  - `play.latterwave.com` -> static `/data/play.latterwave.com` (`*.glb` `model/gltf-binary`)
- **Tailnet-Only (`@blocked not remote_ip 100.64.0.0/10 127.0.0.0/8 10.89.0.0/16`) Sites (38):**
  - Local: `admin.narwallagram.com` + `http://153.75.251.202` (`headplane:3000`), `books` (`kavita:5000`), `audiobooks` (`audiobookshelf:80`), `listen` (`koito:4110`), `sys` (`10.89.0.1:61209`), `home` (`homarr-proxy:61210`), `dash` (`dashdot:3001`), `rd` (`rustdesk-api:21114`), `dns` (`adguard:80`), `track` (`tracearr:3000`), `region` (`10.89.0.1:8880`), `qui` (`10.89.0.1:7476`), `adults` (`172.39.0.9:6969`), `requests` (`172.39.0.7:5055`), `movies` (`172.39.0.4:7878`), `shows` (`172.39.0.3:8989`), `tunes` (`172.39.0.5:8686`), `subs` (`172.39.0.6:6767`), `index` (`172.39.0.2:9696`), `dl` (`172.39.0.2:8081`).
  - `zima` over Tailscale (`100.64.0.6`): `home.z` (`7575`), `books.z` (`5000`), `audiobooks.z` (`13378`), `listen.z` (`4110`), `adults.z` (`6969`), `movies.z` (`7878`), `shows.z` (`8989`), `tunes.z` (`8686`), `subs.z` (`6767`), `index.z` (`9696`), `dl.z` (`8081`), `sys.z` (`3001`), `dash.z` (`3001`), `qui.z` (`7476`), `im.z` (`2283`), `dns.z` (`3000`); plus `requests.z` (currently pointing to local `172.39.0.7:5055`).
- **`xirtus.com` Routes (`/etc/caddy/config/xmeta.caddy` — 7 site blocks):**
  - `passport.xirtus.com` (`xmeta-passport:8091` / `xmeta-world:8093`), `metaspace.xirtus.com` (`xmeta-world:8093`), `realtime.xirtus.com` (`xmeta-realtime:8092`), `matrix.xirtus.com` + `matrix.xirtus.com:8448` (`xmeta-mas:8080` + `xmeta-synapse:8008`), `auth.xirtus.com` (`forward_auth xmeta-passport:8091` + `xmeta-mas:8080` + static `/config/messenger/public`), `passage.xirtus.com` (`xmeta-private-passage:8094`).

### 3.5 Homarr `Narwallagram` on `narwal`
- **Database:** `/opt/homarr/db/db.sqlite` (35 Drizzle ORM tables, `PRAGMA journal_mode = delete`).
- **Board:** `id='a6q295n4n0dssaaygzerxnqk'`, `name='Narwallagram'`, `page_title='Narwallagram'`, `logo_image_url='/api/user-medias/nv9u1eaer6cda5wpep4gwvpq'`, `background_image_url='/api/user-medias/l2fek56yvp7kvbu35np9rq0x'`, `primary_color='#fab005'`, `secondary_color='#40c057'`, `opacity=100`, `item_radius='lg'`, `custom_css` (14,889 B frosted-glass cards + neon rings).
- **Media blobs (2):** `nv9u1eaer6cda5wpep4gwvpq` (`qrbtc.png`, `image/png`, 206,299 B), `l2fek56yvp7kvbu35np9rq0x` (`img.webp`, `image/webp`, 123,496 B).
- **Apps:** 17; **Items:** 24; **Integrations:** 6 (`integrationSecret`: 4 `<REDACTED>`); **Search engines:** 3 (`g`, `yt`, `docs`).

### 3.6 Noted Live Configuration Drifts on `narwal`
1. **`/opt/media` vs `/opt/compose/media`:** `podman-compose-media.service` (`WorkingDirectory=/opt/media`) and `/opt/media/vpn-widget.py` (edits `/opt/media/.env`) target `/opt/media/`, whereas running `pod_media` containers bind `/opt/compose/media/*` and `/data/media`.
2. **SSHFS vs NFSv3 vs NFSv4.2:** `zima-mount.service` (`/usr/local/bin/zima-mount.sh`) uses SSHFS, `/etc/fstab` + `narwal-autoheal.sh` mount `100.64.0.6:/srv/media` with `nfsvers=3`, and `nfs-health-check.sh` remounts with `nfsvers=4.2`.
3. **`container-dispatcharr.service` Failed:** Unit is `failed` on `narwal` while `tv.narwallagram.com` points to `10.89.0.1:9191` and `dispatcharr` runs actively on `zima:9191`.
4. **`caddy` Standalone:** `caddy` runs as a standalone container attached to `headscale-net` + `xmeta` rather than inside `pod_narwal`.
5. **`requests.z.narwallagram.com` Drift:** Site block on `narwal` forwards `requests.z` to local `172.39.0.7:5055` instead of `100.64.0.6:5055`.

---

## 4. 1:1 Mapping into `STROUS01` & SexOS Server Engines

| Legacy Domain | `ServerSlotKind` Tag(s) | Target `/system/server/...` Path | Canonical SexOS Engine |
| :--- | :--- | :--- | :--- |
| Boot manifest | `ServerConfig` (1) | `/system/server.toml` | `sex-ops` |
| ACME & TLS certs | `AcmeAccount` (2), `TlsCert` (3) | `/system/server/{acme,tls}/...` | `sex-edge` |
| Headscale + Headplane + DERP | `HeadscaleNodeKey` (4), `HeadscalePreauthKey` (5), `HeadscaleAcl` (6), `HeadscaleInstance` (21) | `/system/server/headscale/...` | `sex-edge` |
| WireGuard + Gluetun/PIA VPN | `WireGuardEgress` (7), `GluetunVpn` (22) | `/system/server/{wg,vpn}/...` | `sex-acquire` / `sex-edge` |
| S3 / Nextcloud + Collabora / DAV | `S3Credentials` (8), `DavAccount` (9), `CloudOffice` (25) | `/system/server/{s3,dav,cloud}/...` | `sex-vault` / `drag-vmm` |
| *Arr / Bazarr / Jackett / Seerr | `ArrIndexerKey` (10) | `/system/server/arr/...` | `sex-acquire` |
| IPTV / Dispatcharr / `TVPass.m3u` | `IptvCredentials` (11), `MediaReaderStack` (26) | `/system/server/{iptv,media_apps}/...` | `drag-vmm` / `sex-media-srv` |
| Radicle seed node | `RadicleIdentity` (12) | `/system/server/radicle/...` | `sex-agent` |
| Jellyfin / Navidrome / Kavita / ABS / Koito / Tracearr | `WatchScrobbleIndex` (13), `MediaReaderStack` (26) | `/system/server/{media,media_apps}/...` | `sex-media-srv` |
| Immich photos & albums | `ImmichAlbumIndex` (14) | `/system/server/photos/...` | `sex-vault` |
| Caddy / AdGuard / qBittorrent / Qui | `EngineManifest` (15), `TorrentControl` (27) | `/system/server/{engines,torrent}/...` | `sex-edge` / `sex-acquire` |
| Containers, Systemd, Crons, Storage, Firewall | `ContainerUnit` (16), `SystemdUnit` (17), `CronJob` (18), `StorageTopology` (19), `FirewallPolicy` (20) | `/system/server/{containers,systemd,cron,storage,firewall}/...` | `sexinit` / `sex-ops` / `sex-edge` |
| RustDesk & Matrix/XMetaspace | `RustDeskRelay` (23), `MatrixXMeta` (24) | `/system/server/{rustdesk,comms}/...` | `sex-edge` / `sex-comms` |
| Homarr boards, CSS & media blobs | `HomarrBoard` (28), `HomarrMedia` (29) | `/system/server/homarr/...` | `sex-ops` |
| Dashdot / Glances / Headplane / Cockpit | `OpsTelemetry` (30) | `/system/server/ops/...` | `sex-ops` |
| Narhorn / Dresby / Dograh / Pollers / Runner | `AgentWorkload` (31) | `/system/server/agents/...` | `sex-agent` |
| Static Caddy sites (`kawai`, `data`, `play`) | `StaticSite` (32) | `/system/server/sites/...` | `sex-edge` |
