#!/bin/bash
# Installs the unattended x17 helper (tools/x17/x17_auto.py) from this checkout; afterwards it keeps itself current from master.
# One-time: run on the Mac to start the unattended x17 installer at every login.
set -e
P=~/Library/LaunchAgents/com.sexos.x17-auto.plist
mkdir -p ~/Projects/Sex/sexwork/x17-auto/requests ~/Projects/Sex/sexwork/x17-auto/done
cp "$(dirname "$0")/x17_auto.py" ~/Projects/Sex/sexwork/x17-auto/x17_auto.py
cat > "$P" <<PL
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
 <key>Label</key><string>com.sexos.x17-auto</string>
 <key>ProgramArguments</key><array><string>/usr/bin/env</string><string>python3</string><string>$HOME/Projects/Sex/sexwork/x17-auto/x17_auto.py</string></array>
 <key>EnvironmentVariables</key><dict><key>PATH</key><string>/opt/homebrew/bin:/usr/local/bin:$HOME/.cargo/bin:/usr/bin:/bin:/usr/sbin:/sbin</string></dict>
 <key>RunAtLoad</key><true/><key>KeepAlive</key><true/>
 <key>StandardOutPath</key><string>$HOME/Projects/Sex/sexwork/x17-auto/agent.log</string>
 <key>StandardErrorPath</key><string>$HOME/Projects/Sex/sexwork/x17-auto/agent.log</string>
</dict></plist>
PL
launchctl bootout gui/$(id -u)/com.sexos.x17-auto 2>/dev/null || true
launchctl bootstrap gui/$(id -u) "$P"
echo "x17-auto running; status in ~/Projects/Sex/sexwork/x17-auto/status.json"
