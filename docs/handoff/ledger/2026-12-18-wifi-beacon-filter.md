# Wi-Fi beacon filtering on association

- What: sex_wifi association sends REPLY_BEACON_FILTERING_CMD (0xd2) with Linux's
  defaults (`iwl_mvm_enable_beacon_filter`, IWL_BF_CMD_CONFIG_DEFAULTS, enable=1)
  after MAC_PM_POWER_TABLE, only when the AP's DTIM period is known (as Linux).
- Why: with PR 1324's Wi-Fi MSI-X, every passed-up beacon (~10/s) is an interrupt
  and a sexnet turn. v465 idle sexnet: 721 syscalls/s; goal ~200.
- Kept: power save off (ba_enable_beacon_abort 0); missed-beacon notices still come.
- Proof: scripts/x17/checks/pr-beacon-filter.toml on the x17.
