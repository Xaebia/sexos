// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! sex-bt: the core of Cufflinks, SexOS's own Bluetooth host stack (no BlueZ, no Linux
//! bridge). Everything here is transport-free state machines and codecs over HCI
//! packets with their one-byte type, so the same code runs in `servers/cufflinks` on
//! the USB ring from SexUSB and in host tests against scripted controllers.
//!
//! - `hci`: command/event/ACL encoding and decoding.
//! - `controller`: bring-up (reset, version, features, address, event masks, scan
//!   enable, LE setup) and the scan commands.
//! - `report`: inquiry results and LE advertising reports, AD/EIR structures.
//! - `intel`: Intel USB parts and their firmware load (Secure Send, reset, DDC).
//! - `l2cap`: basic frames, fragmentation and reassembly, signaling.
//! - `smp` + `crypto`: LE Secure Connections pairing (P-256, AES-CMAC f4/f5/f6/g2).
//! - `ssp`: classic Secure Simple Pairing event flow.
//! - `pack`: firmware pack lookup.
//! - `att` + `gatt`: ATT client codec and HID over GATT (HOGP) discovery and reports.
//! - `hid`: boot reports and report-map parsing into keys and pointer motion.
//! - `hidp`: classic HID (L2CAP PSM 0x11/0x13, boot protocol).
//! - `bonds`: LE (LTK, IRK, identity) and classic (link key) bonds and their stored form.
//! - `sdp`: service discovery (client for the A2DP Sink record, server for our Source
//!   and AVRCP records).
//! - `avdtp`: A2DP stream setup as source (initiator and acceptor).
//! - `sbc`: the SBC encoder (A2DP's mandatory codec), frame header and CRC.
//! - `aac`: A2DP MPEG-2,4 AAC-LC capability negotiation, RFC 3016 LATM-in-RTP framing,
//!   ADTS header helper, and caller-supplied frame encoder interface.
//! - `a2dp`: SBC/AAC frames in RTP media packets plus jitter-tolerant soak ring.
//! - `avrcp`: AVRCP over AVCTP: headset buttons (we are target) and absolute volume
//!   (we are controller).
//! - `rfcomm`: RFCOMM multiplexer sessions and channels (credit-based flow control).
//! - `hfp`: Hands-Free Profile, Audio Gateway side: the headset's AT commands.
//! - `msbc`: HFP 1.7/1.8 wideband speech (mSBC) encoder, decoder, H2 framing, and PLC.
//! - `host`: all of the above composed into one packet-in/packet-out host stack.
#![no_std]
extern crate alloc;

pub mod a2dp;
pub mod aac;
pub mod att;
pub mod avdtp;
pub mod avrcp;
pub mod bonds;
pub mod controller;
pub mod crypto;
pub mod hci;
pub mod gatt;
pub mod hid;
pub mod hfp;
pub mod hidp;
pub mod host;
pub mod intel;
pub mod jitter;
pub mod l2cap;
pub mod msbc;
pub mod pack;
pub mod report;
pub mod rfcomm;
pub mod sbc;
pub mod sdp;
pub mod smp;
pub mod ssp;
