// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Files' loaded reply carries what Settings let the program do with the network.
use sex_pdx::program_store as store;

#[test]
fn loaded_reply_carries_settings_network() {
    for (net, want) in [(None, None), (Some(false), Some(false)), (Some(true), Some(true))] {
        let v = store::loaded_with_rights(12_062_248, net);
        assert_eq!(store::decode_reply(v), Some(Ok(12_062_248)), "length survives");
        assert_eq!(store::reply_network(v), want);
    }
    assert_eq!(store::reply_network(store::loaded(5)), None);
    assert_eq!(store::reply_network(store::failed(store::NOT_FOUND) | store::LOADED_RIGHTS_KNOWN), None);
}
