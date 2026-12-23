// SPDX-License-Identifier: GPL-3.0-only
#![allow(dead_code)]
extern crate self as sex_pdx;
#[path="../crates/sex-pdx/src/desktop_recording.rs"]pub mod desktop_recording;
pub mod app_permissions { pub const CONFIG_PATH: &[u8] = b"/system/app-permissions.cfg"; }
include!(env!("RECORDING_FILES_PATH_SOURCE"));
fn confined(binding:&Binding,path:&[u8])->Option<Vec<u8>>{
 let mut out=[0;w::PATH_BYTES];confine(binding,path,&mut out).map(|n|out[..n].to_vec())
}
#[test]
fn recorder_constructor_uses_explicit_root_without_generic_loader_or_picker_state(){
 assert!(recording_binding(0).is_none());let binding=recording_binding(107).unwrap();
 assert_eq!(binding.task,107);assert_eq!(&binding.root[..binding.len],b"/recordings");
 assert_eq!(binding.args_len,0);assert_eq!(binding.picked_len,0);
 assert_eq!(confined(&binding,b"my desktop.mkv"),Some(b"/recordings/my desktop.mkv".to_vec()));
 for path in [b"../private.mkv".as_slice(),b"../../bin/record",b"@/private",b"@/recordings/existing.mkv"]{assert_eq!(confined(&binding,path),None);}
}
#[test]
fn ordinary_basename_record_or_recordings_cannot_inherit_the_recorder_root(){
 for basename in [b"record".as_slice(),b"recordings"]{
  let mut binding=recording_binding(108).unwrap();let mut root=b"/data/".to_vec();root.extend_from_slice(basename);
  binding.root[..root.len()].copy_from_slice(&root);binding.len=root.len();
  for attempt in [b"/recordings/private.mkv".as_slice(),b"recordings/private.mkv"]{
   let path=confined(&binding,attempt).unwrap();assert!(path.starts_with(&root));assert!(!path.starts_with(b"/recordings/"));
  }
  for attempt in [b"../../recordings/private.mkv".as_slice(),b"@/recordings/private.mkv"]{assert!(confined(&binding,attempt).is_none());}
 }
}
#[test]
fn a_picked_root_is_available_only_when_the_explicit_grant_was_installed(){
 let mut binding=recording_binding(108).unwrap();binding.root[..12].copy_from_slice(b"/data/record");binding.len=12;
 let path=b"@/recordings/private.mkv";assert!(confined(&binding,path).is_none());
 let grant=b"@/recordings";binding.picked[..grant.len()].copy_from_slice(grant);binding.picked_len=grant.len();
 assert_eq!(confined(&binding,path),Some(b"/recordings/private.mkv".to_vec()));
 assert!(confined(&binding,b"@/recordings2/private.mkv").is_none());
 assert!(confined(&binding,b"@/recordings/../private.mkv").is_none());
}
#[test]
fn confine_allows_policy_paths_only_for_system_tatami(){
 let mut tatami=recording_binding(109).unwrap();
 tatami.system=true;
 tatami.root[..12].copy_from_slice(b"/data/tatami");
 tatami.len=12;
 assert_eq!(confined(&tatami,b"@/system/app-permissions.cfg"),Some(b"/system/app-permissions.cfg".to_vec()));
 assert_eq!(confined(&tatami,b"@/system/choke/rules"),Some(b"/system/choke/rules".to_vec()));
 assert_eq!(confined(&tatami,b"@/system/collar/rules"),Some(b"/system/collar/rules".to_vec()));
 assert_eq!(confined(&tatami,b"@/system/collar/grants"),Some(b"/system/collar/grants".to_vec()));
 assert_eq!(confined(&tatami,b"@/system/collar/diary"),Some(b"/system/collar/diary".to_vec()));
 assert!(confined(&tatami,b"@/system/password").is_none());

 // Non-system `/data/tatami` or other apps cannot escape into `/system/choke/*` or `/system/collar/*`.
 tatami.system=false;
 assert!(confined(&tatami,b"@/system/choke/rules").is_none());
 assert!(confined(&tatami,b"@/system/collar/grants").is_none());

 let mut other=recording_binding(110).unwrap();
 other.system=true;
 other.root[..10].copy_from_slice(b"/data/quil");
 other.len=10;
 assert!(confined(&other,b"@/system/choke/rules").is_none());
 assert!(confined(&other,b"@/system/app-permissions.cfg").is_none());
}
#[test]
fn may_mutate_security_path_enforces_collar_choke_perms_and_saving(){
 // /system/collar/* and /system/home.recovery.escrow are never directly writable/modifiable by user programs (only PDX ops / Files internal `@/`).
 for collar in [b"/system/collar/grants".as_slice(),b"/system/collar/rules",b"/system/collar/diary",b"/system/home.recovery.escrow",b"/system/.home.recovery.escrow.saving"]{
  assert!(!may_mutate_security_path(true,false,collar));
  assert!(!may_mutate_security_path(true,true,collar));
  assert!(may_mutate_security_path(false,false,collar));
 }
 // /system/choke/rules, /system/app-permissions.cfg, and their atomic `.saving` siblings require Settings or `@/`.
 for sec in [
  b"/system/choke/rules".as_slice(),
  b"/system/choke/.rules.saving",
  b"/system/app-permissions.cfg",
  b"/system/.app-permissions.cfg.saving",
 ]{
  assert!(!may_mutate_security_path(true,false,sec));
  assert!(may_mutate_security_path(true,true,sec));
  assert!(may_mutate_security_path(false,false,sec));
 }
 // Rename guard: both source AND destination are checked independently.
 let rename_both=|src:&[u8],dst:&[u8],is_prog:bool,is_settings:bool|->bool{
  may_mutate_security_path(is_prog,is_settings,src)&&may_mutate_security_path(is_prog,is_settings,dst)
 };
 assert!(!rename_both(b"/system/choke/rules",b"/tmp/moved",true,false));
 assert!(!rename_both(b"/tmp/moved",b"/system/choke/rules",true,false));
 assert!(rename_both(b"/system/choke/.rules.saving",b"/system/choke/rules",true,true));
 assert!(rename_both(b"/data/quil/a.txt",b"/data/quil/b.txt",true,false));
}
