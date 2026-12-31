// SPDX-License-Identifier: GPL-3.0-only
//! Source-bound x86 stack/copy model. This does not execute the syscall stub,
//! PKRU, SYSRET, scheduler, interrupt entry, or native IPC delivery.
use std::collections::BTreeMap;
include!(env!("SYSCALL_RETURN_SOURCE"));
const OUTPUTS:[&str;5]=["rdi","rsi","rdx","r10","r8"];

fn saved_names(asm:&[&str])->Vec<String>{
    let end=asm.iter().position(|&s|s=="mov rbp, rsp").unwrap();let mut names=Vec::new();let mut rax_count=0;
    for instruction in &asm[..end]{if let Some(reg)=instruction.strip_prefix("push "){
        let name=if reg=="qword ptr gs:[24]"{"user_rsp"}else if reg=="rax"{rax_count+=1;if rax_count==1{"rax"}else{assert_eq!(rax_count,2);"pkru"}}else{reg};names.push(name.to_string());
    }}assert_eq!(rax_count,2);names.reverse();names
}
fn offset(instruction:&str,prefix:&str,suffix:&str)->usize{instruction.strip_prefix(prefix).unwrap().strip_suffix(suffix).unwrap().parse().unwrap()}
fn field_offset(name:&str)->usize{match name{
    "rax"=>core::mem::offset_of!(SyscallRegs,rax),"rdi"=>core::mem::offset_of!(SyscallRegs,rdi),"rsi"=>core::mem::offset_of!(SyscallRegs,rsi),"rdx"=>core::mem::offset_of!(SyscallRegs,rdx),"r10"=>core::mem::offset_of!(SyscallRegs,r10),"r8"=>core::mem::offset_of!(SyscallRegs,r8),"r9"=>core::mem::offset_of!(SyscallRegs,r9),"rcx"=>core::mem::offset_of!(SyscallRegs,rcx),"r11"=>core::mem::offset_of!(SyscallRegs,r11),_=>panic!("unknown SyscallRegs field")}}
fn inputs(selector:u64,number:u64)->BTreeMap<String,u64>{
    let mut regs=BTreeMap::new();for (n,name)in ["rax","rdi","rsi","rdx","r10","r8","r9","rcx","r11","rbp","rbx","r12","r13","r14","r15","pkru","user_rsp"].iter().enumerate(){regs.insert(name.to_string(),0x1234_0000+n as u64);}
    regs.insert("rdi".into(),selector);regs.insert("rax".into(),number);regs
}
fn model(asm:&[&str],initial:&BTreeMap<String,u64>,handler:impl FnOnce(&mut SyscallRegs)->u64)->BTreeMap<String,u64>{
    let names=saved_names(asm);let mut frame:Vec<u64>=names.iter().map(|n|initial[n]).collect();
    let base=asm.iter().position(|&s|s=="mov rbp, rsp").unwrap();let call=asm.iter().position(|&s|s=="call syscall_handler").unwrap();
    let mut regs_off=None;let mut pad=0usize;
    for &instruction in &asm[base+1..call]{
        if instruction.starts_with("lea rdi, [rbp + "){regs_off=Some(offset(instruction,"lea rdi, [rbp + ","]"));}
        else if instruction.starts_with("sub rsp, "){pad+=offset(instruction,"sub rsp, ","");}
        else{panic!("unmodeled pre-call instruction {instruction}");}
    }
    let regs_off=regs_off.expect("missing lea rdi, [rbp + N]");assert_eq!(regs_off%8,0);
    assert_eq!((names.len()*8+pad)%16,0,"RSP before call syscall_handler must be 16-byte aligned");
    let start=regs_off/8;let words=core::mem::size_of::<SyscallRegs>()/8;
    // repr(C), nine u64 fields sitting directly in place on syscall_entry's stack frame.
    let mut args=unsafe{core::ptr::read(frame[start..start+words].as_ptr().cast::<SyscallRegs>())};let returned=handler(&mut args);
    let modified=unsafe{core::slice::from_raw_parts((&args as *const SyscallRegs).cast::<u64>(),words)};
    frame[start..start+words].copy_from_slice(modified);
    let mut after=call+1;let mut unpad=0usize;
    while after<asm.len()&&(asm[after]=="cli"||asm[after].starts_with("add rsp, ")){
        if asm[after].starts_with("add rsp, "){unpad+=offset(asm[after],"add rsp, ","");}
        after+=1;
    }
    assert_eq!(unpad,pad,"post-call stack unalign must match pre-call pad");
    let mut registers=initial.clone();registers.insert("rax".into(),returned);let mut sp=0usize;
    let tail=&asm[after..];let mut at=0;
    while at<tail.len(){let instruction=&tail[at];at+=1;
        if *instruction=="mov rdi, [rsp + 56]"{registers.insert("rdi".into(),frame[(sp+56)/8]);}
        else if *instruction=="shr rdi, 47"{registers.insert("rdi".into(),registers["rdi"]>>47);}
        else if *instruction=="jz 94f"{if registers["rdi"]==0{at=tail.iter().position(|&s|s=="94:").unwrap()+1;}}
        else if *instruction=="mov qword ptr [rsp + 56], 0"{frame[(sp+56)/8]=0;}
        else if let Some(name)=instruction.strip_prefix("pop "){
            let value=frame[sp/8];sp+=8;registers.insert(name.to_string(),value);
        }else if let Some(name)=instruction.strip_prefix("push "){
            sp=sp.checked_sub(8).unwrap();frame[sp/8]=registers[name];
        }else if instruction.starts_with("add rsp, "){sp+=offset(instruction,"add rsp, ","");}
        else if *instruction=="mov rax, rdi"{registers.insert("rax".into(),registers["rdi"]);}
        else if *instruction=="xor ecx, ecx"{registers.insert("rcx".into(),0);}
        else if *instruction=="xor edx, edx"{registers.insert("rdx".into(),0);}
        else{assert!(instruction.starts_with("cmp byte ptr ")||matches!(*instruction,"je 93f"|"wrpkru"|"93:"|"94:"|"swapgs"|"sysretq"),"unmodeled return instruction {instruction}");}
    }
    assert_eq!(sp,names.len()*8);registers
}
fn receive_outputs(regs:&mut SyscallRegs)->u64{regs.rdi=901;regs.rsi=3;regs.rdx=0x100_0000_0001;regs.r10=u64::MAX;regs.r8=0xfeed_abb0;0x201}

#[test]fn actual_repr_c_and_pushes_define_all_nine_struct_fields_and_saved_rdi_slot(){
    assert_eq!(core::mem::size_of::<SyscallRegs>(),72);assert_eq!(core::mem::align_of::<SyscallRegs>(),8);let names=saved_names(ENTRY_ASM);
    assert_eq!(names.iter().position(|s|s=="rdi").unwrap()*8,64);assert_eq!(field_offset("rdi"),8);
    let base=ENTRY_ASM.iter().position(|&s|s=="mov rbp, rsp").unwrap();let call=ENTRY_ASM.iter().position(|&s|s=="call syscall_handler").unwrap();
    let lea=ENTRY_ASM[base+1..call].iter().find(|s|s.starts_with("lea rdi, [rbp + ")).unwrap();
    let start=offset(lea,"lea rdi, [rbp + ","]")/8;
    let in_place:Vec<&str>=names[start..start+9].iter().map(String::as_str).collect();
    for (n,name)in in_place.iter().enumerate(){assert_eq!(field_offset(name),n*8);}
    assert_eq!(in_place,["rax","rdi","rsi","rdx","r10","r8","r9","rcx","r11"]);
}
#[test]fn positive_receive_returns_actual_sender_task_and_all_four_payload_outputs(){
    for selector in [0,1,17]{let initial=inputs(selector,28);let returned=model(ENTRY_ASM,&initial,receive_outputs);for(name,value)in OUTPUTS.into_iter().zip([901,3,0x100_0000_0001,u64::MAX,0xfeed_abb0]){assert_eq!(returned[name],value,"output {name} retained old selector/input");}assert_eq!(returned["rax"],0x201);assert_ne!(returned["rdi"],selector);}
}
#[test]fn actual_invalid_listen_branch_clears_sender_task_and_payload_through_real_copy_section(){
    let initial=inputs(u64::MAX,28);let returned=model(ENTRY_ASM,&initial,actual_invalid_listen);for name in OUTPUTS{assert_eq!(returned[name],0,"invalid listen leaked {name}");}assert_eq!(returned["rax"],0);
}
#[test]fn unrelated_dispatch_preserves_original_rdi_selector_when_handler_leaves_it_unchanged(){
    for syscall in [0,1,29,63,64,65,68,69,71]{let initial=inputs(0x1234,syscall);let returned=model(ENTRY_ASM,&initial,|regs|{regs.rsi=0x7788;0x66});assert_eq!(returned["rdi"],0x1234);assert_eq!(returned["rsi"],0x7788);assert_eq!(returned["rax"],0x66);}
}
#[test]fn return_pop_layout_preserves_nonoutput_state_and_does_not_add_r9_ipc(){
    let initial=inputs(0,28);let returned=model(ENTRY_ASM,&initial,receive_outputs);
    for name in ["r9","rcx","r11","rbp","rbx","r12","r13","r14","r15"]{assert_eq!(returned[name],initial[name],"saved {name}");}assert_eq!(returned["rsp"],initial["user_rsp"]);
}
#[test]fn in_place_rcx_rewind_updates_returned_user_rip(){
    let mut initial=inputs(0,28);initial.insert("rcx".into(),0x40_1002);
    let returned=model(ENTRY_ASM,&initial,|regs|{regs.rcx-=2;0});
    assert_eq!(returned["rcx"],0x40_1000);
}
#[test]fn non_canonical_return_rip_is_sent_to_zero_and_canonical_rip_is_kept(){
    for (rip,expected) in [(0x7fff_ffff_f000u64,0x7fff_ffff_f000u64),(0x8000_0000_0000,0),(0xffff_8000_0000_1000,0)]{let mut initial=inputs(0,28);initial.insert("rcx".into(),rip);let returned=model(ENTRY_ASM,&initial,|_|0);assert_eq!(returned["rcx"],expected,"rip {rip:#x}");assert_eq!(returned["rdi"],0);}
}
