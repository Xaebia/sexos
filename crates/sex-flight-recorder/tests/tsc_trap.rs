use sex_flight_recorder::tsc_trap::{emulate, oracle_value, TscInstruction, TSC_ORACLE_BASE};

#[test]
fn decodes_rdtsc_and_rdtscp_only() {
    assert_eq!(
        TscInstruction::decode(&[0x0f, 0x31]),
        Some((TscInstruction::Rdtsc, 2))
    );
    assert_eq!(
        TscInstruction::decode(&[0x0f, 0x01, 0xf9]),
        Some((TscInstruction::Rdtscp, 3))
    );
    assert_eq!(
        TscInstruction::decode(&[0x66, 0x0f, 0x31]),
        Some((TscInstruction::Rdtsc, 3))
    );
    assert_eq!(
        TscInstruction::decode(&[0x48, 0x0f, 0x01, 0xf9]),
        Some((TscInstruction::Rdtscp, 4))
    );
    assert_eq!(
        TscInstruction::decode(&[0x0f, 0x31, 0x90]),
        Some((TscInstruction::Rdtsc, 2))
    );
    assert_eq!(TscInstruction::decode(&[0x0f, 0x01, 0xf8]), None); // SWAPGS, not RDTSCP
    assert_eq!(TscInstruction::decode(&[0x0f, 0xa2]), None); // CPUID
    assert_eq!(TscInstruction::decode(&[]), None);
}

#[test]
fn oracle_is_sequential_and_written_in_two_dwords() {
    assert_eq!(oracle_value(0), TSC_ORACLE_BASE);
    assert_eq!(oracle_value(1), TSC_ORACLE_BASE.wrapping_add(1));
    let a = emulate(0, TscInstruction::Rdtsc);
    assert_eq!((a.rax as u32, a.rdx as u32), (0x1000, 0x5345_5854));
    assert_eq!(a.rax | (a.rdx << 32), TSC_ORACLE_BASE);
    assert_eq!(a.rcx, None);
    let b = emulate(7, TscInstruction::Rdtscp);
    assert_eq!((b.rax as u32, b.rdx as u32), (0x1007, 0x5345_5854));
    assert_eq!(b.rcx, Some(0));
    // Writes are zero-extended 32-bit registers, not fused into old RAX.
    assert!(b.rax <= u64::from(u32::MAX) && b.rdx <= u64::from(u32::MAX));
}

#[test]
fn oracle_wraps_at_64_bits_without_panicking() {
    assert_eq!(oracle_value(u64::MAX), TSC_ORACLE_BASE.wrapping_sub(1));
}
