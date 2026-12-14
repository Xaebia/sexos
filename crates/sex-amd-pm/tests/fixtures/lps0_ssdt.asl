/*
 * SPDX-License-Identifier: GPL-2.0-or-later OR MIT
 * Fixture for crates/sex-amd-pm/tests/lps0_aml.rs: a pretend AMD power engine plug-in device
 * (_HID AMDI0007, _CID PNP0D80) with AMD's and Microsoft's low-power S0 _DSMs, plus Intel's
 * (which an AMD machine must never call). Each call is logged as (uuid << 4 | function), and
 * 0xEE when the revision is not 0. Written for the test, not copied from any firmware.
 * Rebuild the .aml after editing: iasl -p lps0_ssdt lps0_ssdt.asl
 */
DefinitionBlock ("", "SSDT", 2, "SEXOS", "LPS0AMD", 1)
{
    Scope (\_SB)
    {
        Device (PEP)
        {
            Name (_HID, "AMDI0007")
            Name (_CID, EisaId ("PNP0D80"))
            Method (_STA, 0, NotSerialized) { Return (0x0F) }
            Name (LOGB, Buffer (32) {})
            Name (LOGN, Zero)
            Name (AMSK, Buffer (1) { 0x3F })            // AMD: functions 0-5
            Name (MMSK, Buffer (2) { 0xF9, 0x03 })      // Microsoft: 0, 3-9
            Method (LOGC, 2, Serialized)
            {
                If (LOGN < 32)
                {
                    LOGB [LOGN] = ((Arg0 << 4) | Arg1)
                    LOGN++
                }
            }
            Method (_DSM, 4, Serialized)
            {
                Local0 = Zero
                If (Arg0 == ToUUID ("e3f32452-febc-43ce-9039-932122d37721")) { Local0 = One }
                If (Arg0 == ToUUID ("11e00d56-ce64-47ce-837b-1f898f9aa461")) { Local0 = 2 }
                If (Arg0 == ToUUID ("c4eb40a0-6cd2-11e2-bcfd-0800200c9a66")) { Local0 = 3 }
                If (Local0 == Zero) { Return (Buffer (One) { Zero }) }
                If (Arg1 != Zero) { LOGC (0x0E, 0x0E) }
                If (Arg2 == Zero)
                {
                    If (Local0 == One) { Return (AMSK) }
                    If (Local0 == 2) { Return (MMSK) }
                    Return (Buffer (One) { 0x7F })
                }
                LOGC (Local0, Arg2)
                Return (Buffer (One) { Zero })
            }
        }
    }
}
