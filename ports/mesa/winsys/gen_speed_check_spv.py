#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Writes sexos_nvk_speed_check_spv.h from the .comp files beside it.

Needs glslangValidator with the optimizer (-Os)."""
import pathlib, struct, subprocess, tempfile

HERE = pathlib.Path(__file__).resolve().parent
SHADERS = [("speed_alu_spv", "alu", []), ("speed_mem_spv", "mem", []),
           ("speed_two_spv", "shape", ["-DBODY=0"]), ("speed_one_spv", "shape", ["-DBODY=1"]),
           ("speed_long_spv", "shape", ["-DBODY=2"])]
out = ["// SPDX-License-Identifier: MIT",
       "/* SPIR-V for sexos_nvk_speed_check.c. Written by gen_speed_check_spv.py; do not edit. */",
       "#ifndef SEXOS_NVK_SPEED_CHECK_SPV_H", "#define SEXOS_NVK_SPEED_CHECK_SPV_H", "#include <stdint.h>", ""]
for name, stem, defines in SHADERS:
    with tempfile.NamedTemporaryFile(suffix=".spv") as f:
        target = "vulkan1.1" if stem == "shape" else "vulkan1.0"
        subprocess.run(["glslangValidator", "-V", "--target-env", target, "-Os", *defines, "-o", f.name,
                        str(HERE / f"sexos_nvk_speed_check_{stem}.comp")], check=True, stdout=subprocess.DEVNULL)
        data = pathlib.Path(f.name).read_bytes()
    words = struct.unpack(f"<{len(data) // 4}I", data)
    out.append(f"static const uint32_t {name}[] = {{")
    out += ["    " + " ".join(f"{w:#010x}u," for w in words[i:i + 6]) for i in range(0, len(words), 6)]
    out += ["};", ""]
out += ["#endif", ""]
(HERE / "sexos_nvk_speed_check_spv.h").write_text("\n".join(out))
