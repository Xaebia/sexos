#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Generates the Windows-to-host Vulkan bridge tables from Khronos vk.xml.

    make_vk_thunks.py <vk.xml> --rust src/tables.rs --guest guest/vulkan_stubs.c
                      [--layout-check out.c]

A Windows program in a Crossdress cell calls Vulkan through its own vulkan-1.dll. Every
function there stores its arguments in 8-byte slots and makes one call to the host with
the command's number and the slots' address. Windows x64 and System V x86-64 give every
Vulkan structure the same layout, so the host does not convert structures: it copies
them out of the cell and replaces each guest pointer inside with a host pointer to a
copy of what it pointed at. What this script writes is the list of those pointers:

  --rust   one record per structure (size, sType, where its pointers are and how long
           what they point at is) and one per command (what each argument is);
  --guest  the C source of the guest functions and the name table for
           vkGetInstanceProcAddr and vkGetDeviceProcAddr;
  --layout-check  a C file of static assertions (sizeof, offsetof) against the real
           Vulkan headers, to prove the sizes and offsets this script computed.

A structure or command this script cannot describe (a callback, a union of pointers, a
length it cannot read) is marked unsupported, and so is every extension that needs it:
the host then hides that extension from the Windows program instead of guessing.
"""
import argparse
import re
import sys
import xml.etree.ElementTree as ET

API = "vulkan"

C_SIZES = {
    "char": 1, "uint8_t": 1, "int8_t": 1, "uint16_t": 2, "int16_t": 2, "uint32_t": 4, "int32_t": 4, "int": 4,
    "float": 4, "double": 8, "uint64_t": 8, "int64_t": 8, "size_t": 8,
    # Windows types of VK_KHR_win32_surface, the one platform extension kept.
    "HINSTANCE": 8, "HWND": 8,
}

# Commands the host serves with code of its own (src/lib.rs), whatever their arguments.
# Extensions the Windows program does not see although the bridge could forward them.
# VK_KHR_present_wait: the SexOS surface's swap chain has no wait for a present, and
# Mesa 25.0.3 asserts in vkWaitForPresentKHR (wsi_common.c) where NVK offers the
# extension all the same. DXVK used it on the x17 and the program aborted.
HIDE_EXT = {"VK_KHR_present_wait"}

# Commands that wait for the device with a timeout the program gives.
WAITS = {"vkWaitForFences", "vkWaitSemaphores", "vkWaitSemaphoresKHR", "vkAcquireNextImageKHR"}

SPECIAL = {
    "vkCreateInstance", "vkDestroyInstance", "vkEnumerateInstanceExtensionProperties", "vkEnumerateDeviceExtensionProperties",
    "vkCreateWin32SurfaceKHR", "vkGetPhysicalDeviceWin32PresentationSupportKHR",
    "vkMapMemory", "vkMapMemory2", "vkMapMemory2KHR", "vkUnmapMemory", "vkUnmapMemory2", "vkUnmapMemory2KHR", "vkAllocateMemory", "vkFreeMemory",
    "vkCreateDescriptorUpdateTemplate", "vkDestroyDescriptorUpdateTemplate", "vkUpdateDescriptorSetWithTemplate",
    "vkCreateDescriptorUpdateTemplateKHR", "vkDestroyDescriptorUpdateTemplateKHR", "vkUpdateDescriptorSetWithTemplateKHR",
    "vkCmdPushDescriptorSetWithTemplateKHR", "vkCmdPushDescriptorSetWithTemplate",
}
# Answered inside the guest DLL; they never reach the host.
GUEST_ONLY = {"vkGetInstanceProcAddr", "vkGetDeviceProcAddr"}

# Pointers the specification lets a program leave uninitialised unless another member
# has one of these values: (structure, member) -> (member that decides, values).
CONDITIONS = {
    ("VkBufferCreateInfo", "pQueueFamilyIndices"): ("sharingMode", [1]),
    ("VkImageCreateInfo", "pQueueFamilyIndices"): ("sharingMode", [1]),
    ("VkSwapchainCreateInfoKHR", "pQueueFamilyIndices"): ("imageSharingMode", [1]),
    ("VkPhysicalDeviceImageDrmFormatModifierInfoEXT", "pQueueFamilyIndices"): ("sharingMode", [1]),
    # VkDescriptorType: sampler 0, combined image sampler 1.
    ("VkDescriptorSetLayoutBinding", "pImmutableSamplers"): ("descriptorType", [0, 1]),
    # sampler 0, combined 1, sampled image 2, storage image 3, input attachment 10.
    ("VkWriteDescriptorSet", "pImageInfo"): ("descriptorType", [0, 1, 2, 3, 10]),
    # uniform 6, storage 7, and their dynamic forms 8, 9.
    ("VkWriteDescriptorSet", "pBufferInfo"): ("descriptorType", [6, 7, 8, 9]),
    # uniform texel buffer 4, storage texel buffer 5.
    ("VkWriteDescriptorSet", "pTexelBufferView"): ("descriptorType", [4, 5]),
}


def api_ok(elem):
    a = elem.get("api")
    return a is None or API in a.split(",")


class Unsupported(Exception):
    pass


class Registry:
    def __init__(self, path):
        self.root = ET.parse(path).getroot()
        self.types = {}      # name -> element
        self.alias = {}      # name -> target
        self.consts = {}     # API constants
        self.enum_values = {}
        self.layout_cache = {}
        self.struct_cache = {}
        self.read_types()
        self.read_enums()
        self.read_commands()
        self.read_requires()

    def read_types(self):
        for types in self.root.findall("types"):
            for t in types.findall("type"):
                if not api_ok(t):
                    continue
                name = t.get("name") or t.findtext("name") or t.findtext("proto/name")
                if not name:
                    continue
                if t.get("alias"):
                    self.alias[name] = t.get("alias")
                else:
                    self.types[name] = t

    def resolve(self, name):
        seen = 0
        while name in self.alias and seen < 8:
            name = self.alias[name]
            seen += 1
        return name

    def read_enums(self):
        for enums in self.root.findall("enums"):
            for e in enums.findall("enum"):
                if e.get("value") is not None and enums.get("name") == "API Constants":
                    v = e.get("value")
                    if re.fullmatch(r"\d+", v):
                        self.consts[e.get("name")] = int(v)
                elif e.get("value") is not None and re.fullmatch(r"-?\d+", e.get("value")):
                    self.enum_values[e.get("name")] = int(e.get("value"))
        def extended(parent, number):
            for req in parent.findall("require"):
                for e in req.findall("enum"):
                    if e.get("extends") and e.get("offset") is not None:
                        n = int(e.get("extnumber") or number)
                        v = 1000000000 + (n - 1) * 1000 + int(e.get("offset"))
                        if e.get("dir") == "-":
                            v = -v
                        self.enum_values[e.get("name")] = v
                    elif e.get("extends") and e.get("value") is not None and re.fullmatch(r"-?\d+", e.get("value")):
                        self.enum_values[e.get("name")] = int(e.get("value"))
        for f in self.root.findall("feature"):
            extended(f, 0)
        for x in self.root.find("extensions").findall("extension"):
            extended(x, x.get("number"))

    def read_commands(self):
        self.commands = {}
        self.command_alias = {}
        for cmds in self.root.findall("commands"):
            for c in cmds.findall("command"):
                if not api_ok(c):
                    continue
                if c.get("alias"):
                    self.command_alias[c.get("name")] = c.get("alias")
                else:
                    self.commands[c.find("proto").findtext("name")] = c

    def read_requires(self):
        """Which commands and types Vulkan (not Vulkan SC) has, and who brings them."""
        self.wanted = {}      # command name -> extension name or None (core)
        self.ext_commands = {}
        self.ext_types = {}
        self.ext_depends = {}
        self.core_types = set()
        for f in self.root.findall("feature"):
            if API not in f.get("api", "").split(","):
                continue
            for req in f.findall("require"):
                if not api_ok(req):
                    continue
                for c in req.findall("command"):
                    self.wanted[c.get("name")] = None
                for t in req.findall("type"):
                    self.core_types.add(t.get("name"))
        for x in self.root.find("extensions").findall("extension"):
            if API not in x.get("supported", "").split(","):
                continue
            name = x.get("name")
            platform = x.get("platform")
            if x.get("provisional") == "true" or (platform and name != "VK_KHR_win32_surface"):
                continue
            self.ext_commands[name] = []
            self.ext_types[name] = []
            self.ext_depends[name] = x.get("depends", "")
            for req in x.findall("require"):
                if not api_ok(req):
                    continue
                for c in req.findall("command"):
                    self.ext_commands[name].append(c.get("name"))
                    self.wanted.setdefault(c.get("name"), name)
                for t in req.findall("type"):
                    self.ext_types[name].append(t.get("name"))

    # ---- layout ----------------------------------------------------------------
    def layout(self, name):
        """(size, alignment) of a type by value."""
        name = self.resolve(name)
        if name in self.layout_cache:
            return self.layout_cache[name]
        if name in C_SIZES:
            r = (C_SIZES[name], C_SIZES[name])
        else:
            t = self.types.get(name)
            if t is None:
                raise Unsupported("unknown type " + name)
            cat = t.get("category")
            if cat in ("handle", "funcpointer"):
                r = (8, 8)
            elif cat == "enum":
                r = (4, 4)
            elif cat in ("basetype", "bitmask"):
                inner = t.findtext("type")
                if inner is None:
                    raise Unsupported("opaque type " + name)
                if "*" in "".join(t.itertext()):
                    r = (8, 8)
                else:
                    r = self.layout(inner)
            elif cat in ("struct", "union"):
                r = self.struct(name)["layout"]
            else:
                raise Unsupported("type %s of category %s" % (name, cat))
        self.layout_cache[name] = r
        return r

    def members(self, t):
        """Each member as a dict: name, type, pointer depth, const, array count, bits."""
        out = []
        for m in t.findall("member"):
            if not api_ok(m):
                continue
            text = (m.text or "") + "".join(("" if c.tag == "comment" else "".join(c.itertext())) + (c.tail or "") for c in m)
            name = m.findtext("name")
            ty = m.findtext("type")
            count = 1
            for dim in re.findall(r"\[([^\]]+)\]", text):
                dim = dim.strip()
                count *= int(dim) if dim.isdigit() else self.consts[dim]
            bits = None
            b = re.search(r":\s*(\d+)\s*$", text.strip())
            if b:
                bits = int(b.group(1))
            out.append({"name": name, "type": ty, "depth": text.count("*"), "const": "const" in text, "count": count, "bits": bits,
                        "len": m.get("altlen") or m.get("len"), "values": m.get("values"), "array": "[" in text})
        return out

    def struct(self, name):
        """Layout and pointer list of a structure or union; raises Unsupported."""
        name = self.resolve(name)
        if name in self.struct_cache:
            s = self.struct_cache[name]
            if isinstance(s, Unsupported):
                raise s
            return s
        t = self.types[name]
        union = t.get("category") == "union"
        # A structure that points at its own kind (VkBaseInStructure) is not described.
        self.struct_cache[name] = Unsupported(name + " refers to itself")
        try:
            s = self.build_struct(name, t, union)
        except Unsupported as e:
            # The layout may still be needed by value in the layout check; keep the reason.
            self.struct_cache[name] = e
            raise
        self.struct_cache[name] = s
        return s

    def plain_layout(self, name):
        """Size, alignment and member offsets only (works for unsupported structures)."""
        name = self.resolve(name)
        t = self.types[name]
        union = t.get("category") == "union"
        offset, align, size, offsets = 0, 1, 0, {}
        bit_room = 0
        for m in self.members(t):
            if m["depth"]:
                ms, ma = 8, 8
            else:
                r = self.resolve(m["type"])
                rt = self.types.get(r)
                if rt is not None and rt.get("category") in ("struct", "union"):
                    ms, ma, _ = self.plain_layout(r)
                else:
                    ms, ma = self.layout(r)
            if m["bits"] is not None:
                # Bit-fields (only uint32_t ones exist): share one 32-bit unit while they fit.
                if bit_room >= m["bits"]:
                    bit_room -= m["bits"]
                    offsets[m["name"]] = None
                    continue
                bit_room = 32 - m["bits"]
                offsets_none = True
            else:
                bit_room = 0
                offsets_none = False
            total = ms * m["count"]
            align = max(align, ma)
            if union:
                offsets[m["name"]] = 0
                size = max(size, total)
            else:
                offset = (offset + ma - 1) // ma * ma
                offsets[m["name"]] = None if offsets_none else offset
                offset += total
                size = offset
        size = (size + align - 1) // align * align
        return size, align, offsets

    def build_struct(self, name, t, union):
        size, align, offsets = self.plain_layout(name)
        members = self.members(t)
        by_name = {m["name"]: m for m in members}
        fixups = []
        stype = 0
        for m in members:
            off = offsets[m["name"]]
            if m["name"] == "sType" and m["values"] and "," not in m["values"]:
                stype = self.enum_values[m["values"]]
            r = self.resolve(m["type"])
            rt = self.types.get(r)
            cat = rt.get("category") if rt is not None else None
            if m["depth"] == 0:
                if cat == "funcpointer":
                    raise Unsupported("%s.%s is a callback" % (name, m["name"]))
                if cat in ("struct", "union"):
                    inner = self.struct(r)
                    if inner["fixups"]:
                        if union or cat == "union":
                            raise Unsupported("%s.%s is a union with pointers" % (name, m["name"]))
                        for i in range(m["count"]):
                            for f in inner["fixups"]:
                                g = dict(f)
                                g["off"] = off + i * inner["layout"][0] + f["off"]
                                g["len"] = shift_len(f["len"], off + i * inner["layout"][0])
                                if g.get("cond"):
                                    c = g["cond"]
                                    g["cond"] = (c[0] + off + i * inner["layout"][0], c[1], c[2])
                                fixups.append(g)
                continue
            if union:
                raise Unsupported("%s is a union with pointers" % name)
            if m["array"]:
                raise Unsupported("%s.%s is an array of pointers" % (name, m["name"]))
            fix = {"off": off, "out": not m["const"], "cond": None, "member": m["name"]}
            length = self.member_len(name, m, by_name, offsets)
            if m["name"] == "pNext" and r == "void":
                fix.update(kind=("PNext",), len=("One",), out=False)
            elif m["depth"] == 2:
                if r == "char" and m["len"] and m["len"].endswith(",null-terminated"):
                    fix.update(kind=("StrArray",), len=length, out=False)
                else:
                    raise Unsupported("%s.%s is a pointer to pointers" % (name, m["name"]))
            elif r == "char" and m["len"] == "null-terminated":
                fix.update(kind=("Str",), len=("One",), out=False)
            elif cat in ("struct", "union"):
                self.struct(r)
                fix.update(kind=("Struct", r), len=length)
            elif r == "void":
                if not m["len"]:
                    raise Unsupported("%s.%s points at data of unknown size" % (name, m["name"]))
                fix.update(kind=("Data", 1), len=length)
            else:
                fix.update(kind=("Data", self.layout(r)[0]), len=length)
            c = CONDITIONS.get((name, m["name"]))
            if c:
                fix["cond"] = (offsets[c[0]], self.layout(by_name[c[0]]["type"])[0], c[1])
            fixups.append(fix)
        fixups.sort(key=lambda f: f["off"])
        return {"name": name, "layout": (size, align), "stype": stype, "fixups": fixups, "offsets": offsets}

    def member_len(self, sname, m, by_name, offsets):
        text = m["len"]
        if not text:
            return ("One",)
        first = text.split(",")[0].strip()
        if first == "null-terminated":
            return ("Nul",)
        if first.startswith("latexmath"):
            raise Unsupported("%s.%s has a length only given as a formula" % (sname, m["name"]))
        def field(n, add=0, div=1):
            f = by_name.get(n)
            if f is None or f["depth"] or offsets.get(n) is None:
                raise Unsupported("%s.%s: length %r is not a member" % (sname, m["name"], n))
            return ("Field", offsets[n], self.layout(f["type"])[0], add, div)
        if re.fullmatch(r"\w+", first):
            if first.isdigit():
                return ("Const", int(first))
            return field(first)
        a = re.fullmatch(r"(\w+)\s*/\s*(\d+)", first)
        if a:
            return field(a.group(1), 0, int(a.group(2)))
        a = re.fullmatch(r"\((\w+)\s*\+\s*(\d+)\)\s*/\s*(\d+)", first)
        if a:
            return field(a.group(1), int(a.group(2)), int(a.group(3)))
        a = re.fullmatch(r"(\d+)\*(\w+)", first)
        if a and a.group(2) in self.consts:
            return ("Const", int(a.group(1)) * self.consts[a.group(2)])
        raise Unsupported("%s.%s: length %r" % (sname, m["name"], first))

    # ---- commands --------------------------------------------------------------
    def params(self, c):
        out = []
        for p in c.findall("param"):
            if not api_ok(p):
                continue
            text = "".join(p.itertext())
            out.append({"name": p.findtext("name"), "type": p.findtext("type"), "depth": text.count("*"), "const": "const" in text,
                        "len": p.get("altlen") or p.get("len"), "array": "[" in text})
        return out

    def command(self, name):
        """(return size in bytes, parameter records, reason it is unsupported or None)."""
        c = self.commands[name]
        ret = c.find("proto").findtext("type")
        ret_size = 0 if ret == "void" else self.layout(ret)[0]
        ps = self.params(c)
        index = {p["name"]: i for i, p in enumerate(ps)}
        recs, reason = [], None
        for p in ps:
            rec = {"slot": 8, "float": False, "kind": ("Val",), "len": ("One",)}
            r = self.resolve(p["type"])
            rt = self.types.get(r)
            cat = rt.get("category") if rt is not None else None
            try:
                if p["array"]:
                    # A C array parameter (float blendConstants[4]) is a pointer.
                    n = int(re.search(r"\[(\d+)\]", "".join(self.commands[name].find("param[name='%s']" % p["name"]).itertext())).group(1))
                    rec.update(kind=("InData", self.layout(r)[0]), len=("Const", n))
                elif p["depth"] == 0:
                    size = self.layout(r)[0]
                    if cat in ("struct", "union"):
                        raise Unsupported("structure by value")
                    rec["slot"] = size
                    if r == "float":
                        rec.update(float=True, kind=("F32",))
                    elif r == "double":
                        raise Unsupported("double argument")
                elif p["name"] == "pAllocator":
                    rec["kind"] = ("Null",)
                elif p["depth"] >= 2:
                    raise Unsupported("pointer to pointer %s" % p["name"])
                else:
                    length = self.param_len(p, ps, index)
                    io = "In" if p["const"] else "Io"
                    if r == "char":
                        if p["len"] != "null-terminated":
                            raise Unsupported("characters %s" % p["name"])
                        rec["kind"] = ("Str",)
                    elif cat in ("struct", "union"):
                        self.struct(r)
                        rec.update(kind=(io + "Struct", r), len=length)
                    elif r == "void":
                        if not p["len"]:
                            raise Unsupported("data of unknown size %s" % p["name"])
                        rec.update(kind=(io + "Data", 1), len=length)
                    else:
                        rec.update(kind=(io + "Data", self.layout(r)[0]), len=length)
            except Unsupported as e:
                reason = reason or str(e)
                rec["kind"] = ("Val",)
            recs.append(rec)
        if len(recs) > 14 or sum(1 for r in recs if r["float"]) > 4:
            reason = reason or "too many arguments"
        return ret_size, recs, reason

    def param_len(self, p, ps, index):
        text = p["len"]
        if not text:
            return ("One",)
        first = text.split(",")[0].strip()
        if first == "null-terminated":
            return ("Nul",)
        if "->" in first:
            owner, member = first.split("->")
            o = ps[index[owner]]
            s = self.struct(o["type"])
            ms = {m["name"]: m for m in self.members(self.types[self.resolve(o["type"])])}
            return ("ParamMember", index[owner], s["offsets"][member], self.layout(ms[member]["type"])[0])
        if first.isdigit():
            return ("Const", int(first))
        add, div = 0, 1
        a = re.fullmatch(r"\((\w+)\s*\+\s*(\d+)\)\s*/\s*(\d+)", first)
        if a:
            first, add, div = a.group(1), int(a.group(2)), int(a.group(3))
        if first in index:
            o = ps[index[first]]
            size = self.layout(o["type"])[0]
            if o["depth"]:
                if (add, div) != (0, 1):
                    raise Unsupported("length %r" % text)
                return ("ParamDeref", index[first], size)
            return ("Param", index[first], add, div)
        raise Unsupported("length %r" % first)


def shift_len(length, by):
    if length[0] == "Field":
        return ("Field", length[1] + by) + tuple(length[2:])
    return length


def rust_len(length):
    k = length[0]
    if k in ("One", "Nul"):
        return "Len::" + k
    if k == "Const":
        return "Len::Const(%d)" % length[1]
    if k == "Field":
        return "Len::Field { off: %d, size: %d, add: %d, div: %d }" % length[1:]
    if k == "Param":
        return "Len::Param { param: %d, add: %d, div: %d }" % length[1:]
    if k == "ParamDeref":
        return "Len::ParamDeref { param: %d, size: %d }" % length[1:]
    if k == "ParamMember":
        return "Len::ParamMember { param: %d, off: %d, size: %d }" % length[1:]
    raise AssertionError(length)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("xml")
    ap.add_argument("--rust")
    ap.add_argument("--guest")
    ap.add_argument("--layout-check")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    reg = Registry(a.xml)

    # Commands, in name order so numbers are stable for one vk.xml.
    cmd_names = []
    for n in sorted(reg.wanted):
        target = n
        while target in reg.command_alias:
            target = reg.command_alias[target]
        if target in reg.commands:
            cmd_names.append((n, target))
    cmds = []
    struct_ids = {}

    def want_struct(name):
        name = reg.resolve(name)
        if name in struct_ids:
            return
        s = reg.struct(name)
        struct_ids[name] = None
        for f in s["fixups"]:
            if f["kind"][0] == "Struct":
                want_struct(f["kind"][1])

    bad_cmds = {}
    for n, target in cmd_names:
        ret, recs, reason = reg.command(target)
        if n in GUEST_ONLY or target in GUEST_ONLY:
            kind = "guest"
        elif n in SPECIAL or target in SPECIAL:
            kind = "special"
            reason = None
            for r in recs:
                if r["kind"][0] in ("InStruct", "IoStruct"):
                    want_struct(r["kind"][1])
        elif reason:
            kind = "unsupported"
            bad_cmds[n] = reason
        else:
            kind = "plain"
            for r in recs:
                if r["kind"][0] in ("InStruct", "IoStruct"):
                    want_struct(r["kind"][1])
        cmds.append({"name": n, "target": target, "ret": ret, "params": recs, "kind": kind})
    # Every structure with an sType can turn up in a pNext chain.
    bad_structs = {}
    kept = set(reg.resolve(t) for t in reg.core_types)
    for x in reg.ext_types:
        kept.update(reg.resolve(t) for t in reg.ext_types[x])
    for name, t in sorted(reg.types.items()):
        if t.get("category") != "struct" or name not in kept:
            continue
        try:
            s = reg.struct(name)
        except (Unsupported, KeyError) as e:
            bad_structs[name] = str(e)
            continue
        if s["stype"]:
            try:
                want_struct(name)
            except (Unsupported, KeyError) as e:
                bad_structs[name] = str(e)
    order = sorted(struct_ids)
    for i, n in enumerate(order):
        struct_ids[n] = i

    # Extensions the Windows program may see: all their commands and structures work.
    good_ext = []
    for x in sorted(reg.ext_commands):
        ok = all(c not in bad_cmds for c in reg.ext_commands[x])
        for t in reg.ext_types[x]:
            r = reg.resolve(t)
            if r in bad_structs:
                ok = False
        if ok and x not in HIDE_EXT:
            good_ext.append(x)
    # An extension that needs a hidden one is hidden too (VK_KHR_ray_query without
    # VK_KHR_acceleration_structure made a game enable both). `depends` is an expression:
    # `+` and, `,` or, parentheses; a core version or a name vk.xml does not offer here
    # counts as there.
    def depends_ok(text, good):
        toks = re.findall(r"[A-Za-z0-9_:]+|[+,()]", text)
        pos = [0]
        def atom():
            t = toks[pos[0]]; pos[0] += 1
            if t == "(":
                v = expr(); pos[0] += 1
                return v
            t = t.split("::")[0]
            return t in good or t not in reg.ext_commands
        def expr():
            v = atom()
            while pos[0] < len(toks) and toks[pos[0]] in "+,":
                op = toks[pos[0]]; pos[0] += 1
                r = atom()
                v = (v and r) if op == "+" else (v or r)
            return v
        return expr() if toks else True
    while True:
        keep = [x for x in good_ext if depends_ok(reg.ext_depends[x], set(good_ext))]
        if len(keep) == len(good_ext):
            break
        good_ext = keep

    if a.report:
        print("commands: %d plain, %d special, %d unsupported" % (
            sum(c["kind"] == "plain" for c in cmds), sum(c["kind"] == "special" for c in cmds), len(bad_cmds)))
        print("structures: %d described, %d unsupported" % (len(order), len(bad_structs)))
        print("extensions: %d of %d offered" % (len(good_ext), len(reg.ext_commands)))
        for n, r in sorted(bad_cmds.items()):
            print("  command %s: %s" % (n, r))
        for n, r in sorted(bad_structs.items()):
            print("  structure %s: %s" % (n, r))

    if a.rust:
        w = []
        w.append("// SPDX-License-Identifier: GPL-3.0-only")
        w.append("// Generated by gen/make_vk_thunks.py from vk.xml. Do not edit.")
        w.append("use crate::table::{Command, Cond, Fixup, Kind, Len, Mode, Param, PKind, StructInfo};")
        w.append("")
        w.append("pub static STRUCTS: [StructInfo; %d] = [" % len(order))
        for n in order:
            s = reg.struct(n)
            fx = []
            for f in s["fixups"]:
                k = f["kind"]
                kind = {"PNext": "Kind::PNext", "Str": "Kind::Str", "StrArray": "Kind::StrArray"}.get(k[0])
                if k[0] == "Struct":
                    kind = "Kind::Struct(%d)" % struct_ids[reg.resolve(k[1])]
                elif k[0] == "Data":
                    kind = "Kind::Data(%d)" % k[1]
                cond = "None"
                if f["cond"]:
                    cond = "Some(Cond { off: %d, size: %d, values: &%s })" % (f["cond"][0], f["cond"][1], f["cond"][2])
                fx.append("Fixup { off: %d, kind: %s, len: %s, out: %s, cond: %s }" % (
                    f["off"], kind, rust_len(f["len"]), "true" if f["out"] else "false", cond))
            w.append("    StructInfo { name: \"%s\", size: %d, stype: %d, fixups: &[%s] }," % (n, s["layout"][0], s["stype"], ", ".join(fx)))
        w.append("];")
        w.append("")
        by_stype = sorted((reg.struct(n)["stype"], struct_ids[n]) for n in order if reg.struct(n)["stype"])
        w.append("/// (sType, index in STRUCTS), sorted by sType.")
        w.append("pub static BY_STYPE: [(u32, u16); %d] = [" % len(by_stype))
        for i in range(0, len(by_stype), 8):
            w.append("    " + " ".join("(%d, %d)," % p for p in by_stype[i:i + 8]))
        w.append("];")
        w.append("")
        w.append("pub static COMMANDS: [Command; %d] = [" % len(cmds))
        for c in cmds:
            ps = []
            for r in c["params"]:
                k = r["kind"]
                if k[0] in ("InStruct", "IoStruct"):
                    kind = "PKind::%s(%d)" % (k[0], struct_ids[reg.resolve(k[1])]) if c["kind"] in ("plain", "special") else "PKind::Val"
                elif k[0] in ("InData", "IoData"):
                    kind = "PKind::%s(%d)" % k
                else:
                    kind = "PKind::" + k[0]
                ps.append("Param { kind: %s, len: %s }" % (kind, rust_len(r["len"])))
            mode = {"plain": "Plain", "special": "Special", "unsupported": "Unsupported", "guest": "Guest"}[c["kind"]]
            w.append("    Command { name: \"%s\\0\", mode: Mode::%s, params: &[%s] }," % (c["name"], mode, ", ".join(ps)))
        w.append("];")
        w.append("")
        w.append("/// Extensions whose every command and structure the bridge can carry, sorted.")
        w.append("pub static EXTENSIONS: [&str; %d] = [" % len(good_ext))
        for x in good_ext:
            w.append("    \"%s\"," % x)
        w.append("];")
        w.append("")
        w.append("/// Numbers of the commands the host serves with code of its own.")
        w.append("#[allow(non_upper_case_globals)]")
        w.append("pub mod cmd {")
        for c in cmds:
            if c["kind"] == "special":
                w.append("    pub const %s: u32 = %d;" % (c["name"], cmds.index(c)))
        w.append("}")
        open(a.rust, "w").write("\n".join(w) + "\n")

    if a.guest:
        ctype = {0: "void", 1: "uint8_t", 2: "uint16_t", 4: "uint32_t", 8: "uint64_t"}
        w = []
        w.append("// SPDX-License-Identifier: GPL-3.0-only")
        w.append("// Generated by gen/make_vk_thunks.py from vk.xml. Do not edit.")
        w.append("// The functions of the guest vulkan-1.dll: each stores its arguments in 8-byte")
        w.append("// slots and hands the host the command number and the slots (vulkan_guest.c).")
        w.append("#include \"vulkan_guest.h\"")
        w.append("")
        live = [c for c in cmds if c["kind"] in ("plain", "special")]

        def deferred(c):
            """For a command the guest may record instead of sending at once: its pointer
            arguments as (slot, bytes expression). None when it must go at once.
            Recordable: a plain vkCmd* that returns nothing and whose pointers are inputs of
            a size the arguments give, to data without pointers of its own."""
            ps = c["params"]
            if c["kind"] != "plain" or not c["name"].startswith("vkCmd") or c["ret"] != 0 or "Multi" in c["name"]:
                return None
            if not ps or ps[0]["kind"] != ("Val",):
                return None
            out = []
            for k, r in enumerate(ps):
                kind = r["kind"]
                if kind[0] in ("Val", "F32"):
                    continue
                if kind[0] == "InData":
                    size = kind[1]
                elif kind[0] == "InStruct":
                    st = reg.struct(kind[1])
                    if st["fixups"]:
                        return None
                    size = st["layout"][0]
                else:
                    return None
                n = r["len"]
                if n[0] == "One":
                    count = "1"
                elif n[0] == "Const":
                    count = str(n[1])
                elif n[0] == "Param" and ps[n[1]]["kind"] == ("Val",):
                    count = "(uint64_t)a%d" % n[1] if (n[2], n[3]) == (0, 1) else "((uint64_t)a%d + %d) / %d" % (n[1], n[2], n[3])
                else:
                    return None
                out.append((k, "%dull * (%s)" % (size, count)))
            return out

        deferred_count = 0
        for c in live:
            i = cmds.index(c)
            args = []
            stores = []
            for k, r in enumerate(c["params"]):
                if r["float"]:
                    args.append("float a%d" % k)
                    stores.append("crossdress_vk_float(a%d)" % k)
                else:
                    args.append("%s a%d" % (ctype[r["slot"]], k))
                    stores.append("(uint64_t)a%d" % k)
            ret = ctype[c["ret"]]
            body = "uint64_t s[%d] = {%s}; " % (max(1, len(stores)), ", ".join(stores) or "0")
            copies = deferred(c)
            if copies is not None:
                # Recorded in the guest and sent with the next call that is not (one exit
                # for many commands). The data its pointers name is copied now.
                deferred_count += 1
                if copies:
                    body += "const struct crossdress_vk_copy c[%d] = {%s}; " % (len(copies), ", ".join("{%d, %s}" % x for x in copies))
                body += "crossdress_vk_defer(%d, s, %d, %s, %d);" % (i, len(stores), "c" if copies else "0", len(copies))
                w.append("CROSSDRESS_VK_EXPORT %s CROSSDRESS_VK_CALL %s(%s) { %s }" % (ret, c["name"], ", ".join(args) or "void", body))
                continue
            # A command that waits is called without the list's lock (the host may let
            # other threads of the cell run while it waits, see Bridge::retry_ms).
            call = "%s(%d, s)" % ("crossdress_vk_wait" if c["name"] in WAITS else "crossdress_vk_call", i)
            body += ("%s;" % call) if c["ret"] == 0 else ("return (%s)%s;" % (ret, call))
            w.append("CROSSDRESS_VK_EXPORT %s CROSSDRESS_VK_CALL %s(%s) { %s }" % (ret, c["name"], ", ".join(args) or "void", body))
        w.append("")
        w.append("const struct crossdress_vk_name crossdress_vk_names[] = {")
        for c in live:
            w.append("    {\"%s\", %d, (void (*)(void))%s}," % (c["name"], cmds.index(c), c["name"]))
        w.append("};")
        w.append("const uint32_t crossdress_vk_name_count = %d;" % len(live))
        if a.report:
            print("guest: %d of %d commands recorded and sent in batches" % (deferred_count, len(live)))
        open(a.guest, "w").write("\n".join(w) + "\n")
        open(a.guest.rsplit(".", 1)[0] + ".def", "w").write(
            "LIBRARY vulkan-1.dll\nEXPORTS\n" + "".join("    %s\n" % c["name"] for c in live) + "    vkGetInstanceProcAddr\n    vkGetDeviceProcAddr\n")

    if a.layout_check:
        w = ["// Generated by gen/make_vk_thunks.py: proves its sizes and offsets against the Vulkan headers.",
             "#include <stddef.h>", "#include <vulkan/vulkan_core.h>", ""]
        for n in order:
            if n in ("VkWin32SurfaceCreateInfoKHR",):
                continue
            s = reg.struct(n)
            w.append("_Static_assert(sizeof(%s) == %d, \"%s size\");" % (n, s["layout"][0], n))
            for f in s["fixups"]:
                if "member" in f and "." not in f["member"] and s["offsets"].get(f["member"]) == f["off"]:
                    w.append("_Static_assert(offsetof(%s, %s) == %d, \"%s.%s\");" % (n, f["member"], f["off"], n, f["member"]))
        open(a.layout_check, "w").write("\n".join(w) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
