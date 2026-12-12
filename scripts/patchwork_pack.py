#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Packs ported programs for Patchwork: one signed .sexpkg per sex-packages/patchwork/*.manifest
and a signed store catalog over them.

  patchwork_pack.py --key KEY --out DIR [--programs iso_root/programs] [NAME...]

Each package holds the program file as `bin/PROGRAM` (from a finished build's program
store). KEY is a tools/sexpkg key name: `test` is the gates' key; a release key signs
what ships. DIR gets NAME-VERSION.sexpkg files, sexos-store.txt and sexos-store.sig,
ready to serve as a Patchwork repository."""
import argparse,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
MANIFESTS=ROOT/'sex-packages/patchwork'

def sexpkg(*args):
 return subprocess.run(['cargo','run','-q','--release','--manifest-path',str(ROOT/'tools/sexpkg/Cargo.toml'),'--',*map(str,args)],check=True,capture_output=True,text=True).stdout.strip()

def manifest(path):
 return dict(l.split('=',1) for l in path.read_text().splitlines() if '=' in l and not l.startswith('#'))

def pack(key,out,programs,names=()):
 out.mkdir(parents=True,exist_ok=True)
 done=[]
 for m in sorted(MANIFESTS.glob('*.manifest')):
  f=manifest(m)
  if names and f['name'] not in names:continue
  elf=programs/f['program']
  if elf.read_bytes()[:4]!=b'\x7fELF':raise SystemExit(f'{elf} is not a program file')
  pkg=out/f"{f['name']}-{f['version']}.sexpkg"
  sexpkg('build',key,m,pkg,f"bin/{f['program']}={elf}")
  done.append((f['name'],f['version'],pkg.stat().st_size))
 if not done:raise SystemExit('no package made')
 sexpkg('index',key,out)
 return done

def main():
 p=argparse.ArgumentParser();p.add_argument('--key',required=True);p.add_argument('--out',required=True,type=Path)
 p.add_argument('--programs',type=Path,default=ROOT/'iso_root/programs');p.add_argument('names',nargs='*');a=p.parse_args()
 for name,version,size in pack(a.key,a.out,a.programs,a.names):print(f'{name} {version} {size} bytes')

if __name__=='__main__':main()
