#!/usr/bin/env python3
"""Writes the byte-exact goldens for tests/goldens.rs with an IPP and DNS encoder that
shares no code with sex-print (scripts/needle_fakes.py, the gate's fake printer).
Run from the repository root: python3 crates/sex-print/tests/fixtures/make_fixtures.py"""
import struct,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[3]/'scripts'))
from needle_fakes import ipp_message,FakePrinter,CAPS,dnssd_answer,dns_name

URI='ipp://10.0.2.2:8631/ipp/print'
OP=lambda *extra:(1,[(0x47,'attributes-charset',['utf-8']),(0x48,'attributes-natural-language',['en']),(0x45,'printer-uri',[URI]),(0x42,'requesting-user-name',['needle'])]+list(extra))
def write(name,data):(HERE/name).write_bytes(data if isinstance(data,bytes) else data.encode())

write('ipp_gpa_request.bin',ipp_message((2,0),0x0B,1,[OP((0x44,'requested-attributes',['printer-name','document-format-supported']))]))
write('ipp_print_job_request.bin',ipp_message((2,0),0x02,1,[OP((0x42,'job-name',['hello.txt']),(0x49,'document-format',['image/pwg-raster'])),
 (2,[(0x21,'copies',[2]),(0x44,'sides',['two-sided-long-edge']),(0x44,'print-color-mode',['monochrome']),(0x44,'media',['iso_a4_210x297mm']),(0x32,'printer-resolution',[(300,300,3)])])],b'RaS2'))
write('ipp_cancel_job_request.bin',ipp_message((1,1),0x08,1,[OP((0x21,'job-id',[42]))]))
p=FakePrinter();p.uri=URI
write('ipp_gpa_response.bin',p.handle(ipp_message((2,0),0x0B,7,[OP()]),'/ipp/print'))
p.handle(ipp_message((2,0),0x02,8,[OP((0x42,'job-name',['one']),(0x49,'document-format',['application/pdf']))],b'%PDF-1.4'),'/')
p.handle(ipp_message((2,0),0x02,9,[OP((0x42,'job-name',['two']),(0x49,'document-format',['image/pwg-raster']))],b'RaS2'),'/')
p.jobs[1]['state']=5
write('ipp_get_jobs_response.bin',p.handle(ipp_message((2,0),0x0A,10,[OP((0x44,'which-jobs',['all']))]),'/'))
p.stop()

question=b''.join(dns_name(n)+struct.pack('>HH',12,0x8001) for n in('_ipp._tcp.local','_ipps._tcp.local','_uscan._tcp.local','_uscans._tcp.local'))
write('dnssd_browse_query.bin',struct.pack('>HHHHHH',0x4e64,0,4,0,0,0)+question)
r=dnssd_answer(0x4e64,question,8631,8080);write('dnssd_response.bin',r[:4]+struct.pack('>H',4)+r[6:])
write('escl_capabilities.xml',CAPS)

# Synthetic RFC 8011 / PWG 5100.14 hand-built (not a recording) IPP/2.0 Get-Printer-Attributes
# response modeling a Brother MFC-L2750DW IPP Everywhere / AirPrint MFP (includes nested
# `media-col-default` collection, `pwg-raster-document-sheet-back=rotated`, URF, Create-Job).
def ipp_collection(name, members):
 b = bytes([0x34]) + struct.pack('>H', len(name)) + name.encode() + struct.pack('>H', 0)
 for tag, mname, mval in members:
  b += bytes([0x4A]) + struct.pack('>H', 0) + struct.pack('>H', len(mname)) + mname.encode()
  raw = struct.pack('>i', mval) if isinstance(mval, int) else mval.encode()
  b += bytes([tag]) + struct.pack('>H', 0) + struct.pack('>H', len(raw)) + raw
 return b + bytes([0x37]) + struct.pack('>HH', 0, 0)

def ipp_coll_attr(name, members_list):
 return b''.join(ipp_collection(name if i == 0 else '', ms) for i, ms in enumerate(members_list))

from needle_fakes import ipp_attrs
hw_g0 = bytes([1]) + b''.join(ipp_attrs(t, n, vs) for t, n, vs in [
 (0x47, 'attributes-charset', ['utf-8']),
 (0x48, 'attributes-natural-language', ['en']),
])
hw_g4 = bytes([4]) + b''.join(ipp_attrs(t, n, vs) for t, n, vs in [
 (0x45, 'printer-uri-supported', ['ipp://192.168.1.44:631/ipp/print']),
 (0x22, 'uri-security-supported', [False]),
 (0x44, 'uri-authentication-supported', ['none']),
 (0x42, 'printer-name', ['Brother MFC-L2750DW series']),
 (0x41, 'printer-info', ['Brother MFC-L2750DW series']),
 (0x41, 'printer-location', ['Office']),
 (0x41, 'printer-make-and-model', ['Brother MFC-L2750DW series']),
 (0x45, 'printer-uuid', ['urn:uuid:e3248000-80ce-11db-8000-3c2af4a1b2c3']),
 (0x23, 'printer-state', [3]),
 (0x44, 'printer-state-reasons', ['none']),
 (0x22, 'printer-is-accepting-jobs', [True]),
 (0x21, 'queued-job-count', [0]),
 (0x49, 'document-format-default', ['application/octet-stream']),
 (0x49, 'document-format-supported', ['application/octet-stream', 'image/urf', 'image/pwg-raster', 'application/pdf']),
 (0x44, 'media-default', ['na_letter_8.5x11in']),
 (0x44, 'media-supported', ['na_letter_8.5x11in', 'iso_a4_210x297mm', 'na_legal_8.5x14in', 'na_number-10_4.125x9.5in']),
 (0x44, 'sides-default', ['one-sided']),
 (0x44, 'sides-supported', ['one-sided', 'two-sided-long-edge', 'two-sided-short-edge']),
 (0x44, 'print-color-mode-default', ['monochrome']),
 (0x44, 'print-color-mode-supported', ['monochrome', 'auto', 'auto-monochrome']),
 (0x22, 'color-supported', [False]),
 (0x32, 'printer-resolution-default', [(600, 600, 3)]),
 (0x32, 'printer-resolution-supported', [(300, 300, 3), (600, 600, 3)]),
 (0x32, 'pwg-raster-document-resolution-supported', [(300, 300, 3), (600, 600, 3)]),
 (0x44, 'pwg-raster-document-type-supported', ['sgray_8']),
 (0x44, 'pwg-raster-document-sheet-back', ['rotated']),
 (0x44, 'urf-supported', ['V1.4', 'CP1', 'W8', 'PQ4', 'SRGB24', 'RS300-600', 'DM1', 'OB10']),
 (0x33, 'copies-supported', [(1, 99)]),
 (0x23, 'operations-supported', [2, 4, 5, 6, 8, 9, 10, 11]),
 (0x44, 'ipp-versions-supported', ['1.1', '2.0']),
]) + ipp_coll_attr('media-col-default', [
 [(0x44, 'media-type', 'stationery'), (0x21, 'media-bottom-margin', 423), (0x21, 'media-left-margin', 423), (0x21, 'media-right-margin', 423), (0x21, 'media-top-margin', 423)]
])
write('synthetic_brother_mfc_gpa_response.bin', bytes((2, 0)) + struct.pack('>HI', 0, 17) + hw_g0 + hw_g4 + b'\x03')
