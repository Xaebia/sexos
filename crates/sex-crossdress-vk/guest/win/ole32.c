// SPDX-License-Identifier: GPL-3.0-only
// OLE32.dll for a Crossdress cell: COM starts, and no class is registered. A program that
// asks for DirectInput, DirectSound or the audio endpoint list gets "class not registered"
// and goes on without (a stub returning 0 would be S_OK with no object: a crash).
#define REGDB_E_CLASSNOTREG 0x80040154
int __stdcall DllMain(void *instance, unsigned reason, void *reserved) { (void)instance; (void)reason; (void)reserved; return 1; }
int __stdcall CoInitializeEx(void *reserved, unsigned mode) { (void)reserved; (void)mode; return 0; }
int __stdcall CoInitialize(void *reserved) { (void)reserved; return 0; }
void __stdcall CoUninitialize(void) {}
int __stdcall CoCreateInstance(const void *clsid, void *outer, unsigned context, const void *iid, void **out)
{
    (void)clsid; (void)outer; (void)context; (void)iid;
    if (out) *out = 0;
    return (int)REGDB_E_CLASSNOTREG;
}
void __stdcall CoTaskMemFree(void *p) { (void)p; }
