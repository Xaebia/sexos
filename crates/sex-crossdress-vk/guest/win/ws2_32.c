// SPDX-License-Identifier: GPL-3.0-only
// WS2_32.dll for a Crossdress cell. There is no network for Windows programs yet, and
// Winsock has a plain way to say so: its start fails. Programs then run without network
// (a stub returning 0 would have claimed a working Winsock with socket 0).
#define WSASYSNOTREADY 10091
int __stdcall DllMain(void *instance, unsigned reason, void *reserved) { (void)instance; (void)reason; (void)reserved; return 1; }
int __stdcall WSAStartup(unsigned short version, void *data) { (void)version; (void)data; return WSASYSNOTREADY; }
int __stdcall WSACleanup(void) { return 0; }
int __stdcall WSAGetLastError(void) { return WSASYSNOTREADY; }
