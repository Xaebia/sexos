// SPDX-License-Identifier: GPL-3.0-only
// d3d11_clear.exe: the first Direct3D 11 program for a Crossdress cell. A window, a
// device and a swap chain from DXVK's d3d11.dll, the back buffer cleared to one colour,
// read back through a staging texture, then presented. Every Direct3D call here becomes
// Vulkan calls in DXVK, which reach the host's driver through vulkan-1.dll.
// No C runtime: KERNEL32, USER32 (the cell's own) and d3d11.dll only.
#define COBJMACROS
#define INITGUID
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <d3d11.h>

int _fltused = 1;
static HANDLE out;

static void say(const char *text)
{
    DWORD n = 0, wrote;
    while (text[n]) n++;
    WriteFile(out, text, n, &wrote, 0);
}
static void say_hex(const char *what, unsigned long long v)
{
    char b[19] = "0x";
    for (int i = 0; i < 16; i++) b[2 + i] = "0123456789abcdef"[(v >> (60 - 4 * i)) & 15];
    b[18] = 0;
    say(what); say(b); say("\n");
}
static int fail(const char *what, HRESULT hr)
{
    say("[d3d11.clear] FAIL "); say_hex(what, (unsigned)hr);
    return 1;
}
static int near_to(int a, int b) { return a - b <= 2 && b - a <= 2; }

#define W 320
#define H 240
#define FRAMES 4

static int run(void)
{
    say("[d3d11.clear] start\n");
    HWND hwnd = CreateWindowExW(0, L"crossdress", L"d3d11 clear", WS_POPUP, 0, 0, W, H, 0, 0, 0, 0);
    if (!hwnd) return fail("CreateWindowExW ", GetLastError());

    DXGI_SWAP_CHAIN_DESC sd = {0};
    sd.BufferDesc.Width = W; sd.BufferDesc.Height = H;
    sd.BufferDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    sd.BufferDesc.RefreshRate.Numerator = 60; sd.BufferDesc.RefreshRate.Denominator = 1;
    sd.SampleDesc.Count = 1;
    sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    sd.BufferCount = 2;
    sd.OutputWindow = hwnd;
    sd.Windowed = TRUE;
    sd.SwapEffect = DXGI_SWAP_EFFECT_DISCARD;

    IDXGISwapChain *chain = 0; ID3D11Device *dev = 0; ID3D11DeviceContext *ctx = 0;
    D3D_FEATURE_LEVEL level = 0;
    HRESULT hr = D3D11CreateDeviceAndSwapChain(0, D3D_DRIVER_TYPE_HARDWARE, 0, 0, 0, 0, D3D11_SDK_VERSION, &sd, &chain, &dev, &level, &ctx);
    if (hr == DXGI_ERROR_UNSUPPORTED || hr == E_FAIL) { say_hex("[d3d11.clear] SKIP no Direct3D 11 device ", (unsigned)hr); return 10; }
    if (FAILED(hr)) return fail("D3D11CreateDeviceAndSwapChain ", hr);
    say_hex("[d3d11.clear] device feature_level=", level);

    ID3D11Texture2D *back = 0;
    hr = IDXGISwapChain_GetBuffer(chain, 0, &IID_ID3D11Texture2D, (void **)&back);
    if (FAILED(hr)) return fail("GetBuffer ", hr);
    ID3D11RenderTargetView *view = 0;
    hr = ID3D11Device_CreateRenderTargetView(dev, (ID3D11Resource *)back, 0, &view);
    if (FAILED(hr)) return fail("CreateRenderTargetView ", hr);

    D3D11_TEXTURE2D_DESC td = {0};
    td.Width = W; td.Height = H; td.MipLevels = 1; td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R8G8B8A8_UNORM; td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_STAGING; td.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    ID3D11Texture2D *staging = 0;
    hr = ID3D11Device_CreateTexture2D(dev, &td, 0, &staging);
    if (FAILED(hr)) return fail("CreateTexture2D(staging) ", hr);

    int colours_ok = 1;
    for (int f = 0; f < FRAMES; f++) {
        // A different colour each frame, so a stale read cannot pass.
        const float colour[4] = { 0.25f * (float)(f + 1) / FRAMES, 0.5f, 1.0f - 0.25f * (float)f, 1.0f };
        ID3D11DeviceContext_OMSetRenderTargets(ctx, 1, &view, 0);
        ID3D11DeviceContext_ClearRenderTargetView(ctx, view, colour);
        ID3D11DeviceContext_CopyResource(ctx, (ID3D11Resource *)staging, (ID3D11Resource *)back);
        D3D11_MAPPED_SUBRESOURCE map;
        hr = ID3D11DeviceContext_Map(ctx, (ID3D11Resource *)staging, 0, D3D11_MAP_READ, 0, &map);
        if (FAILED(hr)) return fail("Map ", hr);
        const unsigned char *first = map.pData;
        const unsigned char *last = (const unsigned char *)map.pData + (H - 1) * map.RowPitch + (W - 1) * 4;
        for (int c = 0; c < 4; c++) {
            int want = (int)(colour[c] * 255.0f + 0.5f);
            colours_ok &= near_to(first[c], want) && near_to(last[c], want);
        }
        ID3D11DeviceContext_Unmap(ctx, (ID3D11Resource *)staging, 0);
        hr = IDXGISwapChain_Present(chain, 0, 0);
        if (FAILED(hr)) return fail("Present ", hr);
    }
    if (!colours_ok) { say("[d3d11.clear] FAIL the back buffer does not hold the clear colour\n"); return 1; }

    ID3D11Texture2D_Release(staging);
    ID3D11RenderTargetView_Release(view);
    ID3D11Texture2D_Release(back);
    IDXGISwapChain_Release(chain);
    ID3D11DeviceContext_Release(ctx);
    ID3D11Device_Release(dev);
    DestroyWindow(hwnd);
    say("[d3d11.clear] PASS clear=1 frames=4\n");
    return 0;
}

void start(void)
{
    out = GetStdHandle(STD_OUTPUT_HANDLE);
    ExitProcess((unsigned)run());
}
