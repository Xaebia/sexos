// SPDX-License-Identifier: GPL-3.0-only
// d3d11_triangle.exe: a Direct3D 11 triangle in a Crossdress cell, through DXVK. A
// vertex buffer, an input layout, a vertex and a pixel shader (DXVK compiles their
// Direct3D bytecode to SPIR-V), a constant buffer that carries the colour, one draw per
// frame. The back buffer is read back each frame: the triangle's middle has the frame's
// colour and the corner has the clear colour. No C runtime.
#define COBJMACROS
#define INITGUID
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <d3d11.h>
#include "d3d11_shaders.h"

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
    say("[d3d11.triangle] FAIL "); say_hex(what, (unsigned)hr);
    return 1;
}
static int near_to(int a, int b) { return a - b <= 2 && b - a <= 2; }
static int is_colour(const unsigned char *p, const float *c)
{
    int ok = 1;
    for (int i = 0; i < 4; i++) ok &= near_to(p[i], (int)(c[i] * 255.0f + 0.5f));
    return ok;
}

#define W 320
#define H 240
#define FRAMES 8

static int run(void)
{
    say("[d3d11.triangle] start\n");
    HWND hwnd = CreateWindowExW(0, L"crossdress", L"d3d11 triangle", WS_POPUP, 0, 0, W, H, 0, 0, 0, 0);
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
    if (hr == DXGI_ERROR_UNSUPPORTED || hr == E_FAIL) { say_hex("[d3d11.triangle] SKIP no Direct3D 11 device ", (unsigned)hr); return 10; }
    if (FAILED(hr)) return fail("D3D11CreateDeviceAndSwapChain ", hr);

    ID3D11Texture2D *back = 0;
    hr = IDXGISwapChain_GetBuffer(chain, 0, &IID_ID3D11Texture2D, (void **)&back);
    if (FAILED(hr)) return fail("GetBuffer ", hr);
    ID3D11RenderTargetView *view = 0;
    hr = ID3D11Device_CreateRenderTargetView(dev, (ID3D11Resource *)back, 0, &view);
    if (FAILED(hr)) return fail("CreateRenderTargetView ", hr);

    ID3D11VertexShader *vs = 0; ID3D11PixelShader *ps = 0;
    hr = ID3D11Device_CreateVertexShader(dev, vs_position_code, sizeof(vs_position_code), 0, &vs);
    if (FAILED(hr)) return fail("CreateVertexShader ", hr);
    hr = ID3D11Device_CreatePixelShader(dev, ps_color_code, sizeof(ps_color_code), 0, &ps);
    if (FAILED(hr)) return fail("CreatePixelShader ", hr);

    static const D3D11_INPUT_ELEMENT_DESC layout_desc[] = {
        { "POSITION", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 0, D3D11_INPUT_PER_VERTEX_DATA, 0 },
    };
    ID3D11InputLayout *layout = 0;
    hr = ID3D11Device_CreateInputLayout(dev, layout_desc, 1, vs_position_code, sizeof(vs_position_code), &layout);
    if (FAILED(hr)) return fail("CreateInputLayout ", hr);

    // Clockwise (Direct3D's front face), around the middle of the window.
    static const float corners[3][4] = { { 0.0f, 0.6f, 0.0f, 1.0f }, { 0.6f, -0.6f, 0.0f, 1.0f }, { -0.6f, -0.6f, 0.0f, 1.0f } };
    D3D11_BUFFER_DESC bd = {0};
    bd.ByteWidth = sizeof(corners); bd.Usage = D3D11_USAGE_DEFAULT; bd.BindFlags = D3D11_BIND_VERTEX_BUFFER;
    D3D11_SUBRESOURCE_DATA init = {0};
    init.pSysMem = corners;
    ID3D11Buffer *vb = 0;
    hr = ID3D11Device_CreateBuffer(dev, &bd, &init, &vb);
    if (FAILED(hr)) return fail("CreateBuffer(vertices) ", hr);

    D3D11_BUFFER_DESC cd = {0};
    cd.ByteWidth = 16; cd.Usage = D3D11_USAGE_DEFAULT; cd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    ID3D11Buffer *cb = 0;
    hr = ID3D11Device_CreateBuffer(dev, &cd, 0, &cb);
    if (FAILED(hr)) return fail("CreateBuffer(constants) ", hr);

    D3D11_TEXTURE2D_DESC td = {0};
    td.Width = W; td.Height = H; td.MipLevels = 1; td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R8G8B8A8_UNORM; td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_STAGING; td.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    ID3D11Texture2D *staging = 0;
    hr = ID3D11Device_CreateTexture2D(dev, &td, 0, &staging);
    if (FAILED(hr)) return fail("CreateTexture2D(staging) ", hr);

    static const float clear[4] = { 0.0f, 0.0f, 0.25f, 1.0f };
    D3D11_VIEWPORT vp = { 0.0f, 0.0f, (float)W, (float)H, 0.0f, 1.0f };
    UINT stride = 16, offset = 0;
    int inside = 1, outside = 1;
    for (int f = 0; f < FRAMES; f++) {
        // A different colour each frame, so a stale picture cannot pass.
        const float colour[4] = { (float)(f + 1) / FRAMES, 1.0f - (float)f / FRAMES, 0.5f, 1.0f };
        ID3D11DeviceContext_UpdateSubresource(ctx, (ID3D11Resource *)cb, 0, 0, colour, 0, 0);
        ID3D11DeviceContext_OMSetRenderTargets(ctx, 1, &view, 0);
        ID3D11DeviceContext_RSSetViewports(ctx, 1, &vp);
        ID3D11DeviceContext_ClearRenderTargetView(ctx, view, clear);
        ID3D11DeviceContext_IASetInputLayout(ctx, layout);
        ID3D11DeviceContext_IASetPrimitiveTopology(ctx, D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ID3D11DeviceContext_IASetVertexBuffers(ctx, 0, 1, &vb, &stride, &offset);
        ID3D11DeviceContext_VSSetShader(ctx, vs, 0, 0);
        ID3D11DeviceContext_PSSetShader(ctx, ps, 0, 0);
        ID3D11DeviceContext_PSSetConstantBuffers(ctx, 0, 1, &cb);
        ID3D11DeviceContext_Draw(ctx, 3, 0);
        ID3D11DeviceContext_CopyResource(ctx, (ID3D11Resource *)staging, (ID3D11Resource *)back);
        D3D11_MAPPED_SUBRESOURCE map;
        hr = ID3D11DeviceContext_Map(ctx, (ID3D11Resource *)staging, 0, D3D11_MAP_READ, 0, &map);
        if (FAILED(hr)) return fail("Map ", hr);
        const unsigned char *px = map.pData;
        inside &= is_colour(px + (H / 2) * map.RowPitch + (W / 2) * 4, colour);
        outside &= is_colour(px + 2 * map.RowPitch + 2 * 4, clear) && is_colour(px + (H - 3) * map.RowPitch + (W - 3) * 4, clear);
        ID3D11DeviceContext_Unmap(ctx, (ID3D11Resource *)staging, 0);
        hr = IDXGISwapChain_Present(chain, 0, 0);
        if (FAILED(hr)) return fail("Present ", hr);
    }
    if (!inside) { say("[d3d11.triangle] FAIL the middle of the triangle does not have the frame's colour\n"); return 1; }
    if (!outside) { say("[d3d11.triangle] FAIL the corners do not have the clear colour\n"); return 1; }

    ID3D11Texture2D_Release(staging);
    ID3D11Buffer_Release(cb);
    ID3D11Buffer_Release(vb);
    ID3D11InputLayout_Release(layout);
    ID3D11PixelShader_Release(ps);
    ID3D11VertexShader_Release(vs);
    ID3D11RenderTargetView_Release(view);
    ID3D11Texture2D_Release(back);
    IDXGISwapChain_Release(chain);
    ID3D11DeviceContext_Release(ctx);
    ID3D11Device_Release(dev);
    DestroyWindow(hwnd);
    say("[d3d11.triangle] PASS triangle=1 frames=8\n");
    return 0;
}

void start(void)
{
    out = GetStdHandle(STD_OUTPUT_HANDLE);
    ExitProcess((unsigned)run());
}
