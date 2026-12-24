// SPDX-License-Identifier: GPL-3.0-only
// d3d11_spin.exe: a small Direct3D 11 program built like a game. A window class with a
// window procedure, a message loop (PeekMessage, TranslateMessage, DispatchMessage), a
// frame per loop turn: clear, a turning triangle, Present with vertical sync. It ends
// when its window is closed (WM_CLOSE, WM_DESTROY, WM_QUIT) or after 600 frames.
// Used for the frame-time proof on the x17 and, with scripted input, in the host tests.
#define COBJMACROS
#define INITGUID
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <d3d11.h>
#include "d3d11_shaders.h"

int _fltused = 1;
static HANDLE out;
static int keys_down, keys_up, sized, closed, created, clicks;

static void say(const char *text)
{
    DWORD n = 0, wrote;
    while (text[n]) n++;
    WriteFile(out, text, n, &wrote, 0);
}
static void say_num(const char *what, unsigned v)
{
    char b[12]; int i = 11;
    b[i] = 0;
    do { b[--i] = (char)('0' + v % 10); v /= 10; } while (v);
    say(what); say(b + i);
}
static int fail(const char *what, unsigned hr)
{
    say("[d3d11.spin] FAIL "); say_num(what, hr); say("\n");
    return 1;
}

static LRESULT CALLBACK window_proc(HWND h, UINT msg, WPARAM wp, LPARAM lp)
{
    switch (msg) {
    case WM_CREATE: created = 1; return 0;
    case WM_SIZE: sized = 1; return 0;
    case WM_KEYDOWN: keys_down++; if (wp == VK_ESCAPE) PostMessageW(h, WM_CLOSE, 0, 0); return 0;
    case WM_KEYUP: keys_up++; return 0;
    case WM_LBUTTONDOWN: clicks++; return 0;
    case WM_CLOSE: closed = 1; DestroyWindow(h); return 0;
    case WM_DESTROY: PostQuitMessage(0); return 0;
    default: return DefWindowProcW(h, msg, wp, lp);
    }
}

#define W 640
#define H 480
#define MAX_FRAMES 600

static int run(void)
{
    say("[d3d11.spin] start\n");
    WNDCLASSEXW wc = {0};
    wc.cbSize = sizeof(wc); wc.lpfnWndProc = window_proc; wc.lpszClassName = L"CrossdressSpin";
    wc.hCursor = LoadCursorW(0, (LPCWSTR)IDC_ARROW);
    if (!RegisterClassExW(&wc)) return fail("RegisterClassExW error=", GetLastError());
    HWND hwnd = CreateWindowExW(0, L"CrossdressSpin", L"Crossdress spin", WS_OVERLAPPEDWINDOW, CW_USEDEFAULT, CW_USEDEFAULT, W, H, 0, 0, 0, 0);
    if (!hwnd) return fail("CreateWindowExW error=", GetLastError());
    ShowWindow(hwnd, SW_SHOW);
    UpdateWindow(hwnd);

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
    HRESULT hr = D3D11CreateDeviceAndSwapChain(0, D3D_DRIVER_TYPE_HARDWARE, 0, 0, 0, 0, D3D11_SDK_VERSION, &sd, &chain, &dev, 0, &ctx);
    if (hr == DXGI_ERROR_UNSUPPORTED || hr == E_FAIL) { say("[d3d11.spin] SKIP no Direct3D 11 device\n"); return 10; }
    if (FAILED(hr)) return fail("D3D11CreateDeviceAndSwapChain hresult=", (unsigned)hr);

    ID3D11Texture2D *back = 0; ID3D11RenderTargetView *view = 0;
    if (FAILED(hr = IDXGISwapChain_GetBuffer(chain, 0, &IID_ID3D11Texture2D, (void **)&back))) return fail("GetBuffer hresult=", (unsigned)hr);
    if (FAILED(hr = ID3D11Device_CreateRenderTargetView(dev, (ID3D11Resource *)back, 0, &view))) return fail("CreateRenderTargetView hresult=", (unsigned)hr);
    ID3D11VertexShader *vs = 0; ID3D11PixelShader *ps = 0; ID3D11InputLayout *layout = 0;
    if (FAILED(hr = ID3D11Device_CreateVertexShader(dev, vs_position_code, sizeof(vs_position_code), 0, &vs))) return fail("CreateVertexShader hresult=", (unsigned)hr);
    if (FAILED(hr = ID3D11Device_CreatePixelShader(dev, ps_color_code, sizeof(ps_color_code), 0, &ps))) return fail("CreatePixelShader hresult=", (unsigned)hr);
    static const D3D11_INPUT_ELEMENT_DESC layout_desc[] = { { "POSITION", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 0, D3D11_INPUT_PER_VERTEX_DATA, 0 } };
    if (FAILED(hr = ID3D11Device_CreateInputLayout(dev, layout_desc, 1, vs_position_code, sizeof(vs_position_code), &layout))) return fail("CreateInputLayout hresult=", (unsigned)hr);
    D3D11_BUFFER_DESC bd = {0};
    bd.ByteWidth = 48; bd.Usage = D3D11_USAGE_DEFAULT; bd.BindFlags = D3D11_BIND_VERTEX_BUFFER;
    ID3D11Buffer *vb = 0, *cb = 0;
    if (FAILED(hr = ID3D11Device_CreateBuffer(dev, &bd, 0, &vb))) return fail("CreateBuffer hresult=", (unsigned)hr);
    bd.ByteWidth = 16; bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    if (FAILED(hr = ID3D11Device_CreateBuffer(dev, &bd, 0, &cb))) return fail("CreateBuffer hresult=", (unsigned)hr);

    // The triangle's corners turn by one degree a frame: (c, s) is the turn so far,
    // multiplied each frame by the turn of one degree.
    const float step_c = 0.99984770f, step_s = 0.01745241f;
    float c = 1.0f, s = 0.0f;
    static const float shape[3][2] = { { 0.0f, 0.7f }, { 0.6f, -0.35f }, { -0.6f, -0.35f } };
    static const float clear[4] = { 0.02f, 0.02f, 0.08f, 1.0f };
    D3D11_VIEWPORT vp = { 0.0f, 0.0f, (float)W, (float)H, 0.0f, 1.0f };
    UINT stride = 16, offset = 0;
    unsigned frames = 0;
    int quit = 0;
    while (!quit && frames < MAX_FRAMES) {
        MSG msg;
        while (PeekMessageW(&msg, 0, 0, 0, PM_REMOVE)) {
            if (msg.message == WM_QUIT) { quit = 1; break; }
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
        if (quit) break;
        float corners[3][4];
        for (int i = 0; i < 3; i++) {
            // Clockwise stays clockwise under a turn; the window is 4:3.
            corners[i][0] = (shape[i][0] * c - shape[i][1] * s) * 0.75f;
            corners[i][1] = shape[i][0] * s + shape[i][1] * c;
            corners[i][2] = 0.0f; corners[i][3] = 1.0f;
        }
        float nc = c * step_c - s * step_s, ns = s * step_c + c * step_s;
        c = nc; s = ns;
        const float colour[4] = { 0.5f + 0.5f * c, 0.5f + 0.5f * s, 0.6f, 1.0f };
        ID3D11DeviceContext_UpdateSubresource(ctx, (ID3D11Resource *)vb, 0, 0, corners, 0, 0);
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
        if (FAILED(hr = IDXGISwapChain_Present(chain, 1, 0))) return fail("Present hresult=", (unsigned)hr);
        frames++;
    }
    ID3D11DeviceContext_ClearState(ctx);
    ID3D11Buffer_Release(cb); ID3D11Buffer_Release(vb);
    ID3D11InputLayout_Release(layout); ID3D11PixelShader_Release(ps); ID3D11VertexShader_Release(vs);
    ID3D11RenderTargetView_Release(view); ID3D11Texture2D_Release(back);
    IDXGISwapChain_Release(chain); ID3D11DeviceContext_Release(ctx); ID3D11Device_Release(dev);
    say_num("[d3d11.spin] PASS frames=", frames);
    say_num(" created=", (unsigned)created); say_num(" sized=", (unsigned)sized);
    say_num(" keys_down=", (unsigned)keys_down); say_num(" keys_up=", (unsigned)keys_up);
    say_num(" clicks=", (unsigned)clicks); say_num(" closed=", (unsigned)closed); say("\n");
    return 0;
}

void start(void)
{
    out = GetStdHandle(STD_OUTPUT_HANDLE);
    ExitProcess((unsigned)run());
}
