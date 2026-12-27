/* SPDX-License-Identifier: GPL-3.0-only */
/* SDL2 video and input for SexOS: the program's own window (sex_app::Window).
 *
 * SDL_CreateWindow opens the window. Its framebuffer (SDL_GetWindowSurface) is the
 * window's pixel area itself when it fits, as XRGB8888, so SDL_UpdateWindowSurface
 * only tells Display which part to show. Keys, pointer and close come from Shell
 * through the window and become SDL events in SDL_PumpEvents.
 *
 * It takes the slot of SDL's dummy video driver (SDL_VIDEO_DRIVER_DUMMY), so that
 * SDL_video.c stays as it is. Its name is "sexos". */
#include "SDL_internal.h"

#include "SDL_video.h"
#include "SDL_hints.h"
#include "SDL_mouse.h"
#include "SDL_vulkan.h"
#include "video/SDL_sysvideo.h"
#include "video/SDL_pixels_c.h"
#include "events/SDL_events_c.h"
#include "events/SDL_keyboard_c.h"
#include "events/SDL_mouse_c.h"
#include "events/SDL_windowevents_c.h"
#include "events/scancodes_linux.h"

#include "sexos_shim.h"

#define FRAMEBUFFER "_SDL_SexOSFramebuffer"

/* One window per program: the SDL window that holds it. */
static SDL_Window *shown_window;
static Uint8 held_buttons;

typedef struct
{
    Uint32 *pixels;   /* the framebuffer SDL draws into */
    SDL_bool direct;  /* it is the window's pixel area itself */
    int w, h;
} Framebuffer;

static int SEXOS_VideoInit(_THIS)
{
    SDL_DisplayMode mode;
    int32_t w = 0, h = 0;
    sex_sdl_window_size(&w, &h);
    SDL_zero(mode);
    mode.format = SDL_PIXELFORMAT_RGB888;
    mode.w = w > 0 ? w : 640;
    mode.h = h > 0 ? h : 400;
    mode.refresh_rate = 60;
    if (SDL_AddBasicVideoDisplay(&mode) < 0) {
        return -1;
    }
    SDL_AddDisplayMode(&_this->displays[0], &mode);
    return 0;
}

static void SEXOS_VideoQuit(_THIS)
{
    (void)_this;
}

static int SEXOS_CreateWindow(_THIS, SDL_Window *window)
{
    (void)_this;
    if (shown_window) {
        return SDL_SetError("A SexOS program has one window");
    }
    shown_window = window;
    window->x = 0;
    window->y = 0;
    sex_sdl_window_title(window->title ? window->title : "SDL");
    SDL_SetKeyboardFocus(window);
    SDL_SendWindowEvent(window, SDL_WINDOWEVENT_SHOWN, 0, 0);
    return 0;
}

static void SEXOS_SetWindowTitle(_THIS, SDL_Window *window)
{
    (void)_this;
    sex_sdl_window_title(window->title ? window->title : "");
}

static void SEXOS_SetWindowFullscreen(_THIS, SDL_Window *window, SDL_VideoDisplay *display, SDL_bool fullscreen)
{
    (void)_this;
    (void)display;
    if (window == shown_window) {
        (void)sex_sdl_window_set_fullscreen(fullscreen ? 1 : 0);
    }
}

static Uint8 held_lshift;
static Uint8 held_rshift;
static Uint8 held_lctrl;
static Uint8 held_rctrl;
static Uint8 held_alt;

static void reset_modifiers(void)
{
    held_lshift = 0;
    held_rshift = 0;
    held_lctrl = 0;
    held_rctrl = 0;
    held_alt = 0;
}

static void SEXOS_DestroyWindow(_THIS, SDL_Window *window)
{
    struct sex_sdl_vulkan_telemetry tel;
    (void)_this;
    if (window == shown_window) {
        SDL_VideoDisplay *display = SDL_GetDisplayForWindow(window);
        if (display && display->fullscreen_window == window) {
            display->fullscreen_window = NULL;
        }
        reset_modifiers();
        shown_window = NULL;
    }
    if (sex_sdl_vulkan_get_telemetry(&tel) == 0 && tel.frames_presented > 0) {
        SDL_LogDebug(SDL_LOG_CATEGORY_VIDEO,
                     "SexOS Vulkan teardown frames=%llu avg_us=%llu starved=%llu",
                     (unsigned long long)tel.frames_presented,
                     (unsigned long long)tel.avg_frame_us,
                     (unsigned long long)tel.starved_acquires);
    }
    sex_sdl_vulkan_reset_telemetry();
}

static void SEXOS_DestroyWindowFramebuffer(_THIS, SDL_Window *window)
{
    Framebuffer *fb = (Framebuffer *)SDL_SetWindowData(window, FRAMEBUFFER, NULL);
    (void)_this;
    if (fb) {
        if (!fb->direct) {
            SDL_free(fb->pixels);
        }
        SDL_free(fb);
    }
}

static int SEXOS_CreateWindowFramebuffer(_THIS, SDL_Window *window, Uint32 *format, void **pixels, int *pitch)
{
    Framebuffer *fb;
    int w, h;

    SEXOS_DestroyWindowFramebuffer(_this, window);
    SDL_GetWindowSizeInPixels(window, &w, &h);
    fb = (Framebuffer *)SDL_calloc(1, sizeof(*fb));
    if (!fb) {
        return SDL_OutOfMemory();
    }
    fb->w = w;
    fb->h = h;
    /* SDL's own memory, copied into the window at each present: the window's pixel
       area is two pages that take turns on screen, so it is no fixed address to draw
       into, and drawing straight into it could show a frame half drawn. */
    fb->direct = SDL_FALSE;
    fb->pixels = (Uint32 *)SDL_calloc((size_t)(w > 0 ? w : 1) * (h > 0 ? h : 1), 4);
    if (!fb->pixels) {
        SDL_free(fb);
        return SDL_OutOfMemory();
    }
    SDL_SetWindowData(window, FRAMEBUFFER, fb);
    *format = SDL_PIXELFORMAT_RGB888;
    *pixels = fb->pixels;
    *pitch = w * 4;
    return 0;
}

static int SEXOS_UpdateWindowFramebuffer(_THIS, SDL_Window *window, const SDL_Rect *rects, int numrects)
{
    Framebuffer *fb = (Framebuffer *)SDL_GetWindowData(window, FRAMEBUFFER);
    (void)_this;
    (void)rects;
    (void)numrects;
    if (!fb) {
        return SDL_SetError("This window has no framebuffer");
    }
    if (!fb->direct) {
        /* Show as much as fits, at the same width. */
        uint64_t len = 0;
        Uint32 *area = sex_sdl_window_pixels(&len);
        int rows = fb->w > 0 ? (int)SDL_min((uint64_t)fb->h, len / (uint64_t)fb->w) : 0;
        if (area && rows > 0) {
            SDL_memcpy(area, fb->pixels, (size_t)fb->w * rows * 4);
        }
        sex_sdl_window_present(fb->w, rows);
        return 0;
    }
    sex_sdl_window_present(fb->w, fb->h);
    return 0;
}

static SDL_Scancode map_scancode(int32_t raw, int32_t detail)
{
    /* Shell passes PS/2 set-1 codes; below 0x59 set-1 and Linux codes
     * agree, so Linux's table maps them. */
    SDL_Scancode code = raw >= 0 && raw < (int32_t)SDL_arraysize(linux_scancode_table)
                            ? linux_scancode_table[raw] : SDL_SCANCODE_UNKNOWN;
    if (raw == 0x61) {
        return SDL_SCANCODE_RCTRL;
    }
    if (raw == 0x38) {
        return SDL_SCANCODE_LALT;
    }
    /* When KEYPAD is flagged, preserve Linux's keypad scancode mapping. */
    if (detail & SEX_SDL_MOD_KEYPAD) {
        return code;
    }
    /* Shell passes the grey movement keys as their set-1 codes without the E0 prefix,
     * which the Linux table reads as the keypad: report them as the movement keys. */
    switch (raw) {
    case 0x47: return SDL_SCANCODE_HOME;
    case 0x48: return SDL_SCANCODE_UP;
    case 0x49: return SDL_SCANCODE_PAGEUP;
    case 0x4b: return SDL_SCANCODE_LEFT;
    case 0x4d: return SDL_SCANCODE_RIGHT;
    case 0x4f: return SDL_SCANCODE_END;
    case 0x50: return SDL_SCANCODE_DOWN;
    case 0x51: return SDL_SCANCODE_PAGEDOWN;
    case 0x52: return SDL_SCANCODE_INSERT;
    case 0x53: return SDL_SCANCODE_DELETE;
    case 0x57: return SDL_SCANCODE_F11;
    case 0x58: return SDL_SCANCODE_F12;
    default: return code;
    }
}

static void sync_modifiers(int shift, int control, int alt)
{
    int cur_shift = held_lshift || held_rshift;
    int cur_ctrl = held_lctrl || held_rctrl;

    if (shift && !cur_shift) {
        held_lshift = 1;
        SDL_SendKeyboardKey(SDL_PRESSED, SDL_SCANCODE_LSHIFT);
    } else if (!shift && cur_shift) {
        if (held_lshift) {
            held_lshift = 0;
            SDL_SendKeyboardKey(SDL_RELEASED, SDL_SCANCODE_LSHIFT);
        }
        if (held_rshift) {
            held_rshift = 0;
            SDL_SendKeyboardKey(SDL_RELEASED, SDL_SCANCODE_RSHIFT);
        }
    }

    if (control && !cur_ctrl) {
        held_lctrl = 1;
        SDL_SendKeyboardKey(SDL_PRESSED, SDL_SCANCODE_LCTRL);
    } else if (!control && cur_ctrl) {
        if (held_lctrl) {
            held_lctrl = 0;
            SDL_SendKeyboardKey(SDL_RELEASED, SDL_SCANCODE_LCTRL);
        }
        if (held_rctrl) {
            held_rctrl = 0;
            SDL_SendKeyboardKey(SDL_RELEASED, SDL_SCANCODE_RCTRL);
        }
    }

    if (alt && !held_alt) {
        held_alt = 1;
        SDL_SendKeyboardKey(SDL_PRESSED, SDL_SCANCODE_LALT);
    } else if (!alt && held_alt) {
        held_alt = 0;
        SDL_SendKeyboardKey(SDL_RELEASED, SDL_SCANCODE_LALT);
    }
}

static void send_key_state(const struct sex_sdl_event *e, Uint8 state)
{
    SDL_Scancode code = map_scancode(e->code, e->detail);
    Uint8 pressed = (state == SDL_PRESSED) ? 1 : 0;
    int alt = (e->detail & SEX_SDL_MOD_ALT) != 0;

    switch (code) {
    case SDL_SCANCODE_LSHIFT:
        if (held_lshift != pressed) {
            held_lshift = pressed;
            SDL_SendKeyboardKey(state, code);
        }
        return;
    case SDL_SCANCODE_RSHIFT:
        if (held_rshift != pressed) {
            held_rshift = pressed;
            SDL_SendKeyboardKey(state, code);
        }
        return;
    case SDL_SCANCODE_LCTRL:
        if (held_lctrl != pressed) {
            held_lctrl = pressed;
            SDL_SendKeyboardKey(state, code);
        }
        return;
    case SDL_SCANCODE_RCTRL:
        if (held_rctrl != pressed) {
            held_rctrl = pressed;
            SDL_SendKeyboardKey(state, code);
        }
        return;
    case SDL_SCANCODE_LALT:
        if (held_alt != pressed) {
            held_alt = pressed;
            SDL_SendKeyboardKey(state, code);
        }
        return;
    default:
        break;
    }

    sync_modifiers(e->shift, e->control, alt);
    if (code != SDL_SCANCODE_UNKNOWN) {
        SDL_SendKeyboardKey(state, code);
    }
    if (state == SDL_PRESSED && e->text > 0 && e->text < 0x80 && !e->control && !alt) {
        char text[2] = { (char)e->text, 0 };
        SDL_SendKeyboardText(text);
    }
}

static Uint8 sdl_button(int button)
{
    switch (button) {
    case 1:
        return SDL_BUTTON_MIDDLE;
    case 2:
        return SDL_BUTTON_RIGHT;
    default:
        return SDL_BUTTON_LEFT;
    }
}

static void send_pointer(SDL_Window *window, const struct sex_sdl_event *e)
{
    if (e->pointer == 5) {
        if (!held_buttons) {
            SDL_SetMouseFocus(NULL);
        }
        return;
    }
    SDL_SetMouseFocus(window);
    SDL_SendMouseMotion(window, 0, 0, e->x, e->y);
    switch (e->pointer) {
    case 2:
        held_buttons |= (Uint8)(1 << e->detail);
        SDL_SendMouseButton(window, 0, SDL_PRESSED, sdl_button(e->detail));
        break;
    case 3:
        held_buttons &= (Uint8)~(1 << e->detail);
        SDL_SendMouseButton(window, 0, SDL_RELEASED, sdl_button(e->detail));
        break;
    case 4:
        SDL_SendMouseWheel(window, 0, 0.0f, (float)e->detail, SDL_MOUSEWHEEL_NORMAL);
        break;
    default:
        break;
    }
}

static void SEXOS_PumpEvents(_THIS)
{
    struct sex_sdl_event e;
    (void)_this;
    while (sex_sdl_poll(&e)) {
        switch (e.kind) {
        case SEX_SDL_KEY:
            send_key_state(&e, SDL_PRESSED);
            break;
        case SEX_SDL_KEY_UP:
            send_key_state(&e, SDL_RELEASED);
            break;
        case SEX_SDL_POINTER:
            if (shown_window) {
                send_pointer(shown_window, &e);
            }
            break;
        case SEX_SDL_CLOSE:
            if (shown_window) {
                SDL_SendWindowEvent(shown_window, SDL_WINDOWEVENT_CLOSE, 0, 0);
            } else {
                SDL_SendQuit();
            }
            break;
        case SEX_SDL_RESIZE:
            if (shown_window && e.x > 0 && e.y > 0) {
                SDL_SendWindowEvent(shown_window, SDL_WINDOWEVENT_SIZE_CHANGED, e.x, e.y);
            }
            break;
        case SEX_SDL_FULLSCREEN:
            if (shown_window) {
                SDL_VideoDisplay *display = SDL_GetDisplayForWindow(shown_window);
                if (e.detail) {
                    shown_window->flags |= SDL_WINDOW_FULLSCREEN;
                    if (display) {
                        display->fullscreen_window = shown_window;
                    }
                } else {
                    shown_window->flags &= ~(SDL_WINDOW_FULLSCREEN | SDL_WINDOW_FULLSCREEN_DESKTOP);
                    if (display && display->fullscreen_window == shown_window) {
                        display->fullscreen_window = NULL;
                    }
                }
                shown_window->last_fullscreen_flags =
                    shown_window->flags & (SDL_WINDOW_FULLSCREEN | SDL_WINDOW_FULLSCREEN_DESKTOP);
            }
            break;
        default:
            break;
        }
    }
}

static void SEXOS_DeleteDevice(SDL_VideoDevice *device)
{
    SDL_free(device);
}

/* Weak symbol resolved when the program links libvulkan_sexos.a. */
extern void *vkGetInstanceProcAddr(void *instance, const char *pName) __attribute__((weak));

static int SEXOS_Vulkan_LoadLibrary(_THIS, const char *path)
{
    void *proc = (void *)vkGetInstanceProcAddr;
    if (!proc) {
        return SDL_SetError("No Vulkan driver linked into this SexOS program");
    }
    if (sex_sdl_vulkan_load(path, proc) != 0) {
        return SDL_SetError("Unsupported Vulkan loader path on SexOS");
    }
    {
        const char *pm = SDL_GetHint("SDL_SEXOS_PRESENT_MODE");
        if (pm && SDL_strcasecmp(pm, "mailbox") == 0) {
            sex_sdl_vulkan_set_present_mode(1);
        } else if (pm && SDL_strcasecmp(pm, "immediate") == 0) {
            sex_sdl_vulkan_set_present_mode(0);
        } else {
            sex_sdl_vulkan_set_present_mode(2);
        }
    }
    _this->vulkan_config.vkGetInstanceProcAddr = (PFN_vkGetInstanceProcAddr)proc;
    if (path) {
        SDL_strlcpy(_this->vulkan_config.loader_path, path, sizeof(_this->vulkan_config.loader_path));
    } else {
        _this->vulkan_config.loader_path[0] = '\0';
    }
    return 0;
}

static void SEXOS_Vulkan_UnloadLibrary(_THIS)
{
    sex_sdl_vulkan_unload();
    _this->vulkan_config.vkGetInstanceProcAddr = NULL;
    _this->vulkan_config.loader_path[0] = '\0';
}

static SDL_bool SEXOS_Vulkan_GetInstanceExtensions(_THIS, SDL_Window *window, unsigned *count, const char **names)
{
    static const char *const exts[2] = { "VK_KHR_surface", "VK_SEXOS_surface" };
    (void)_this;
    (void)window;
    if (!count) {
        return SDL_FALSE;
    }
    if (names) {
        if (*count < 2) {
            SDL_SetError("Output array for SDL_Vulkan_GetInstanceExtensions needs at least 2 entries");
            *count = 2;
            return SDL_FALSE;
        }
        names[0] = exts[0];
        names[1] = exts[1];
    }
    *count = 2;
    return SDL_TRUE;
}

static SDL_bool SEXOS_Vulkan_CreateSurface(_THIS, SDL_Window *window, VkInstance instance, VkSurfaceKHR *surface)
{
    uint64_t out_surf = 0;
    uint64_t surf_id = sex_sdl_window_surface_id();
    (void)_this;
    (void)window;
    if (sex_sdl_vulkan_create_surface((void *)instance, surf_id, &out_surf) != 0) {
        SDL_SetError("vkCreateSexosSurfaceSEX failed");
        return SDL_FALSE;
    }
    *surface = (VkSurfaceKHR)(uintptr_t)out_surf;
    return SDL_TRUE;
}

static void SEXOS_Vulkan_GetDrawableSize(_THIS, SDL_Window *window, int *w, int *h)
{
    int32_t dw = 0, dh = 0;
    (void)_this;
    sex_sdl_window_drawable_size(&dw, &dh);
    if (w) {
        *w = dw > 0 ? dw : (window ? window->w : 0);
    }
    if (h) {
        *h = dh > 0 ? dh : (window ? window->h : 0);
    }
}

static SDL_VideoDevice *SEXOS_CreateDevice(void)
{
    SDL_VideoDevice *device = (SDL_VideoDevice *)SDL_calloc(1, sizeof(SDL_VideoDevice));
    if (!device) {
        SDL_OutOfMemory();
        return NULL;
    }
    device->VideoInit = SEXOS_VideoInit;
    device->VideoQuit = SEXOS_VideoQuit;
    device->PumpEvents = SEXOS_PumpEvents;
    device->CreateSDLWindow = SEXOS_CreateWindow;
    device->SetWindowTitle = SEXOS_SetWindowTitle;
    device->SetWindowFullscreen = SEXOS_SetWindowFullscreen;
    device->DestroyWindow = SEXOS_DestroyWindow;
    device->CreateWindowFramebuffer = SEXOS_CreateWindowFramebuffer;
    device->UpdateWindowFramebuffer = SEXOS_UpdateWindowFramebuffer;
    device->DestroyWindowFramebuffer = SEXOS_DestroyWindowFramebuffer;
    device->Vulkan_LoadLibrary = SEXOS_Vulkan_LoadLibrary;
    device->Vulkan_UnloadLibrary = SEXOS_Vulkan_UnloadLibrary;
    device->Vulkan_GetInstanceExtensions = SEXOS_Vulkan_GetInstanceExtensions;
    device->Vulkan_CreateSurface = SEXOS_Vulkan_CreateSurface;
    device->Vulkan_GetDrawableSize = SEXOS_Vulkan_GetDrawableSize;
    device->free = SEXOS_DeleteDevice;
    return device;
}

VideoBootStrap DUMMY_bootstrap = {
    "sexos", "SexOS program window",
    SEXOS_CreateDevice,
    NULL
};
