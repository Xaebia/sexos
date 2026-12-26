/* SPDX-License-Identifier: GPL-3.0-only */
/* SDL2 Joystick, GameController and HIDAPI implementation for SexOS.
 * Bridges SDL_Joystick* / SDL_GameController* / SDL_hid_* to crates/sex-sdl/src/controller.rs. */
#include "SDL_internal.h"

#include "SDL_events.h"
#include "SDL_hints.h"
#include "SDL_gamecontroller.h"
#include "SDL_hidapi.h"
#include "SDL_joystick.h"
#include "SDL_mutex.h"
#include "SDL_timer.h"
#include "events/SDL_events_c.h"
#include "joystick/SDL_joystick_c.h"
#include "joystick/SDL_sysjoystick.h"

#include "sexos_shim.h"

struct _SDL_GameController {
    SDL_Joystick *joystick;
    int ref_count;
    struct _SDL_GameController *next;
};

struct SDL_hid_device_ {
    int instance_id;
    int nonblocking;
};

static SDL_bool g_joy_init = SDL_FALSE;
static SDL_bool g_joy_quitting = SDL_FALSE;
static int g_joy_event_state = SDL_ENABLE;
static SDL_mutex *g_joy_mutex = NULL;
static SDL_Joystick *g_joysticks = NULL;
static SDL_GameController *g_controllers = NULL;
static char g_joy_magic;
static char g_gc_magic;

SDL_bool SDL_JoysticksInitialized(void) { return g_joy_init; }
SDL_bool SDL_JoysticksQuitting(void) { return g_joy_quitting; }
SDL_bool SDL_JoysticksLocked(void) { return SDL_FALSE; }
void SDL_AssertJoysticksLocked(void) {}

void SDL_LockJoysticks(void)
{
    if (g_joy_mutex) {
        SDL_LockMutex(g_joy_mutex);
    }
}

void SDL_UnlockJoysticks(void)
{
    if (g_joy_mutex) {
        SDL_UnlockMutex(g_joy_mutex);
    }
}

int SDL_JoystickInit(void)
{
    const char *dz = SDL_GetHint("SDL_SEXOS_STICK_DEADZONE");
    if (!g_joy_mutex) {
        g_joy_mutex = SDL_CreateMutex();
    }
    if (dz && *dz) {
        int val = SDL_atoi(dz);
        if (val >= 0 && val <= 32767) {
            sex_sdl_pad_set_deadzone((int16_t)val, 1024, 1);
        }
    }
    g_joy_init = SDL_TRUE;
    g_joy_quitting = SDL_FALSE;
    return 0;
}

void SDL_JoystickQuit(void)
{
    g_joy_quitting = SDL_TRUE;
    while (g_joysticks) {
        SDL_Joystick *j = g_joysticks;
        g_joysticks = j->next;
        SDL_free(j->name);
        SDL_free(j->path);
        SDL_free(j);
    }
    g_joy_init = SDL_FALSE;
    g_joy_quitting = SDL_FALSE;
    if (g_joy_mutex) {
        SDL_DestroyMutex(g_joy_mutex);
        g_joy_mutex = NULL;
    }
}

int SDL_GameControllerInit(void) { return 0; }
void SDL_GameControllerQuit(void)
{
    while (g_controllers) {
        SDL_GameController *gc = g_controllers;
        g_controllers = gc->next;
        SDL_free(gc);
    }
}

int SDL_NumJoysticks(void) { return sex_sdl_pad_count(); }

SDL_JoystickID SDL_JoystickGetDeviceInstanceID(int device_index)
{
    return (SDL_JoystickID)sex_sdl_pad_instance_id(device_index);
}

SDL_JoystickGUID SDL_JoystickGetDeviceGUID(int device_index)
{
    SDL_JoystickGUID guid;
    SDL_zero(guid);
    sex_sdl_pad_info(device_index, NULL, NULL, NULL, NULL, guid.data, NULL, 0);
    return guid;
}

const char *SDL_JoystickNameForIndex(int device_index)
{
    static char name[128];
    if (sex_sdl_pad_info(device_index, NULL, NULL, NULL, NULL, NULL, name, sizeof(name)) != 0) {
        return NULL;
    }
    return name;
}

const char *SDL_JoystickPathForIndex(int device_index)
{
    static char path[64];
    int id = sex_sdl_pad_instance_id(device_index);
    if (id < 0) {
        return NULL;
    }
    SDL_snprintf(path, sizeof(path), "sexos://pad/%d", id);
    return path;
}

Uint16 SDL_JoystickGetDeviceVendor(int device_index)
{
    Uint16 v = 0;
    sex_sdl_pad_info(device_index, &v, NULL, NULL, NULL, NULL, NULL, 0);
    return v;
}

Uint16 SDL_JoystickGetDeviceProduct(int device_index)
{
    Uint16 p = 0;
    sex_sdl_pad_info(device_index, NULL, &p, NULL, NULL, NULL, NULL, 0);
    return p;
}

Uint16 SDL_JoystickGetDeviceProductVersion(int device_index)
{
    Uint16 ver = 0;
    sex_sdl_pad_info(device_index, NULL, NULL, &ver, NULL, NULL, NULL, 0);
    return ver;
}

SDL_JoystickType SDL_JoystickGetDeviceType(int device_index)
{
    return sex_sdl_pad_instance_id(device_index) >= 0 ? SDL_JOYSTICK_TYPE_GAMECONTROLLER
                                                      : SDL_JOYSTICK_TYPE_UNKNOWN;
}

int SDL_JoystickGetDevicePlayerIndex(int device_index)
{
    return sex_sdl_pad_instance_id(device_index) >= 0 ? device_index : -1;
}

SDL_Joystick *SDL_JoystickOpen(int device_index)
{
    int id = sex_sdl_pad_instance_id(device_index);
    SDL_Joystick *j;
    char name[128];
    if (id < 0) {
        SDL_SetError("Invalid joystick device index %d", device_index);
        return NULL;
    }
    for (j = g_joysticks; j; j = j->next) {
        if (j->instance_id == id) {
            j->ref_count++;
            return j;
        }
    }
    j = (SDL_Joystick *)SDL_calloc(1, sizeof(*j));
    if (!j) {
        SDL_OutOfMemory();
        return NULL;
    }
    j->magic = &g_joy_magic;
    j->instance_id = id;
    j->ref_count = 1;
    j->attached = SDL_TRUE;
    j->is_game_controller = SDL_TRUE;
    j->naxes = SDL_CONTROLLER_AXIS_MAX;
    j->nbuttons = SDL_CONTROLLER_BUTTON_MAX;
    j->nhats = 1;
    sex_sdl_pad_info(device_index, NULL, NULL, NULL, NULL, j->guid.data, name, sizeof(name));
    j->name = SDL_strdup(name);
    j->path = SDL_strdup(SDL_JoystickPathForIndex(device_index));
    j->next = g_joysticks;
    g_joysticks = j;
    return j;
}

void SDL_JoystickClose(SDL_Joystick *joystick)
{
    SDL_Joystick **prev;
    if (!joystick || joystick->magic != &g_joy_magic) {
        return;
    }
    if (--joystick->ref_count > 0) {
        return;
    }
    for (prev = &g_joysticks; *prev; prev = &(*prev)->next) {
        if (*prev == joystick) {
            *prev = joystick->next;
            break;
        }
    }
    joystick->magic = NULL;
    SDL_free(joystick->name);
    SDL_free(joystick->path);
    SDL_free(joystick);
}

SDL_Joystick *SDL_JoystickFromInstanceID(SDL_JoystickID instance_id)
{
    SDL_Joystick *j;
    for (j = g_joysticks; j; j = j->next) {
        if (j->instance_id == instance_id) {
            return j;
        }
    }
    return NULL;
}

SDL_Joystick *SDL_JoystickFromPlayerIndex(int player_index)
{
    return SDL_JoystickOpen(player_index);
}

const char *SDL_JoystickName(SDL_Joystick *joystick) { return joystick ? joystick->name : NULL; }
const char *SDL_JoystickPath(SDL_Joystick *joystick) { return joystick ? joystick->path : NULL; }
int SDL_JoystickGetPlayerIndex(SDL_Joystick *joystick)
{
    return joystick ? sex_sdl_pad_index_from_id(joystick->instance_id) : -1;
}
void SDL_JoystickSetPlayerIndex(SDL_Joystick *joystick, int player_index)
{
    (void)joystick;
    (void)player_index;
}
SDL_JoystickGUID SDL_JoystickGetGUID(SDL_Joystick *joystick)
{
    SDL_JoystickGUID g;
    SDL_zero(g);
    return joystick ? joystick->guid : g;
}
Uint16 SDL_JoystickGetVendor(SDL_Joystick *joystick)
{
    return joystick ? SDL_JoystickGetDeviceVendor(SDL_JoystickGetPlayerIndex(joystick)) : 0;
}
Uint16 SDL_JoystickGetProduct(SDL_Joystick *joystick)
{
    return joystick ? SDL_JoystickGetDeviceProduct(SDL_JoystickGetPlayerIndex(joystick)) : 0;
}
Uint16 SDL_JoystickGetProductVersion(SDL_Joystick *joystick)
{
    return joystick ? SDL_JoystickGetDeviceProductVersion(SDL_JoystickGetPlayerIndex(joystick)) : 0;
}
Uint16 SDL_JoystickGetFirmwareVersion(SDL_Joystick *joystick) { (void)joystick; return 0; }
const char *SDL_JoystickGetSerial(SDL_Joystick *joystick) { (void)joystick; return NULL; }
SDL_JoystickType SDL_JoystickGetType(SDL_Joystick *joystick)
{
    return joystick ? SDL_JOYSTICK_TYPE_GAMECONTROLLER : SDL_JOYSTICK_TYPE_UNKNOWN;
}
SDL_bool SDL_JoystickGetAttached(SDL_Joystick *joystick)
{
    return joystick && sex_sdl_pad_index_from_id(joystick->instance_id) >= 0;
}
SDL_JoystickID SDL_JoystickInstanceID(SDL_Joystick *joystick)
{
    return joystick ? joystick->instance_id : -1;
}
int SDL_JoystickNumAxes(SDL_Joystick *joystick) { return joystick ? joystick->naxes : 0; }
int SDL_JoystickNumBalls(SDL_Joystick *joystick) { (void)joystick; return 0; }
int SDL_JoystickNumHats(SDL_Joystick *joystick) { return joystick ? joystick->nhats : 0; }
int SDL_JoystickNumButtons(SDL_Joystick *joystick) { return joystick ? joystick->nbuttons : 0; }

Sint16 SDL_JoystickGetAxis(SDL_Joystick *joystick, int axis)
{
    return joystick ? sex_sdl_pad_axis(joystick->instance_id, axis) : 0;
}
SDL_bool SDL_JoystickGetAxisInitialState(SDL_Joystick *joystick, int axis, Sint16 *state)
{
    if (!joystick || !state) {
        return SDL_FALSE;
    }
    *state = sex_sdl_pad_axis(joystick->instance_id, axis);
    return SDL_TRUE;
}
Uint8 SDL_JoystickGetHat(SDL_Joystick *joystick, int hat)
{
    return (joystick && hat == 0) ? sex_sdl_pad_hat(joystick->instance_id) : 0;
}
int SDL_JoystickGetBall(SDL_Joystick *joystick, int ball, int *dx, int *dy)
{
    (void)joystick; (void)ball; (void)dx; (void)dy;
    return -1;
}
Uint8 SDL_JoystickGetButton(SDL_Joystick *joystick, int button)
{
    return joystick ? sex_sdl_pad_button(joystick->instance_id, button) : 0;
}
int SDL_JoystickRumble(SDL_Joystick *joystick, Uint16 low, Uint16 high, Uint32 duration_ms)
{
    (void)duration_ms;
    return joystick ? sex_sdl_pad_rumble(joystick->instance_id, low, high) : -1;
}
int SDL_JoystickRumbleTriggers(SDL_Joystick *joystick, Uint16 l, Uint16 r, Uint32 duration_ms)
{
    (void)duration_ms;
    return joystick ? sex_sdl_pad_rumble_triggers(joystick->instance_id, l, r) : -1;
}
SDL_bool SDL_JoystickHasLED(SDL_Joystick *joystick) { return joystick ? SDL_TRUE : SDL_FALSE; }
SDL_bool SDL_JoystickHasRumble(SDL_Joystick *joystick) { return joystick ? SDL_TRUE : SDL_FALSE; }
SDL_bool SDL_JoystickHasRumbleTriggers(SDL_Joystick *joystick) { return joystick ? SDL_TRUE : SDL_FALSE; }
int SDL_JoystickSetLED(SDL_Joystick *joystick, Uint8 r, Uint8 g, Uint8 b)
{
    return joystick ? sex_sdl_pad_set_led(joystick->instance_id, r, g, b) : -1;
}
int SDL_JoystickSendEffect(SDL_Joystick *joystick, const void *data, int size)
{
    if (!joystick || !data || size <= 0) {
        return -1;
    }
    return sex_sdl_hid_write(joystick->instance_id, (const uint8_t *)data, (size_t)size) >= 0 ? 0 : -1;
}
SDL_JoystickPowerLevel SDL_JoystickCurrentPowerLevel(SDL_Joystick *joystick)
{
    (void)joystick;
    return SDL_JOYSTICK_POWER_WIRED;
}

void SDL_JoystickGetGUIDString(SDL_JoystickGUID guid, char *pszGUID, int cbGUID)
{
    static const char hex[] = "0123456789abcdef";
    int i;
    if (!pszGUID || cbGUID <= 0) {
        return;
    }
    for (i = 0; i < 16 && (i * 2 + 2) < cbGUID; i++) {
        pszGUID[i * 2] = hex[(guid.data[i] >> 4) & 0xF];
        pszGUID[i * 2 + 1] = hex[guid.data[i] & 0xF];
    }
    pszGUID[i * 2] = '\0';
}

SDL_JoystickGUID SDL_JoystickGetGUIDFromString(const char *pchGUID)
{
    return SDL_GUIDFromString(pchGUID);
}

void SDL_GetJoystickGUIDInfo(SDL_JoystickGUID guid, Uint16 *vendor, Uint16 *product, Uint16 *version, Uint16 *crc16)
{
    if (vendor) *vendor = (Uint16)(guid.data[4] | ((Uint16)guid.data[5] << 8));
    if (product) *product = (Uint16)(guid.data[8] | ((Uint16)guid.data[9] << 8));
    if (version) *version = (Uint16)(guid.data[12] | ((Uint16)guid.data[13] << 8));
    if (crc16) *crc16 = (Uint16)(guid.data[2] | ((Uint16)guid.data[3] << 8));
}

int SDL_JoystickEventState(int state)
{
    if (state == SDL_QUERY) {
        return g_joy_event_state;
    }
    g_joy_event_state = state ? SDL_ENABLE : SDL_IGNORE;
    return g_joy_event_state;
}

void SDL_JoystickUpdate(void)
{
    struct sex_sdl_pad_event pe;
    sex_sdl_pad_pump_hid();
    while (sex_sdl_pad_poll_event(&pe)) {
        SDL_Event ev;
        if (g_joy_event_state != SDL_ENABLE) {
            continue;
        }
        SDL_zero(ev);
        if (pe.kind == SEX_SDL_PAD_ADDED) {
            ev.type = SDL_JOYDEVICEADDED;
            ev.jdevice.which = pe.control;
            SDL_PushEvent(&ev);
            ev.type = SDL_CONTROLLERDEVICEADDED;
            ev.cdevice.which = pe.control;
            SDL_PushEvent(&ev);
        } else if (pe.kind == SEX_SDL_PAD_REMOVED) {
            ev.type = SDL_JOYDEVICEREMOVED;
            ev.jdevice.which = pe.instance_id;
            SDL_PushEvent(&ev);
            ev.type = SDL_CONTROLLERDEVICEREMOVED;
            ev.cdevice.which = pe.instance_id;
            SDL_PushEvent(&ev);
        } else if (pe.kind == SEX_SDL_PAD_AXIS) {
            ev.type = SDL_JOYAXISMOTION;
            ev.jaxis.which = pe.instance_id;
            ev.jaxis.axis = (Uint8)pe.control;
            ev.jaxis.value = (Sint16)pe.value;
            SDL_PushEvent(&ev);
            ev.type = SDL_CONTROLLERAXISMOTION;
            ev.caxis.which = pe.instance_id;
            ev.caxis.axis = (Uint8)pe.control;
            ev.caxis.value = (Sint16)pe.value;
            SDL_PushEvent(&ev);
        } else if (pe.kind == SEX_SDL_PAD_BUTTON) {
            Uint8 state = pe.value ? SDL_PRESSED : SDL_RELEASED;
            ev.type = state == SDL_PRESSED ? SDL_JOYBUTTONDOWN : SDL_JOYBUTTONUP;
            ev.jbutton.which = pe.instance_id;
            ev.jbutton.button = (Uint8)pe.control;
            ev.jbutton.state = state;
            SDL_PushEvent(&ev);
            ev.type = state == SDL_PRESSED ? SDL_CONTROLLERBUTTONDOWN : SDL_CONTROLLERBUTTONUP;
            ev.cbutton.which = pe.instance_id;
            ev.cbutton.button = (Uint8)pe.control;
            ev.cbutton.state = state;
            SDL_PushEvent(&ev);
        } else if (pe.kind == SEX_SDL_PAD_HAT) {
            ev.type = SDL_JOYHATMOTION;
            ev.jhat.which = pe.instance_id;
            ev.jhat.hat = (Uint8)pe.control;
            ev.jhat.value = (Uint8)pe.value;
            SDL_PushEvent(&ev);
        }
    }
}

/* GameController API */
int SDL_GameControllerAddMapping(const char *mappingString)
{
    return sex_sdl_pad_add_mapping(mappingString);
}

int SDL_GameControllerAddMappingsFromRW(SDL_RWops *rw, int freerw)
{
    Sint64 size;
    char *buf;
    int added = 0;
    char *line;
    if (!rw) {
        return -1;
    }
    size = SDL_RWsize(rw);
    if (size <= 0) {
        if (freerw) SDL_RWclose(rw);
        return 0;
    }
    buf = (char *)SDL_malloc((size_t)size + 1);
    if (!buf) {
        if (freerw) SDL_RWclose(rw);
        return SDL_OutOfMemory();
    }
    SDL_RWread(rw, buf, 1, (size_t)size);
    buf[size] = '\0';
    if (freerw) SDL_RWclose(rw);
    line = buf;
    while (line && *line) {
        char *nl = SDL_strchr(line, '\n');
        if (nl) *nl = '\0';
        if (line[0] != '#' && line[0] != '\0' && SDL_GameControllerAddMapping(line) >= 0) {
            added++;
        }
        line = nl ? nl + 1 : NULL;
    }
    SDL_free(buf);
    return added;
}

int SDL_GameControllerNumMappings(void) { return sex_sdl_pad_num_mappings(); }
char *SDL_GameControllerMappingForIndex(int mapping_index) { (void)mapping_index; return NULL; }
char *SDL_GameControllerMappingForGUID(SDL_JoystickGUID guid)
{
    char buf[512];
    if (sex_sdl_pad_mapping_for_guid(guid.data, buf, sizeof(buf)) < 0) {
        return NULL;
    }
    return SDL_strdup(buf);
}
char *SDL_GameControllerMapping(SDL_GameController *gc)
{
    return gc ? SDL_GameControllerMappingForGUID(SDL_JoystickGetGUID(gc->joystick)) : NULL;
}
char *SDL_GameControllerMappingForDeviceIndex(int idx)
{
    return SDL_GameControllerMappingForGUID(SDL_JoystickGetDeviceGUID(idx));
}

SDL_bool SDL_IsGameController(int joystick_index)
{
    return sex_sdl_pad_instance_id(joystick_index) >= 0 ? SDL_TRUE : SDL_FALSE;
}

const char *SDL_GameControllerNameForIndex(int joystick_index)
{
    return SDL_JoystickNameForIndex(joystick_index);
}

const char *SDL_GameControllerPathForIndex(int joystick_index)
{
    return SDL_JoystickPathForIndex(joystick_index);
}

SDL_GameControllerType SDL_GameControllerTypeForIndex(int joystick_index)
{
    int32_t kind = 0;
    if (sex_sdl_pad_info(joystick_index, NULL, NULL, NULL, &kind, NULL, NULL, 0) != 0) {
        return SDL_CONTROLLER_TYPE_UNKNOWN;
    }
    return (SDL_GameControllerType)kind;
}

SDL_GameController *SDL_GameControllerOpen(int joystick_index)
{
    SDL_Joystick *j = SDL_JoystickOpen(joystick_index);
    SDL_GameController *gc;
    if (!j) {
        return NULL;
    }
    for (gc = g_controllers; gc; gc = gc->next) {
        if (gc->joystick && gc->joystick->instance_id == j->instance_id) {
            gc->ref_count++;
            return gc;
        }
    }
    gc = (SDL_GameController *)SDL_calloc(1, sizeof(*gc));
    if (!gc) {
        SDL_JoystickClose(j);
        SDL_OutOfMemory();
        return NULL;
    }
    gc->joystick = j;
    gc->ref_count = 1;
    gc->next = g_controllers;
    g_controllers = gc;
    (void)g_gc_magic;
    return gc;
}

void SDL_GameControllerClose(SDL_GameController *gc)
{
    SDL_GameController **prev;
    if (!gc) {
        return;
    }
    if (--gc->ref_count > 0) {
        SDL_JoystickClose(gc->joystick);
        return;
    }
    for (prev = &g_controllers; *prev; prev = &(*prev)->next) {
        if (*prev == gc) {
            *prev = gc->next;
            break;
        }
    }
    SDL_JoystickClose(gc->joystick);
    SDL_free(gc);
}

SDL_GameController *SDL_GameControllerFromInstanceID(SDL_JoystickID joyid)
{
    SDL_GameController *gc;
    for (gc = g_controllers; gc; gc = gc->next) {
        if (gc->joystick && gc->joystick->instance_id == joyid) {
            return gc;
        }
    }
    return NULL;
}

SDL_GameController *SDL_GameControllerFromPlayerIndex(int player_index)
{
    return SDL_GameControllerOpen(player_index);
}

const char *SDL_GameControllerName(SDL_GameController *gc)
{
    return gc ? SDL_JoystickName(gc->joystick) : NULL;
}
const char *SDL_GameControllerPath(SDL_GameController *gc)
{
    return gc ? SDL_JoystickPath(gc->joystick) : NULL;
}
SDL_GameControllerType SDL_GameControllerGetType(SDL_GameController *gc)
{
    return gc ? SDL_GameControllerTypeForIndex(SDL_GameControllerGetPlayerIndex(gc))
              : SDL_CONTROLLER_TYPE_UNKNOWN;
}
int SDL_GameControllerGetPlayerIndex(SDL_GameController *gc)
{
    return gc ? SDL_JoystickGetPlayerIndex(gc->joystick) : -1;
}
void SDL_GameControllerSetPlayerIndex(SDL_GameController *gc, int player_index)
{
    if (gc) SDL_JoystickSetPlayerIndex(gc->joystick, player_index);
}
Uint16 SDL_GameControllerGetVendor(SDL_GameController *gc)
{
    return gc ? SDL_JoystickGetVendor(gc->joystick) : 0;
}
Uint16 SDL_GameControllerGetProduct(SDL_GameController *gc)
{
    return gc ? SDL_JoystickGetProduct(gc->joystick) : 0;
}
Uint16 SDL_GameControllerGetProductVersion(SDL_GameController *gc)
{
    return gc ? SDL_JoystickGetProductVersion(gc->joystick) : 0;
}
Uint16 SDL_GameControllerGetFirmwareVersion(SDL_GameController *gc) { (void)gc; return 0; }
const char *SDL_GameControllerGetSerial(SDL_GameController *gc) { (void)gc; return NULL; }
Uint64 SDL_GameControllerGetSteamHandle(SDL_GameController *gc) { (void)gc; return 0; }
SDL_bool SDL_GameControllerGetAttached(SDL_GameController *gc)
{
    return gc ? SDL_JoystickGetAttached(gc->joystick) : SDL_FALSE;
}
SDL_Joystick *SDL_GameControllerGetJoystick(SDL_GameController *gc)
{
    return gc ? gc->joystick : NULL;
}
int SDL_GameControllerEventState(int state) { return SDL_JoystickEventState(state); }
void SDL_GameControllerUpdate(void) { SDL_JoystickUpdate(); }

SDL_bool SDL_GameControllerHasAxis(SDL_GameController *gc, SDL_GameControllerAxis axis)
{
    return (gc && axis >= 0 && axis < SDL_CONTROLLER_AXIS_MAX) ? SDL_TRUE : SDL_FALSE;
}
Sint16 SDL_GameControllerGetAxis(SDL_GameController *gc, SDL_GameControllerAxis axis)
{
    return gc ? SDL_JoystickGetAxis(gc->joystick, (int)axis) : 0;
}
SDL_bool SDL_GameControllerHasButton(SDL_GameController *gc, SDL_GameControllerButton button)
{
    return (gc && button >= 0 && button < SDL_CONTROLLER_BUTTON_MAX) ? SDL_TRUE : SDL_FALSE;
}
Uint8 SDL_GameControllerGetButton(SDL_GameController *gc, SDL_GameControllerButton button)
{
    return gc ? SDL_JoystickGetButton(gc->joystick, (int)button) : 0;
}
int SDL_GameControllerRumble(SDL_GameController *gc, Uint16 low, Uint16 high, Uint32 duration_ms)
{
    return gc ? SDL_JoystickRumble(gc->joystick, low, high, duration_ms) : -1;
}
int SDL_GameControllerRumbleTriggers(SDL_GameController *gc, Uint16 l, Uint16 r, Uint32 duration_ms)
{
    return gc ? SDL_JoystickRumbleTriggers(gc->joystick, l, r, duration_ms) : -1;
}
SDL_bool SDL_GameControllerHasLED(SDL_GameController *gc)
{
    return gc ? SDL_JoystickHasLED(gc->joystick) : SDL_FALSE;
}
SDL_bool SDL_GameControllerHasRumble(SDL_GameController *gc)
{
    return gc ? SDL_JoystickHasRumble(gc->joystick) : SDL_FALSE;
}
SDL_bool SDL_GameControllerHasRumbleTriggers(SDL_GameController *gc)
{
    return gc ? SDL_JoystickHasRumbleTriggers(gc->joystick) : SDL_FALSE;
}
int SDL_GameControllerSetLED(SDL_GameController *gc, Uint8 r, Uint8 g, Uint8 b)
{
    return gc ? SDL_JoystickSetLED(gc->joystick, r, g, b) : -1;
}
int SDL_GameControllerSendEffect(SDL_GameController *gc, const void *data, int size)
{
    return gc ? SDL_JoystickSendEffect(gc->joystick, data, size) : -1;
}

/* HIDAPI C surface */
int SDL_hid_init(void) { return 0; }
int SDL_hid_exit(void) { return 0; }
Uint32 SDL_hid_device_change_count(void) { return sex_sdl_pad_hid_changes(); }

SDL_hid_device_info *SDL_hid_enumerate(unsigned short vendor_id, unsigned short product_id)
{
    int count = sex_sdl_pad_count();
    SDL_hid_device_info *head = NULL, *tail = NULL;
    int i;
    for (i = 0; i < count; i++) {
        Uint16 v = 0, p = 0, ver = 0;
        char name[128];
        if (sex_sdl_pad_info(i, &v, &p, &ver, NULL, NULL, name, sizeof(name)) != 0) {
            continue;
        }
        if ((vendor_id && v != vendor_id) || (product_id && p != product_id)) {
            continue;
        }
        SDL_hid_device_info *node = (SDL_hid_device_info *)SDL_calloc(1, sizeof(*node));
        if (!node) break;
        node->path = SDL_strdup(SDL_JoystickPathForIndex(i));
        node->vendor_id = v;
        node->product_id = p;
        node->release_number = ver;
        node->usage_page = 0x01;
        node->usage = 0x05;
        node->interface_number = 0;
        if (!head) head = node; else tail->next = node;
        tail = node;
    }
    return head;
}

void SDL_hid_free_enumeration(SDL_hid_device_info *devs)
{
    while (devs) {
        SDL_hid_device_info *next = devs->next;
        SDL_free(devs->path);
        SDL_free(devs);
        devs = next;
    }
}

SDL_hid_device *SDL_hid_open(unsigned short vendor_id, unsigned short product_id, const wchar_t *serial_number)
{
    int count = sex_sdl_pad_count();
    int i;
    (void)serial_number;
    for (i = 0; i < count; i++) {
        Uint16 v = 0, p = 0;
        if (sex_sdl_pad_info(i, &v, &p, NULL, NULL, NULL, NULL, 0) == 0 &&
            (vendor_id == 0 || v == vendor_id) && (product_id == 0 || p == product_id)) {
            SDL_hid_device *dev = (SDL_hid_device *)SDL_calloc(1, sizeof(*dev));
            if (dev) dev->instance_id = sex_sdl_pad_instance_id(i);
            return dev;
        }
    }
    return NULL;
}

SDL_hid_device *SDL_hid_open_path(const char *path, int bExclusive)
{
    (void)bExclusive;
    if (!path) return NULL;
    return SDL_hid_open(0, 0, NULL);
}

int SDL_hid_write(SDL_hid_device *dev, const unsigned char *data, size_t length)
{
    if (!dev || !data || length == 0) {
        return -1;
    }
    return sex_sdl_hid_write(dev->instance_id, data, length);
}
int SDL_hid_read_timeout(SDL_hid_device *dev, unsigned char *data, size_t length, int milliseconds)
{
    if (!dev || !data || length == 0) {
        return -1;
    }
    return sex_sdl_hid_read(dev->instance_id, data, length, dev->nonblocking ? 0 : milliseconds);
}
int SDL_hid_read(SDL_hid_device *dev, unsigned char *data, size_t length)
{
    return SDL_hid_read_timeout(dev, data, length, 0);
}
int SDL_hid_set_nonblocking(SDL_hid_device *dev, int nonblock)
{
    if (!dev) return -1;
    dev->nonblocking = nonblock;
    return 0;
}
int SDL_hid_send_feature_report(SDL_hid_device *dev, const unsigned char *data, size_t length)
{
    if (!dev || !data || length == 0) {
        return -1;
    }
    return sex_sdl_hid_send_feature(dev->instance_id, data, length);
}
int SDL_hid_get_feature_report(SDL_hid_device *dev, unsigned char *data, size_t length)
{
    if (!dev || !data || length == 0) {
        return -1;
    }
    return sex_sdl_hid_get_feature(dev->instance_id, data, length);
}
void SDL_hid_close(SDL_hid_device *dev) { SDL_free(dev); }
int SDL_hid_get_manufacturer_string(SDL_hid_device *dev, wchar_t *string, size_t maxlen)
{
    (void)dev; if (string && maxlen > 0) string[0] = 0; return 0;
}
int SDL_hid_get_product_string(SDL_hid_device *dev, wchar_t *string, size_t maxlen)
{
    (void)dev; if (string && maxlen > 0) string[0] = 0; return 0;
}
int SDL_hid_get_serial_number_string(SDL_hid_device *dev, wchar_t *string, size_t maxlen)
{
    (void)dev; if (string && maxlen > 0) string[0] = 0; return 0;
}
int SDL_hid_get_indexed_string(SDL_hid_device *dev, int string_index, wchar_t *string, size_t maxlen)
{
    (void)dev; (void)string_index; if (string && maxlen > 0) string[0] = 0; return 0;
}
void SDL_hid_ble_scan(SDL_bool active) { (void)active; }
