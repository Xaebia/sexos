/* SPDX-License-Identifier: GPL-3.0-only */
/* The Rust side of SDL's SexOS backends (crates/sex-sdl/src/lib.rs): the program's
 * window, Vulkan WSI, USB/BT game controllers, keys/pointer, and sound ring. */
#ifndef SEXOS_SHIM_H
#define SEXOS_SHIM_H
#include <stddef.h>
#include <stdint.h>

enum {
    SEX_SDL_NONE = 0,
    SEX_SDL_KEY = 1,     /* code (set-1), shift, control, text, detail = SEX_SDL_MOD_* */
    SEX_SDL_POINTER = 2, /* x, y, buttons, kind (1 move 2 down 3 up 4 wheel 5 leave), detail */
    SEX_SDL_CLOSE = 3,
    SEX_SDL_RESIZE = 4,  /* x = width, y = height */
    SEX_SDL_KEY_UP = 5,  /* key release matching Shell Event::KeyUp, detail = SEX_SDL_MOD_* */
    SEX_SDL_FULLSCREEN = 6, /* detail = 1 when Shell confirmed fullscreen, 0 otherwise */
};

enum {
    SEX_SDL_MOD_ALT = 1 << 0,
    SEX_SDL_MOD_KEYPAD = 1 << 1,
};

struct sex_sdl_event {
    int32_t kind;
    int32_t code;
    int32_t shift;
    int32_t control;
    int32_t text;        /* the character the key types, or 0 */
    int32_t x, y;
    int32_t buttons;
    int32_t pointer;
    int32_t detail;
};

enum {
    SEX_SDL_PAD_ADDED = 1,
    SEX_SDL_PAD_REMOVED = 2,
    SEX_SDL_PAD_AXIS = 3,
    SEX_SDL_PAD_BUTTON = 4,
    SEX_SDL_PAD_HAT = 5,
};

struct sex_sdl_pad_event {
    int32_t kind;
    int32_t instance_id;
    int32_t control;
    int32_t value;
};

/* The window: opened on the first call, then the same one. Returns its pixel area
 * (0x00RRGGBB, row-major at the width shown) and its length in pixels. */
uint32_t *sex_sdl_window_pixels(uint64_t *len);
void sex_sdl_window_size(int32_t *w, int32_t *h);
void sex_sdl_window_present(int32_t w, int32_t h);
void sex_sdl_window_title(const char *title);
uint64_t sex_sdl_window_surface_id(void);
void sex_sdl_window_drawable_size(int32_t *w, int32_t *h);
int32_t sex_sdl_window_set_fullscreen(int32_t on);
int32_t sex_sdl_window_fullscreen(void);
/* 1 and the event, or 0 when nothing is waiting. */
int32_t sex_sdl_poll(struct sex_sdl_event *out);

/* Vulkan WSI bridge (VK_SEXOS_surface) & 60fps swapchain telemetry. */
struct sex_sdl_vulkan_telemetry {
    uint64_t frames_presented;
    uint64_t on_budget_frames;
    uint64_t fifo_presents;
    uint64_t mailbox_presents;
    uint64_t mailbox_supersedes;
    uint64_t starved_acquires;
    uint64_t dropped_input_events;
    uint64_t last_frame_us;
    uint64_t avg_frame_us;
    uint64_t max_frame_us;
};

int32_t sex_sdl_vulkan_load(const char *path, void *proc_addr);
void sex_sdl_vulkan_unload(void);
void *sex_sdl_vulkan_get_proc_addr(void);
int32_t sex_sdl_vulkan_create_surface(void *instance, uint64_t surface_id, uint64_t *out_surface);
void sex_sdl_vulkan_set_present_mode(int32_t mode);
int32_t sex_sdl_vulkan_get_telemetry(struct sex_sdl_vulkan_telemetry *out);
void sex_sdl_vulkan_reset_telemetry(void);

/* USB/BT game controllers & HIDAPI mapping. */
int32_t sex_sdl_pad_count(void);
int32_t sex_sdl_pad_instance_id(int32_t index);
int32_t sex_sdl_pad_index_from_id(int32_t instance_id);
int32_t sex_sdl_pad_info(int32_t index, uint16_t *vendor, uint16_t *product, uint16_t *version,
                         int32_t *kind, uint8_t *guid_out, char *name_out, size_t name_cap);
int16_t sex_sdl_pad_axis(int32_t instance_id, int32_t axis);
uint8_t sex_sdl_pad_button(int32_t instance_id, int32_t button);
uint8_t sex_sdl_pad_hat(int32_t instance_id);
int32_t sex_sdl_pad_add_mapping(const char *mapping);
int32_t sex_sdl_pad_num_mappings(void);
int32_t sex_sdl_pad_mapping_for_guid(const uint8_t *guid_bytes, char *out, size_t cap);
void sex_sdl_pad_set_deadzone(int16_t stick, int16_t trigger, int32_t rescale);
int32_t sex_sdl_pad_rumble(int32_t instance_id, uint16_t low, uint16_t high);
int32_t sex_sdl_pad_rumble_triggers(int32_t instance_id, uint16_t left, uint16_t right);
int32_t sex_sdl_pad_set_led(int32_t instance_id, uint8_t r, uint8_t g, uint8_t b);
int32_t sex_sdl_pad_poll_event(struct sex_sdl_pad_event *out);
uint32_t sex_sdl_pad_hid_changes(void);
int32_t sex_sdl_pad_pump_hid(void);
int32_t sex_sdl_hid_read(int32_t instance_id, uint8_t *data, size_t len, int32_t timeout_ms);
int32_t sex_sdl_hid_write(int32_t instance_id, const uint8_t *data, size_t len);
int32_t sex_sdl_hid_send_feature(int32_t instance_id, const uint8_t *data, size_t len);
int32_t sex_sdl_hid_get_feature(int32_t instance_id, uint8_t *data, size_t len);

/* Sound: stereo i16 frames at `rate` into the program's sound ring. */
int32_t sex_sdl_audio_open(uint32_t rate);
uint64_t sex_sdl_audio_write(const int16_t *frames, uint64_t count);
uint64_t sex_sdl_audio_room(void);
uint64_t sex_sdl_audio_pending(void);
void sex_sdl_audio_close(void);

/* A line in the serial record. */
void sex_sdl_record(const char *line);
#endif
