# Present without waiting for Display, once it composes

Once Display answered COMPOSED for a swapchain, the Mesa WSI sends each later present without waiting for the answer (about 3 ms each before). The answers are read at the next present. Any answer other than COMPOSED (for example after Display turned images off), or 9 presents in a row with no answer, goes back to asking and waiting. A frame that was sent while Display had already declined is not copied, so that window shows its previous picture for one frame.

- ports/mesa/winsys/sexos_nvk_wsi.{c,h}: ops `display_send` and `display_answers`, swapchain fields `composed`, `awaiting`, `unanswered`; test `test_async_present` in test_wsi.c.
- ports/mesa/service/nvk_platform.rs: `sexos_nvk_display_send`, `sexos_nvk_display_answers`. `show_only` takes Display's answers out of the inbox before the window's loop runs, so the window doesn't drop them.

With the environment variable SEXOS_PRESENT_WAIT set, every present waits as before, so one image can measure both.

`make -C ports/mesa` passes. Not yet run on the x17.
