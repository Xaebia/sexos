# A present asks Display only when Display can draw the frame

- **Seen (x17, v662):** Doom on the build with #1708 ran at 136 to 141 fps, the build before at
  253 to 261 in the same image. `vkQueuePresentKHR` took 3.4 ms instead of 0.5, and the CPU
  reached 100 C within 10 s.
- **Cause (from the code):** since #1708 every present sends Display a message, waits for the
  answer in a yield loop and makes Display repaint. That also happened where Display can never
  draw the frame itself: a window the program hands its frames to (Crossdress), and images
  without a GPU object.
- **Change:** such windows and images send nothing. For the others, Display hears of a frame
  only once it has taken the one before (as the copy path does), and after it declines, 60 of
  those frames are copied before it is asked again.
- **Left for the GPU desktop:** Crossdress windows never use the direct path, because they are
  bound targets. Nothing yet keeps the image Display reads from being drawn into again.
- **x17, v662 with this build:** Doom in a window at a median of 340 fps for 60 s (CPU 62 C at
  the start, 84 to 90 C in play) and about 337 fps for 110 s. The build installed before gave
  282 fps in the same image from 57 C. `vkQueuePresentKHR` takes 0.72 ms. No lane fault.
- **Open:** a window Display draws itself, in an image with `organza-service`.
