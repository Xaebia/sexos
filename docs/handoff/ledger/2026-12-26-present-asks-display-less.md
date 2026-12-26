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
- **Open:** Doom on the x17 with this build.
