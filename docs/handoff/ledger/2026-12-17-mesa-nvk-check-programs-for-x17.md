## 2026-12-17 Mesa NVK check programs ready for x17 test images

- The Mesa NVK CI run on the fork now publishes stripped `nvk_sexos_*_check`
  programs with a `SHA256SUMS` file on branch `vendor/mesa-25.0.3-gen`
  (folder `bin/`) of `xirtus/sexos-surculus`, so an x17 test image can carry
  them in `iso_root/programs/` without building Mesa in the image build.
- The device facts reader test gains a vector with the BIND engine (0x3f),
  which the GPU service offers from 2026-12-17.
- Not yet run on hardware: the check programs have only been linked, never
  started on the x17.
