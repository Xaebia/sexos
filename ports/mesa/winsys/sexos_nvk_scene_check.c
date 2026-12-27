// SPDX-License-Identifier: MIT
/*
 * A heavier 3D check for Mesa NVK on SexOS than the single triangle of
 * sexos_nvk_draw_check.c, through the public Vulkan API only.
 *
 * Every frame draws 3,073 textured cubes with one instanced draw into a
 * 1920x1080 B8G8R8A8_UNORM target with a D32_SFLOAT depth buffer (both asked
 * for from device-local memory). The cube texture is 256x256 and reaches the
 * GPU through a staging buffer. Instance 0 is a plate close to the camera,
 * drawn first; the 64x48 grid of turning cubes lies behind it and is drawn
 * after it, so the depth test alone keeps the plate visible.
 *
 * After the last frame the picture is read back and three things are checked:
 *   corner  pixel (0,0) is the clear colour (nothing reaches the corner),
 *   centre  pixel shows the plate's texture, not a cube behind it (depth test,
 *           texture upload and sampling),
 *   cover   some pixels outside the plate show cubes (the grid was drawn).
 *
 * Output: "[nvk.scene] early_ms .. steady_fps=" (steady: the frames after the first
 * 200), "[nvk.scene] frames= ms= fps= draws= tris= pixel_ok=" then
 * "[nvk.scene] complete". Exit: 0 pass, 10 no GPU offered, other values name
 * the failing step.
 *
 * The shaders below are GLSL 450 compiled with
 * `glslangValidator -V --target-env vulkan1.0 -Os`; their source is in
 * sexos_nvk_scene_check.vert / .frag next to this file.
 *
 * With -DSEXOS_NVK_SCENE_HOST the same program builds against any Vulkan
 * loader (used to check the expected pixels on lavapipe).
 */
#include <inttypes.h>
#include <stdio.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#ifdef SEXOS_NVK_SCENE_HOST
#include <time.h>
static uint64_t now_ms(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000u + (uint64_t)t.tv_nsec / 1000000u;
}
#else
#include "sexos_nvk_pdx.h"
#include "sexos_nvk_platform.h"

const struct sexos_nvk_service *sexos_nvk_service_get(void)
{
    return sexos_nvk_pdx_service();
}

static uint64_t now_ms(void)
{
    return sexos_nvk_platform_now_ms();
}
#endif

static const uint32_t scene_vert_spv[] = {
    0x07230203u, 0x00010000u, 0x0008000bu, 0x000000e5u, 0x00000000u, 0x00020011u,
    0x00000001u, 0x0006000bu, 0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu,
    0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x000b000fu, 0x00000000u,
    0x00000004u, 0x6e69616du, 0x00000000u, 0x00000008u, 0x00000014u, 0x000000b3u,
    0x000000ccu, 0x000000ceu, 0x000000d1u, 0x00030003u, 0x00000002u, 0x000001c2u,
    0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00070005u, 0x00000008u,
    0x495f6c67u, 0x6174736eu, 0x4965636eu, 0x7865646eu, 0x00000000u, 0x00040005u,
    0x00000014u, 0x705f6e69u, 0x0000736fu, 0x00040005u, 0x0000002bu, 0x68737550u,
    0x00000000u, 0x00050006u, 0x0000002bu, 0x00000000u, 0x6c676e61u, 0x00000065u,
    0x00050006u, 0x0000002bu, 0x00000001u, 0x65707361u, 0x00007463u, 0x00050006u,
    0x0000002bu, 0x00000002u, 0x736c6f63u, 0x00000000u, 0x00050006u, 0x0000002bu,
    0x00000003u, 0x73776f72u, 0x00000000u, 0x00030005u, 0x0000002du, 0x00006370u,
    0x00060005u, 0x000000b1u, 0x505f6c67u, 0x65567265u, 0x78657472u, 0x00000000u,
    0x00060006u, 0x000000b1u, 0x00000000u, 0x505f6c67u, 0x7469736fu, 0x006e6f69u,
    0x00070006u, 0x000000b1u, 0x00000001u, 0x505f6c67u, 0x746e696fu, 0x657a6953u,
    0x00000000u, 0x00070006u, 0x000000b1u, 0x00000002u, 0x435f6c67u, 0x4470696cu,
    0x61747369u, 0x0065636eu, 0x00070006u, 0x000000b1u, 0x00000003u, 0x435f6c67u,
    0x446c6c75u, 0x61747369u, 0x0065636eu, 0x00030005u, 0x000000b3u, 0x00000000u,
    0x00040005u, 0x000000ccu, 0x5f74756fu, 0x00007675u, 0x00040005u, 0x000000ceu,
    0x755f6e69u, 0x00000076u, 0x00050005u, 0x000000d1u, 0x5f74756fu, 0x746e6974u,
    0x00000000u, 0x00040047u, 0x00000008u, 0x0000000bu, 0x0000002bu, 0x00040047u,
    0x00000014u, 0x0000001eu, 0x00000000u, 0x00030047u, 0x0000002bu, 0x00000002u,
    0x00050048u, 0x0000002bu, 0x00000000u, 0x00000023u, 0x00000000u, 0x00050048u,
    0x0000002bu, 0x00000001u, 0x00000023u, 0x00000004u, 0x00050048u, 0x0000002bu,
    0x00000002u, 0x00000023u, 0x00000008u, 0x00050048u, 0x0000002bu, 0x00000003u,
    0x00000023u, 0x0000000cu, 0x00030047u, 0x000000b1u, 0x00000002u, 0x00050048u,
    0x000000b1u, 0x00000000u, 0x0000000bu, 0x00000000u, 0x00050048u, 0x000000b1u,
    0x00000001u, 0x0000000bu, 0x00000001u, 0x00050048u, 0x000000b1u, 0x00000002u,
    0x0000000bu, 0x00000003u, 0x00050048u, 0x000000b1u, 0x00000003u, 0x0000000bu,
    0x00000004u, 0x00040047u, 0x000000ccu, 0x0000001eu, 0x00000000u, 0x00040047u,
    0x000000ceu, 0x0000001eu, 0x00000001u, 0x00040047u, 0x000000d1u, 0x0000001eu,
    0x00000001u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u,
    0x00040015u, 0x00000006u, 0x00000020u, 0x00000001u, 0x00040020u, 0x00000007u,
    0x00000001u, 0x00000006u, 0x0004003bu, 0x00000007u, 0x00000008u, 0x00000001u,
    0x0004002bu, 0x00000006u, 0x0000000au, 0x00000000u, 0x00020014u, 0x0000000bu,
    0x00030016u, 0x0000000fu, 0x00000020u, 0x00040017u, 0x00000010u, 0x0000000fu,
    0x00000003u, 0x00040020u, 0x00000013u, 0x00000001u, 0x00000010u, 0x0004003bu,
    0x00000013u, 0x00000014u, 0x00000001u, 0x0004002bu, 0x0000000fu, 0x00000016u,
    0x3f333333u, 0x0004002bu, 0x0000000fu, 0x00000017u, 0x3dcccccdu, 0x0006002cu,
    0x00000010u, 0x00000018u, 0x00000016u, 0x00000016u, 0x00000017u, 0x0004002bu,
    0x0000000fu, 0x0000001au, 0x00000000u, 0x0004002bu, 0x0000000fu, 0x0000001bu,
    0x40000000u, 0x0006002cu, 0x00000010u, 0x0000001cu, 0x0000001au, 0x0000001au,
    0x0000001bu, 0x0004002bu, 0x0000000fu, 0x0000001fu, 0x3f800000u, 0x0006002cu,
    0x00000010u, 0x00000020u, 0x0000001fu, 0x0000001fu, 0x0000001fu, 0x00040015u,
    0x00000022u, 0x00000020u, 0x00000000u, 0x0004002bu, 0x00000006u, 0x00000026u,
    0x00000001u, 0x0006001eu, 0x0000002bu, 0x0000000fu, 0x0000000fu, 0x00000022u,
    0x00000022u, 0x00040020u, 0x0000002cu, 0x00000009u, 0x0000002bu, 0x0004003bu,
    0x0000002cu, 0x0000002du, 0x00000009u, 0x0004002bu, 0x00000006u, 0x0000002eu,
    0x00000002u, 0x00040020u, 0x0000002fu, 0x00000009u, 0x00000022u, 0x00040020u,
    0x0000003au, 0x00000009u, 0x0000000fu, 0x0004002bu, 0x0000000fu, 0x0000003fu,
    0x3ebd70a4u, 0x0004002bu, 0x00000022u, 0x0000005eu, 0x00000001u, 0x0004002bu,
    0x0000000fu, 0x00000084u, 0x3f000000u, 0x0004002bu, 0x0000000fu, 0x0000008cu,
    0x40666666u, 0x0004002bu, 0x00000006u, 0x00000094u, 0x00000003u, 0x0004002bu,
    0x0000000fu, 0x0000009cu, 0x40c00000u, 0x0004002bu, 0x0000000fu, 0x000000a1u,
    0x3eb33333u, 0x0006002cu, 0x00000010u, 0x000000a2u, 0x000000a1u, 0x000000a1u,
    0x000000a1u, 0x0004002bu, 0x0000000fu, 0x000000a3u, 0x3f266666u, 0x0004002bu,
    0x0000000fu, 0x000000a4u, 0x3e051eb8u, 0x0004002bu, 0x0000000fu, 0x000000a5u,
    0x3e947ae1u, 0x0004002bu, 0x0000000fu, 0x000000a6u, 0x3ef0a3d7u, 0x0006002cu,
    0x00000010u, 0x000000a7u, 0x000000a4u, 0x000000a5u, 0x000000a6u, 0x00040017u,
    0x000000afu, 0x0000000fu, 0x00000004u, 0x0004001cu, 0x000000b0u, 0x0000000fu,
    0x0000005eu, 0x0006001eu, 0x000000b1u, 0x000000afu, 0x0000000fu, 0x000000b0u,
    0x000000b0u, 0x00040020u, 0x000000b2u, 0x00000003u, 0x000000b1u, 0x0004003bu,
    0x000000b2u, 0x000000b3u, 0x00000003u, 0x0004002bu, 0x0000000fu, 0x000000b6u,
    0x3fc00000u, 0x00040020u, 0x000000c8u, 0x00000003u, 0x000000afu, 0x00040017u,
    0x000000cau, 0x0000000fu, 0x00000002u, 0x00040020u, 0x000000cbu, 0x00000003u,
    0x000000cau, 0x0004003bu, 0x000000cbu, 0x000000ccu, 0x00000003u, 0x00040020u,
    0x000000cdu, 0x00000001u, 0x000000cau, 0x0004003bu, 0x000000cdu, 0x000000ceu,
    0x00000001u, 0x00040020u, 0x000000d0u, 0x00000003u, 0x00000010u, 0x0004003bu,
    0x000000d0u, 0x000000d1u, 0x00000003u, 0x0004002bu, 0x0000000fu, 0x000000e2u,
    0x3f834835u, 0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u,
    0x000200f8u, 0x00000005u, 0x0004003du, 0x00000006u, 0x00000009u, 0x00000008u,
    0x000500aau, 0x0000000bu, 0x0000000cu, 0x00000009u, 0x0000000au, 0x000300f7u,
    0x0000000eu, 0x00000000u, 0x000400fau, 0x0000000cu, 0x0000000du, 0x00000021u,
    0x000200f8u, 0x0000000du, 0x0004003du, 0x00000010u, 0x00000015u, 0x00000014u,
    0x00050085u, 0x00000010u, 0x00000019u, 0x00000015u, 0x00000018u, 0x00050081u,
    0x00000010u, 0x0000001du, 0x00000019u, 0x0000001cu, 0x000200f9u, 0x0000000eu,
    0x000200f8u, 0x00000021u, 0x00050082u, 0x00000006u, 0x00000027u, 0x00000009u,
    0x00000026u, 0x0004007cu, 0x00000022u, 0x00000028u, 0x00000027u, 0x00050041u,
    0x0000002fu, 0x00000030u, 0x0000002du, 0x0000002eu, 0x0004003du, 0x00000022u,
    0x00000031u, 0x00000030u, 0x00050089u, 0x00000022u, 0x00000032u, 0x00000028u,
    0x00000031u, 0x00050086u, 0x00000022u, 0x00000037u, 0x00000028u, 0x00000031u,
    0x00050041u, 0x0000003au, 0x0000003bu, 0x0000002du, 0x0000000au, 0x0004003du,
    0x0000000fu, 0x0000003cu, 0x0000003bu, 0x00040070u, 0x0000000fu, 0x0000003eu,
    0x00000028u, 0x00050085u, 0x0000000fu, 0x00000040u, 0x0000003eu, 0x0000003fu,
    0x00050081u, 0x0000000fu, 0x00000041u, 0x0000003cu, 0x00000040u, 0x0006000cu,
    0x0000000fu, 0x00000044u, 0x00000001u, 0x0000000eu, 0x00000041u, 0x0006000cu,
    0x0000000fu, 0x00000047u, 0x00000001u, 0x0000000du, 0x00000041u, 0x00050085u,
    0x0000000fu, 0x0000004au, 0x00000041u, 0x00000016u, 0x0006000cu, 0x0000000fu,
    0x0000004bu, 0x00000001u, 0x0000000eu, 0x0000004au, 0x0006000cu, 0x0000000fu,
    0x0000004fu, 0x00000001u, 0x0000000du, 0x0000004au, 0x0004003du, 0x00000010u,
    0x00000051u, 0x00000014u, 0x0005008eu, 0x00000010u, 0x00000052u, 0x00000051u,
    0x00000017u, 0x00050051u, 0x0000000fu, 0x00000055u, 0x00000052u, 0x00000000u,
    0x00050085u, 0x0000000fu, 0x00000057u, 0x00000055u, 0x00000044u, 0x00050051u,
    0x0000000fu, 0x0000005au, 0x00000052u, 0x00000002u, 0x00050085u, 0x0000000fu,
    0x0000005cu, 0x0000005au, 0x00000047u, 0x00050081u, 0x0000000fu, 0x0000005du,
    0x00000057u, 0x0000005cu, 0x00050051u, 0x0000000fu, 0x00000060u, 0x00000052u,
    0x00000001u, 0x0004007fu, 0x0000000fu, 0x00000063u, 0x00000055u, 0x00050085u,
    0x0000000fu, 0x00000065u, 0x00000063u, 0x00000047u, 0x00050085u, 0x0000000fu,
    0x00000069u, 0x0000005au, 0x00000044u, 0x00050081u, 0x0000000fu, 0x0000006au,
    0x00000065u, 0x00000069u, 0x00050085u, 0x0000000fu, 0x00000071u, 0x00000060u,
    0x0000004bu, 0x00050085u, 0x0000000fu, 0x00000075u, 0x0000006au, 0x0000004fu,
    0x00050083u, 0x0000000fu, 0x00000076u, 0x00000071u, 0x00000075u, 0x00050085u,
    0x0000000fu, 0x0000007au, 0x00000060u, 0x0000004fu, 0x00050085u, 0x0000000fu,
    0x0000007eu, 0x0000006au, 0x0000004bu, 0x00050081u, 0x0000000fu, 0x0000007fu,
    0x0000007au, 0x0000007eu, 0x00060050u, 0x00000010u, 0x00000080u, 0x0000005du,
    0x00000076u, 0x0000007fu, 0x00040070u, 0x0000000fu, 0x00000083u, 0x00000032u,
    0x00050081u, 0x0000000fu, 0x00000085u, 0x00000083u, 0x00000084u, 0x00040070u,
    0x0000000fu, 0x00000088u, 0x00000031u, 0x00050088u, 0x0000000fu, 0x00000089u,
    0x00000085u, 0x00000088u, 0x00050085u, 0x0000000fu, 0x0000008au, 0x00000089u,
    0x0000001bu, 0x00050083u, 0x0000000fu, 0x0000008bu, 0x0000008au, 0x0000001fu,
    0x00050085u, 0x0000000fu, 0x0000008du, 0x0000008bu, 0x0000008cu, 0x00050041u,
    0x0000003au, 0x0000008eu, 0x0000002du, 0x00000026u, 0x0004003du, 0x0000000fu,
    0x0000008fu, 0x0000008eu, 0x00050085u, 0x0000000fu, 0x00000090u, 0x0000008du,
    0x0000008fu, 0x00040070u, 0x0000000fu, 0x00000092u, 0x00000037u, 0x00050081u,
    0x0000000fu, 0x00000093u, 0x00000092u, 0x00000084u, 0x00050041u, 0x0000002fu,
    0x00000095u, 0x0000002du, 0x00000094u, 0x0004003du, 0x00000022u, 0x00000096u,
    0x00000095u, 0x00040070u, 0x0000000fu, 0x00000097u, 0x00000096u, 0x00050088u,
    0x0000000fu, 0x00000098u, 0x00000093u, 0x00000097u, 0x00050085u, 0x0000000fu,
    0x00000099u, 0x00000098u, 0x0000001bu, 0x00050083u, 0x0000000fu, 0x0000009au,
    0x00000099u, 0x0000001fu, 0x00050085u, 0x0000000fu, 0x0000009bu, 0x0000009au,
    0x0000008cu, 0x00060050u, 0x00000010u, 0x0000009du, 0x00000090u, 0x0000009bu,
    0x0000009cu, 0x00050081u, 0x00000010u, 0x000000a0u, 0x00000080u, 0x0000009du,
    0x00050080u, 0x00000022u, 0x000000a9u, 0x00000028u, 0x0000005eu, 0x00040070u,
    0x0000000fu, 0x000000aau, 0x000000a9u, 0x0005008eu, 0x00000010u, 0x000000abu,
    0x000000a7u, 0x000000aau, 0x0006000cu, 0x00000010u, 0x000000acu, 0x00000001u,
    0x0000000au, 0x000000abu, 0x0005008eu, 0x00000010u, 0x000000adu, 0x000000acu,
    0x000000a3u, 0x00050081u, 0x00000010u, 0x000000aeu, 0x000000a2u, 0x000000adu,
    0x000200f9u, 0x0000000eu, 0x000200f8u, 0x0000000eu, 0x000700f5u, 0x00000010u,
    0x000000e4u, 0x00000020u, 0x0000000du, 0x000000aeu, 0x00000021u, 0x000700f5u,
    0x00000010u, 0x000000e3u, 0x0000001du, 0x0000000du, 0x000000a0u, 0x00000021u,
    0x00050051u, 0x0000000fu, 0x000000b5u, 0x000000e3u, 0x00000000u, 0x00050085u,
    0x0000000fu, 0x000000b7u, 0x000000b5u, 0x000000b6u, 0x00050041u, 0x0000003au,
    0x000000b8u, 0x0000002du, 0x00000026u, 0x0004003du, 0x0000000fu, 0x000000b9u,
    0x000000b8u, 0x00050088u, 0x0000000fu, 0x000000bau, 0x000000b7u, 0x000000b9u,
    0x00050051u, 0x0000000fu, 0x000000bcu, 0x000000e3u, 0x00000001u, 0x00050085u,
    0x0000000fu, 0x000000bdu, 0x000000bcu, 0x000000b6u, 0x00050051u, 0x0000000fu,
    0x000000bfu, 0x000000e3u, 0x00000002u, 0x00050083u, 0x0000000fu, 0x000000c0u,
    0x000000bfu, 0x00000084u, 0x00050085u, 0x0000000fu, 0x000000c4u, 0x000000c0u,
    0x000000e2u, 0x00070050u, 0x000000afu, 0x000000c7u, 0x000000bau, 0x000000bdu,
    0x000000c4u, 0x000000bfu, 0x00050041u, 0x000000c8u, 0x000000c9u, 0x000000b3u,
    0x0000000au, 0x0003003eu, 0x000000c9u, 0x000000c7u, 0x0004003du, 0x000000cau,
    0x000000cfu, 0x000000ceu, 0x0003003eu, 0x000000ccu, 0x000000cfu, 0x0003003eu,
    0x000000d1u, 0x000000e4u, 0x000100fdu, 0x00010038u,
};

static const uint32_t scene_frag_spv[] = {
    0x07230203u, 0x00010000u, 0x0008000bu, 0x0000001eu, 0x00000000u, 0x00020011u,
    0x00000001u, 0x0006000bu, 0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu,
    0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x0008000fu, 0x00000004u,
    0x00000004u, 0x6e69616du, 0x00000000u, 0x00000009u, 0x00000011u, 0x00000016u,
    0x00030010u, 0x00000004u, 0x00000007u, 0x00030003u, 0x00000002u, 0x000001c2u,
    0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00050005u, 0x00000009u,
    0x5f74756fu, 0x6f6c6f63u, 0x00000072u, 0x00030005u, 0x0000000du, 0x00786574u,
    0x00040005u, 0x00000011u, 0x755f6e69u, 0x00000076u, 0x00040005u, 0x00000016u,
    0x745f6e69u, 0x00746e69u, 0x00040047u, 0x00000009u, 0x0000001eu, 0x00000000u,
    0x00040047u, 0x0000000du, 0x00000021u, 0x00000000u, 0x00040047u, 0x0000000du,
    0x00000022u, 0x00000000u, 0x00040047u, 0x00000011u, 0x0000001eu, 0x00000000u,
    0x00040047u, 0x00000016u, 0x0000001eu, 0x00000001u, 0x00020013u, 0x00000002u,
    0x00030021u, 0x00000003u, 0x00000002u, 0x00030016u, 0x00000006u, 0x00000020u,
    0x00040017u, 0x00000007u, 0x00000006u, 0x00000004u, 0x00040020u, 0x00000008u,
    0x00000003u, 0x00000007u, 0x0004003bu, 0x00000008u, 0x00000009u, 0x00000003u,
    0x00090019u, 0x0000000au, 0x00000006u, 0x00000001u, 0x00000000u, 0x00000000u,
    0x00000000u, 0x00000001u, 0x00000000u, 0x0003001bu, 0x0000000bu, 0x0000000au,
    0x00040020u, 0x0000000cu, 0x00000000u, 0x0000000bu, 0x0004003bu, 0x0000000cu,
    0x0000000du, 0x00000000u, 0x00040017u, 0x0000000fu, 0x00000006u, 0x00000002u,
    0x00040020u, 0x00000010u, 0x00000001u, 0x0000000fu, 0x0004003bu, 0x00000010u,
    0x00000011u, 0x00000001u, 0x00040017u, 0x00000014u, 0x00000006u, 0x00000003u,
    0x00040020u, 0x00000015u, 0x00000001u, 0x00000014u, 0x0004003bu, 0x00000015u,
    0x00000016u, 0x00000001u, 0x0004002bu, 0x00000006u, 0x00000018u, 0x3f800000u,
    0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u,
    0x00000005u, 0x0004003du, 0x0000000bu, 0x0000000eu, 0x0000000du, 0x0004003du,
    0x0000000fu, 0x00000012u, 0x00000011u, 0x00050057u, 0x00000007u, 0x00000013u,
    0x0000000eu, 0x00000012u, 0x0004003du, 0x00000014u, 0x00000017u, 0x00000016u,
    0x00050051u, 0x00000006u, 0x00000019u, 0x00000017u, 0x00000000u, 0x00050051u,
    0x00000006u, 0x0000001au, 0x00000017u, 0x00000001u, 0x00050051u, 0x00000006u,
    0x0000001bu, 0x00000017u, 0x00000002u, 0x00070050u, 0x00000007u, 0x0000001cu,
    0x00000019u, 0x0000001au, 0x0000001bu, 0x00000018u, 0x00050085u, 0x00000007u,
    0x0000001du, 0x00000013u, 0x0000001cu, 0x0003003eu, 0x00000009u, 0x0000001du,
    0x000100fdu, 0x00010038u,
};

#define SCENE_W 1920u
#define SCENE_H 1080u
#define SCENE_COLS 64u
#define SCENE_ROWS 48u
#define SCENE_INSTANCES (1u + SCENE_COLS * SCENE_ROWS)
#define SCENE_FRAMES 600u
#define SCENE_PART_FRAMES 200u
#define SCENE_TEX 256u
#define SCENE_CLEAR UINT32_C(0xff112233)
/* The middle of the texture, as the B8G8R8A8 target stores it. */
#define SCENE_PLATE UINT32_C(0xff80c040)

struct push {
    float angle;
    float aspect;
    uint32_t cols;
    uint32_t rows;
};

struct vertex {
    float pos[3];
    float uv[2];
};

#define STOP(code, step, result)                                          \
    do {                                                                  \
        printf("[nvk.scene] stopped step=%s result=%d\n", step, (int)(result)); \
        return code;                                                      \
    } while (0)

static uint32_t find_memory_type(const VkPhysicalDeviceMemoryProperties *mem,
                                 uint32_t type_bits, VkMemoryPropertyFlags want,
                                 VkMemoryPropertyFlags avoid)
{
    for (uint32_t i = 0; i < mem->memoryTypeCount; i++) {
        VkMemoryPropertyFlags have = mem->memoryTypes[i].propertyFlags;
        if ((type_bits & (1u << i)) && (have & want) == want && !(have & avoid))
            return i;
    }
    return UINT32_MAX;
}

/* Device-local memory the CPU cannot map if the driver has such a type
 * (video memory on the RTX 3070), else any device-local type. */
static uint32_t local_memory_type(const VkPhysicalDeviceMemoryProperties *mem, uint32_t type_bits)
{
    uint32_t t = find_memory_type(mem, type_bits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    if (t == UINT32_MAX)
        t = find_memory_type(mem, type_bits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
    if (t == UINT32_MAX)
        t = find_memory_type(mem, type_bits, 0, 0);
    return t;
}

static int channel_close(uint32_t a, uint32_t b)
{
    for (int shift = 0; shift < 32; shift += 8) {
        int d = (int)((a >> shift) & 0xffu) - (int)((b >> shift) & 0xffu);
        if (d < -1 || d > 1)
            return 0;
    }
    return 1;
}

/* A cube of side 1 around the origin: 6 faces, 2 triangles each, every face
 * with the whole texture on it. */
static void cube(struct vertex out[36])
{
    static const float corner[4][2] = { {-0.5f, -0.5f}, {0.5f, -0.5f}, {0.5f, 0.5f}, {-0.5f, 0.5f} };
    static const int order[6] = { 0, 1, 2, 0, 2, 3 };
    for (int face = 0; face < 6; face++) {
        int axis = face / 2;
        float side = (face & 1) ? 0.5f : -0.5f;
        for (int k = 0; k < 6; k++) {
            const float *c = corner[order[k]];
            struct vertex *v = &out[face * 6 + k];
            v->pos[axis] = side;
            v->pos[(axis + 1) % 3] = c[0];
            v->pos[(axis + 2) % 3] = c[1];
            v->uv[0] = c[0] + 0.5f;
            v->uv[1] = c[1] + 0.5f;
        }
    }
}

/* A checker of 32-pixel squares, with one plain block in the middle that the
 * centre of every cube face samples. Bytes are R, G, B, A. */
static void texture(uint8_t *px)
{
    for (uint32_t y = 0; y < SCENE_TEX; y++) {
        for (uint32_t x = 0; x < SCENE_TEX; x++) {
            uint8_t *p = px + 4u * (y * SCENE_TEX + x);
            int middle = x >= 96u && x < 160u && y >= 96u && y < 160u;
            int light = ((x / 32u) ^ (y / 32u)) & 1u;
            p[0] = middle ? 0x80 : light ? 0xff : 0x60;
            p[1] = middle ? 0xc0 : light ? 0xff : 0x60;
            p[2] = middle ? 0x40 : light ? 0xff : 0x70;
            p[3] = 0xff;
        }
    }
}

struct image {
    VkImage image;
    VkDeviceMemory memory;
    VkImageView view;
};

static VkResult make_image(VkDevice device, const VkPhysicalDeviceMemoryProperties *mem_props,
                           VkFormat format, uint32_t w, uint32_t h, VkImageUsageFlags usage,
                           VkImageAspectFlags aspect, struct image *out)
{
    VkImageCreateInfo info = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = format,
        .extent = { w, h, 1 },
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    VkResult r = vkCreateImage(device, &info, NULL, &out->image);
    if (r != VK_SUCCESS)
        return r;
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(device, out->image, &req);
    VkMemoryAllocateInfo alloc = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = local_memory_type(mem_props, req.memoryTypeBits),
    };
    r = vkAllocateMemory(device, &alloc, NULL, &out->memory);
    if (r != VK_SUCCESS)
        return r;
    r = vkBindImageMemory(device, out->image, out->memory, 0);
    if (r != VK_SUCCESS)
        return r;
    VkImageViewCreateInfo view = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = out->image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = format,
        .subresourceRange = { aspect, 0, 1, 0, 1 },
    };
    return vkCreateImageView(device, &view, NULL, &out->view);
}

struct buffer {
    VkBuffer buffer;
    VkDeviceMemory memory;
    void *map;
};

/* A buffer the CPU can write and read, or one in video memory only (`map` stays NULL). */
static VkResult make_buffer(VkDevice device, const VkPhysicalDeviceMemoryProperties *mem_props,
                            VkDeviceSize size, VkBufferUsageFlags usage, int local, struct buffer *out)
{
    VkBufferCreateInfo info = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkResult r = vkCreateBuffer(device, &info, NULL, &out->buffer);
    if (r != VK_SUCCESS)
        return r;
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(device, out->buffer, &req);
    VkMemoryAllocateInfo alloc = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = local ? local_memory_type(mem_props, req.memoryTypeBits)
                                 : find_memory_type(mem_props, req.memoryTypeBits,
                                                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0),
    };
    r = vkAllocateMemory(device, &alloc, NULL, &out->memory);
    if (r != VK_SUCCESS)
        return r;
    r = vkBindBufferMemory(device, out->buffer, out->memory, 0);
    if (r != VK_SUCCESS || local)
        return r;
    return vkMapMemory(device, out->memory, 0, VK_WHOLE_SIZE, 0, &out->map);
}

static void barrier(VkCommandBuffer cmd, VkImage image, VkImageLayout from, VkImageLayout to,
                    VkAccessFlags src_access, VkAccessFlags dst_access,
                    VkPipelineStageFlags src_stage, VkPipelineStageFlags dst_stage)
{
    VkImageMemoryBarrier b = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = src_access,
        .dstAccessMask = dst_access,
        .oldLayout = from,
        .newLayout = to,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = image,
        .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
    };
    vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 0, NULL, 0, NULL, 1, &b);
}

static VkResult run(VkDevice device, VkQueue queue, VkCommandBuffer cmd, VkFence fence)
{
    VkSubmitInfo submit = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &cmd,
    };
    VkResult r = vkResetFences(device, 1, &fence);
    if (r != VK_SUCCESS)
        return r;
    r = vkQueueSubmit(queue, 1, &submit, fence);
    if (r != VK_SUCCESS)
        return r;
    return vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX);
}

int main(void)
{
    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "nvk-scene-check",
        .apiVersion = VK_API_VERSION_1_3,
    };
    VkInstanceCreateInfo iinfo = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    VkInstance instance = VK_NULL_HANDLE;
    VkResult r = vkCreateInstance(&iinfo, NULL, &instance);
    if (r != VK_SUCCESS)
        STOP(1, "instance", r);

    VkPhysicalDevice gpu = VK_NULL_HANDLE;
    uint32_t count = 1;
    r = vkEnumeratePhysicalDevices(instance, &count, &gpu);
    if (r != VK_SUCCESS && r != VK_INCOMPLETE)
        STOP(2, "enumerate", r);
    if (count == 0) {
        printf("[nvk.scene] no GPU offered to this program\n");
        vkDestroyInstance(instance, NULL);
        return 10;
    }

    VkPhysicalDeviceMemoryProperties mem_props;
    vkGetPhysicalDeviceMemoryProperties(gpu, &mem_props);

    float priority = 1.0f;
    VkDeviceQueueCreateInfo qinfo = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = 0,
        .queueCount = 1,
        .pQueuePriorities = &priority,
    };
    VkDeviceCreateInfo dinfo = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qinfo,
    };
    VkDevice device = VK_NULL_HANDLE;
    r = vkCreateDevice(gpu, &dinfo, NULL, &device);
    if (r != VK_SUCCESS)
        STOP(3, "device", r);
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(device, 0, 0, &queue);

    /* Targets, texture and buffers. */
    struct image color = {0}, depth = {0}, tex = {0};
    r = make_image(device, &mem_props, VK_FORMAT_B8G8R8A8_UNORM, SCENE_W, SCENE_H,
                   VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                   VK_IMAGE_ASPECT_COLOR_BIT, &color);
    if (r != VK_SUCCESS)
        STOP(4, "color_image", r);
    r = make_image(device, &mem_props, VK_FORMAT_D32_SFLOAT, SCENE_W, SCENE_H,
                   VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_ASPECT_DEPTH_BIT, &depth);
    if (r != VK_SUCCESS)
        STOP(5, "depth_image", r);
    r = make_image(device, &mem_props, VK_FORMAT_R8G8B8A8_UNORM, SCENE_TEX, SCENE_TEX,
                   VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                   VK_IMAGE_ASPECT_COLOR_BIT, &tex);
    if (r != VK_SUCCESS)
        STOP(6, "texture_image", r);

    struct buffer vertices = {0}, local_vertices = {0}, upload = {0}, readback = {0};
    r = make_buffer(device, &mem_props, 36u * sizeof(struct vertex),
                    VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 0, &vertices);
    if (r == VK_SUCCESS)
        r = make_buffer(device, &mem_props, 36u * sizeof(struct vertex),
                        VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, 1,
                        &local_vertices);
    if (r != VK_SUCCESS)
        STOP(7, "vertex_buffer", r);
    cube(vertices.map);
    r = make_buffer(device, &mem_props, (VkDeviceSize)SCENE_TEX * SCENE_TEX * 4u,
                    VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 0, &upload);
    if (r != VK_SUCCESS)
        STOP(8, "upload_buffer", r);
    texture(upload.map);
    r = make_buffer(device, &mem_props, (VkDeviceSize)SCENE_W * SCENE_H * 4u,
                    VK_BUFFER_USAGE_TRANSFER_DST_BIT, 0, &readback);
    if (r != VK_SUCCESS)
        STOP(9, "readback_buffer", r);
    memset(readback.map, 0xaa, (size_t)SCENE_W * SCENE_H * 4u);

    VkSamplerCreateInfo sampler_info = {
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_NEAREST,
        .minFilter = VK_FILTER_NEAREST,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
    };
    VkSampler sampler = VK_NULL_HANDLE;
    r = vkCreateSampler(device, &sampler_info, NULL, &sampler);
    if (r != VK_SUCCESS)
        STOP(11, "sampler", r);

    /* Render pass: clear both, keep colour ready to copy out. */
    VkAttachmentDescription atts[2] = {
        {
            .format = VK_FORMAT_B8G8R8A8_UNORM,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        },
        {
            .format = VK_FORMAT_D32_SFLOAT,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        },
    };
    VkAttachmentReference color_ref = { 0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
    VkAttachmentReference depth_ref = { 1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
    VkSubpassDescription subpass = {
        .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
        .colorAttachmentCount = 1,
        .pColorAttachments = &color_ref,
        .pDepthStencilAttachment = &depth_ref,
    };
    VkRenderPassCreateInfo rp_info = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
        .attachmentCount = 2,
        .pAttachments = atts,
        .subpassCount = 1,
        .pSubpasses = &subpass,
    };
    VkRenderPass rp = VK_NULL_HANDLE;
    r = vkCreateRenderPass(device, &rp_info, NULL, &rp);
    if (r != VK_SUCCESS)
        STOP(12, "renderpass", r);

    VkImageView fb_views[2] = { color.view, depth.view };
    VkFramebufferCreateInfo fb_info = {
        .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
        .renderPass = rp,
        .attachmentCount = 2,
        .pAttachments = fb_views,
        .width = SCENE_W,
        .height = SCENE_H,
        .layers = 1,
    };
    VkFramebuffer fb = VK_NULL_HANDLE;
    r = vkCreateFramebuffer(device, &fb_info, NULL, &fb);
    if (r != VK_SUCCESS)
        STOP(13, "framebuffer", r);

    /* One texture for the fragment shader. */
    VkDescriptorSetLayoutBinding binding = {
        .binding = 0,
        .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        .descriptorCount = 1,
        .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
    };
    VkDescriptorSetLayoutCreateInfo dsl_info = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 1,
        .pBindings = &binding,
    };
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    r = vkCreateDescriptorSetLayout(device, &dsl_info, NULL, &dsl);
    if (r != VK_SUCCESS)
        STOP(14, "set_layout", r);
    VkDescriptorPoolSize pool_size = { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1 };
    VkDescriptorPoolCreateInfo dp_info = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1,
        .poolSizeCount = 1,
        .pPoolSizes = &pool_size,
    };
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    r = vkCreateDescriptorPool(device, &dp_info, NULL, &dpool);
    if (r != VK_SUCCESS)
        STOP(15, "descriptor_pool", r);
    VkDescriptorSetAllocateInfo ds_alloc = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = dpool,
        .descriptorSetCount = 1,
        .pSetLayouts = &dsl,
    };
    VkDescriptorSet dset = VK_NULL_HANDLE;
    r = vkAllocateDescriptorSets(device, &ds_alloc, &dset);
    if (r != VK_SUCCESS)
        STOP(16, "descriptor_set", r);
    VkDescriptorImageInfo dimage = { sampler, tex.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    VkWriteDescriptorSet write = {
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = dset,
        .dstBinding = 0,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        .pImageInfo = &dimage,
    };
    vkUpdateDescriptorSets(device, 1, &write, 0, NULL);

    VkPushConstantRange pc_range = { VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(struct push) };
    VkPipelineLayoutCreateInfo pl_info = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &dsl,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pc_range,
    };
    VkPipelineLayout pl = VK_NULL_HANDLE;
    r = vkCreatePipelineLayout(device, &pl_info, NULL, &pl);
    if (r != VK_SUCCESS)
        STOP(17, "pipeline_layout", r);

    VkShaderModuleCreateInfo vs_info = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = sizeof(scene_vert_spv),
        .pCode = scene_vert_spv,
    };
    VkShaderModuleCreateInfo fs_info = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = sizeof(scene_frag_spv),
        .pCode = scene_frag_spv,
    };
    VkShaderModule vs = VK_NULL_HANDLE, fs = VK_NULL_HANDLE;
    r = vkCreateShaderModule(device, &vs_info, NULL, &vs);
    if (r == VK_SUCCESS)
        r = vkCreateShaderModule(device, &fs_info, NULL, &fs);
    if (r != VK_SUCCESS)
        STOP(18, "shader", r);

    VkPipelineShaderStageCreateInfo stages[2] = {
        {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_VERTEX_BIT,
            .module = vs,
            .pName = "main",
        },
        {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
            .module = fs,
            .pName = "main",
        },
    };
    VkVertexInputBindingDescription vbind = { 0, sizeof(struct vertex), VK_VERTEX_INPUT_RATE_VERTEX };
    VkVertexInputAttributeDescription vattr[2] = {
        { 0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(struct vertex, pos) },
        { 1, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(struct vertex, uv) },
    };
    VkPipelineVertexInputStateCreateInfo vi = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = 1,
        .pVertexBindingDescriptions = &vbind,
        .vertexAttributeDescriptionCount = 2,
        .pVertexAttributeDescriptions = vattr,
    };
    VkPipelineInputAssemblyStateCreateInfo ia = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
    };
    VkViewport vp = { 0.0f, 0.0f, (float)SCENE_W, (float)SCENE_H, 0.0f, 1.0f };
    VkRect2D sc = { {0, 0}, {SCENE_W, SCENE_H} };
    VkPipelineViewportStateCreateInfo vps = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1,
        .pViewports = &vp,
        .scissorCount = 1,
        .pScissors = &sc,
    };
    VkPipelineRasterizationStateCreateInfo rast = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode = VK_POLYGON_MODE_FILL,
        .cullMode = VK_CULL_MODE_NONE,
        .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
        .lineWidth = 1.0f,
    };
    VkPipelineMultisampleStateCreateInfo ms = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
    };
    VkPipelineDepthStencilStateCreateInfo ds = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .depthTestEnable = VK_TRUE,
        .depthWriteEnable = VK_TRUE,
        .depthCompareOp = VK_COMPARE_OP_LESS,
        .maxDepthBounds = 1.0f,
    };
    VkPipelineColorBlendAttachmentState cba = {
        .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                          VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
    };
    VkPipelineColorBlendStateCreateInfo cb = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = 1,
        .pAttachments = &cba,
    };
    VkGraphicsPipelineCreateInfo gp_info = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .stageCount = 2,
        .pStages = stages,
        .pVertexInputState = &vi,
        .pInputAssemblyState = &ia,
        .pViewportState = &vps,
        .pRasterizationState = &rast,
        .pMultisampleState = &ms,
        .pDepthStencilState = &ds,
        .pColorBlendState = &cb,
        .layout = pl,
        .renderPass = rp,
        .subpass = 0,
    };
    VkPipeline pipeline = VK_NULL_HANDLE;
    r = vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &gp_info, NULL, &pipeline);
    if (r != VK_SUCCESS)
        STOP(19, "pipeline", r);
    /* The same drawing with every pixel but one cut off, to time the cubes alone. */
    sc.extent = (VkExtent2D){ 1, 1 };
    VkPipeline no_pixels = VK_NULL_HANDLE;
    r = vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &gp_info, NULL, &no_pixels);
    if (r != VK_SUCCESS)
        STOP(19, "pipeline_no_pixels", r);

    VkCommandPoolCreateInfo cp_info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = 0,
    };
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    r = vkCreateCommandPool(device, &cp_info, NULL, &cmd_pool);
    if (r != VK_SUCCESS)
        STOP(20, "cmd_pool", r);
    VkCommandBufferAllocateInfo cb_alloc = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = cmd_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    r = vkAllocateCommandBuffers(device, &cb_alloc, &cmd);
    if (r != VK_SUCCESS)
        STOP(21, "cmd_alloc", r);
    VkFenceCreateInfo fence_info = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    VkFence fence = VK_NULL_HANDLE;
    r = vkCreateFence(device, &fence_info, NULL, &fence);
    if (r != VK_SUCCESS)
        STOP(22, "fence", r);

    VkCommandBufferBeginInfo begin = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };

    /* Texture: staging buffer to image, then readable by the shader. */
    r = vkBeginCommandBuffer(cmd, &begin);
    if (r != VK_SUCCESS)
        STOP(23, "upload_begin", r);
    barrier(cmd, tex.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            0, VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    VkBufferImageCopy up = {
        .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
        .imageExtent = { SCENE_TEX, SCENE_TEX, 1 },
    };
    vkCmdCopyBufferToImage(cmd, upload.buffer, tex.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &up);
    barrier(cmd, tex.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
    VkBufferCopy whole = { .size = 36u * sizeof(struct vertex) };
    vkCmdCopyBuffer(cmd, vertices.buffer, local_vertices.buffer, 1, &whole);
    VkMemoryBarrier copied = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT,
    };
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,
                         0, 1, &copied, 0, NULL, 0, NULL);
    r = vkEndCommandBuffer(cmd);
    if (r == VK_SUCCESS)
        r = run(device, queue, cmd, fence);
    if (r != VK_SUCCESS)
        STOP(24, "upload", r);
    printf("[nvk.scene] ready size=%ux%u instances=%u texture=%ux%u\n",
           SCENE_W, SCENE_H, SCENE_INSTANCES, SCENE_TEX, SCENE_TEX);

    VkClearValue clears[2] = {
        { .color = { .float32 = { 17.0f / 255.0f, 34.0f / 255.0f, 51.0f / 255.0f, 1.0f } } },
        { .depthStencil = { 1.0f, 0 } },
    };
    VkRenderPassBeginInfo rpb = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
        .renderPass = rp,
        .framebuffer = fb,
        .renderArea = { {0, 0}, {SCENE_W, SCENE_H} },
        .clearValueCount = 2,
        .pClearValues = clears,
    };
    struct push pc = {
        .aspect = (float)SCENE_W / (float)SCENE_H,
        .cols = SCENE_COLS,
        .rows = SCENE_ROWS,
    };
    VkDeviceSize zero = 0;

    /* When each hundredth frame was done: a slow start (clocks, page tables)
     * looks different from slow frames. */
    uint32_t hundreds[SCENE_FRAMES / 100u];
    uint32_t early[7] = { 0 }; /* after frames 1, 2, 4 .. 64 */
    uint32_t last_ms = 0, worst_ms = 0, worst_frame = 0;
    const uint64_t t0 = now_ms();
    for (uint32_t f = 0; f < SCENE_FRAMES; f++) {
        r = vkBeginCommandBuffer(cmd, &begin);
        if (r != VK_SUCCESS)
            STOP(25, "frame_begin", r);
        pc.angle = (float)f * 0.02f;
        vkCmdBeginRenderPass(cmd, &rpb, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &dset, 0, NULL);
        vkCmdBindVertexBuffers(cmd, 0, 1, &vertices.buffer, &zero);
        vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc), &pc);
        vkCmdDraw(cmd, 36, SCENE_INSTANCES, 0, 0);
        vkCmdEndRenderPass(cmd);
        if (f + 1u == SCENE_FRAMES) {
            VkBufferImageCopy down = {
                .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
                .imageExtent = { SCENE_W, SCENE_H, 1 },
            };
            vkCmdCopyImageToBuffer(cmd, color.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   readback.buffer, 1, &down);
        }
        r = vkEndCommandBuffer(cmd);
        if (r == VK_SUCCESS)
            r = run(device, queue, cmd, fence);
        if (r != VK_SUCCESS) {
            printf("[nvk.scene] stopped step=frame frame=%u result=%d\n", f, (int)r);
            return 26;
        }
        const uint32_t done_ms = (uint32_t)(now_ms() - t0);
        if (done_ms - last_ms > worst_ms) {
            worst_ms = done_ms - last_ms;
            worst_frame = f + 1u;
        }
        last_ms = done_ms;
        for (uint32_t e = 0; e < 7u; e++)
            if (f + 1u == 1u << e)
                early[e] = done_ms;
        if ((f + 1u) % 100u == 0)
            hundreds[f / 100u] = done_ms;
    }
    const uint64_t ms_total = now_ms() - t0;

#ifdef SEXOS_NVK_SCENE_HOST
    /* SCENE_LOOP_S=20 [SCENE_DRAWS=40]: draws for that long, each frame the scene
     * SCENE_DRAWS times in one pass, and says when a frame took far longer than
     * usual. For watching what another program's fault does to this one. */
    if (getenv("SCENE_LOOP_S")) {
        const uint64_t loop_ms = strtoull(getenv("SCENE_LOOP_S"), NULL, 10) * 1000u;
        const uint32_t loop_draws = getenv("SCENE_DRAWS") ? (uint32_t)atoi(getenv("SCENE_DRAWS")) : 1u;
        const uint64_t start = now_ms();
        uint64_t last = start, second = start, worst = 0;
        uint32_t in_second = 0;
        setvbuf(stdout, NULL, _IOLBF, 0);
        while (last - start < loop_ms) {
            r = vkBeginCommandBuffer(cmd, &begin);
            vkCmdBeginRenderPass(cmd, &rpb, VK_SUBPASS_CONTENTS_INLINE);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &dset, 0, NULL);
            vkCmdBindVertexBuffers(cmd, 0, 1, &vertices.buffer, &zero);
            vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc), &pc);
            for (uint32_t d = 0; d < loop_draws; d++)
                vkCmdDraw(cmd, 36, SCENE_INSTANCES, 0, 0);
            vkCmdEndRenderPass(cmd);
            if (r == VK_SUCCESS)
                r = vkEndCommandBuffer(cmd);
            if (r == VK_SUCCESS)
                r = run(device, queue, cmd, fence);
            const uint64_t now = now_ms();
            if (now - last > worst)
                worst = now - last;
            in_second++;
            if (r != VK_SUCCESS || now - second >= 1000u) {
                printf("[nvk.scene] loop mono_ms=%" PRIu64 " frames=%u ms=%" PRIu64 " worst_ms=%" PRIu64 " result=%d\n",
                       now, in_second, now - second, worst, (int)r);
                second = now;
                in_second = 0;
                worst = 0;
            }
            last = now;
            if (r != VK_SUCCESS)
                return 30;
        }
        printf("[nvk.scene] loop done\n");
        return 0;
    }
#endif

    printf("[nvk.scene] done_ms");
    for (uint32_t h = 0; h < SCENE_FRAMES / 100u; h++)
        printf(" %u=%" PRIu32, (h + 1u) * 100u, hundreds[h]);
    printf("\n[nvk.scene] early_ms");
    for (uint32_t e = 0; e < 7u; e++)
        printf(" %u=%" PRIu32, 1u << e, early[e]);
    const uint32_t steady_ms = hundreds[SCENE_FRAMES / 100u - 1u] - hundreds[1];
    printf(" worst_frame=%" PRIu32 " worst_ms=%" PRIu32 " steady_fps=%" PRIu32 "\n", worst_frame, worst_ms,
           steady_ms ? (SCENE_FRAMES - 200u) * 1000u / steady_ms : 0);

    /* Where a frame's time goes: the GPU's own time and the whole round trip,
     * for only the clears, one cube, and all of them; then all of them with the
     * cube's corners in video memory instead of the CPU's, and without pixels. */
    VkPhysicalDeviceProperties dev_props;
    vkGetPhysicalDeviceProperties(gpu, &dev_props);
    VkQueryPoolCreateInfo qp_info = {
        .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
        .queryType = VK_QUERY_TYPE_TIMESTAMP,
        .queryCount = 2,
    };
    VkQueryPool stamps = VK_NULL_HANDLE;
    r = vkCreateQueryPool(device, &qp_info, NULL, &stamps);
    if (r != VK_SUCCESS)
        STOP(27, "query_pool", r);
    static const struct {
        uint32_t instances;
        int local, pixels;
    } parts[] = {
        { 0u, 0, 1 },
        { 1u, 0, 1 },
        { SCENE_INSTANCES / 4u, 0, 1 },
        { SCENE_INSTANCES, 0, 1 },
        { SCENE_INSTANCES, 1, 1 },
        { SCENE_INSTANCES, 0, 0 },
        { SCENE_INSTANCES, 1, 0 },
    };
    for (uint32_t p = 0; p < sizeof(parts) / sizeof(parts[0]); p++) {
        const uint32_t instances = parts[p].instances;
        uint64_t gpu_ticks = 0;
        const uint64_t part_start = now_ms();
        for (uint32_t f = 0; f < SCENE_PART_FRAMES; f++) {
            r = vkBeginCommandBuffer(cmd, &begin);
            if (r != VK_SUCCESS)
                STOP(28, "part_begin", r);
            vkCmdResetQueryPool(cmd, stamps, 0, 2);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, stamps, 0);
            vkCmdBeginRenderPass(cmd, &rpb, VK_SUBPASS_CONTENTS_INLINE);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                              parts[p].pixels ? pipeline : no_pixels);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &dset, 0, NULL);
            vkCmdBindVertexBuffers(cmd, 0, 1,
                                   parts[p].local ? &local_vertices.buffer : &vertices.buffer, &zero);
            vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc), &pc);
            if (instances != 0)
                vkCmdDraw(cmd, 36, instances, 0, 0);
            vkCmdEndRenderPass(cmd);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, stamps, 1);
            r = vkEndCommandBuffer(cmd);
            if (r == VK_SUCCESS)
                r = run(device, queue, cmd, fence);
            uint64_t t[2] = {0};
            if (r == VK_SUCCESS)
                r = vkGetQueryPoolResults(device, stamps, 0, 2, sizeof(t), t, sizeof(t[0]),
                                          VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
            if (r != VK_SUCCESS)
                STOP(29, "part_frame", r);
            gpu_ticks += t[1] - t[0];
        }
        const uint64_t part_us = (now_ms() - part_start) * 1000u / SCENE_PART_FRAMES;
        const uint64_t gpu_us =
            (uint64_t)((double)gpu_ticks * dev_props.limits.timestampPeriod / 1000.0) / SCENE_PART_FRAMES;
        printf("[nvk.scene] part instances=%u vertices=%s pixels=%d frames=%u gpu_us=%" PRIu64
               " frame_us=%" PRIu64 "\n",
               instances, parts[p].local ? "vram" : "cpu", parts[p].pixels, SCENE_PART_FRAMES, gpu_us, part_us);
    }
    vkDestroyQueryPool(device, stamps, NULL);

    const uint32_t *px = readback.map;
    const uint32_t corner = px[0];
    const uint32_t centre = px[(SCENE_H / 2u) * SCENE_W + SCENE_W / 2u];
    /* Cubes outside the plate: sample every 8th pixel of the band of rows
     * well above it. */
    uint32_t cover = 0;
    for (uint32_t y = 96u; y < 200u; y += 8u)
        for (uint32_t x = 96u; x < SCENE_W - 96u; x += 8u)
            cover += px[y * SCENE_W + x] != corner;
    const int pixel_ok = channel_close(corner, SCENE_CLEAR) && channel_close(centre, SCENE_PLATE) && cover > 0;

    printf("[nvk.scene] corner=0x%08" PRIx32 " centre=0x%08" PRIx32 " cover=%" PRIu32
           " expected_corner=0x%08" PRIx32 " expected_centre=0x%08" PRIx32 "\n",
           corner, centre, cover, SCENE_CLEAR, SCENE_PLATE);
    printf("[nvk.scene] frames=%u ms=%" PRIu64 " fps=%" PRIu64 " draws=%u tris=%" PRIu64 " pixel_ok=%d\n",
           SCENE_FRAMES, ms_total, ms_total ? (uint64_t)SCENE_FRAMES * 1000u / ms_total : 0,
           SCENE_FRAMES, (uint64_t)SCENE_FRAMES * SCENE_INSTANCES * 12u, pixel_ok);

#ifdef SEXOS_NVK_SCENE_HOST
    if (getenv("SCENE_DUMP")) {
        FILE *out = fopen(getenv("SCENE_DUMP"), "wb");
        if (out) {
            fprintf(out, "P6\n%u %u\n255\n", SCENE_W, SCENE_H);
            for (uint32_t i = 0; i < SCENE_W * SCENE_H; i++) {
                uint8_t rgb[3] = { (uint8_t)(px[i] >> 16), (uint8_t)(px[i] >> 8), (uint8_t)px[i] };
                fwrite(rgb, 1, 3, out);
            }
            fclose(out);
        }
    }
#endif

    vkDeviceWaitIdle(device);
    vkDestroyFence(device, fence, NULL);
    vkDestroyCommandPool(device, cmd_pool, NULL);
    vkDestroyPipeline(device, pipeline, NULL);
    vkDestroyPipeline(device, no_pixels, NULL);
    vkDestroyShaderModule(device, fs, NULL);
    vkDestroyShaderModule(device, vs, NULL);
    vkDestroyPipelineLayout(device, pl, NULL);
    vkDestroyDescriptorPool(device, dpool, NULL);
    vkDestroyDescriptorSetLayout(device, dsl, NULL);
    vkDestroyFramebuffer(device, fb, NULL);
    vkDestroyRenderPass(device, rp, NULL);
    vkDestroySampler(device, sampler, NULL);
    struct buffer *buffers[4] = { &vertices, &local_vertices, &upload, &readback };
    for (int i = 0; i < 4; i++) {
        if (buffers[i]->map != NULL)
            vkUnmapMemory(device, buffers[i]->memory);
        vkDestroyBuffer(device, buffers[i]->buffer, NULL);
        vkFreeMemory(device, buffers[i]->memory, NULL);
    }
    struct image *images[3] = { &color, &depth, &tex };
    for (int i = 0; i < 3; i++) {
        vkDestroyImageView(device, images[i]->view, NULL);
        vkDestroyImage(device, images[i]->image, NULL);
        vkFreeMemory(device, images[i]->memory, NULL);
    }
    vkDestroyDevice(device, NULL);
    vkDestroyInstance(instance, NULL);

    if (!pixel_ok) {
        printf("[nvk.scene] stopped step=verify mismatch\n");
        return 27;
    }
    printf("[nvk.scene] complete\n");
    return 0;
}
