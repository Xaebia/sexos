// SPDX-License-Identifier: GPL-3.0-only
// The Crossdress Vulkan bridge's test program: a Vulkan triangle that reaches its
// driver only through the guest vulkan-1.dll (vkGetInstanceProcAddr and the functions
// it hands out). One source, two builds:
//
//  - vk_triangle.exe (build.sh): a 64-bit Windows program for a Crossdress cell;
//  - the host test (tests/lavapipe.rs): the same code in the test process, where
//    every pointer the program hands to Vulkan is moved by `vk_test_delta` first, so a
//    pointer the bridge forgets to translate is a wild address and the test crashes.
//
// It checks the paths a Direct3D layer leans on: the extension lists, a pNext chain
// with a link the bridge does not know, arrays behind counts, strings, arrays of
// strings, pointers Vulkan lets a program leave uninitialised, descriptor update
// templates, vkMapMemory, and (where the host has surfaces) a swapchain.
// Result: 0, or the number of the step that failed. No C runtime.
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan_core.h>
#include "triangle_spv.h"

// Provided by the build: a line of text out, and the two lookups of vulkan-1.dll.
void vk_test_say(const char *text);
void (*vkGetInstanceProcAddr(uint64_t instance, const char *name))(void);
uint64_t vk_test_delta;

// VK_KHR_win32_surface without <windows.h>.
typedef struct {
    VkStructureType sType;
    const void *pNext;
    VkFlags flags;
    void *hinstance;
    void *hwnd;
} Win32SurfaceCreateInfo;
#define STYPE_WIN32_SURFACE_CREATE_INFO ((VkStructureType)1000009000)
typedef VkResult (VKAPI_PTR *PFN_CreateWin32Surface)(VkInstance, const Win32SurfaceCreateInfo *, const VkAllocationCallbacks *, VkSurfaceKHR *);

// A pointer as the program gives it to Vulkan, and one Vulkan gave the program.
#define P(x) ((void *)((uintptr_t)(x) + (uintptr_t)vk_test_delta))
#define FROM(x) ((void *)((uintptr_t)(x) - (uintptr_t)vk_test_delta))
#define F(name) PFN_##name name = (PFN_##name)vkGetInstanceProcAddr((uint64_t)(uintptr_t)instance, #name); if (!name) return fail(step, #name " missing")

static int same(const char *a, const char *b)
{
    while (*a && *a == *b) { a++; b++; }
    return *a == *b;
}

static void say_hex(const char *label, uint32_t v)
{
    char line[96];
    int n = 0;
    while (*label && n < 80) line[n++] = *label++;
    for (int s = 28; s >= 0; s -= 4) line[n++] = "0123456789abcdef"[(v >> s) & 15];
    line[n] = 0;
    vk_test_say(line);
}

static int fail(int step, const char *what)
{
    say_hex("[vk.triangle] FAILED step=0x", (uint32_t)step);
    vk_test_say(what);
    return step;
}

static int close_to(uint32_t a, uint32_t b)
{
    for (int s = 0; s < 32; s += 8) {
        int d = (int)((a >> s) & 255) - (int)((b >> s) & 255);
        if (d < -2 || d > 2) return 0;
    }
    return 1;
}

static VkExtensionProperties ext_list[512];
static VkQueueFamilyProperties families[16];
static VkImage chain_images[8];

int vk_triangle_run(void)
{
    const uint32_t W = 64, H = 64;
    int step = 1;
    VkInstance instance = 0;
    VkResult r;

    // 1: instance extensions, with the two-call idiom.
    PFN_vkEnumerateInstanceExtensionProperties enum_ext =
        (PFN_vkEnumerateInstanceExtensionProperties)vkGetInstanceProcAddr(0, "vkEnumerateInstanceExtensionProperties");
    PFN_vkCreateInstance create_instance = (PFN_vkCreateInstance)vkGetInstanceProcAddr(0, "vkCreateInstance");
    if (!enum_ext || !create_instance) return fail(step, "no global commands");
    if (vkGetInstanceProcAddr(0, "vkNoSuchCommand")) return fail(step, "unknown name resolved");
    uint32_t ext_count = 0;
    if (enum_ext(0, P(&ext_count), 0) != VK_SUCCESS || ext_count > 512) return fail(step, "extension count");
    uint32_t one = 1;
    if (ext_count > 1 && enum_ext(0, P(&one), P(ext_list)) != VK_INCOMPLETE) return fail(step, "short list is not VK_INCOMPLETE");
    if (enum_ext(0, P(&ext_count), P(ext_list)) != VK_SUCCESS) return fail(step, "extension list");
    int has_surface = 0, has_win32 = 0;
    for (uint32_t i = 0; i < ext_count; i++) {
        if (same(ext_list[i].extensionName, "VK_KHR_surface")) has_surface = 1;
        if (same(ext_list[i].extensionName, "VK_KHR_win32_surface")) has_win32 = 1;
        if (same(ext_list[i].extensionName, "VK_EXT_debug_utils")) return fail(step, "an extension the bridge cannot carry is offered");
        if (same(ext_list[i].extensionName, "VK_EXT_headless_surface") || same(ext_list[i].extensionName, "VK_KHR_xcb_surface"))
            return fail(step, "a host window extension is offered");
    }
    int windows = has_surface && has_win32;

    // 2: instance (strings, an array of strings, a nested structure).
    step = 2;
    VkApplicationInfo app = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .pApplicationName = P("vk-triangle"), .apiVersion = VK_API_VERSION_1_1 };
    const char *wanted[2] = { P("VK_KHR_surface"), P("VK_KHR_win32_surface") };
    VkInstanceCreateInfo iinfo = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = P(&app),
        .enabledExtensionCount = windows ? 2 : 0, .ppEnabledExtensionNames = P(wanted),
    };
    r = create_instance(P(&iinfo), 0, P(&instance));
    if (r != VK_SUCCESS) return fail(step, "vkCreateInstance");
    F(vkDestroyInstance); F(vkEnumeratePhysicalDevices); F(vkGetPhysicalDeviceProperties2); F(vkGetPhysicalDeviceMemoryProperties);
    F(vkGetPhysicalDeviceQueueFamilyProperties); F(vkEnumerateDeviceExtensionProperties); F(vkCreateDevice); F(vkDestroyDevice);
    F(vkGetDeviceQueue); F(vkCreateImage); F(vkGetImageMemoryRequirements); F(vkAllocateMemory); F(vkBindImageMemory);
    F(vkCreateImageView); F(vkCreateBuffer); F(vkGetBufferMemoryRequirements); F(vkBindBufferMemory); F(vkMapMemory); F(vkUnmapMemory);
    F(vkCreateRenderPass); F(vkCreateFramebuffer); F(vkCreateShaderModule); F(vkCreatePipelineLayout); F(vkCreateGraphicsPipelines);
    F(vkCreateCommandPool); F(vkAllocateCommandBuffers); F(vkBeginCommandBuffer); F(vkCmdBeginRenderPass); F(vkCmdBindPipeline);
    F(vkCmdSetViewport); F(vkCmdSetScissor); F(vkCmdSetBlendConstants); F(vkCmdSetDepthBias); F(vkCmdDraw); F(vkCmdEndRenderPass);
    F(vkCmdCopyImageToBuffer); F(vkEndCommandBuffer); F(vkQueueSubmit); F(vkCreateFence); F(vkWaitForFences); F(vkDestroyFence);
    F(vkCreateDescriptorSetLayout); F(vkCreateDescriptorPool); F(vkAllocateDescriptorSets); F(vkUpdateDescriptorSets);
    F(vkCreateDescriptorUpdateTemplate); F(vkUpdateDescriptorSetWithTemplate); F(vkDestroyDescriptorUpdateTemplate);
    F(vkDestroyDescriptorPool); F(vkDestroyDescriptorSetLayout); F(vkDestroyPipeline); F(vkDestroyPipelineLayout);
    F(vkDestroyShaderModule); F(vkDestroyFramebuffer); F(vkDestroyRenderPass); F(vkDestroyImageView); F(vkDestroyImage);
    F(vkDestroyBuffer); F(vkFreeMemory); F(vkDestroyCommandPool); F(vkDeviceWaitIdle);

    // 3: the device; a pNext chain whose first link the bridge cannot know.
    step = 3;
    VkPhysicalDevice gpu = 0;
    uint32_t count = 1;
    r = vkEnumeratePhysicalDevices(instance, P(&count), P(&gpu));
    if ((r != VK_SUCCESS && r != VK_INCOMPLETE) || count == 0) { vkDestroyInstance(instance, 0); return fail(10, "no GPU offered"); }
    VkPhysicalDeviceIDProperties ids = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES };
    struct { VkStructureType sType; void *pNext; uint64_t canary; } stranger = { (VkStructureType)0x7fff1234, P(&ids), 0x1122334455667788ull };
    VkPhysicalDeviceProperties2 props = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = P(&stranger) };
    ids.deviceUUID[0] = 0x5a; ids.deviceNodeMask = 0xdeadbeef;
    vkGetPhysicalDeviceProperties2(gpu, P(&props));
    if (props.properties.apiVersion < VK_API_VERSION_1_1 || !props.properties.deviceName[0]) return fail(step, "device properties did not come back");
    if (props.pNext != P(&stranger) || stranger.pNext != P(&ids) || stranger.canary != 0x1122334455667788ull) return fail(step, "the program's pNext pointers were changed");
    if (ids.deviceNodeMask == 0xdeadbeef) return fail(step, "the chained structure was not filled");
    vk_test_say(props.properties.deviceName);
    VkPhysicalDeviceMemoryProperties mem_props;
    vkGetPhysicalDeviceMemoryProperties(gpu, P(&mem_props));
    uint32_t family_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, P(&family_count), 0);
    if (family_count == 0 || family_count > 16) return fail(step, "queue family count");
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, P(&family_count), P(families));
    uint32_t family = 0;
    while (family < family_count && !(families[family].queueFlags & VK_QUEUE_GRAPHICS_BIT)) family++;
    if (family == family_count) return fail(step, "no graphics queue");
    uint32_t dev_ext = 0;
    if (vkEnumerateDeviceExtensionProperties(gpu, 0, P(&dev_ext), 0) != VK_SUCCESS) return fail(step, "device extension count");
    float priority = 1.0f;
    VkDeviceQueueCreateInfo qinfo = { .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = family, .queueCount = 1, .pQueuePriorities = P(&priority) };
    const char *dev_wanted[1] = { P("VK_KHR_swapchain") };
    VkDeviceCreateInfo dinfo = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .queueCreateInfoCount = 1, .pQueueCreateInfos = P(&qinfo),
        .enabledExtensionCount = windows ? 1 : 0, .ppEnabledExtensionNames = P(dev_wanted),
    };
    VkDevice device = 0;
    if (vkCreateDevice(gpu, P(&dinfo), 0, P(&device)) != VK_SUCCESS) return fail(step, "vkCreateDevice");
    VkQueue queue = 0;
    vkGetDeviceQueue(device, family, 0, P(&queue));
    if (!queue) return fail(step, "no queue");

    // 4: image, memory, a mapped buffer.
    step = 4;
    VkImageCreateInfo img_info = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = VK_FORMAT_B8G8R8A8_UNORM, .extent = { W, H, 1 },
        .mipLevels = 1, .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        // Ignored with exclusive sharing: a program may leave anything here.
        .queueFamilyIndexCount = 7, .pQueueFamilyIndices = (void *)(uintptr_t)0x1000,
    };
    VkImage image = 0;
    if (vkCreateImage(device, P(&img_info), 0, P(&image)) != VK_SUCCESS) return fail(step, "vkCreateImage");
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(device, image, P(&req));
    uint32_t type = 0;
    while (type < mem_props.memoryTypeCount && !(req.memoryTypeBits & (1u << type))) type++;
    VkMemoryAllocateInfo alloc = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = req.size, .memoryTypeIndex = type };
    VkDeviceMemory img_mem = 0;
    if (vkAllocateMemory(device, P(&alloc), 0, P(&img_mem)) != VK_SUCCESS || vkBindImageMemory(device, image, img_mem, 0) != VK_SUCCESS) return fail(step, "image memory");
    VkImageViewCreateInfo iv_info = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = image, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = VK_FORMAT_B8G8R8A8_UNORM,
        .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
    };
    VkImageView view = 0;
    if (vkCreateImageView(device, P(&iv_info), 0, P(&view)) != VK_SUCCESS) return fail(step, "vkCreateImageView");
    VkBufferCreateInfo buf_info = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = (VkDeviceSize)W * H * 4,
        .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkBuffer staging = 0;
    if (vkCreateBuffer(device, P(&buf_info), 0, P(&staging)) != VK_SUCCESS) return fail(step, "vkCreateBuffer");
    vkGetBufferMemoryRequirements(device, staging, P(&req));
    const VkMemoryPropertyFlags visible = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (type = 0; type < mem_props.memoryTypeCount; type++)
        if ((req.memoryTypeBits & (1u << type)) && (mem_props.memoryTypes[type].propertyFlags & visible) == visible) break;
    if (type == mem_props.memoryTypeCount) return fail(step, "no host-visible memory");
    alloc.allocationSize = req.size;
    alloc.memoryTypeIndex = type;
    VkDeviceMemory buf_mem = 0;
    if (vkAllocateMemory(device, P(&alloc), 0, P(&buf_mem)) != VK_SUCCESS || vkBindBufferMemory(device, staging, buf_mem, 0) != VK_SUCCESS) return fail(step, "buffer memory");
    void *mapped = 0;
    if (vkMapMemory(device, buf_mem, 0, VK_WHOLE_SIZE, 0, P(&mapped)) != VK_SUCCESS || !mapped) return fail(step, "vkMapMemory");
    uint32_t *px = FROM(mapped);
    for (uint32_t i = 0; i < W * H; i++) px[i] = 0xaaaaaaaa;

    // 5: render pass, shaders, pipeline (deep structures, uninitialised pointers).
    step = 5;
    VkAttachmentDescription att = {
        .format = VK_FORMAT_B8G8R8A8_UNORM, .samples = VK_SAMPLE_COUNT_1_BIT, .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE, .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED, .finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
    };
    VkAttachmentReference ref = { 0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
    VkSubpassDescription subpass = { .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS, .colorAttachmentCount = 1, .pColorAttachments = P(&ref) };
    VkRenderPassCreateInfo rp_info = { .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, .attachmentCount = 1, .pAttachments = P(&att), .subpassCount = 1, .pSubpasses = P(&subpass) };
    VkRenderPass rp = 0;
    if (vkCreateRenderPass(device, P(&rp_info), 0, P(&rp)) != VK_SUCCESS) return fail(step, "vkCreateRenderPass");
    VkFramebufferCreateInfo fb_info = { .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, .renderPass = rp, .attachmentCount = 1, .pAttachments = P(&view), .width = W, .height = H, .layers = 1 };
    VkFramebuffer fb = 0;
    if (vkCreateFramebuffer(device, P(&fb_info), 0, P(&fb)) != VK_SUCCESS) return fail(step, "vkCreateFramebuffer");
    VkShaderModuleCreateInfo vs_info = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = sizeof draw_vert_spv, .pCode = P(draw_vert_spv) };
    VkShaderModuleCreateInfo fs_info = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = sizeof draw_frag_spv, .pCode = P(draw_frag_spv) };
    VkShaderModule vs = 0, fs = 0;
    if (vkCreateShaderModule(device, P(&vs_info), 0, P(&vs)) != VK_SUCCESS || vkCreateShaderModule(device, P(&fs_info), 0, P(&fs)) != VK_SUCCESS) return fail(step, "vkCreateShaderModule");
    VkDescriptorSetLayoutBinding binding = {
        .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
        // Ignored for a uniform buffer.
        .pImmutableSamplers = (void *)(uintptr_t)0x2000,
    };
    VkDescriptorSetLayoutCreateInfo dsl_info = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 1, .pBindings = P(&binding) };
    VkDescriptorSetLayout dsl = 0;
    if (vkCreateDescriptorSetLayout(device, P(&dsl_info), 0, P(&dsl)) != VK_SUCCESS) return fail(step, "vkCreateDescriptorSetLayout");
    VkPipelineLayoutCreateInfo pl_info = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = P(&dsl) };
    VkPipelineLayout pl = 0;
    if (vkCreatePipelineLayout(device, P(&pl_info), 0, P(&pl)) != VK_SUCCESS) return fail(step, "vkCreatePipelineLayout");
    VkPipelineShaderStageCreateInfo stages[2] = {
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vs, .pName = P("main") },
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fs, .pName = P("main") },
    };
    VkPipelineVertexInputStateCreateInfo vi = { .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
    VkPipelineInputAssemblyStateCreateInfo ia = { .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST };
    // Viewport and scissor are dynamic: their pointers are ignored and left wild.
    VkPipelineViewportStateCreateInfo vps = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1, .pViewports = (void *)(uintptr_t)0x3000,
        .scissorCount = 1, .pScissors = (void *)(uintptr_t)0x3000,
    };
    VkPipelineRasterizationStateCreateInfo rast = { .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, .polygonMode = VK_POLYGON_MODE_FILL, .cullMode = VK_CULL_MODE_NONE, .lineWidth = 1.0f };
    uint32_t sample_mask = 1;
    VkPipelineMultisampleStateCreateInfo ms = { .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT, .pSampleMask = P(&sample_mask) };
    VkPipelineColorBlendAttachmentState cba = { .colorWriteMask = 15 };
    VkPipelineColorBlendStateCreateInfo cb = { .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, .attachmentCount = 1, .pAttachments = P(&cba) };
    VkDynamicState dynamic[4] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_BLEND_CONSTANTS, VK_DYNAMIC_STATE_DEPTH_BIAS };
    VkPipelineDynamicStateCreateInfo dyn = { .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, .dynamicStateCount = 4, .pDynamicStates = P(dynamic) };
    VkGraphicsPipelineCreateInfo gp_info = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .stageCount = 2, .pStages = P(stages), .pVertexInputState = P(&vi),
        .pInputAssemblyState = P(&ia), .pViewportState = P(&vps), .pRasterizationState = P(&rast), .pMultisampleState = P(&ms),
        // No tessellation stage: this pointer is ignored. It points at something else.
        .pTessellationState = P(&vi),
        .pColorBlendState = P(&cb), .pDynamicState = P(&dyn), .layout = pl, .renderPass = rp,
    };
    VkPipeline pipeline = 0;
    if (vkCreateGraphicsPipelines(device, 0, 1, P(&gp_info), 0, P(&pipeline)) != VK_SUCCESS) return fail(step, "vkCreateGraphicsPipelines");

    // 6: descriptor sets, written both ways.
    step = 6;
    VkDescriptorPoolSize pool_size = { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2 };
    VkDescriptorPoolCreateInfo dp_info = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 2, .poolSizeCount = 1, .pPoolSizes = P(&pool_size) };
    VkDescriptorPool dpool = 0;
    if (vkCreateDescriptorPool(device, P(&dp_info), 0, P(&dpool)) != VK_SUCCESS) return fail(step, "vkCreateDescriptorPool");
    VkDescriptorSetLayout layouts[2] = { dsl, dsl };
    VkDescriptorSetAllocateInfo ds_alloc = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dpool, .descriptorSetCount = 2, .pSetLayouts = P(layouts) };
    VkDescriptorSet sets[2] = { 0, 0 };
    if (vkAllocateDescriptorSets(device, P(&ds_alloc), P(sets)) != VK_SUCCESS || !sets[0] || !sets[1]) return fail(step, "vkAllocateDescriptorSets");
    VkDescriptorBufferInfo buffer_info = { staging, 0, 64 };
    VkWriteDescriptorSet write = {
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = sets[0], .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
        // Only pBufferInfo counts for a uniform buffer; the other two are wild.
        .pImageInfo = (void *)(uintptr_t)0x4000, .pBufferInfo = P(&buffer_info), .pTexelBufferView = (void *)(uintptr_t)0x4000,
    };
    vkUpdateDescriptorSets(device, 1, P(&write), 0, 0);
    VkDescriptorUpdateTemplateEntry entry = { .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .offset = 8, .stride = sizeof buffer_info };
    VkDescriptorUpdateTemplateCreateInfo t_info = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_UPDATE_TEMPLATE_CREATE_INFO, .descriptorUpdateEntryCount = 1, .pDescriptorUpdateEntries = P(&entry),
        .templateType = VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET, .descriptorSetLayout = dsl,
    };
    VkDescriptorUpdateTemplate tmpl = 0;
    if (vkCreateDescriptorUpdateTemplate(device, P(&t_info), 0, P(&tmpl)) != VK_SUCCESS) return fail(step, "vkCreateDescriptorUpdateTemplate");
    struct { uint64_t pad; VkDescriptorBufferInfo info; } t_data = { 0, { staging, 0, 64 } };
    vkUpdateDescriptorSetWithTemplate(device, sets[1], tmpl, P(&t_data));

    // 7: record, submit, wait, read back.
    step = 7;
    VkCommandPoolCreateInfo cp_info = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = family };
    VkCommandPool pool = 0;
    if (vkCreateCommandPool(device, P(&cp_info), 0, P(&pool)) != VK_SUCCESS) return fail(step, "vkCreateCommandPool");
    VkCommandBufferAllocateInfo cb_alloc = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 2 };
    VkCommandBuffer cmds[2] = { 0, 0 };
    if (vkAllocateCommandBuffers(device, P(&cb_alloc), P(cmds)) != VK_SUCCESS || !cmds[0] || !cmds[1]) return fail(step, "vkAllocateCommandBuffers");
    VkCommandBuffer cmd = cmds[1];
    // A primary command buffer: pInheritanceInfo is ignored and left wild.
    VkCommandBufferBeginInfo begin = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, .pInheritanceInfo = (void *)(uintptr_t)0x5000 };
    if (vkBeginCommandBuffer(cmd, P(&begin)) != VK_SUCCESS) return fail(step, "vkBeginCommandBuffer");
    VkClearValue clear = { .color = { .float32 = { 17.0f / 255.0f, 34.0f / 255.0f, 51.0f / 255.0f, 1.0f } } };
    VkRenderPassBeginInfo rpb = { .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, .renderPass = rp, .framebuffer = fb, .renderArea = { { 0, 0 }, { W, H } }, .clearValueCount = 1, .pClearValues = P(&clear) };
    vkCmdBeginRenderPass(cmd, P(&rpb), VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    VkViewport vp = { 0, 0, (float)W, (float)H, 0, 1 };
    VkRect2D sc = { { 0, 0 }, { W, H } };
    float blend[4] = { 0, 0, 0, 0 };
    vkCmdSetViewport(cmd, 0, 1, P(&vp));
    vkCmdSetScissor(cmd, 0, 1, P(&sc));
    vkCmdSetBlendConstants(cmd, P(blend));
    vkCmdSetDepthBias(cmd, 0.0f, 0.0f, 0.0f);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    vkCmdEndRenderPass(cmd);
    VkBufferImageCopy region = { .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 }, .imageExtent = { W, H, 1 } };
    vkCmdCopyImageToBuffer(cmd, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, staging, 1, P(&region));
    if (vkEndCommandBuffer(cmd) != VK_SUCCESS) return fail(step, "vkEndCommandBuffer");
    VkFenceCreateInfo f_info = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    VkFence fence = 0;
    if (vkCreateFence(device, P(&f_info), 0, P(&fence)) != VK_SUCCESS) return fail(step, "vkCreateFence");
    VkSubmitInfo submit = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = P(&cmd) };
    if (vkQueueSubmit(queue, 1, P(&submit), fence) != VK_SUCCESS) return fail(step, "vkQueueSubmit");
    if (vkWaitForFences(device, 1, P(&fence), VK_TRUE, 10000000000ull) != VK_SUCCESS) return fail(step, "vkWaitForFences");
    uint32_t corner = px[0], center = px[(H / 2) * W + W / 2];
    say_hex("[vk.triangle] corner=0x", corner);
    say_hex("[vk.triangle] center=0x", center);
    if (!close_to(corner, 0xff112233) || !close_to(center, 0xff2288ff)) return fail(step, "wrong pixels");

    // 8: a window surface and a swapchain, where the host has them.
    step = 8;
    if (windows) {
        PFN_CreateWin32Surface create_surface = (PFN_CreateWin32Surface)vkGetInstanceProcAddr((uint64_t)(uintptr_t)instance, "vkCreateWin32SurfaceKHR");
        F(vkDestroySurfaceKHR); F(vkGetPhysicalDeviceSurfaceCapabilitiesKHR); F(vkGetPhysicalDeviceSurfaceFormatsKHR);
        F(vkCreateSwapchainKHR); F(vkGetSwapchainImagesKHR); F(vkAcquireNextImageKHR); F(vkQueuePresentKHR); F(vkDestroySwapchainKHR);
        if (!create_surface) return fail(step, "vkCreateWin32SurfaceKHR missing");
        Win32SurfaceCreateInfo s_info = { .sType = STYPE_WIN32_SURFACE_CREATE_INFO, .hinstance = (void *)(uintptr_t)0x140000000ull, .hwnd = (void *)(uintptr_t)0x10042 };
        VkSurfaceKHR surface = 0;
        if (create_surface(instance, P(&s_info), 0, P(&surface)) != VK_SUCCESS || !surface) return fail(step, "vkCreateWin32SurfaceKHR");
        VkSurfaceCapabilitiesKHR caps;
        if (vkGetPhysicalDeviceSurfaceCapabilitiesKHR(gpu, surface, P(&caps)) != VK_SUCCESS) return fail(step, "surface capabilities");
        VkSurfaceFormatKHR formats[32];
        uint32_t format_count = 32;
        r = vkGetPhysicalDeviceSurfaceFormatsKHR(gpu, surface, P(&format_count), P(formats));
        if ((r != VK_SUCCESS && r != VK_INCOMPLETE) || format_count == 0) return fail(step, "surface formats");
        VkExtent2D extent = caps.currentExtent.width == 0xffffffff ? (VkExtent2D){ W, H } : caps.currentExtent;
        VkSwapchainCreateInfoKHR sw_info = {
            .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR, .surface = surface, .minImageCount = caps.minImageCount < 2 ? 2 : caps.minImageCount,
            .imageFormat = formats[0].format, .imageColorSpace = formats[0].colorSpace, .imageExtent = extent, .imageArrayLayers = 1,
            .imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, .imageSharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .pQueueFamilyIndices = (void *)(uintptr_t)0x6000, .queueFamilyIndexCount = 3,
            .preTransform = caps.currentTransform, .compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR, .presentMode = VK_PRESENT_MODE_FIFO_KHR, .clipped = VK_TRUE,
        };
        VkSwapchainKHR chain = 0;
        if (vkCreateSwapchainKHR(device, P(&sw_info), 0, P(&chain)) != VK_SUCCESS) return fail(step, "vkCreateSwapchainKHR");
        uint32_t image_count = 8;
        r = vkGetSwapchainImagesKHR(device, chain, P(&image_count), P(chain_images));
        if ((r != VK_SUCCESS && r != VK_INCOMPLETE) || image_count == 0 || !chain_images[0]) return fail(step, "vkGetSwapchainImagesKHR");
        uint32_t index = 99;
        r = vkAcquireNextImageKHR(device, chain, 10000000000ull, 0, 0, P(&index));
        if ((r != VK_SUCCESS && r != VK_SUBOPTIMAL_KHR) || index >= image_count) return fail(step, "vkAcquireNextImageKHR");
        // The driver writes through VkPresentInfoKHR.pResults, a pointer inside a const structure.
        VkResult presented = (VkResult)12345;
        VkPresentInfoKHR present = { .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR, .swapchainCount = 1, .pSwapchains = P(&chain), .pImageIndices = P(&index), .pResults = P(&presented) };
        r = vkQueuePresentKHR(queue, P(&present));
        if ((int)presented == 12345) return fail(step, "pResults was not written back");
        say_hex("[vk.triangle] swapchain images=0x", image_count);
        vkDeviceWaitIdle(device);
        vkDestroySwapchainKHR(device, chain, 0);
        vkDestroySurfaceKHR(instance, surface, 0);
    } else {
        vk_test_say("[vk.triangle] no window surfaces on this host: swapchain step skipped");
    }

    // 9: everything goes away again.
    step = 9;
    vkDeviceWaitIdle(device);
    vkDestroyFence(device, fence, 0);
    vkDestroyCommandPool(device, pool, 0);
    vkDestroyDescriptorUpdateTemplate(device, tmpl, 0);
    vkDestroyDescriptorPool(device, dpool, 0);
    vkDestroyPipeline(device, pipeline, 0);
    vkDestroyPipelineLayout(device, pl, 0);
    vkDestroyDescriptorSetLayout(device, dsl, 0);
    vkDestroyShaderModule(device, vs, 0);
    vkDestroyShaderModule(device, fs, 0);
    vkDestroyFramebuffer(device, fb, 0);
    vkDestroyRenderPass(device, rp, 0);
    vkDestroyImageView(device, view, 0);
    vkDestroyImage(device, image, 0);
    vkUnmapMemory(device, buf_mem);
    vkDestroyBuffer(device, staging, 0);
    vkFreeMemory(device, buf_mem, 0);
    vkFreeMemory(device, img_mem, 0);
    vkDestroyDevice(device, 0);
    vkDestroyInstance(instance, 0);
    vk_test_say(windows ? "[vk.triangle] PASS triangle=1 swapchain=1" : "[vk.triangle] PASS triangle=1 swapchain=0");
    return 0;
}
