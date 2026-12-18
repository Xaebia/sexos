// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Comprehensive C-ABI and simulated GA104 GPU tests for Satin's Vulkan 1.2/1.3 ICD.
//!
//! Exercises ICD negotiation, physical device feature/property chains (16-bit/8-bit
//! storage, shaderFloat16, shaderInt8, BDA, cooperative matrix, subgroups), multi-slab
//! VRAM (`VramAlloc`) + sysmem (`MemPin`) + `VK_EXT_memory_budget` + `vkMapMemory`,
//! specialization constants + pipeline cache, copy/fill/barrier/timestamp queries,
//! timeline semaphores, and Zebra's real AI kernels (dequant_q4k, matvec_q4k,
//! rms_norm, rope, softmax, swiglu) end-to-end purely through `vk*` C-ABI calls.

use core::ffi::{c_char, c_void};
use core::ptr;

use sex_bobbin::samples;
use sex_bobbin::spirv::{builtin, deco, op, storage, string_words, Builder, EXEC_MODE_LOCAL_SIZE, EXEC_MODEL_GL_COMPUTE};
use sex_bobbin::tensor;
use sex_satin::heap::{DynamicHeap, Error as HeapError, Kind, MultiSlabAllocator, SlabBacking, SlabDesc};
use sex_satin::icd::{
    vk_icdGetInstanceProcAddr, vk_icdNegotiateLoaderICDInterfaceVersion, SATIN_ICD_INTERFACE_VERSION,
};
use sex_satin::v3_adapter::PendingInternalTracker;
use sex_satin::vk_api::*;

fn c_name(s: &[u8]) -> [c_char; 64] {
    let mut buf = [0 as c_char; 64];
    for (i, &b) in s.iter().enumerate() {
        buf[i] = b as c_char;
    }
    buf
}

fn find_mem_type(props: &VkPhysicalDeviceMemoryProperties, bits: u32, want: VkFlags) -> u32 {
    for i in 0..props.memoryTypeCount {
        if (bits & (1 << i)) != 0 && (props.memoryTypes[i as usize].propertyFlags & want) == want {
            return i;
        }
    }
    panic!("no memory type matching flags {want:#x}");
}

struct VkHarness {
    instance: VkInstance,
    phys: VkPhysicalDevice,
    device: VkDevice,
    queue: VkQueue,
    mem_props: VkPhysicalDeviceMemoryProperties,
    cmd_pool: VkCommandPool,
    desc_pool: VkDescriptorPool,
    set_layout: VkDescriptorSetLayout,
    pipe_layout: VkPipelineLayout,
}

impl VkHarness {
    unsafe fn new() -> Self {
        satin_set_force_sim(1);
        let app_name = c_name(b"satin-vk-test");
        let app = VkApplicationInfo {
            sType: VK_STRUCTURE_TYPE_APPLICATION_INFO,
            pNext: ptr::null(),
            pApplicationName: app_name.as_ptr(),
            applicationVersion: 1,
            pEngineName: app_name.as_ptr(),
            engineVersion: 1,
            apiVersion: VK_API_VERSION_1_3,
        };
        let ici = VkInstanceCreateInfo {
            sType: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            pApplicationInfo: &app,
            enabledLayerCount: 0,
            ppEnabledLayerNames: ptr::null(),
            enabledExtensionCount: 0,
            ppEnabledExtensionNames: ptr::null(),
        };
        let mut instance = ptr::null_mut();
        assert_eq!(vkCreateInstance(&ici, ptr::null(), &mut instance), VK_SUCCESS);

        let mut count = 1u32;
        let mut phys = ptr::null_mut();
        assert_eq!(vkEnumeratePhysicalDevices(instance, &mut count, &mut phys), VK_SUCCESS);
        assert_eq!(count, 1);

        let mut mem_props = VkPhysicalDeviceMemoryProperties::default();
        vkGetPhysicalDeviceMemoryProperties(phys, &mut mem_props);

        let prio = 1.0f32;
        let qci = VkDeviceQueueCreateInfo {
            sType: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            queueFamilyIndex: 0,
            queueCount: 1,
            pQueuePriorities: &prio,
        };
        let dci = VkDeviceCreateInfo {
            sType: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            queueCreateInfoCount: 1,
            pQueueCreateInfos: &qci,
            enabledLayerCount: 0,
            ppEnabledLayerNames: ptr::null(),
            enabledExtensionCount: 0,
            ppEnabledExtensionNames: ptr::null(),
            pEnabledFeatures: ptr::null(),
        };
        let mut device = ptr::null_mut();
        assert_eq!(vkCreateDevice(phys, &dci, ptr::null(), &mut device), VK_SUCCESS);
        let mut queue = ptr::null_mut();
        vkGetDeviceQueue(device, 0, 0, &mut queue);

        let cpci = VkCommandPoolCreateInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            queueFamilyIndex: 0,
        };
        let mut cmd_pool = 0;
        assert_eq!(vkCreateCommandPool(device, &cpci, ptr::null(), &mut cmd_pool), VK_SUCCESS);

        let pool_size = VkDescriptorPoolSize {
            ty: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptorCount: 64,
        };
        let dpci = VkDescriptorPoolCreateInfo {
            sType: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            maxSets: 32,
            poolSizeCount: 1,
            pPoolSizes: &pool_size,
        };
        let mut desc_pool = 0;
        assert_eq!(vkCreateDescriptorPool(device, &dpci, ptr::null(), &mut desc_pool), VK_SUCCESS);

        let bindings: [VkDescriptorSetLayoutBinding; 4] = core::array::from_fn(|i| VkDescriptorSetLayoutBinding {
            binding: i as u32,
            descriptorType: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptorCount: 1,
            stageFlags: VK_SHADER_STAGE_COMPUTE_BIT,
            pImmutableSamplers: ptr::null(),
        });
        let dslci = VkDescriptorSetLayoutCreateInfo {
            sType: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            bindingCount: bindings.len() as u32,
            pBindings: bindings.as_ptr(),
        };
        let mut set_layout = 0;
        assert_eq!(vkCreateDescriptorSetLayout(device, &dslci, ptr::null(), &mut set_layout), VK_SUCCESS);

        let pc_range = VkPushConstantRange {
            stageFlags: VK_SHADER_STAGE_COMPUTE_BIT,
            offset: 0,
            size: 128,
        };
        let plci = VkPipelineLayoutCreateInfo {
            sType: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            setLayoutCount: 1,
            pSetLayouts: &set_layout,
            pushConstantRangeCount: 1,
            pPushConstantRanges: &pc_range,
        };
        let mut pipe_layout = 0;
        assert_eq!(vkCreatePipelineLayout(device, &plci, ptr::null(), &mut pipe_layout), VK_SUCCESS);

        Self {
            instance,
            phys,
            device,
            queue,
            mem_props,
            cmd_pool,
            desc_pool,
            set_layout,
            pipe_layout,
        }
    }

    unsafe fn alloc_buffer(&self, bytes: u64, mem_flags: VkFlags, usage: VkFlags) -> (VkBuffer, VkDeviceMemory) {
        let bci = VkBufferCreateInfo {
            sType: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            size: bytes,
            usage,
            sharingMode: 0,
            queueFamilyIndexCount: 0,
            pQueueFamilyIndices: ptr::null(),
        };
        let mut buf = 0;
        assert_eq!(vkCreateBuffer(self.device, &bci, ptr::null(), &mut buf), VK_SUCCESS);
        let mut req = VkMemoryRequirements {
            size: 0,
            alignment: 0,
            memoryTypeBits: 0,
        };
        vkGetBufferMemoryRequirements(self.device, buf, &mut req);
        let mtype = find_mem_type(&self.mem_props, req.memoryTypeBits, mem_flags);
        let flags_info = VkMemoryAllocateFlagsInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
            pNext: ptr::null(),
            flags: VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
            deviceMask: 0,
        };
        let mai = VkMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            pNext: &flags_info as *const _ as *const c_void,
            allocationSize: req.size,
            memoryTypeIndex: mtype,
        };
        let mut mem = 0;
        assert_eq!(vkAllocateMemory(self.device, &mai, ptr::null(), &mut mem), VK_SUCCESS);
        assert_eq!(vkBindBufferMemory(self.device, buf, mem, 0), VK_SUCCESS);
        (buf, mem)
    }

    unsafe fn write_host_u32(&self, mem: VkDeviceMemory, data: &[u32]) {
        let mut ptr_raw = ptr::null_mut();
        assert_eq!(vkMapMemory(self.device, mem, 0, VK_WHOLE_SIZE, 0, &mut ptr_raw), VK_SUCCESS);
        ptr::copy_nonoverlapping(data.as_ptr(), ptr_raw as *mut u32, data.len());
        vkUnmapMemory(self.device, mem);
    }

    unsafe fn read_host_u32(&self, mem: VkDeviceMemory, count: usize) -> Vec<u32> {
        let mut ptr_raw = ptr::null_mut();
        assert_eq!(vkMapMemory(self.device, mem, 0, VK_WHOLE_SIZE, 0, &mut ptr_raw), VK_SUCCESS);
        let out = core::slice::from_raw_parts(ptr_raw as *const u32, count).to_vec();
        vkUnmapMemory(self.device, mem);
        out
    }

    unsafe fn create_pipeline(&self, spv_words: &[u32], spec: Option<&VkSpecializationInfo>) -> (VkShaderModule, VkPipeline) {
        let smci = VkShaderModuleCreateInfo {
            sType: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            codeSize: spv_words.len() * 4,
            pCode: spv_words.as_ptr(),
        };
        let mut shader = 0;
        assert_eq!(vkCreateShaderModule(self.device, &smci, ptr::null(), &mut shader), VK_SUCCESS);
        let main_name = c_name(b"main");
        let cpci = VkComputePipelineCreateInfo {
            sType: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            stage: VkPipelineShaderStageCreateInfo {
                sType: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                pNext: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_COMPUTE_BIT,
                module: shader,
                pName: main_name.as_ptr(),
                pSpecializationInfo: spec.map_or(ptr::null(), |s| s as *const _),
            },
            layout: self.pipe_layout,
            basePipelineHandle: 0,
            basePipelineIndex: -1,
        };
        let mut pipe = 0;
        assert_eq!(vkCreateComputePipelines(self.device, 0, 1, &cpci, ptr::null(), &mut pipe), VK_SUCCESS);
        (shader, pipe)
    }

    unsafe fn dispatch_and_wait(&self, pipe: VkPipeline, bufs: &[(VkBuffer, u64)], push_words: &[u32], groups: [u32; 3]) {
        let dsai = VkDescriptorSetAllocateInfo {
            sType: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            pNext: ptr::null(),
            descriptorPool: self.desc_pool,
            descriptorSetCount: 1,
            pSetLayouts: &self.set_layout,
        };
        let mut dset = 0;
        assert_eq!(vkAllocateDescriptorSets(self.device, &dsai, &mut dset), VK_SUCCESS);
        let infos: Vec<VkDescriptorBufferInfo> = bufs
            .iter()
            .map(|&(buffer, range)| VkDescriptorBufferInfo {
                buffer,
                offset: 0,
                range,
            })
            .collect();
        let writes: Vec<VkWriteDescriptorSet> = infos
            .iter()
            .enumerate()
            .map(|(i, bi)| VkWriteDescriptorSet {
                sType: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                pNext: ptr::null(),
                dstSet: dset,
                dstBinding: i as u32,
                dstArrayElement: 0,
                descriptorCount: 1,
                descriptorType: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                pImageInfo: ptr::null(),
                pBufferInfo: bi,
                pTexelBufferView: ptr::null(),
            })
            .collect();
        vkUpdateDescriptorSets(self.device, writes.len() as u32, writes.as_ptr(), 0, ptr::null());

        let cbai = VkCommandBufferAllocateInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            pNext: ptr::null(),
            commandPool: self.cmd_pool,
            level: 0,
            commandBufferCount: 1,
        };
        let mut cb = ptr::null_mut();
        assert_eq!(vkAllocateCommandBuffers(self.device, &cbai, &mut cb), VK_SUCCESS);
        let cbbi = VkCommandBufferBeginInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            pNext: ptr::null(),
            flags: 0,
            pInheritanceInfo: ptr::null(),
        };
        assert_eq!(vkBeginCommandBuffer(cb, &cbbi), VK_SUCCESS);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, self.pipe_layout, 0, 1, &dset, 0, ptr::null());
        if !push_words.is_empty() {
            vkCmdPushConstants(
                cb,
                self.pipe_layout,
                VK_SHADER_STAGE_COMPUTE_BIT,
                0,
                (push_words.len() * 4) as u32,
                push_words.as_ptr() as *const c_void,
            );
        }
        vkCmdDispatch(cb, groups[0], groups[1], groups[2]);
        assert_eq!(vkEndCommandBuffer(cb), VK_SUCCESS);

        let fci = VkFenceCreateInfo {
            sType: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
        };
        let mut fence = 0;
        assert_eq!(vkCreateFence(self.device, &fci, ptr::null(), &mut fence), VK_SUCCESS);
        let cb_sub = VkCommandBufferSubmitInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
            pNext: ptr::null(),
            commandBuffer: cb,
            deviceMask: 0,
        };
        let sub2 = VkSubmitInfo2 {
            sType: VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
            pNext: ptr::null(),
            flags: 0,
            waitSemaphoreInfoCount: 0,
            pWaitSemaphoreInfos: ptr::null(),
            commandBufferInfoCount: 1,
            pCommandBufferInfos: &cb_sub,
            signalSemaphoreInfoCount: 0,
            pSignalSemaphoreInfos: ptr::null(),
        };
        assert_eq!(vkQueueSubmit2(self.queue, 1, &sub2, fence), VK_SUCCESS);
        assert_eq!(vkWaitForFences(self.device, 1, &fence, VK_TRUE, u64::MAX), VK_SUCCESS);
        vkDestroyFence(self.device, fence, ptr::null());
        vkFreeCommandBuffers(self.device, self.cmd_pool, 1, &cb);
    }
}

impl Drop for VkHarness {
    fn drop(&mut self) {
        unsafe {
            vkDestroyPipelineLayout(self.device, self.pipe_layout, ptr::null());
            vkDestroyDescriptorSetLayout(self.device, self.set_layout, ptr::null());
            vkDestroyDescriptorPool(self.device, self.desc_pool, ptr::null());
            vkDestroyCommandPool(self.device, self.cmd_pool, ptr::null());
            vkDestroyDevice(self.device, ptr::null());
            vkDestroyInstance(self.instance, ptr::null());
        }
    }
}

#[test]
fn vk_icd_negotiation_and_proc_addrs() {
    unsafe {
        let mut ver = 7u32;
        assert_eq!(vk_icdNegotiateLoaderICDInterfaceVersion(&mut ver), VK_SUCCESS);
        assert_eq!(ver, SATIN_ICD_INTERFACE_VERSION);

        let mut api = 0u32;
        assert_eq!(vkEnumerateInstanceVersion(&mut api), VK_SUCCESS);
        assert_eq!(api, VK_API_VERSION_1_3);

        for name in [
            b"vkCreateInstance\0".as_slice(),
            b"vkEnumeratePhysicalDevices\0".as_slice(),
            b"vkGetPhysicalDeviceFeatures2\0".as_slice(),
            b"vkGetPhysicalDeviceProperties2\0".as_slice(),
            b"vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR\0".as_slice(),
            b"vkCreateComputePipelines\0".as_slice(),
            b"vkQueueSubmit2\0".as_slice(),
            b"vkGetBufferDeviceAddress\0".as_slice(),
        ] {
            assert!(vk_icdGetInstanceProcAddr(ptr::null_mut(), name.as_ptr() as *const c_char).is_some());
        }

        let h = VkHarness::new();
        let fn_ptr = vkGetDeviceProcAddr(h.device, b"vkCmdDispatch\0".as_ptr() as *const c_char);
        assert!(fn_ptr.is_some());
        assert!(vkGetDeviceProcAddr(h.device, b"vkCreateInstance\0".as_ptr() as *const c_char).is_none());
    }
}

#[test]
fn vk_physical_device_v4_v5_features_and_properties() {
    unsafe {
        let h = VkHarness::new();

        let mut coop_feat = VkPhysicalDeviceCooperativeMatrixFeaturesKHR {
            sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
            pNext: ptr::null_mut(),
            cooperativeMatrix: 0,
            cooperativeMatrixRobustBufferAccess: 0,
        };
        let mut v13_feat = VkPhysicalDeviceVulkan13Features {
            sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
            pNext: &mut coop_feat as *mut _ as *mut c_void,
            robustImageAccess: 0,
            inlineUniformBlock: 0,
            descriptorBindingInlineUniformBlockUpdateAfterBind: 0,
            pipelineCreationCacheControl: 0,
            privateData: 0,
            shaderDemoteToHelperInvocation: 0,
            shaderTerminateInvocation: 0,
            subgroupSizeControl: 0,
            computeFullSubgroups: 0,
            synchronization2: 0,
            textureCompressionASTC_HDR: 0,
            shaderZeroInitializeWorkgroupMemory: 0,
            dynamicRendering: 0,
            shaderIntegerDotProduct: 0,
            maintenance4: 0,
        };
        let mut v12_feat = VkPhysicalDeviceVulkan12Features {
            sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
            pNext: &mut v13_feat as *mut _ as *mut c_void,
            samplerMirrorClampToEdge: 0,
            drawIndirectCount: 0,
            storageBuffer8BitAccess: 0,
            uniformAndStorageBuffer8BitAccess: 0,
            storagePushConstant8: 0,
            shaderBufferInt64Atomics: 0,
            shaderSharedInt64Atomics: 0,
            shaderFloat16: 0,
            shaderInt8: 0,
            descriptorIndexing: 0,
            shaderInputAttachmentArrayDynamicIndexing: 0,
            shaderUniformTexelBufferArrayDynamicIndexing: 0,
            shaderStorageTexelBufferArrayDynamicIndexing: 0,
            shaderUniformBufferArrayNonUniformIndexing: 0,
            shaderSampledImageArrayNonUniformIndexing: 0,
            shaderStorageBufferArrayNonUniformIndexing: 0,
            shaderStorageImageArrayNonUniformIndexing: 0,
            shaderInputAttachmentArrayNonUniformIndexing: 0,
            shaderUniformTexelBufferArrayNonUniformIndexing: 0,
            shaderStorageTexelBufferArrayNonUniformIndexing: 0,
            descriptorBindingUniformBufferUpdateAfterBind: 0,
            descriptorBindingSampledImageUpdateAfterBind: 0,
            descriptorBindingStorageImageUpdateAfterBind: 0,
            descriptorBindingStorageBufferUpdateAfterBind: 0,
            descriptorBindingUniformTexelBufferUpdateAfterBind: 0,
            descriptorBindingStorageTexelBufferUpdateAfterBind: 0,
            descriptorBindingUpdateUnusedWhilePending: 0,
            descriptorBindingPartiallyBound: 0,
            descriptorBindingVariableDescriptorCount: 0,
            runtimeDescriptorArray: 0,
            samplerFilterMinmax: 0,
            scalarBlockLayout: 0,
            imagelessFramebuffer: 0,
            uniformBufferStandardLayout: 0,
            shaderSubgroupExtendedTypes: 0,
            separateDepthStencilLayouts: 0,
            hostQueryReset: 0,
            timelineSemaphore: 0,
            bufferDeviceAddress: 0,
            bufferDeviceAddressCaptureReplay: 0,
            bufferDeviceAddressMultiDevice: 0,
            vulkanMemoryModel: 0,
            vulkanMemoryModelDeviceScope: 0,
            vulkanMemoryModelAvailabilityVisibilityChains: 0,
            shaderOutputViewportIndex: 0,
            shaderOutputLayer: 0,
            subgroupBroadcastDynamicId: 0,
        };
        let mut f16_bits = VkPhysicalDevice16BitStorageFeatures {
            sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES,
            pNext: &mut v12_feat as *mut _ as *mut c_void,
            storageBuffer16BitAccess: 0,
            uniformAndStorageBuffer16BitAccess: 0,
            storagePushConstant16: 0,
            storageInputOutput16: 0,
        };
        let mut f2 = VkPhysicalDeviceFeatures2 {
            sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
            pNext: &mut f16_bits as *mut _ as *mut c_void,
            features: VkPhysicalDeviceFeatures::default(),
        };
        vkGetPhysicalDeviceFeatures2(h.phys, &mut f2);
        assert_eq!(f16_bits.storageBuffer16BitAccess, VK_TRUE);
        assert_eq!(v12_feat.storageBuffer8BitAccess, VK_TRUE);
        assert_eq!(v12_feat.shaderFloat16, VK_TRUE);
        assert_eq!(v12_feat.shaderInt8, VK_TRUE);
        assert_eq!(v12_feat.bufferDeviceAddress, VK_TRUE);
        assert_eq!(v12_feat.timelineSemaphore, VK_TRUE);
        assert_eq!(v13_feat.synchronization2, VK_TRUE);
        assert_eq!(v13_feat.shaderIntegerDotProduct, VK_TRUE);
        assert_eq!(coop_feat.cooperativeMatrix, VK_TRUE);

        let mut subgroup = VkPhysicalDeviceSubgroupProperties {
            sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
            pNext: ptr::null_mut(),
            subgroupSize: 0,
            supportedStages: 0,
            supportedOperations: 0,
            quadOperationsInAllStages: 0,
        };
        let mut p2 = VkPhysicalDeviceProperties2 {
            sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
            pNext: &mut subgroup as *mut _ as *mut c_void,
            properties: VkPhysicalDeviceProperties {
                apiVersion: 0,
                driverVersion: 0,
                vendorID: 0,
                deviceID: 0,
                deviceType: 0,
                deviceName: [0; 256],
                pipelineCacheUUID: [0; 16],
                limits: VkPhysicalDeviceLimits::default(),
                sparseProperties: VkPhysicalDeviceSparseProperties::default(),
            },
        };
        vkGetPhysicalDeviceProperties2(h.phys, &mut p2);
        assert_eq!(p2.properties.vendorID, 0x10de);
        assert_eq!(p2.properties.deviceID, 0x24dd);
        assert_eq!(subgroup.subgroupSize, 32);
        assert_ne!(subgroup.supportedOperations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT, 0);

        let mut coop_n = 0u32;
        assert_eq!(vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(h.phys, &mut coop_n, ptr::null_mut()), VK_SUCCESS);
        assert!(coop_n >= 1);

        let mut budget = VkPhysicalDeviceMemoryBudgetPropertiesEXT {
            sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT,
            pNext: ptr::null_mut(),
            heapBudget: [0; 16],
            heapUsage: [0; 16],
        };
        let mut mp2 = VkPhysicalDeviceMemoryProperties2 {
            sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,
            pNext: &mut budget as *mut _ as *mut c_void,
            memoryProperties: VkPhysicalDeviceMemoryProperties::default(),
        };
        vkGetPhysicalDeviceMemoryProperties2(h.phys, &mut mp2);
        assert_eq!(mp2.memoryProperties.memoryHeapCount, 2);
        assert_eq!(budget.heapBudget[0], 8 * 1024 * 1024 * 1024);
        assert_eq!(budget.heapBudget[1], 2 * 1024 * 1024 * 1024);
    }
}

#[test]
fn vk_multislab_vram_sysmem_and_bda() {
    unsafe {
        let h = VkHarness::new();
        // Allocate two 12 MiB buffers in Sysmem (>16 MiB total -> forces 2nd slab!)
        let (b1, m1) = h.alloc_buffer(12 * 1024 * 1024, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0);
        let (b2, m2) = h.alloc_buffer(12 * 1024 * 1024, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0);
        let (bv, mv) = h.alloc_buffer(4 * 1024 * 1024, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);

        let a1 = vkGetBufferDeviceAddress(
            h.device,
            &VkBufferDeviceAddressInfo {
                sType: VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
                pNext: ptr::null(),
                buffer: b1,
            },
        );
        let a2 = vkGetBufferDeviceAddress(
            h.device,
            &VkBufferDeviceAddressInfo {
                sType: VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
                pNext: ptr::null(),
                buffer: b2,
            },
        );
        assert!(a1 >= 0x1_2000_0000);
        assert_ne!(a1, a2);

        let budget = device_memory_budget(h.device).unwrap();
        assert!(budget.heap_usage[1] >= 24 * 1024 * 1024);
        assert!(budget.heap_usage[0] >= 4 * 1024 * 1024);

        let (_, slabs, _) = device_backend_stats(h.device).unwrap();
        assert!(slabs >= 3, "expected at least 2 sysmem slabs + 1 vram slab, got {slabs}");

        vkDestroyBuffer(h.device, bv, ptr::null());
        vkFreeMemory(h.device, mv, ptr::null());
        vkDestroyBuffer(h.device, b2, ptr::null());
        vkFreeMemory(h.device, m2, ptr::null());
        vkDestroyBuffer(h.device, b1, ptr::null());
        vkFreeMemory(h.device, m1, ptr::null());
    }
}

#[test]
fn vk_specialization_constants_copy_fill_timestamps_and_timeline() {
    unsafe {
        let h = VkHarness::new();

        // Build SPIR-V shader: out[i] = in[i] + SPEC_ADD (OpSpecConstant SpecId=7)
        let mut b = Builder::new();
        let main = b.id();
        let gid = b.id();
        b.head(op::CAPABILITY, &[1]);
        b.head(op::MEMORY_MODEL, &[0, 1]);
        let mut ep = vec![EXEC_MODEL_GL_COMPUTE, main];
        ep.extend(string_words("main"));
        ep.push(gid);
        b.head(op::ENTRY_POINT, &ep);
        b.head(op::EXECUTION_MODE, &[main, EXEC_MODE_LOCAL_SIZE, 64, 1, 1]);
        b.deco(op::DECORATE, &[gid, deco::BUILT_IN, builtin::GLOBAL_INVOCATION_ID]);

        let void = b.ty(op::TYPE_VOID, &[]);
        let fnty = b.ty(op::TYPE_FUNCTION, &[void]);
        let uint = b.ty(op::TYPE_INT, &[32, 0]);
        let boolean = b.ty(op::TYPE_BOOL, &[]);
        let v3 = b.ty(op::TYPE_VECTOR, &[uint, 3]);
        let ptr_in_v3 = b.ty(op::TYPE_POINTER, &[storage::INPUT, v3]);
        let ptr_in_u = b.ty(op::TYPE_POINTER, &[storage::INPUT, uint]);
        b.global(op::VARIABLE, &[ptr_in_v3, gid, storage::INPUT]);

        let rta = b.ty(op::TYPE_RUNTIME_ARRAY, &[uint]);
        b.deco(op::DECORATE, &[rta, deco::ARRAY_STRIDE, 4]);
        let st = b.ty(op::TYPE_STRUCT, &[rta]);
        b.deco(op::DECORATE, &[st, deco::BLOCK]);
        b.deco(op::MEMBER_DECORATE, &[st, 0, deco::OFFSET, 0]);
        let ptr_sb_st = b.ty(op::TYPE_POINTER, &[storage::STORAGE_BUFFER, st]);
        let ptr_sb_u = b.ty(op::TYPE_POINTER, &[storage::STORAGE_BUFFER, uint]);

        let make_sb = |b: &mut Builder, binding: u32| -> u32 {
            let var = b.id();
            b.global(op::VARIABLE, &[ptr_sb_st, var, storage::STORAGE_BUFFER]);
            b.deco(op::DECORATE, &[var, deco::DESCRIPTOR_SET, 0]);
            b.deco(op::DECORATE, &[var, deco::BINDING, binding]);
            var
        };
        let buf_in = make_sb(&mut b, 0);
        let buf_out = make_sb(&mut b, 1);

        let c0 = b.constant(uint, 0);
        let c64 = b.constant(uint, 64);
        let spec_add = b.id();
        // OpSpecConstant = 50, SpecId = 1
        b.deco(op::DECORATE, &[spec_add, 1, 7]);
        b.head(50, &[uint, spec_add, 1]); // default 1

        b.code(op::FUNCTION, &[void, main, 0, fnty]);
        let l0 = b.id();
        b.code(op::LABEL, &[l0]);
        let pg = b.val(op::ACCESS_CHAIN, ptr_in_u, &[gid, c0]);
        let i = b.val(op::LOAD, uint, &[pg]);
        let oob = b.val(op::U_GREATER_THAN_EQUAL, boolean, &[i, c64]);
        let lr = b.id();
        let lb = b.id();
        b.code(op::SELECTION_MERGE, &[lb, 0]);
        b.code(op::BRANCH_CONDITIONAL, &[oob, lr, lb]);
        b.code(op::LABEL, &[lr]);
        b.code(op::RETURN, &[]);
        b.code(op::LABEL, &[lb]);
        let pi = b.val(op::ACCESS_CHAIN, ptr_sb_u, &[buf_in, c0, i]);
        let vi = b.val(op::LOAD, uint, &[pi]);
        let sum = b.val(op::I_ADD, uint, &[vi, spec_add]);
        let po = b.val(op::ACCESS_CHAIN, ptr_sb_u, &[buf_out, c0, i]);
        b.code(op::STORE, &[po, sum]);
        b.code(op::RETURN, &[]);
        b.code(op::FUNCTION_END, &[]);
        let spv = b.finish();

        let spec_val = 42u32;
        let entry = VkSpecializationMapEntry {
            constantID: 7,
            offset: 0,
            size: 4,
        };
        let spec_info = VkSpecializationInfo {
            mapEntryCount: 1,
            pMapEntries: &entry,
            dataSize: 4,
            pData: &spec_val as *const _ as *const c_void,
        };
        let (shader, pipe) = h.create_pipeline(&spv, Some(&spec_info));

        let (b_host, m_host) = h.alloc_buffer(256, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0);
        let (b_vram_in, m_vram_in) = h.alloc_buffer(256, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
        let (b_vram_out, m_vram_out) = h.alloc_buffer(256, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
        let (b_readback, m_readback) = h.alloc_buffer(256, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0);

        let host_words: Vec<u32> = (0..64).collect();
        h.write_host_u32(m_host, &host_words);

        let qpci = VkQueryPoolCreateInfo {
            sType: VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            queryType: VK_QUERY_TYPE_TIMESTAMP,
            queryCount: 2,
            pipelineStatistics: 0,
        };
        let mut qpool = 0;
        assert_eq!(vkCreateQueryPool(h.device, &qpci, ptr::null(), &mut qpool), VK_SUCCESS);

        let stci = VkSemaphoreTypeCreateInfo {
            sType: VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
            pNext: ptr::null(),
            semaphoreType: VK_SEMAPHORE_TYPE_TIMELINE,
            initialValue: 10,
        };
        let sci = VkSemaphoreCreateInfo {
            sType: VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
            pNext: &stci as *const _ as *const c_void,
            flags: 0,
        };
        let mut sem = 0;
        assert_eq!(vkCreateSemaphore(h.device, &sci, ptr::null(), &mut sem), VK_SUCCESS);

        let dsai = VkDescriptorSetAllocateInfo {
            sType: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            pNext: ptr::null(),
            descriptorPool: h.desc_pool,
            descriptorSetCount: 1,
            pSetLayouts: &h.set_layout,
        };
        let mut dset = 0;
        assert_eq!(vkAllocateDescriptorSets(h.device, &dsai, &mut dset), VK_SUCCESS);
        let bi0 = VkDescriptorBufferInfo { buffer: b_vram_in, offset: 0, range: 256 };
        let bi1 = VkDescriptorBufferInfo { buffer: b_vram_out, offset: 0, range: 256 };
        let writes = [
            VkWriteDescriptorSet {
                sType: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                pNext: ptr::null(),
                dstSet: dset,
                dstBinding: 0,
                dstArrayElement: 0,
                descriptorCount: 1,
                descriptorType: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                pImageInfo: ptr::null(),
                pBufferInfo: &bi0,
                pTexelBufferView: ptr::null(),
            },
            VkWriteDescriptorSet {
                sType: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                pNext: ptr::null(),
                dstSet: dset,
                dstBinding: 1,
                dstArrayElement: 0,
                descriptorCount: 1,
                descriptorType: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                pImageInfo: ptr::null(),
                pBufferInfo: &bi1,
                pTexelBufferView: ptr::null(),
            },
        ];
        vkUpdateDescriptorSets(h.device, 2, writes.as_ptr(), 0, ptr::null());

        let mut cb = ptr::null_mut();
        assert_eq!(
            vkAllocateCommandBuffers(
                h.device,
                &VkCommandBufferAllocateInfo {
                    sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                    pNext: ptr::null(),
                    commandPool: h.cmd_pool,
                    level: 0,
                    commandBufferCount: 1,
                },
                &mut cb,
            ),
            VK_SUCCESS
        );
        assert_eq!(
            vkBeginCommandBuffer(
                cb,
                &VkCommandBufferBeginInfo {
                    sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                    pNext: ptr::null(),
                    flags: 0,
                    pInheritanceInfo: ptr::null(),
                },
            ),
            VK_SUCCESS
        );
        vkCmdResetQueryPool(cb, qpool, 0, 2);
        vkCmdWriteTimestamp(cb, VK_SHADER_STAGE_COMPUTE_BIT, qpool, 0);
        vkCmdCopyBuffer(cb, b_host, b_vram_in, 1, &VkBufferCopy { srcOffset: 0, dstOffset: 0, size: 256 });
        vkCmdFillBuffer(cb, b_vram_out, 0, 256, 0xdead_beef);
        vkCmdPipelineBarrier(cb, 0, 0, 0, 0, ptr::null(), 0, ptr::null(), 0, ptr::null());
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, h.pipe_layout, 0, 1, &dset, 0, ptr::null());
        vkCmdDispatch(cb, 1, 1, 1);
        vkCmdPipelineBarrier(cb, 0, 0, 0, 0, ptr::null(), 0, ptr::null(), 0, ptr::null());
        vkCmdCopyBuffer(cb, b_vram_out, b_readback, 1, &VkBufferCopy { srcOffset: 0, dstOffset: 0, size: 256 });
        vkCmdWriteTimestamp(cb, VK_SHADER_STAGE_COMPUTE_BIT, qpool, 1);
        assert_eq!(vkEndCommandBuffer(cb), VK_SUCCESS);

        let wait_info = VkSemaphoreSubmitInfo {
            sType: VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
            pNext: ptr::null(),
            semaphore: sem,
            value: 10,
            stageMask: 0,
            deviceIndex: 0,
        };
        let sig_info = VkSemaphoreSubmitInfo {
            sType: VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
            pNext: ptr::null(),
            semaphore: sem,
            value: 11,
            stageMask: 0,
            deviceIndex: 0,
        };
        let cb_info = VkCommandBufferSubmitInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
            pNext: ptr::null(),
            commandBuffer: cb,
            deviceMask: 0,
        };
        let sub2 = VkSubmitInfo2 {
            sType: VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
            pNext: ptr::null(),
            flags: 0,
            waitSemaphoreInfoCount: 1,
            pWaitSemaphoreInfos: &wait_info,
            commandBufferInfoCount: 1,
            pCommandBufferInfos: &cb_info,
            signalSemaphoreInfoCount: 1,
            pSignalSemaphoreInfos: &sig_info,
        };
        assert_eq!(vkQueueSubmit2(h.queue, 1, &sub2, 0), VK_SUCCESS);

        let mut ctr = 0u64;
        assert_eq!(vkGetSemaphoreCounterValue(h.device, sem, &mut ctr), VK_SUCCESS);
        assert_eq!(ctr, 11);

        let got = h.read_host_u32(m_readback, 64);
        for (i, &v) in got.iter().enumerate() {
            assert_eq!(v, i as u32 + 42, "spec const result mismatch at {i}");
        }

        let mut ts = [0u64; 2];
        assert_eq!(
            vkGetQueryPoolResults(
                h.device,
                qpool,
                0,
                2,
                16,
                ts.as_mut_ptr() as *mut c_void,
                8,
                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT,
            ),
            VK_SUCCESS
        );
        assert!(ts[1] > ts[0], "timestamp should advance across GPU dispatch: {:?}", ts);

        vkDestroySemaphore(h.device, sem, ptr::null());
        vkDestroyQueryPool(h.device, qpool, ptr::null());
        vkDestroyPipeline(h.device, pipe, ptr::null());
        vkDestroyShaderModule(h.device, shader, ptr::null());
        vkDestroyBuffer(h.device, b_readback, ptr::null());
        vkFreeMemory(h.device, m_readback, ptr::null());
        vkDestroyBuffer(h.device, b_vram_out, ptr::null());
        vkFreeMemory(h.device, m_vram_out, ptr::null());
        vkDestroyBuffer(h.device, b_vram_in, ptr::null());
        vkFreeMemory(h.device, m_vram_in, ptr::null());
        vkDestroyBuffer(h.device, b_host, ptr::null());
        vkFreeMemory(h.device, m_host, ptr::null());
    }
}

fn words_le(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[test]
fn vk_zebra_q4k_matmul_rmsnorm_rope_softmax_swiglu_end_to_end() {
    unsafe {
        let h = VkHarness::new();

        // 1. RMSNorm via Vulkan C-ABI
        {
            let spv = sex_bobbin::spirv::words_from_bytes(include_bytes!("zebra/rms_norm.spv")).unwrap();
            let (sh, pipe) = h.create_pipeline(&spv, None);
            let x = words_le(include_bytes!("zebra/rms_norm.x.in.bin"));
            let w = words_le(include_bytes!("zebra/rms_norm.w.in.bin"));
            let want = words_le(include_bytes!("zebra/rms_norm.out.bin"));
            let (bx, mx) = h.alloc_buffer((x.len() * 4) as u64, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0);
            let (bw, mw) = h.alloc_buffer((w.len() * 4) as u64, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0);
            let (by, my) = h.alloc_buffer((x.len() * 4) as u64, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0);
            h.write_host_u32(mx, &x);
            h.write_host_u32(mw, &w);
            h.dispatch_and_wait(
                pipe,
                &[(bx, (x.len() * 4) as u64), (bw, (w.len() * 4) as u64), (by, (x.len() * 4) as u64)],
                &[1000, 1e-5f32.to_bits()],
                [2, 1, 1],
            );
            let got = h.read_host_u32(my, x.len());
            for i in 0..got.len() {
                let (g, wt) = (f32::from_bits(got[i]), f32::from_bits(want[i]));
                let err = (g - wt).abs() / wt.abs().max(1e-3);
                assert!(err <= 1e-5, "rms_norm[{i}]: {g} vs {wt}");
            }
            vkDestroyPipeline(h.device, pipe, ptr::null());
            vkDestroyShaderModule(h.device, sh, ptr::null());
            for (b, m) in [(bx, mx), (bw, mw), (by, my)] {
                vkDestroyBuffer(h.device, b, ptr::null());
                vkFreeMemory(h.device, m, ptr::null());
            }
        }

        // 2. Q4_K MatVec via Vulkan C-ABI
        {
            let spv = sex_bobbin::spirv::words_from_bytes(include_bytes!("zebra/matvec_q4k.spv")).unwrap();
            let (sh, pipe) = h.create_pipeline(&spv, None);
            let w = words_le(include_bytes!("zebra/matvec_q4k.w.in.bin"));
            let x = words_le(include_bytes!("zebra/matvec_q4k.x.in.bin"));
            let want = words_le(include_bytes!("zebra/matvec_q4k.out.bin"));
            let (bw, mw) = h.alloc_buffer((w.len() * 4) as u64, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0);
            let (bx, mx) = h.alloc_buffer((x.len() * 4) as u64, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0);
            let (bo, mo) = h.alloc_buffer(256, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0);
            h.write_host_u32(mw, &w);
            h.write_host_u32(mx, &x);
            h.dispatch_and_wait(
                pipe,
                &[(bw, (w.len() * 4) as u64), (bx, (x.len() * 4) as u64), (bo, 24)],
                &[512, 6],
                [2, 1, 1],
            );
            let got = h.read_host_u32(mo, 6);
            for i in 0..6 {
                let (g, wt) = (f32::from_bits(got[i]), f32::from_bits(want[i]));
                let err = (g - wt).abs() / wt.abs().max(1e-3);
                assert!(err <= 1e-5, "matvec_q4k[{i}]: {g} vs {wt}");
            }
            vkDestroyPipeline(h.device, pipe, ptr::null());
            vkDestroyShaderModule(h.device, sh, ptr::null());
            for (b, m) in [(bw, mw), (bx, mx), (bo, mo)] {
                vkDestroyBuffer(h.device, b, ptr::null());
                vkFreeMemory(h.device, m, ptr::null());
            }
        }

        // 3. RoPE via Vulkan C-ABI
        {
            let spv = sex_bobbin::spirv::words_from_bytes(include_bytes!("zebra/rope.spv")).unwrap();
            let (sh, pipe) = h.create_pipeline(&spv, None);
            let x = words_le(include_bytes!("zebra/rope.x.in.bin"));
            let freq = words_le(include_bytes!("zebra/rope.freq.bin"));
            let want = words_le(include_bytes!("zebra/rope.mode0.out.bin"));
            let (bx, mx) = h.alloc_buffer((x.len() * 4) as u64, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0);
            let (bf, mf) = h.alloc_buffer((freq.len() * 4) as u64, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0);
            h.write_host_u32(mx, &x);
            h.write_host_u32(mf, &freq);
            h.dispatch_and_wait(
                pipe,
                &[(bx, (x.len() * 4) as u64), (bf, (freq.len() * 4) as u64)],
                &[4, 64, 64, 37, 0],
                [2, 1, 1],
            );
            let got = h.read_host_u32(mx, x.len());
            for i in 0..x.len() {
                let (g, wt) = (f32::from_bits(got[i]), f32::from_bits(want[i]));
                assert!((g - wt).abs() <= 1e-5, "rope[{i}]: {g} vs {wt}");
            }
            vkDestroyPipeline(h.device, pipe, ptr::null());
            vkDestroyShaderModule(h.device, sh, ptr::null());
            for (b, m) in [(bx, mx), (bf, mf)] {
                vkDestroyBuffer(h.device, b, ptr::null());
                vkFreeMemory(h.device, m, ptr::null());
            }
        }

        // 4. Fused SwiGLU via Bobbin tensor::swiglu_spv + Vulkan C-ABI
        {
            let spv = tensor::swiglu_spv(64);
            let (sh, pipe) = h.create_pipeline(&spv, None);
            let gate: Vec<u32> = (0..64).map(|i| ((i as f32 - 32.0) * 0.1).to_bits()).collect();
            let up: Vec<u32> = (0..64).map(|i| (1.0 + (i as f32) * 0.05).to_bits()).collect();
            let (bg, mg) = h.alloc_buffer(256, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0);
            let (bu, mu) = h.alloc_buffer(256, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0);
            let (bo, mo) = h.alloc_buffer(256, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0);
            h.write_host_u32(mg, &gate);
            h.write_host_u32(mu, &up);
            h.dispatch_and_wait(pipe, &[(bg, 256), (bu, 256), (bo, 256)], &[64], [1, 1, 1]);
            let got = h.read_host_u32(mo, 64);
            for i in 0..64 {
                let gv = f32::from_bits(gate[i]);
                let uv = f32::from_bits(up[i]);
                let want = (gv / (1.0 + (-gv).exp())) * uv;
                let g = f32::from_bits(got[i]);
                assert!((g - want).abs() <= 1e-4, "swiglu[{i}]: {g} vs {want}");
            }
            vkDestroyPipeline(h.device, pipe, ptr::null());
            vkDestroyShaderModule(h.device, sh, ptr::null());
            for (b, m) in [(bg, mg), (bu, mu), (bo, mo)] {
                vkDestroyBuffer(h.device, b, ptr::null());
                vkFreeMemory(h.device, m, ptr::null());
            }
        }

        // 5. Softmax via Vulkan C-ABI
        {
            let spv = sex_bobbin::spirv::words_from_bytes(include_bytes!("zebra/softmax.spv")).unwrap();
            let (sh, pipe) = h.create_pipeline(&spv, None);
            let s = words_le(include_bytes!("zebra/softmax.in.bin"));
            let want = words_le(include_bytes!("zebra/softmax.out.bin"));
            let (bs, ms) = h.alloc_buffer((s.len() * 4) as u64, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0);
            h.write_host_u32(ms, &s);
            h.dispatch_and_wait(pipe, &[(bs, (s.len() * 4) as u64)], &[700, 768], [3, 1, 1]);
            let got = h.read_host_u32(ms, s.len());
            for i in 0..got.len() {
                let (g, wt) = (f32::from_bits(got[i]), f32::from_bits(want[i]));
                let err = (g - wt).abs() / wt.abs().max(1e-3);
                assert!(err <= 1e-5, "softmax[{i}]: {g} vs {wt}");
            }
            vkDestroyPipeline(h.device, pipe, ptr::null());
            vkDestroyShaderModule(h.device, sh, ptr::null());
            vkDestroyBuffer(h.device, bs, ptr::null());
            vkFreeMemory(h.device, ms, ptr::null());
        }

        // 6. GQA attention score (head_dim=128) via Bobbin tensor::gqa_attention_score_spv
        {
            let spv = tensor::gqa_attention_score_spv();
            let (sh, pipe) = h.create_pipeline(&spv, None);
            let heads = 4usize;
            let kv_heads = 2usize;
            let hd = 128usize;
            let q: Vec<f32> = (0..heads * hd).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
            let k: Vec<f32> = (0..kv_heads * hd).map(|i| ((i % 11) as f32 - 5.0) * 0.1).collect();
            let q_u32: Vec<u32> = q.iter().map(|v| v.to_bits()).collect();
            let k_u32: Vec<u32> = k.iter().map(|v| v.to_bits()).collect();
            let (bq, mq) = h.alloc_buffer((q.len() * 4) as u64, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0);
            let (bk, mk) = h.alloc_buffer((k.len() * 4) as u64, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0);
            let (bo, mo) = h.alloc_buffer(256, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0);
            h.write_host_u32(mq, &q_u32);
            h.write_host_u32(mk, &k_u32);
            let scale = 1.0f32 / (hd as f32).sqrt();
            h.dispatch_and_wait(
                pipe,
                &[(bq, (q.len() * 4) as u64), (bk, (k.len() * 4) as u64), (bo, 256)],
                &[(heads / kv_heads) as u32, scale.to_bits()],
                [heads as u32, 1, 1],
            );
            let got = h.read_host_u32(mo, heads);
            for head in 0..heads {
                let kh = head / (heads / kv_heads);
                let dot: f32 = (0..hd).map(|d| q[head * hd + d] * k[kh * hd + d]).sum();
                let want = dot * scale;
                let g = f32::from_bits(got[head]);
                assert!((g - want).abs() <= 1e-4, "gqa[{head}]: {g} vs {want}");
            }
            vkDestroyPipeline(h.device, pipe, ptr::null());
            vkDestroyShaderModule(h.device, sh, ptr::null());
            for (b, m) in [(bq, mq), (bk, mk), (bo, mo)] {
                vkDestroyBuffer(h.device, b, ptr::null());
                vkFreeMemory(h.device, m, ptr::null());
            }
        }
    }
}

#[test]
fn vk_1500_dispatches_and_copies_zero_internal_heap_leak() {
    // 1. Verify PendingInternalTracker retires every 4 KiB push/fence block across 1,500 cycles on a 4 MiB heap.
    let mut heap = DynamicHeap::new(Kind::Sysmem, 0x1_2000_0000, 4 * 1024 * 1024);
    let mut tracker = PendingInternalTracker::default();
    for pt in 1..=1500u64 {
        let pb_va = heap.alloc(4096, 256).expect("alloc pb_va without OOM");
        let fence_va = heap.alloc(256, 256).expect("alloc fence_va without OOM");
        tracker.push(pt, pb_va, 4096);
        tracker.push(pt, fence_va, 256);
        if pt >= 8 {
            tracker.reclaim(pt - 7, &mut heap);
        }
    }
    tracker.reclaim(1500, &mut heap);
    assert!(tracker.is_empty());
    assert_eq!(heap.used(), 0);

    // 2. Verify 1,500 real Vulkan dispatches + 1,500 buffer copies via vk* C-ABI do not leak internal_heap.
    unsafe {
        let h = VkHarness::new();
        assert_eq!(vkDeviceWaitIdle(h.device), VK_SUCCESS);

        let spv = samples::vector_add();
        let (sh, pipe) = h.create_pipeline(&spv, None);
        let (ba, ma) = h.alloc_buffer(256, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0);
        let (bb, mb) = h.alloc_buffer(256, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0);
        let (bc, mc) = h.alloc_buffer(256, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
        let (bd, md) = h.alloc_buffer(256, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0);
        h.write_host_u32(ma, &[1u32; 64]);
        h.write_host_u32(mb, &[2u32; 64]);

        let baseline_used = device_internal_heap_used(h.device).unwrap();
        let mut cb = ptr::null_mut();
        assert_eq!(
            vkAllocateCommandBuffers(
                h.device,
                &VkCommandBufferAllocateInfo {
                    sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                    pNext: ptr::null(),
                    commandPool: h.cmd_pool,
                    level: 0,
                    commandBufferCount: 1,
                },
                &mut cb,
            ),
            VK_SUCCESS
        );
        let mut dset = 0;
        assert_eq!(
            vkAllocateDescriptorSets(
                h.device,
                &VkDescriptorSetAllocateInfo {
                    sType: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                    pNext: ptr::null(),
                    descriptorPool: h.desc_pool,
                    descriptorSetCount: 1,
                    pSetLayouts: &h.set_layout,
                },
                &mut dset,
            ),
            VK_SUCCESS
        );
        let infos = [
            VkDescriptorBufferInfo { buffer: ba, offset: 0, range: 256 },
            VkDescriptorBufferInfo { buffer: bb, offset: 0, range: 256 },
            VkDescriptorBufferInfo { buffer: bc, offset: 0, range: 256 },
        ];
        let writes: [VkWriteDescriptorSet; 3] = core::array::from_fn(|i| VkWriteDescriptorSet {
            sType: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            pNext: ptr::null(),
            dstSet: dset,
            dstBinding: i as u32,
            dstArrayElement: 0,
            descriptorCount: 1,
            descriptorType: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            pImageInfo: ptr::null(),
            pBufferInfo: &infos[i],
            pTexelBufferView: ptr::null(),
        });
        vkUpdateDescriptorSets(h.device, 3, writes.as_ptr(), 0, ptr::null());

        let mut fence = 0;
        assert_eq!(
            vkCreateFence(
                h.device,
                &VkFenceCreateInfo {
                    sType: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
                    pNext: ptr::null(),
                    flags: 0,
                },
                ptr::null(),
                &mut fence,
            ),
            VK_SUCCESS
        );

        let n_words = 64u32;
        for _ in 0..1500 {
            assert_eq!(vkResetFences(h.device, 1, &fence), VK_SUCCESS);
            assert_eq!(vkResetCommandBuffer(cb, 0), VK_SUCCESS);
            assert_eq!(
                vkBeginCommandBuffer(
                    cb,
                    &VkCommandBufferBeginInfo {
                        sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                        pNext: ptr::null(),
                        flags: 0,
                        pInheritanceInfo: ptr::null(),
                    },
                ),
                VK_SUCCESS
            );
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, h.pipe_layout, 0, 1, &dset, 0, ptr::null());
            vkCmdPushConstants(
                cb,
                h.pipe_layout,
                VK_SHADER_STAGE_COMPUTE_BIT,
                0,
                4,
                &n_words as *const _ as *const c_void,
            );
            vkCmdDispatch(cb, 1, 1, 1);
            vkCmdPipelineBarrier(cb, 0x800, 0x800, 0, 0, ptr::null(), 0, ptr::null(), 0, ptr::null());
            vkCmdCopyBuffer(
                cb,
                bc,
                bd,
                1,
                &VkBufferCopy {
                    srcOffset: 0,
                    dstOffset: 0,
                    size: 256,
                },
            );
            assert_eq!(vkEndCommandBuffer(cb), VK_SUCCESS);
            let sub = VkSubmitInfo {
                sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                pNext: ptr::null(),
                waitSemaphoreCount: 0,
                pWaitSemaphores: ptr::null(),
                pWaitDstStageMask: ptr::null(),
                commandBufferCount: 1,
                pCommandBuffers: &cb,
                signalSemaphoreCount: 0,
                pSignalSemaphores: ptr::null(),
            };
            assert_eq!(vkQueueSubmit(h.queue, 1, &sub, fence), VK_SUCCESS);
            assert_eq!(vkWaitForFences(h.device, 1, &fence, VK_TRUE, u64::MAX), VK_SUCCESS);
        }

        assert_eq!(vkDeviceWaitIdle(h.device), VK_SUCCESS);
        assert_eq!(device_internal_heap_used(h.device).unwrap(), baseline_used);
        let got = h.read_host_u32(md, 64);
        assert_eq!(got, vec![3u32; 64]);

        vkDestroyFence(h.device, fence, ptr::null());
        vkFreeCommandBuffers(h.device, h.cmd_pool, 1, &cb);
        vkDestroyPipeline(h.device, pipe, ptr::null());
        vkDestroyShaderModule(h.device, sh, ptr::null());
        for (b, m) in [(ba, ma), (bb, mb), (bc, mc), (bd, md)] {
            vkDestroyBuffer(h.device, b, ptr::null());
            vkFreeMemory(h.device, m, ptr::null());
        }
    }
}

#[test]
fn vk_large_40mib_alloc_honest_mem_types_and_slab_rollback() {
    struct SmallSlabMock {
        live: usize,
        next_va: u64,
    }
    impl SlabBacking for SmallSlabMock {
        fn alloc_slab(&mut self, kind: Kind, _bytes: u64) -> Result<SlabDesc, HeapError> {
            self.live += 1;
            let va = self.next_va;
            self.next_va += 16 * 1024 * 1024;
            Ok(SlabDesc {
                id: self.live as u32,
                kind,
                v3_object: self.live as u64,
                gpu_va: va,
                cpu_ptr: None,
                size: 16 * 1024 * 1024, // smaller than requested -> forces heap.alloc OutOfMemory
            })
        }
        fn free_slab(&mut self, _slab: &SlabDesc) -> Result<(), HeapError> {
            self.live -= 1;
            Ok(())
        }
    }

    let mut mock = SmallSlabMock {
        live: 0,
        next_va: 0x2_0000_0000,
    };
    let mut alloc = MultiSlabAllocator::new(256 * 1024 * 1024, 256 * 1024 * 1024);
    assert_eq!(alloc.allocate(&mut mock, Kind::Vram, 40 * 1024 * 1024, 256, false).unwrap_err(), HeapError::OutOfMemory);
    assert_eq!(mock.live, 0, "failed post-alloc_slab must free the slab immediately");

    unsafe {
        let h = VkHarness::new();
        // Honest memory properties: only 2 types (VRAM on heap 0, Sysmem on heap 1).
        assert_eq!(h.mem_props.memoryTypeCount, 2);
        assert_eq!(h.mem_props.memoryTypes[0].heapIndex, 0);
        assert_eq!(h.mem_props.memoryTypes[1].heapIndex, 1);

        let mut bad_mem = 0;
        let bad_mai = VkMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            pNext: ptr::null(),
            allocationSize: 4096,
            memoryTypeIndex: 2,
        };
        assert_ne!(vkAllocateMemory(h.device, &bad_mai, ptr::null(), &mut bad_mem), VK_SUCCESS);

        // Allocate >16 MiB (40 MiB) in Sysmem and VRAM and verify data copy roundtrip!
        let big = 40 * 1024 * 1024u64;
        let (b_src, m_src) = h.alloc_buffer(big, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0);
        let (b_vram, m_vram) = h.alloc_buffer(big, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
        let (b_dst, m_dst) = h.alloc_buffer(big, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0);

        let mut p_src = ptr::null_mut();
        assert_eq!(vkMapMemory(h.device, m_src, 0, VK_WHOLE_SIZE, 0, &mut p_src), VK_SUCCESS);
        let words_src = core::slice::from_raw_parts_mut(p_src as *mut u32, (big / 4) as usize);
        words_src[0] = 0x1122_3344;
        words_src[(16 * 1024 * 1024) / 4] = 0x5566_7788;
        words_src[(32 * 1024 * 1024) / 4] = 0x99aa_bbcc;
        words_src[words_src.len() - 1] = 0xddee_ff00;
        vkUnmapMemory(h.device, m_src);

        let mut cb = ptr::null_mut();
        assert_eq!(
            vkAllocateCommandBuffers(
                h.device,
                &VkCommandBufferAllocateInfo {
                    sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                    pNext: ptr::null(),
                    commandPool: h.cmd_pool,
                    level: 0,
                    commandBufferCount: 1,
                },
                &mut cb,
            ),
            VK_SUCCESS
        );
        assert_eq!(
            vkBeginCommandBuffer(
                cb,
                &VkCommandBufferBeginInfo {
                    sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                    pNext: ptr::null(),
                    flags: 0,
                    pInheritanceInfo: ptr::null(),
                },
            ),
            VK_SUCCESS
        );
        vkCmdCopyBuffer(cb, b_src, b_vram, 1, &VkBufferCopy { srcOffset: 0, dstOffset: 0, size: big });
        vkCmdPipelineBarrier(cb, 0x1000, 0x1000, 0, 0, ptr::null(), 0, ptr::null(), 0, ptr::null());
        vkCmdCopyBuffer(cb, b_vram, b_dst, 1, &VkBufferCopy { srcOffset: 0, dstOffset: 0, size: big });
        assert_eq!(vkEndCommandBuffer(cb), VK_SUCCESS);
        let sub = VkSubmitInfo {
            sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
            pNext: ptr::null(),
            waitSemaphoreCount: 0,
            pWaitSemaphores: ptr::null(),
            pWaitDstStageMask: ptr::null(),
            commandBufferCount: 1,
            pCommandBuffers: &cb,
            signalSemaphoreCount: 0,
            pSignalSemaphores: ptr::null(),
        };
        assert_eq!(vkQueueSubmit(h.queue, 1, &sub, 0), VK_SUCCESS);
        assert_eq!(vkDeviceWaitIdle(h.device), VK_SUCCESS);

        let mut p_dst = ptr::null_mut();
        assert_eq!(vkMapMemory(h.device, m_dst, 0, VK_WHOLE_SIZE, 0, &mut p_dst), VK_SUCCESS);
        let words_dst = core::slice::from_raw_parts(p_dst as *const u32, (big / 4) as usize);
        assert_eq!(words_dst[0], 0x1122_3344);
        assert_eq!(words_dst[(16 * 1024 * 1024) / 4], 0x5566_7788);
        assert_eq!(words_dst[(32 * 1024 * 1024) / 4], 0x99aa_bbcc);
        assert_eq!(words_dst[words_dst.len() - 1], 0xddee_ff00);
        vkUnmapMemory(h.device, m_dst);

        vkFreeCommandBuffers(h.device, h.cmd_pool, 1, &cb);
        for (b, m) in [(b_src, m_src), (b_vram, m_vram), (b_dst, m_dst)] {
            vkDestroyBuffer(h.device, b, ptr::null());
            vkFreeMemory(h.device, m, ptr::null());
        }
    }
}

#[test]
fn vk_large_kernel_over_32kib_uploads_and_runs_cleanly() {
    // Build a valid SPIR-V shader whose compiled SM86 binary exceeds 32 KiB (>8 inline chunks),
    // exercising chunked upload_kernel push batches + strict wait_point.
    let mut b = Builder::new();
    let main = b.id();
    let gid = b.id();
    b.head(op::CAPABILITY, &[1]);
    b.head(op::MEMORY_MODEL, &[0, 1]);
    let mut ep = vec![EXEC_MODEL_GL_COMPUTE, main];
    ep.extend(string_words("main"));
    ep.push(gid);
    b.head(op::ENTRY_POINT, &ep);
    b.head(op::EXECUTION_MODE, &[main, EXEC_MODE_LOCAL_SIZE, 32, 1, 1]);
    b.deco(op::DECORATE, &[gid, deco::BUILT_IN, builtin::GLOBAL_INVOCATION_ID]);

    let void = b.ty(op::TYPE_VOID, &[]);
    let fnty = b.ty(op::TYPE_FUNCTION, &[void]);
    let uint = b.ty(op::TYPE_INT, &[32, 0]);
    let v3 = b.ty(op::TYPE_VECTOR, &[uint, 3]);
    let ptr_in_v3 = b.ty(op::TYPE_POINTER, &[storage::INPUT, v3]);
    let ptr_in_u = b.ty(op::TYPE_POINTER, &[storage::INPUT, uint]);
    b.global(op::VARIABLE, &[ptr_in_v3, gid, storage::INPUT]);

    let rta = b.ty(op::TYPE_RUNTIME_ARRAY, &[uint]);
    b.deco(op::DECORATE, &[rta, deco::ARRAY_STRIDE, 4]);
    let st = b.ty(op::TYPE_STRUCT, &[rta]);
    b.deco(op::DECORATE, &[st, deco::BLOCK]);
    b.deco(op::MEMBER_DECORATE, &[st, 0, deco::OFFSET, 0]);
    let ptr_sb = b.ty(op::TYPE_POINTER, &[storage::STORAGE_BUFFER, st]);
    let ptr_sb_u = b.ty(op::TYPE_POINTER, &[storage::STORAGE_BUFFER, uint]);
    let out_var = b.id();
    b.global(op::VARIABLE, &[ptr_sb, out_var, storage::STORAGE_BUFFER]);
    b.deco(op::DECORATE, &[out_var, deco::DESCRIPTOR_SET, 0]);
    b.deco(op::DECORATE, &[out_var, deco::BINDING, 0]);

    let c0 = b.constant(uint, 0);
    let c1 = b.constant(uint, 1);
    let c3 = b.constant(uint, 3);

    b.code(op::FUNCTION, &[void, main, 0, fnty]);
    let entry = b.id();
    b.code(op::LABEL, &[entry]);
    let pg = b.val(op::ACCESS_CHAIN, ptr_in_u, &[gid, c0]);
    let mut acc = b.val(op::LOAD, uint, &[pg]);
    // Alternate add + xor 2000 times so constant folding cannot collapse the chain (~64 KiB SM86).
    for _ in 0..2000 {
        acc = b.val(op::I_ADD, uint, &[acc, c1]);
        acc = b.val(op::BITWISE_XOR, uint, &[acc, c3]);
    }
    let idx = b.val(op::LOAD, uint, &[pg]);
    let po = b.val(op::ACCESS_CHAIN, ptr_sb_u, &[out_var, c0, idx]);
    b.code(op::STORE, &[po, acc]);
    b.code(op::RETURN, &[]);
    b.code(op::FUNCTION_END, &[]);
    let spv = b.finish();
    let compiled = sex_bobbin::compile(&spv).unwrap();
    assert!(compiled.bytes.len() > 36 * 1024, "expected >36 KiB kernel, got {}", compiled.bytes.len());

    unsafe {
        let h = VkHarness::new();
        let (sh, pipe) = h.create_pipeline(&spv, None);
        let (bo, mo) = h.alloc_buffer(256, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0);
        h.dispatch_and_wait(pipe, &[(bo, 256)], &[], [1, 1, 1]);
        let got = h.read_host_u32(mo, 32);
        for i in 0..32u32 {
            let mut want = i;
            for _ in 0..2000 {
                want = want.wrapping_add(1) ^ 3;
            }
            assert_eq!(got[i as usize], want);
        }
        vkDestroyPipeline(h.device, pipe, ptr::null());
        vkDestroyShaderModule(h.device, sh, ptr::null());
        vkDestroyBuffer(h.device, bo, ptr::null());
        vkFreeMemory(h.device, mo, ptr::null());
    }
}
