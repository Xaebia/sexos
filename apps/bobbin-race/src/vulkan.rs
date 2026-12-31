// SPDX-License-Identifier: GPL-3.0-only
//! Vulkan's side. Buffers, images and ray scenes lie in device-local memory that the CPU
//! does not see, filled by copies; images are optimally tiled.
use ash::{khr, vk};
use sex_bobbin::samples;
use sex_satin::{place_check, rays_check};

use crate::{Test, SIDE};

type Result<T> = std::result::Result<T, String>;

const COLOR: vk::Format = vk::Format::R8G8B8A8_UNORM;
const DEPTH: vk::Format = vk::Format::D32_SFLOAT;
/// Every stage sees the bindings and the root words.
const STAGES: vk::ShaderStageFlags = vk::ShaderStageFlags::from_raw(
    vk::ShaderStageFlags::COMPUTE.as_raw() | vk::ShaderStageFlags::VERTEX.as_raw() | vk::ShaderStageFlags::FRAGMENT.as_raw(),
);

#[derive(Clone, Copy)]
struct Buffer {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    at: vk::DeviceAddress,
}

struct Image {
    image: vk::Image,
    view: vk::ImageView,
}

struct Tree {
    tree: vk::AccelerationStructureKHR,
    at: vk::DeviceAddress,
}

struct Pipeline {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    set: vk::DescriptorSet,
}

/// Nothing is given back before the program ends: it makes little.
pub struct Side {
    _entry: ash::Entry,
    dev: ash::Device,
    trees: khr::acceleration_structure::Device,
    memory: vk::PhysicalDeviceMemoryProperties,
    queue: vk::Queue,
    commands: vk::CommandBuffer,
    fence: vk::Fence,
    clock: vk::QueryPool,
    /// Nanoseconds a tick.
    tick: f64,
    scene: Tree,
}

fn e<E: std::fmt::Debug>(what: &'static str) -> impl Fn(E) -> String {
    move |x| format!("{what}: {x:?}")
}

fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

#[cfg(not(target_os = "hermit"))]
fn entry(on_cores: bool) -> Result<ash::Entry> {
    std::env::set_var("NVK_RT_CORES", if on_cores { "1" } else { "0" });
    // SAFETY: the system's Vulkan loader.
    unsafe { ash::Entry::load() }.map_err(e("loader"))
}

#[cfg(target_os = "hermit")]
fn entry(on_cores: bool) -> Result<ash::Entry> {
    crate::sexos::tell(c"NVK_RT_CORES", if on_cores { c"1" } else { c"0" });
    crate::sexos::entry()
}

fn whole(aspect: vk::ImageAspectFlags) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default().aspect_mask(aspect).level_count(1).layer_count(1)
}

fn all_of_it() -> vk::BufferImageCopy {
    let layer = vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1);
    vk::BufferImageCopy::default().image_subresource(layer).image_extent(vk::Extent3D { width: SIDE, height: SIDE, depth: 1 })
}

// SAFETY, for the whole block: handles are this device's and live until the program ends,
// `run` waits for the work before anything is read or used again, and every structure is
// filled as the specification asks.
impl Side {
    pub fn new(on_cores: bool) -> Result<Side> {
        let entry = entry(on_cores)?;
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let instance = unsafe { entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None) }.map_err(e("instance"))?;
        let gpu = *unsafe { instance.enumerate_physical_devices() }.map_err(e("devices"))?.first().ok_or("no device")?;
        let about = unsafe { instance.get_physical_device_properties(gpu) };
        println!("[race] vulkan device={:?} cores_asked={on_cores}", about.device_name_as_c_str().unwrap_or_default());
        let families = unsafe { instance.get_physical_device_queue_family_properties(gpu) };
        let wanted = vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE;
        let family = families.iter().position(|f| f.queue_flags.contains(wanted) && f.timestamp_valid_bits > 0).ok_or("no queue")? as u32;
        let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&[1.0])];
        let extensions = [khr::acceleration_structure::NAME.as_ptr(), khr::ray_query::NAME.as_ptr(), khr::deferred_host_operations::NAME.as_ptr()];
        let mut v12 = vk::PhysicalDeviceVulkan12Features::default().buffer_device_address(true);
        let mut v13 = vk::PhysicalDeviceVulkan13Features::default().dynamic_rendering(true).synchronization2(true);
        let mut tree = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default().acceleration_structure(true);
        let mut rays = vk::PhysicalDeviceRayQueryFeaturesKHR::default().ray_query(true);
        let info = vk::DeviceCreateInfo::default().queue_create_infos(&queues).enabled_extension_names(&extensions)
            .push_next(&mut v12).push_next(&mut v13).push_next(&mut tree).push_next(&mut rays);
        let dev = unsafe { instance.create_device(gpu, &info, None) }.map_err(e("device"))?;
        let pool = vk::CommandPoolCreateInfo::default().queue_family_index(family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let pool = unsafe { dev.create_command_pool(&pool, None) }.map_err(e("command pool"))?;
        let one = vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1);
        let clock = vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2);
        let mut side = Side {
            commands: unsafe { dev.allocate_command_buffers(&one) }.map_err(e("commands"))?[0],
            fence: unsafe { dev.create_fence(&vk::FenceCreateInfo::default(), None) }.map_err(e("fence"))?,
            clock: unsafe { dev.create_query_pool(&clock, None) }.map_err(e("clock"))?,
            queue: unsafe { dev.get_device_queue(family, 0) },
            memory: unsafe { instance.get_physical_device_memory_properties(gpu) },
            trees: khr::acceleration_structure::Device::new(&instance, &dev),
            tick: f64::from(about.limits.timestamp_period),
            scene: Tree { tree: vk::AccelerationStructureKHR::null(), at: 0 },
            _entry: entry,
            dev,
        };
        side.scene = side.field()?;
        Ok(side)
    }

    /// Records, submits and waits; the GPU's nanoseconds from the first command to the last.
    fn run(&self, record: &dyn Fn(&ash::Device, vk::CommandBuffer)) -> Result<u64> {
        let (d, c) = (&self.dev, self.commands);
        let begin = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        let mut at = [0u64; 2];
        unsafe {
            d.begin_command_buffer(c, &begin).map_err(e("begin"))?;
            d.cmd_reset_query_pool(c, self.clock, 0, 2);
            d.cmd_write_timestamp2(c, vk::PipelineStageFlags2::ALL_COMMANDS, self.clock, 0);
            record(d, c);
            d.cmd_write_timestamp2(c, vk::PipelineStageFlags2::ALL_COMMANDS, self.clock, 1);
            d.end_command_buffer(c).map_err(e("end"))?;
            d.queue_submit(self.queue, &[vk::SubmitInfo::default().command_buffers(&[c])], self.fence).map_err(e("submit"))?;
            d.wait_for_fences(&[self.fence], true, 10_000_000_000).map_err(e("wait"))?;
            d.reset_fences(&[self.fence]).map_err(e("fence"))?;
            d.get_query_pool_results(self.clock, 0, &mut at, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT).map_err(e("clock"))?;
        }
        Ok((at[1].wrapping_sub(at[0]) as f64 * self.tick) as u64)
    }

    fn memory(&self, need: vk::MemoryRequirements, host: bool) -> Result<vk::DeviceMemory> {
        use vk::MemoryPropertyFlags as F;
        let types = &self.memory.memory_types[..self.memory.memory_type_count as usize];
        let find = |want: F, not: F| (0..types.len()).find(|&i| need.memory_type_bits >> i & 1 != 0 && types[i].property_flags.contains(want) && !types[i].property_flags.intersects(not));
        let index = if host {
            find(F::HOST_VISIBLE | F::HOST_COHERENT | F::HOST_CACHED, F::empty()).or(find(F::HOST_VISIBLE | F::HOST_COHERENT, F::empty()))
        } else {
            // A processor that draws by itself has only memory of both kinds.
            find(F::DEVICE_LOCAL, F::HOST_VISIBLE).or(find(F::DEVICE_LOCAL, F::empty()))
        };
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let info = vk::MemoryAllocateInfo::default().allocation_size(need.size).memory_type_index(index.ok_or("no memory type")? as u32).push_next(&mut flags);
        unsafe { self.dev.allocate_memory(&info, None) }.map_err(e("memory"))
    }

    fn buffer(&self, size: u64, host: bool) -> Result<Buffer> {
        use vk::BufferUsageFlags as U;
        let mut usage = U::STORAGE_BUFFER | U::TRANSFER_SRC | U::TRANSFER_DST | U::SHADER_DEVICE_ADDRESS;
        if !host {
            usage |= U::ACCELERATION_STRUCTURE_STORAGE_KHR | U::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
        }
        unsafe {
            let buffer = self.dev.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(usage), None).map_err(e("buffer"))?;
            let memory = self.memory(self.dev.get_buffer_memory_requirements(buffer), host)?;
            self.dev.bind_buffer_memory(buffer, memory, 0).map_err(e("bind"))?;
            let at = self.dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer));
            Ok(Buffer { buffer, memory, at })
        }
    }

    /// A buffer the CPU filled and only the GPU copies from.
    fn staged(&self, data: &[u8]) -> Result<Buffer> {
        let b = self.buffer(data.len() as u64, true)?;
        unsafe {
            let to = self.dev.map_memory(b.memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).map_err(e("map"))?;
            std::ptr::copy_nonoverlapping(data.as_ptr(), to.cast(), data.len());
            self.dev.unmap_memory(b.memory);
        }
        Ok(b)
    }

    fn filled(&self, data: &[u8]) -> Result<Buffer> {
        let (from, to) = (self.staged(data)?, self.buffer(data.len() as u64, false)?);
        self.run(&|d, c| unsafe { d.cmd_copy_buffer(c, from.buffer, to.buffer, &[vk::BufferCopy::default().size(data.len() as u64)]) })?;
        Ok(to)
    }

    /// `SIDE` x `SIDE` words the GPU left, by way of `copy`.
    fn words(&self, copy: &dyn Fn(&ash::Device, vk::CommandBuffer, vk::Buffer)) -> Result<Vec<u32>> {
        let n = (SIDE * SIDE) as usize;
        let b = self.buffer(4 * n as u64, true)?;
        self.run(&|d, c| copy(d, c, b.buffer))?;
        let mut words = vec![0u32; n];
        unsafe {
            let from = self.dev.map_memory(b.memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).map_err(e("map"))?;
            std::ptr::copy_nonoverlapping(from.cast(), words.as_mut_ptr(), n);
            self.dev.unmap_memory(b.memory);
        }
        Ok(words)
    }

    fn image(&self, format: vk::Format, usage: vk::ImageUsageFlags, aspect: vk::ImageAspectFlags) -> Result<Image> {
        let info = vk::ImageCreateInfo::default().image_type(vk::ImageType::TYPE_2D).format(format)
            .extent(vk::Extent3D { width: SIDE, height: SIDE, depth: 1 }).mip_levels(1).array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1).tiling(vk::ImageTiling::OPTIMAL).usage(usage);
        unsafe {
            let image = self.dev.create_image(&info, None).map_err(e("image"))?;
            let memory = self.memory(self.dev.get_image_memory_requirements(image), false)?;
            self.dev.bind_image_memory(image, memory, 0).map_err(e("bind"))?;
            let view = vk::ImageViewCreateInfo::default().image(image).view_type(vk::ImageViewType::TYPE_2D).format(format).subresource_range(whole(aspect));
            Ok(Image { image, view: self.dev.create_image_view(&view, None).map_err(e("view"))? })
        }
    }

    /// Waits for all before, and moves `image` from one layout to another.
    fn turn(d: &ash::Device, c: vk::CommandBuffer, image: vk::Image, aspect: vk::ImageAspectFlags, from: vk::ImageLayout, to: vk::ImageLayout) {
        let all = (vk::PipelineStageFlags2::ALL_COMMANDS, vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE);
        let b = [vk::ImageMemoryBarrier2::default().src_stage_mask(all.0).src_access_mask(all.1).dst_stage_mask(all.0).dst_access_mask(all.1)
            .old_layout(from).new_layout(to).image(image).subresource_range(whole(aspect))];
        unsafe { d.cmd_pipeline_barrier2(c, &vk::DependencyInfo::default().image_memory_barriers(&b)) };
    }

    fn tree(&self, kind: vk::AccelerationStructureTypeKHR, geometry: vk::AccelerationStructureGeometryKHR, count: u32) -> Result<Tree> {
        let geometry = [geometry];
        let mut info = vk::AccelerationStructureBuildGeometryInfoKHR::default().ty(kind).geometries(&geometry)
            .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE).mode(vk::BuildAccelerationStructureModeKHR::BUILD);
        let mut size = vk::AccelerationStructureBuildSizesInfoKHR::default();
        unsafe { self.trees.get_acceleration_structure_build_sizes(vk::AccelerationStructureBuildTypeKHR::DEVICE, &info, &[count], &mut size) };
        let (place, scratch) = (self.buffer(size.acceleration_structure_size, false)?, self.buffer(size.build_scratch_size + 256, false)?);
        let make = vk::AccelerationStructureCreateInfoKHR::default().buffer(place.buffer).size(size.acceleration_structure_size).ty(kind);
        let tree = unsafe { self.trees.create_acceleration_structure(&make, None) }.map_err(e("tree"))?;
        info = info.dst_acceleration_structure(tree).scratch_data(vk::DeviceOrHostAddressKHR { device_address: (scratch.at + 255) & !255 });
        let range = [vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(count)];
        self.run(&|_, c| unsafe { self.trees.cmd_build_acceleration_structures(c, &[info], &[&range]) })?;
        let at = unsafe { self.trees.get_acceleration_structure_device_address(&vk::AccelerationStructureDeviceAddressInfoKHR::default().acceleration_structure(tree)) };
        Ok(Tree { tree, at })
    }

    fn triangles(&self, corners: &[[f32; 3]], index: &[u32]) -> Result<Tree> {
        let v = self.filled(&bytes(&corners.iter().flatten().map(|x| x.to_bits()).collect::<Vec<_>>()))?;
        let mut t = vk::AccelerationStructureGeometryTrianglesDataKHR::default().vertex_format(vk::Format::R32G32B32_SFLOAT)
            .vertex_data(vk::DeviceOrHostAddressConstKHR { device_address: v.at }).vertex_stride(12).max_vertex(corners.len() as u32 - 1)
            .index_type(vk::IndexType::NONE_KHR);
        let mut count = corners.len() / 3;
        if !index.is_empty() {
            t = t.index_type(vk::IndexType::UINT32).index_data(vk::DeviceOrHostAddressConstKHR { device_address: self.filled(&bytes(index))?.at });
            count = index.len() / 3;
        }
        let g = vk::AccelerationStructureGeometryKHR::default().geometry_type(vk::GeometryTypeKHR::TRIANGLES)
            .geometry(vk::AccelerationStructureGeometryDataKHR { triangles: t }).flags(vk::GeometryFlagsKHR::OPAQUE);
        self.tree(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL, g, count as u32)
    }

    fn field(&self) -> Result<Tree> {
        let f = rays_check::field();
        let shapes = [self.triangles(&f.floor, f.floor_index.as_flattened())?, self.triangles(&f.ball, &[])?];
        let mut data = Vec::new();
        for (i, at) in f.placed.iter().enumerate() {
            let place: Vec<u32> = at.iter().flatten().map(|x| x.to_bits()).collect();
            data.extend(bytes(&place));
            data.extend(bytes(&[i as u32 | 0xff << 24, 0]));
            data.extend(shapes[usize::from(i > 0)].at.to_le_bytes());
        }
        let b = self.filled(&data)?;
        let i = vk::AccelerationStructureGeometryInstancesDataKHR::default().data(vk::DeviceOrHostAddressConstKHR { device_address: b.at });
        let g = vk::AccelerationStructureGeometryKHR::default().geometry_type(vk::GeometryTypeKHR::INSTANCES)
            .geometry(vk::AccelerationStructureGeometryDataKHR { instances: i });
        self.tree(vk::AccelerationStructureTypeKHR::TOP_LEVEL, g, f.placed.len() as u32)
    }

    /// Set 0 with `kinds` bound from 0 on, and room for the root words.
    fn layout(&self, kinds: &[vk::DescriptorType]) -> Result<(vk::PipelineLayout, vk::DescriptorSet)> {
        let slots: Vec<_> = kinds.iter().enumerate().map(|(i, k)| vk::DescriptorSetLayoutBinding::default().binding(i as u32).descriptor_type(*k).descriptor_count(1).stage_flags(STAGES)).collect();
        let sizes: Vec<_> = kinds.iter().map(|k| vk::DescriptorPoolSize { ty: *k, descriptor_count: 1 }).collect();
        unsafe {
            let set = [self.dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&slots), None).map_err(e("set layout"))?];
            let push = [vk::PushConstantRange { stage_flags: STAGES, offset: 0, size: 68 }];
            let layout = self.dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&set).push_constant_ranges(&push), None).map_err(e("layout"))?;
            let pool = self.dev.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes), None).map_err(e("pool"))?;
            let sets = self.dev.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&set)).map_err(e("set"))?;
            Ok((layout, sets[0]))
        }
    }

    fn bind(&self, set: vk::DescriptorSet, slot: u32, b: &Buffer) {
        let info = [vk::DescriptorBufferInfo { buffer: b.buffer, offset: 0, range: vk::WHOLE_SIZE }];
        let w = vk::WriteDescriptorSet::default().dst_set(set).dst_binding(slot).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&info);
        unsafe { self.dev.update_descriptor_sets(&[w], &[]) };
    }

    fn module(&self, words: &[u32]) -> Result<vk::ShaderModule> {
        unsafe { self.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None) }.map_err(e("shader"))
    }

    fn compute(&self, words: &[u32], kinds: &[vk::DescriptorType]) -> Result<Pipeline> {
        let (layout, set) = self.layout(kinds)?;
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(self.module(words)?).name(c"main");
        let info = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)];
        let pipeline = unsafe { self.dev.create_compute_pipelines(vk::PipelineCache::null(), &info, None) }.map_err(e("pipeline"))?[0];
        Ok(Pipeline { pipeline, layout, set })
    }

    /// One 8 x 8 group for every 8 x 8 lanes, while `again` says so; the words it leaves.
    fn dispatch(&self, p: &Pipeline, push: &[u32], out: &Buffer, again: rays_check::Again) -> Result<Vec<u32>> {
        let push = bytes(push);
        while again(self.run(&|d, c| unsafe {
            d.cmd_bind_pipeline(c, vk::PipelineBindPoint::COMPUTE, p.pipeline);
            d.cmd_bind_descriptor_sets(c, vk::PipelineBindPoint::COMPUTE, p.layout, 0, &[p.set], &[]);
            d.cmd_push_constants(c, p.layout, STAGES, 0, &push);
            d.cmd_dispatch(c, SIDE.div_ceil(8), SIDE.div_ceil(8), 1);
        })?) {}
        self.words(&|d, c, to| unsafe { d.cmd_copy_buffer(c, out.buffer, to, &[vk::BufferCopy::default().size(u64::from(SIDE * SIDE) * 4)]) })
    }

    fn bind_scene(&self, set: vk::DescriptorSet) {
        let trees = [self.scene.tree];
        let mut scene = vk::WriteDescriptorSetAccelerationStructureKHR::default().acceleration_structures(&trees);
        let mut w = vk::WriteDescriptorSet::default().dst_set(set).descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR).push_next(&mut scene);
        w.descriptor_count = 1;
        unsafe { self.dev.update_descriptor_sets(&[w], &[]) };
    }

    fn rays(&self, words: &[u32], push: &[u32], again: rays_check::Again) -> Result<Vec<u32>> {
        let p = self.compute(words, &[vk::DescriptorType::ACCELERATION_STRUCTURE_KHR, vk::DescriptorType::STORAGE_BUFFER])?;
        self.bind_scene(p.set);
        let out = self.buffer(u64::from(SIDE * SIDE) * 4, false)?;
        self.bind(p.set, 1, &out);
        self.dispatch(&p, push, &out, again)
    }

    fn texture(&self, again: rays_check::Again) -> Result<Vec<u32>> {
        use vk::{ImageAspectFlags as A, ImageLayout as L, ImageUsageFlags as U};
        let image = self.image(COLOR, U::SAMPLED | U::TRANSFER_DST, A::COLOR)?;
        let from = self.staged(&place_check::texels(SIDE))?;
        self.run(&|d, c| {
            Self::turn(d, c, image.image, A::COLOR, L::UNDEFINED, L::TRANSFER_DST_OPTIMAL);
            unsafe { d.cmd_copy_buffer_to_image(c, from.buffer, image.image, L::TRANSFER_DST_OPTIMAL, &[all_of_it()]) };
            Self::turn(d, c, image.image, A::COLOR, L::TRANSFER_DST_OPTIMAL, L::SHADER_READ_ONLY_OPTIMAL);
        })?;
        let edge = vk::SamplerAddressMode::CLAMP_TO_EDGE;
        let sampler = vk::SamplerCreateInfo::default().mag_filter(vk::Filter::LINEAR).min_filter(vk::Filter::LINEAR).address_mode_u(edge).address_mode_v(edge).address_mode_w(edge).max_lod(16.0);
        let sampler = unsafe { self.dev.create_sampler(&sampler, None) }.map_err(e("sampler"))?;
        let p = self.compute(&samples::texture_speed(), &[vk::DescriptorType::COMBINED_IMAGE_SAMPLER, vk::DescriptorType::STORAGE_BUFFER])?;
        let info = [vk::DescriptorImageInfo { sampler, image_view: image.view, image_layout: L::SHADER_READ_ONLY_OPTIMAL }];
        let w = vk::WriteDescriptorSet::default().dst_set(p.set).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&info);
        unsafe { self.dev.update_descriptor_sets(&[w], &[]) };
        let out = self.buffer(u64::from(SIDE * SIDE) * 4, false)?;
        self.bind(p.set, 1, &out);
        self.dispatch(&p, &[SIDE, place_check::SAMPLES_EACH], &out, again)
    }

    fn model(&self, across: u32, again: rays_check::Again) -> Result<Vec<u32>> {
        let vertices = self.filled(&bytes(&place_check::corners(across)))?;
        let (layout, set) = self.layout(&[vk::DescriptorType::STORAGE_BUFFER])?;
        self.bind(set, 0, &vertices);
        self.draw([&samples::scene_vert(), &samples::scene_frag()], (layout, set), &place_check::view(), 6 * across * across, true, again)
    }

    /// The picture made of rays, by the fragment shaders of `across` x `across` squares.
    fn drawn(&self, sky: u32, across: u32, again: rays_check::Again) -> Result<Vec<u32>> {
        let (layout, set) = self.layout(&[vk::DescriptorType::ACCELERATION_STRUCTURE_KHR])?;
        self.bind_scene(set);
        let mut push = [across; 17];
        push[..16].copy_from_slice(&rays_check::camera(SIDE, sky));
        self.draw([&samples::ray_drawn_vert(), &samples::ray_drawn_frag()], (layout, set), &push, 6 * across * across, false, again)
    }

    /// What `count` vertices leave on a picture.
    fn draw(&self, shaders: [&[u32]; 2], (layout, set): (vk::PipelineLayout, vk::DescriptorSet), push: &[u32], count: u32, deep: bool, again: rays_check::Again) -> Result<Vec<u32>> {
        use vk::{ImageAspectFlags as A, ImageLayout as L, ImageUsageFlags as U};
        let color = self.image(COLOR, U::COLOR_ATTACHMENT | U::TRANSFER_SRC, A::COLOR)?;
        let depth = self.image(DEPTH, U::DEPTH_STENCIL_ATTACHMENT, A::DEPTH)?;
        let stage = |words: &[u32], stage| Ok::<_, String>(vk::PipelineShaderStageCreateInfo::default().stage(stage).module(self.module(words)?).name(c"main"));
        let stages = [stage(shaders[0], vk::ShaderStageFlags::VERTEX)?, stage(shaders[1], vk::ShaderStageFlags::FRAGMENT)?];
        let inputs = vk::PipelineVertexInputStateCreateInfo::default();
        let assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let area = vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: SIDE, height: SIDE } };
        let (views, cuts) = ([vk::Viewport { x: 0.0, y: 0.0, width: SIDE as f32, height: SIDE as f32, min_depth: 0.0, max_depth: 1.0 }], [area]);
        let view = vk::PipelineViewportStateCreateInfo::default().viewports(&views).scissors(&cuts);
        let raster = vk::PipelineRasterizationStateCreateInfo::default().line_width(1.0);
        let samples_each = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let test = vk::PipelineDepthStencilStateCreateInfo::default().depth_test_enable(deep).depth_write_enable(deep).depth_compare_op(vk::CompareOp::LESS);
        let keep = [vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::RGBA)];
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&keep);
        let mut targets = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&[COLOR]);
        if deep {
            targets = targets.depth_attachment_format(DEPTH);
        }
        let info = vk::GraphicsPipelineCreateInfo::default().stages(&stages).vertex_input_state(&inputs).input_assembly_state(&assembly).viewport_state(&view)
            .rasterization_state(&raster).multisample_state(&samples_each).depth_stencil_state(&test).color_blend_state(&blend).layout(layout).push_next(&mut targets);
        let pipeline = unsafe { self.dev.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None) }.map_err(e("pipeline"))?[0];
        self.run(&|d, c| {
            Self::turn(d, c, color.image, A::COLOR, L::UNDEFINED, L::COLOR_ATTACHMENT_OPTIMAL);
            Self::turn(d, c, depth.image, A::DEPTH, L::UNDEFINED, L::DEPTH_ATTACHMENT_OPTIMAL);
        })?;
        let push = bytes(push);
        let clear = |view, layout, value| vk::RenderingAttachmentInfo::default().image_view(view).image_layout(layout)
            .load_op(vk::AttachmentLoadOp::CLEAR).store_op(vk::AttachmentStoreOp::STORE).clear_value(value);
        let colors = [clear(color.view, L::COLOR_ATTACHMENT_OPTIMAL, vk::ClearValue::default())];
        let far = clear(depth.view, L::DEPTH_ATTACHMENT_OPTIMAL, vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 } });
        let mut pass = vk::RenderingInfo::default().render_area(area).layer_count(1).color_attachments(&colors);
        if deep {
            pass = pass.depth_attachment(&far);
        }
        while again(self.run(&|d, c| unsafe {
            d.cmd_begin_rendering(c, &pass);
            d.cmd_bind_pipeline(c, vk::PipelineBindPoint::GRAPHICS, pipeline);
            d.cmd_bind_descriptor_sets(c, vk::PipelineBindPoint::GRAPHICS, layout, 0, &[set], &[]);
            d.cmd_push_constants(c, layout, STAGES, 0, &push);
            d.cmd_draw(c, count, 1, 0, 0);
            d.cmd_end_rendering(c);
        })?) {}
        self.words(&|d, c, to| {
            Self::turn(d, c, color.image, A::COLOR, L::COLOR_ATTACHMENT_OPTIMAL, L::TRANSFER_SRC_OPTIMAL);
            unsafe { d.cmd_copy_image_to_buffer(c, color.image, L::TRANSFER_SRC_OPTIMAL, to, &[all_of_it()]) };
        })
    }
}

impl crate::Side for Side {
    fn run(&mut self, test: Test, again: rays_check::Again) -> Result<Vec<u32>> {
        match test {
            Test::Picture { sky } => self.rays(&samples::ray_picture(), &rays_check::camera(SIDE, sky), again),
            Test::Rays { kind } => self.rays(&samples::ray_speed(), &[kind, SIDE, rays_check::RAYS_EACH], again),
            Test::Texture => self.texture(again),
            Test::Model { across } => self.model(across, again),
            Test::Drawn { sky, across } => self.drawn(sky, across, again),
        }
    }
}
