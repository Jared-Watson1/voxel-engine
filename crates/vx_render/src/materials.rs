//! Material albedo texture array for the triplanar terrain shader (D19) and the per material
//! GGX roughness (D39). Layers arrive as RGBA8 sRGB images whose alpha is the openness the
//! terrain shader turns into the cavity; the mip chain is generated on the CPU and every level is
//! uploaded, so the GPU never runs a blit pass for materials. The roughness of each layer goes
//! into a small uniform the terrain fragment stage blends by the material weights into the
//! G-buffer's albedo alpha.

use bytemuck::{Pod, Zeroable};

use crate::surface_map::{SurfaceMap, SurfaceMapUniform};
use crate::{
    MAX_ROCK_BANDS, MaterialTextures, PreparedMaterialTextures, RockPalette, RockProvinces,
    TERRAIN_MATERIAL_IDS,
};

/// Matches `struct Materials` in `assets/shaders/terrain.wgsl` (engineering rule 9): the GGX
/// roughness of material id `i` at `roughness[i / 4][i % 4]`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub(crate) struct MaterialUniform {
    pub roughness: [[f32; 4]; 4],
    /// `LightingParams::albedo_variation` (D49).
    pub variation: f32,
    /// `LightingParams::detail_normal_strength` (D49).
    pub detail_normal: f32,
    /// Camera distance in metres from which the far canopy tint (D59) starts, and from which it
    /// is full: where the trees thin out and where they end.
    pub canopy_from_m: f32,
    pub canopy_full_m: f32,
    /// The shrubs' and the ground plants' look on the terrain (D74).
    pub plants: PlantLook,
}

const _: () = assert!(size_of::<MaterialUniform>() == 128);

/// Matches the plant fields of `struct Materials` in `terrain.wgsl` (D74): what the terrain pass
/// draws of the shrubs and ground plants where the drawn ones thin out. All 0 draws nothing.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default, Pod, Zeroable)]
pub(crate) struct PlantLook {
    /// x: distance within which every ground plant is drawn. y: their range. z: candidates per
    /// square metre. w: slope at which plants stop growing.
    pub ground: [f32; 4],
    /// The same for the shrubs; w: 0.
    pub shrub: [f32; 4],
    /// Seed of the flower drifts.
    pub drift_seed: u32,
    pub pad: [u32; 3],
}
const _: () = assert!(TERRAIN_MATERIAL_IDS <= 16);

impl MaterialUniform {
    /// The roughness of each layer, 1 for the ids without a layer.
    pub(crate) fn new(roughness: &[f32]) -> Self {
        let mut out = [[1.0; 4]; 4];
        for (i, &r) in roughness.iter().take(16).enumerate() {
            out[i / 4][i % 4] = r;
        }
        Self {
            roughness: out,
            variation: 0.0,
            detail_normal: 0.0,
            canopy_from_m: CANOPY_OFF_M,
            canopy_full_m: 2.0 * CANOPY_OFF_M,
            plants: PlantLook::default(),
        }
    }
}

/// Matches `struct RockColumn` in `assets/shaders/terrain.wgsl` (engineering rule 9): the bands
/// of [`RockPalette`] with each band's top within the cycle, and the fold.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub(crate) struct RockUniform {
    /// xyz: linear colour. w: depth of the band's top within the cycle, metres.
    pub bands: [[f32; 4]; MAX_ROCK_BANDS],
    /// xyz: unit fold axis. w: fold wavelength, metres.
    pub warp_axis: [f32; 4],
    pub cycle_m: f32,
    pub count: u32,
    pub datum_radius_m: f32,
    pub warp_m: f32,
    pub edge_m: f32,
    /// 0 until a palette is set: the shader then leaves the rock's texture colour.
    pub enabled: u32,
    /// Cells per face edge of the province texture, 0 until provinces are set (D67): the shader
    /// then colours by this uniform's column alone.
    pub province_cells: u32,
    pub pad1: u32,
}

const _: () = assert!(size_of::<RockUniform>() == 144);

/// Matches `struct ProvinceColumn` in `assets/shaders/terrain.wgsl` (engineering rule 9): one
/// province's rock column (D67) in the storage buffer the province texture indexes.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub(crate) struct ProvinceColumnGpu {
    /// xyz: linear colour. w: depth of the band's top within the cycle, metres.
    pub bands: [[f32; 4]; MAX_ROCK_BANDS],
    /// xyz: unit fold axis. w: fold wavelength, metres.
    pub warp_axis: [f32; 4],
    /// xyz: unit dip axis. w: dip (rise over run).
    pub dip: [f32; 4],
    pub cycle_m: f32,
    pub count: u32,
    /// The province's datum over the mean radius, metres: depths count from here.
    pub datum_m: f32,
    pub warp_m: f32,
    pub edge_m: f32,
    /// Radius the fold and the dip are measured at, metres.
    pub datum_radius_m: f32,
    pub pad0: u32,
    pub pad1: u32,
}

const _: () = assert!(size_of::<ProvinceColumnGpu>() == 160);

impl ProvinceColumnGpu {
    /// The column of `palette` with its datum `datum_m` over the mean radius `radius_m`.
    pub(crate) fn new(palette: &RockPalette, radius_m: f32) -> Self {
        let u = RockUniform::new(palette);
        Self {
            bands: u.bands,
            warp_axis: u.warp_axis,
            dip: [
                palette.dip_axis[0],
                palette.dip_axis[1],
                palette.dip_axis[2],
                palette.dip,
            ],
            cycle_m: u.cycle_m.max(1.0e-3),
            count: u.count.max(1),
            datum_m: palette.datum_radius_m - radius_m,
            warp_m: u.warp_m,
            edge_m: u.edge_m,
            datum_radius_m: palette.datum_radius_m,
            pad0: 0,
            pad1: 0,
        }
    }
}

/// The province texture and the column buffer (D67): a placeholder of one texel and one column
/// until provinces are set.
struct ProvinceResources {
    view: wgpu::TextureView,
    columns: wgpu::Buffer,
    bytes: usize,
}

impl ProvinceResources {
    fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        cells: u32,
        ids: &[u8],
        columns: &[ProvinceColumnGpu],
    ) -> Self {
        let side = cells + 1;
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("terrain rock provinces"),
            size: wgpu::Extent3d {
                width: side,
                height: side,
                depth_or_array_layers: 6,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Uint,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            ids,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(side),
                rows_per_image: Some(side),
            },
            wgpu::Extent3d {
                width: side,
                height: side,
                depth_or_array_layers: 6,
            },
        );
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("terrain rock province columns"),
            size: (size_of::<ProvinceColumnGpu>() * columns.len().max(1)) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&buffer, 0, bytemuck::cast_slice(columns));
        Self {
            view,
            columns: buffer,
            bytes: ids.len() + std::mem::size_of_val(columns),
        }
    }

    fn placeholder(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        // One cell per face: 2 x 2 texels per layer, all province 0.
        Self::new(device, queue, 1, &[0u8; 24], &[ProvinceColumnGpu::zeroed()])
    }
}

impl RockUniform {
    /// The uniform of `palette`, its bands capped at [`MAX_ROCK_BANDS`]; disabled when no band
    /// has a positive thickness.
    pub(crate) fn new(palette: &RockPalette) -> Self {
        let mut out = Self::zeroed();
        let mut top = 0.0f32;
        for (i, &(colour, thickness)) in palette.bands.iter().take(MAX_ROCK_BANDS).enumerate() {
            out.bands[i] = [colour[0], colour[1], colour[2], top];
            top += thickness.max(0.0);
            out.count = i as u32 + 1;
        }
        out.cycle_m = top;
        out.warp_axis = [
            palette.warp_axis[0],
            palette.warp_axis[1],
            palette.warp_axis[2],
            palette.warp_wavelength_m.max(1.0),
        ];
        out.datum_radius_m = palette.datum_radius_m;
        out.warp_m = palette.warp_m;
        out.edge_m = palette.edge_m.max(1.0e-3);
        out.enabled = u32::from(top > 0.0);
        out
    }
}

/// Canopy distances before the vegetation's ranges are set: beyond any view.
const CANOPY_OFF_M: f32 = 1.0e9;

/// Size of the built in debug layers.
const DEBUG_SIZE: u32 = 16;
/// Debug colours by layer: magenta for 0 (air, never a surface material), then grey, brown,
/// green, yellow and white (snow), each with a faint checker so the tile repeat is visible.
const DEBUG_COLOURS: [[u8; 3]; 6] = [
    [255, 0, 255],
    [128, 128, 128],
    [120, 80, 50],
    [70, 130, 50],
    [200, 180, 60],
    [240, 240, 245],
];

/// Matches `struct CanopyRelief` in `terrain.wgsl` (M4.8 V): the camera distances over which
/// far forest lifts the terrain by its canopy height, and the lift's scale (0 for none).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct CanopyRelief {
    /// Distance from which the lift grows, metres.
    pub from_m: f32,
    /// Distance at which it is whole, metres.
    pub full_m: f32,
    /// Scale of the canopy heights (`LightingParams::canopy_relief`).
    pub scale: f32,
    /// Distance at which the crown detail of the relief is whole: where the impostors begin to
    /// thin into the canopy, metres.
    pub crown_from_m: f32,
}

impl CanopyRelief {
    /// No relief.
    pub const OFF: Self = Self {
        from_m: 1.0e9,
        full_m: 2.0e9,
        scale: 0.0,
        crown_from_m: 1.0e9,
    };
}

pub(crate) struct MaterialArray {
    layout: wgpu::BindGroupLayout,
    bind_group: wgpu::BindGroup,
    sampler: wgpu::Sampler,
    /// [`MaterialUniform`] at binding 2.
    uniform: wgpu::Buffer,
    /// [`RockUniform`] at binding 3.
    rock: wgpu::Buffer,
    /// The contents last written to `rock`.
    rock_data: RockUniform,
    /// [`CanopyRelief`] at binding 6 (M4.8 V).
    relief: wgpu::Buffer,
    /// The province texture (binding 4) and column buffer (binding 5).
    provinces: ProvinceResources,
    /// The albedo array bound at binding 0.
    albedo: wgpu::TextureView,
    /// The planet surface map at bindings 6 to 8 (M4.8 A).
    surface: SurfaceMapGpu,
    /// The contents last written to `uniform`.
    data: MaterialUniform,
    bytes: usize,
}

impl MaterialArray {
    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("terrain materials"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2Array,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        // The vertex stage fades the far canopy by distance (D59).
                        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: wgpu::BufferSize::new(
                                size_of::<MaterialUniform>() as u64
                            ),
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        // The vertex stage measures the depth below the datum (M4.8).
                        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: wgpu::BufferSize::new(
                                size_of::<RockUniform>() as u64
                            ),
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Uint,
                            view_dimension: wgpu::TextureViewDimension::D2Array,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 5,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: wgpu::BufferSize::new(
                                size_of::<ProvinceColumnGpu>() as u64
                            ),
                        },
                        count: None,
                    },
                    // The planet surface map (M4.8 A).
                    wgpu::BindGroupLayoutEntry {
                        binding: 6,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2Array,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 7,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 8,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: wgpu::BufferSize::new(
                                size_of::<SurfaceMapUniform>() as u64,
                            ),
                        },
                        count: None,
                    },
                    // The far canopy relief (M4.8 V): the vertex stage lifts the canopy.
                    wgpu::BindGroupLayoutEntry {
                        binding: 9,
                        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: wgpu::BufferSize::new(
                                size_of::<CanopyRelief>() as u64
                            ),
                        },
                        count: None,
                    },
                ],
            });
        // Anisotropy needs linear filters on all three axes; four samples is enough for terrain
        // viewed at grazing angles without the cost of sixteen on an M1.
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("terrain materials"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: 4,
            ..Default::default()
        });
        let debug = prepare(&debug_textures()).unwrap_or_else(|e| {
            // The built in pattern has a fixed valid shape; a failure here is a programming error.
            panic!("the built in material textures must prepare: {e}")
        });
        let (view, bytes) = upload(device, queue, &debug, "terrain materials debug");
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("terrain materials roughness"),
            size: size_of::<MaterialUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let data = MaterialUniform::new(&debug.roughness);
        queue.write_buffer(&uniform, 0, bytemuck::bytes_of(&data));
        let rock = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("terrain rock column"),
            size: size_of::<RockUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&rock, 0, bytemuck::bytes_of(&RockUniform::zeroed()));
        let relief = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("terrain canopy relief"),
            size: size_of::<CanopyRelief>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&relief, 0, bytemuck::bytes_of(&CanopyRelief::OFF));
        let provinces = ProvinceResources::placeholder(device, queue);
        let surface = SurfaceMapGpu::new(device, queue);
        let bind_group = make_bind_group(
            device, &layout, &view, &sampler, &uniform, &rock, &relief, &provinces, &surface,
        );
        Self {
            layout,
            bind_group,
            sampler,
            uniform,
            rock,
            rock_data: RockUniform::zeroed(),
            relief,
            provinces,
            surface,
            albedo: view,
            data,
            bytes,
        }
    }

    /// Replaces the array. On a set the device cannot hold, the previous array stays bound.
    pub(crate) fn set(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        textures: &PreparedMaterialTextures,
    ) -> Result<(), String> {
        validate_limits(device, textures)?;
        let (view, bytes) = upload(device, queue, textures, "terrain materials");
        self.data = MaterialUniform {
            variation: self.data.variation,
            detail_normal: self.data.detail_normal,
            canopy_from_m: self.data.canopy_from_m,
            canopy_full_m: self.data.canopy_full_m,
            plants: self.data.plants,
            ..MaterialUniform::new(&textures.roughness)
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&self.data));
        self.bind_group = make_bind_group(
            device,
            &self.layout,
            &view,
            &self.sampler,
            &self.uniform,
            &self.rock,
            &self.relief,
            &self.provinces,
            &self.surface,
        );
        self.albedo = view;
        self.bytes = bytes;
        Ok(())
    }

    /// Sets the strength of the macro albedo variation and of the cavity bump (D49), both 0 to
    /// leave the M4 image untouched.
    pub(crate) fn set_surface_look(&mut self, queue: &wgpu::Queue, variation: f32, bump: f32) {
        self.data.variation = variation;
        self.data.detail_normal = bump;
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&self.data));
    }

    /// Sets the camera distances over which the far canopy tint fades in (D59): from `from_m`,
    /// full at `full_m` (clamped above `from_m`).
    pub(crate) fn set_canopy_fade(&mut self, queue: &wgpu::Queue, from_m: f32, full_m: f32) {
        self.data.canopy_from_m = from_m.max(0.0);
        self.data.canopy_full_m = full_m.max(self.data.canopy_from_m + 1.0);
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&self.data));
    }

    /// Sets the look of the shrubs and ground plants beyond the drawn ones (D74).
    pub(crate) fn set_plant_look(&mut self, queue: &wgpu::Queue, look: PlantLook) {
        self.data.plants = look;
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&self.data));
    }

    /// Sets the far canopy relief (M4.8 V).
    pub(crate) fn set_canopy_relief(&mut self, queue: &wgpu::Queue, relief: &CanopyRelief) {
        queue.write_buffer(&self.relief, 0, bytemuck::bytes_of(relief));
    }

    /// Sets the rock column of `rock_tint` (M4.8); provinces set before stay in use.
    pub(crate) fn set_rock_palette(&mut self, queue: &wgpu::Queue, palette: &RockPalette) {
        let cells = self.rock_data.province_cells;
        self.rock_data = RockUniform::new(palette);
        self.rock_data.province_cells = cells;
        queue.write_buffer(&self.rock, 0, bytemuck::bytes_of(&self.rock_data));
    }

    /// Sets the province texture and columns (D67): the terrain pass then colours rock by the
    /// province under each pixel. Provinces without bands leave the rock's texture colour.
    pub(crate) fn set_rock_provinces(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        provinces: &RockProvinces,
    ) -> Result<(), String> {
        let side = provinces.cells as usize + 1;
        if provinces.cells == 0 || provinces.ids.len() != 6 * side * side {
            return Err(format!(
                "province ids: {} for {} cells",
                provinces.ids.len(),
                provinces.cells
            ));
        }
        if provinces.columns.is_empty() || provinces.columns.len() > 256 {
            return Err(format!("{} province columns", provinces.columns.len()));
        }
        let max = device.limits().max_texture_dimension_2d;
        if side as u32 > max {
            return Err(format!("province texture side {side} over {max}"));
        }
        let columns: Vec<ProvinceColumnGpu> = provinces
            .columns
            .iter()
            .map(|p| ProvinceColumnGpu::new(p, provinces.radius_m))
            .collect();
        // Ids past the columns read column 0.
        let last = columns.len() as u8 - 1;
        let ids: Vec<u8> = provinces.ids.iter().map(|&i| i.min(last)).collect();
        self.provinces = ProvinceResources::new(device, queue, provinces.cells, &ids, &columns);
        self.rock_data.province_cells = provinces.cells;
        self.rock_data.datum_radius_m = provinces.radius_m;
        self.rock_data.enabled = 1;
        queue.write_buffer(&self.rock, 0, bytemuck::bytes_of(&self.rock_data));
        self.bind_group = make_bind_group(
            device,
            &self.layout,
            &self.albedo,
            &self.sampler,
            &self.uniform,
            &self.rock,
            &self.relief,
            &self.provinces,
            &self.surface,
        );
        Ok(())
    }

    /// Replaces the planet surface map (M4.8 A) and enables it.
    pub(crate) fn set_surface_map(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        map: &SurfaceMap,
    ) {
        self.surface.set(device, queue, map);
        self.bind_group = make_bind_group(
            device,
            &self.layout,
            &self.albedo,
            &self.sampler,
            &self.uniform,
            &self.rock,
            &self.relief,
            &self.provinces,
            &self.surface,
        );
    }

    /// GPU bytes of the surface map's levels, 0 before one is set.
    pub(crate) fn surface_map_bytes(&self) -> usize {
        self.surface.bytes
    }

    pub(crate) fn layout(&self) -> &wgpu::BindGroupLayout {
        &self.layout
    }

    pub(crate) fn bind_group(&self) -> &wgpu::BindGroup {
        &self.bind_group
    }

    /// Bytes of every level of every layer, of the roughness and rock uniforms and of the
    /// province texture and columns.
    pub(crate) fn bytes(&self) -> usize {
        self.bytes
            + size_of::<MaterialUniform>()
            + size_of::<RockUniform>()
            + size_of::<CanopyRelief>()
            + self.provinces.bytes
    }
}

/// Shape checks and the CPU mip chains, without a device, so the work can run on a worker.
pub(crate) fn prepare(textures: &MaterialTextures) -> Result<PreparedMaterialTextures, String> {
    profiling::scope!("materials prepare");
    validate_shape(textures)?;
    let layers = textures
        .layers
        .iter()
        .map(|base| mip_chain(base, textures.size, textures.size))
        .collect();
    Ok(PreparedMaterialTextures {
        size: textures.size,
        layers,
        roughness: textures.roughness.clone(),
    })
}

fn validate_limits(
    device: &wgpu::Device,
    textures: &PreparedMaterialTextures,
) -> Result<(), String> {
    let limits = device.limits();
    if textures.size > limits.max_texture_dimension_2d {
        return Err(format!(
            "material texture size {} is above {}",
            textures.size, limits.max_texture_dimension_2d
        ));
    }
    if textures.layers.len() as u32 > limits.max_texture_array_layers {
        return Err(format!(
            "material layer count {} is above {}",
            textures.layers.len(),
            limits.max_texture_array_layers
        ));
    }
    Ok(())
}

fn validate_shape(textures: &MaterialTextures) -> Result<(), String> {
    if textures.size == 0 {
        return Err("material texture size is 0".into());
    }
    if textures.layers.is_empty() {
        return Err("no material layers".into());
    }
    if textures.layers.len() > TERRAIN_MATERIAL_IDS {
        return Err(format!(
            "{} material layers, the terrain shader blends ids 0 to {} only",
            textures.layers.len(),
            TERRAIN_MATERIAL_IDS - 1
        ));
    }
    let expected = (textures.size * textures.size * 4) as usize;
    if let Some((i, layer)) = textures
        .layers
        .iter()
        .enumerate()
        .find(|(_, l)| l.len() != expected)
    {
        return Err(format!(
            "material layer {i} has {} bytes, expected {expected} for {size} by {size} RGBA8",
            layer.len(),
            size = textures.size
        ));
    }
    if textures.roughness.len() != textures.layers.len() {
        return Err(format!(
            "{} roughness values for {} material layers",
            textures.roughness.len(),
            textures.layers.len()
        ));
    }
    if let Some((i, r)) = textures
        .roughness
        .iter()
        .enumerate()
        .find(|(_, r)| !(0.0..=1.0).contains(*r))
    {
        return Err(format!(
            "material layer {i} has roughness {r}, outside 0 to 1"
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn make_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
    uniform: &wgpu::Buffer,
    rock: &wgpu::Buffer,
    relief: &wgpu::Buffer,
    provinces: &ProvinceResources,
    surface: &SurfaceMapGpu,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("terrain materials"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: uniform.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: rock.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(&provinces.view),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: provinces.columns.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: wgpu::BindingResource::TextureView(&surface.view),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: wgpu::BindingResource::Sampler(&surface.sampler),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: surface.uniform.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 9,
                resource: relief.as_entire_binding(),
            },
        ],
    })
}

/// The surface map's texture, sampler and uniform (M4.8 A).
struct SurfaceMapGpu {
    view: wgpu::TextureView,
    sampler: wgpu::Sampler,
    uniform: wgpu::Buffer,
    /// GPU bytes of the levels of a set map, 0 for the placeholder.
    bytes: usize,
}

impl SurfaceMapGpu {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let placeholder = crate::surface_map::placeholder();
        let (_, view) = crate::surface_map::upload(device, queue, &placeholder);
        // Clamped at the face edges: the texel grids of neighbouring faces meet there, half a
        // texel past the last centre on each side.
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("surface map"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("surface map params"),
            size: size_of::<SurfaceMapUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(
            &uniform,
            0,
            bytemuck::bytes_of(&SurfaceMapUniform::new(1.0, false)),
        );
        Self {
            view,
            sampler,
            uniform,
            bytes: 0,
        }
    }

    fn set(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, map: &SurfaceMap) {
        let (_, view) = crate::surface_map::upload(device, queue, map);
        self.view = view;
        self.bytes = map.bytes();
        queue.write_buffer(
            &self.uniform,
            0,
            bytemuck::bytes_of(&SurfaceMapUniform::new(map.texel_m, true)),
        );
    }
}

/// Creates the sRGB array with a full mip chain and writes every level. Returns the view and the
/// total bytes resident on the GPU.
fn upload(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    textures: &PreparedMaterialTextures,
    label: &str,
) -> (wgpu::TextureView, usize) {
    let size = textures.size;
    let levels = mip_level_count(size);
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: textures.layers.len() as u32,
        },
        mip_level_count: levels,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let mut bytes = 0;
    for (layer, chain) in textures.layers.iter().enumerate() {
        for (level, (width, height, pixels)) in chain.iter().enumerate() {
            bytes += pixels.len();
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: level as u32,
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: 0,
                        z: layer as u32,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                pixels,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(width * 4),
                    rows_per_image: Some(*height),
                },
                wgpu::Extent3d {
                    width: *width,
                    height: *height,
                    depth_or_array_layers: 1,
                },
            );
        }
    }
    let view = texture.create_view(&wgpu::TextureViewDescriptor {
        label: Some(label),
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    (view, bytes)
}

/// Levels down to 1 by 1: floor(log2(size)) + 1.
fn mip_level_count(size: u32) -> u32 {
    debug_assert!(size > 0);
    u32::BITS - size.leading_zeros()
}

/// Every level from the base image down to 1 by 1 as (width, height, RGBA8 sRGB pixels).
fn mip_chain(base: &[u8], width: u32, height: u32) -> Vec<(u32, u32, Vec<u8>)> {
    let to_linear: [f32; 256] = std::array::from_fn(|i| srgb_to_linear(i as u8));
    let mut chain = vec![(width, height, base.to_vec())];
    while let Some((w, h, src)) = chain.last()
        && (*w > 1 || *h > 1)
    {
        let next = downsample(src, *w, *h, &to_linear);
        chain.push(next);
    }
    chain
}

/// Box filter over 2 by 2 source texels, averaged in linear light so dark and bright texels mix
/// as they would on screen (averaging sRGB codes directly darkens the result). Odd dimensions
/// clamp the second sample to the edge. Alpha is averaged as stored.
fn downsample(src: &[u8], width: u32, height: u32, to_linear: &[f32; 256]) -> (u32, u32, Vec<u8>) {
    let w = (width / 2).max(1);
    let h = (height / 2).max(1);
    let mut out = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let mut rgb = [0.0f32; 3];
            let mut alpha = 0.0f32;
            for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let sx = (2 * x + dx).min(width - 1);
                let sy = (2 * y + dy).min(height - 1);
                let i = ((sy * width + sx) * 4) as usize;
                for c in 0..3 {
                    rgb[c] += to_linear[src[i + c] as usize];
                }
                alpha += f32::from(src[i + 3]);
            }
            out.extend(rgb.map(|v| linear_to_srgb(v / 4.0)));
            out.push((alpha / 4.0).round() as u8);
        }
    }
    (w, h, out)
}

fn srgb_to_linear(code: u8) -> f32 {
    let c = f32::from(code) / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb(linear: f32) -> u8 {
    let c = if linear <= 0.003_130_8 {
        linear * 12.92
    } else {
        1.055 * linear.powf(1.0 / 2.4) - 0.055
    };
    (c * 255.0).round().clamp(0.0, 255.0) as u8
}

fn debug_textures() -> MaterialTextures {
    let layers = DEBUG_COLOURS
        .iter()
        .map(|colour| {
            let mut pixels = Vec::with_capacity((DEBUG_SIZE * DEBUG_SIZE * 4) as usize);
            for y in 0..DEBUG_SIZE {
                for x in 0..DEBUG_SIZE {
                    let dark = ((x / 8) + (y / 8)) % 2 == 1;
                    for &c in colour {
                        pixels.push(if dark { c - c / 8 } else { c });
                    }
                    pixels.push(255);
                }
            }
            pixels
        })
        .collect();
    MaterialTextures {
        size: DEBUG_SIZE,
        layers,
        roughness: vec![1.0; DEBUG_COLOURS.len()],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mip_level_count_covers_down_to_one_texel() {
        assert_eq!(mip_level_count(1), 1);
        assert_eq!(mip_level_count(2), 2);
        assert_eq!(mip_level_count(16), 5);
        assert_eq!(mip_level_count(20), 5);
        assert_eq!(mip_level_count(1024), 11);
    }

    #[test]
    fn mip_chain_halves_until_one_texel_and_averages_in_linear_light() {
        // A 4 by 4 image whose left half is black and right half is white.
        let mut base = Vec::new();
        for _y in 0..4 {
            for x in 0..4 {
                let v = if x < 2 { 0 } else { 255 };
                base.extend_from_slice(&[v, v, v, 255]);
            }
        }
        let chain = mip_chain(&base, 4, 4);
        let dims: Vec<(u32, u32)> = chain.iter().map(|(w, h, _)| (*w, *h)).collect();
        assert_eq!(dims, [(4, 4), (2, 2), (1, 1)]);
        assert_eq!(chain.len() as u32, mip_level_count(4));
        let (_, _, level1) = &chain[1];
        assert_eq!(&level1[..4], &[0, 0, 0, 255], "left texel stays black");
        assert_eq!(
            &level1[4..8],
            &[255, 255, 255, 255],
            "right texel stays white"
        );
        let (_, _, level2) = &chain[2];
        // Half black and half white in linear light is sRGB 188, not 128.
        assert_eq!(level2[0], linear_to_srgb(0.5));
        assert_eq!(level2[0], 188);
        assert_eq!(level2[3], 255);
    }

    #[test]
    fn odd_sizes_clamp_at_the_edge() {
        let base = vec![100u8; 3 * 3 * 4];
        let chain = mip_chain(&base, 3, 3);
        let dims: Vec<(u32, u32)> = chain.iter().map(|(w, h, _)| (*w, *h)).collect();
        assert_eq!(dims, [(3, 3), (1, 1)]);
        assert_eq!(chain[1].2, vec![100, 100, 100, 100]);
    }

    #[test]
    fn srgb_round_trips() {
        for code in [0u8, 1, 10, 100, 128, 200, 254, 255] {
            assert_eq!(linear_to_srgb(srgb_to_linear(code)), code);
        }
    }

    #[test]
    fn layers_beyond_the_weighted_ids_are_rejected() {
        let layer = vec![0u8; 4];
        let textures = |count| MaterialTextures {
            size: 1,
            layers: vec![layer.clone(); count],
            roughness: vec![0.5; count],
        };
        assert!(prepare(&textures(TERRAIN_MATERIAL_IDS)).is_ok());
        assert!(prepare(&textures(TERRAIN_MATERIAL_IDS + 1)).is_err());
    }

    #[test]
    fn roughness_needs_one_value_per_layer_within_0_and_1() {
        let base = MaterialTextures {
            size: 1,
            layers: vec![vec![0u8; 4]; 3],
            roughness: vec![0.8, 0.15, 1.0],
        };
        let prepared = prepare(&base).expect("valid");
        assert_eq!(prepared.roughness(), [0.8, 0.15, 1.0]);
        let short = MaterialTextures {
            roughness: vec![0.8],
            ..base.clone()
        };
        assert!(prepare(&short).is_err());
        let out_of_range = MaterialTextures {
            roughness: vec![0.8, 1.5, 1.0],
            ..base
        };
        assert!(prepare(&out_of_range).is_err());
    }

    #[test]
    fn debug_layers_are_well_formed() {
        let debug = debug_textures();
        assert_eq!(debug.layers.len(), DEBUG_COLOURS.len());
        for layer in &debug.layers {
            assert_eq!(layer.len(), (DEBUG_SIZE * DEBUG_SIZE * 4) as usize);
        }
        assert_eq!(&debug.layers[0][..4], &[255, 0, 255, 255]);
    }

    #[test]
    fn the_roughness_uniform_matches_the_wgsl() {
        let (size, offsets) =
            crate::atmosphere::tests::wgsl_struct_layout(crate::terrain::TERRAIN_WGSL, "Materials");
        assert_eq!(size as usize, size_of::<MaterialUniform>());
        assert_eq!(
            offsets,
            [
                std::mem::offset_of!(MaterialUniform, roughness) as u32,
                std::mem::offset_of!(MaterialUniform, variation) as u32,
                std::mem::offset_of!(MaterialUniform, detail_normal) as u32,
                std::mem::offset_of!(MaterialUniform, canopy_from_m) as u32,
                std::mem::offset_of!(MaterialUniform, canopy_full_m) as u32,
                (std::mem::offset_of!(MaterialUniform, plants)
                    + std::mem::offset_of!(PlantLook, ground)) as u32,
                (std::mem::offset_of!(MaterialUniform, plants)
                    + std::mem::offset_of!(PlantLook, shrub)) as u32,
                (std::mem::offset_of!(MaterialUniform, plants)
                    + std::mem::offset_of!(PlantLook, drift_seed)) as u32,
            ]
        );
        let uniform = MaterialUniform::new(&[0.8, 0.9, 0.85, 0.7, 0.55, 0.15]);
        assert_eq!(uniform.roughness[0], [0.8, 0.9, 0.85, 0.7]);
        assert_eq!(uniform.roughness[1], [0.55, 0.15, 1.0, 1.0]);
        assert_eq!(uniform.roughness[3], [1.0; 4]);
    }

    #[test]
    fn the_rock_uniform_matches_the_wgsl() {
        let (size, offsets) = crate::atmosphere::tests::wgsl_struct_layout(
            crate::terrain::TERRAIN_WGSL,
            "RockColumn",
        );
        assert_eq!(size as usize, size_of::<RockUniform>());
        assert_eq!(
            offsets,
            [
                std::mem::offset_of!(RockUniform, bands) as u32,
                std::mem::offset_of!(RockUniform, warp_axis) as u32,
                std::mem::offset_of!(RockUniform, cycle_m) as u32,
                std::mem::offset_of!(RockUniform, count) as u32,
                std::mem::offset_of!(RockUniform, datum_radius_m) as u32,
                std::mem::offset_of!(RockUniform, warp_m) as u32,
                std::mem::offset_of!(RockUniform, edge_m) as u32,
                std::mem::offset_of!(RockUniform, enabled) as u32,
                std::mem::offset_of!(RockUniform, province_cells) as u32,
                std::mem::offset_of!(RockUniform, pad1) as u32,
            ]
        );
        let (size, offsets) = crate::atmosphere::tests::wgsl_struct_layout(
            crate::terrain::TERRAIN_WGSL,
            "ProvinceColumn",
        );
        assert_eq!(size as usize, size_of::<ProvinceColumnGpu>());
        assert_eq!(
            offsets,
            [
                std::mem::offset_of!(ProvinceColumnGpu, bands) as u32,
                std::mem::offset_of!(ProvinceColumnGpu, warp_axis) as u32,
                std::mem::offset_of!(ProvinceColumnGpu, dip) as u32,
                std::mem::offset_of!(ProvinceColumnGpu, cycle_m) as u32,
                std::mem::offset_of!(ProvinceColumnGpu, count) as u32,
                std::mem::offset_of!(ProvinceColumnGpu, datum_m) as u32,
                std::mem::offset_of!(ProvinceColumnGpu, warp_m) as u32,
                std::mem::offset_of!(ProvinceColumnGpu, edge_m) as u32,
                std::mem::offset_of!(ProvinceColumnGpu, datum_radius_m) as u32,
                std::mem::offset_of!(ProvinceColumnGpu, pad0) as u32,
                std::mem::offset_of!(ProvinceColumnGpu, pad1) as u32,
            ]
        );
        let palette = RockPalette {
            bands: vec![([0.1, 0.2, 0.3], 5.0), ([0.4, 0.5, 0.6], 7.0)],
            datum_radius_m: 600_000.0,
            warp_m: 10.0,
            warp_wavelength_m: 2000.0,
            warp_axis: [0.0, 1.0, 0.0],
            edge_m: 0.5,
            dip: 0.1,
            dip_axis: [1.0, 0.0, 0.0],
        };
        let c = ProvinceColumnGpu::new(&palette, 599_900.0);
        assert_eq!(c.datum_m, 100.0);
        assert_eq!(c.dip, [1.0, 0.0, 0.0, 0.1]);
        let u = RockUniform::new(&palette);
        assert_eq!(u.count, 2);
        assert_eq!(u.cycle_m, 12.0);
        assert_eq!(u.bands[1], [0.4, 0.5, 0.6, 5.0]);
        assert_eq!(u.enabled, 1);
    }

    /// The G-buffer texel at `(x, y)` of the albedo and normal targets, read by a compute pass
    /// (the targets are not copyable).
    fn read_gbuffer(s: &crate::water::tests::frames::Scene, x: u32, y: u32) -> [[f32; 4]; 2] {
        let source = format!(
            r"
@group(0) @binding(0) var albedo: texture_2d<f32>;
@group(0) @binding(1) var normal: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<vec4<f32>, 2>;
@compute @workgroup_size(1)
fn main() {{
    out[0] = textureLoad(albedo, vec2<i32>({x}, {y}), 0);
    out[1] = textureLoad(normal, vec2<i32>({x}, {y}), 0);
}}
"
        );
        let device = &s.device;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gbuffer readback"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("gbuffer readback"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let out = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gbuffer readback out"),
            size: 32,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gbuffer readback"),
            size: 32,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let targets = &s.passes.targets;
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gbuffer readback"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&targets.albedo),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&targets.normal),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: out.as_entire_binding(),
                },
            ],
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&out, 0, &readback, 0, 32);
        s.queue.submit([encoder.finish()]);
        readback.map_async(wgpu::MapMode::Read, .., |r| r.expect("map"));
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
        let data = readback.get_mapped_range(..).expect("mapped");
        let v: &[[f32; 4]] = bytemuck::cast_slice(&data);
        [v[0], v[1]]
    }

    /// Beyond the trees' range a vertex's canopy cover turns the ground into the far canopy
    /// (D59): darker and greener, rough, with the canopy's openness; inside the range, or with no
    /// cover, the ground keeps its own look.
    #[test]
    fn the_far_canopy_tints_the_ground_beyond_the_trees() {
        let Some(mut s) = crate::water::tests::frames::Scene::new(64, 48) else {
            eprintln!("no GPU adapter available, skipping the_far_canopy_tints_the_ground");
            return;
        };
        let textures = MaterialTextures {
            size: 4,
            layers: vec![[255u8, 0, 255, 255], [150, 170, 110, 255]]
                .into_iter()
                .map(|texel| texel.iter().copied().cycle().take(4 * 4 * 4).collect())
                .collect(),
            roughness: vec![1.0, 0.6],
        };
        let prepared = prepare(&textures).expect("textures");
        s.passes
            .terrain
            .set_material_textures(&s.device, &s.queue, &prepared);
        let frame = crate::atmosphere::tests::frame_input(
            600_000.0,
            2.0,
            glam::Vec3::new(0.0, 0.7, 0.7),
            glam::Vec3::new(0.0, -0.5, -1.0),
            s.width,
            s.height,
        );
        s.flat_canopy(glam::Vec3::new(-64.0, -5.0, -42.0), 64.0, 1, 15);
        s.flat_canopy(glam::Vec3::new(0.0, -5.0, -42.0), 64.0, 1, 0);
        let cy = s.height / 2;
        let read = |s: &crate::water::tests::frames::Scene| {
            [s.width / 4, 3 * s.width / 4].map(|x| read_gbuffer(s, x, cy))
        };
        // Within the range (the fade starts beyond the view): both quads alike.
        s.render(&frame, 1);
        let [near_cover, near_bare] = read(&s);
        assert!(
            (near_cover[0][1] - near_bare[0][1]).abs() < 1.0e-3,
            "{near_cover:?} {near_bare:?}"
        );
        // Beyond the range: the covered quad is the canopy.
        s.passes.terrain.set_canopy_fade(&s.queue, 1.0, 2.0);
        s.render(&frame, 1);
        let [cover, bare] = read(&s);
        assert!(
            (bare[0][1] - near_bare[0][1]).abs() < 1.0e-3,
            "no cover, no tint"
        );
        assert!(cover[0][1] < 0.5 * bare[0][1], "darker: {cover:?} {bare:?}");
        assert!(
            cover[0][1] > cover[0][0] && cover[0][1] > cover[0][2],
            "green: {cover:?}"
        );
        assert!((cover[0][3] - 0.9).abs() < 1.5 / 255.0, "rough: {cover:?}");
        assert!((cover[1][3] - 0.45).abs() < 1.0e-2, "open: {cover:?}");
    }

    /// The terrain pass writes the roughness of the drawn material into the albedo alpha and one
    /// minus the texture's alpha (the openness) into the normal's w (D39), read back from the
    /// G-buffer for two materials of different roughness and openness.
    #[test]
    fn the_gbuffer_carries_the_roughness_and_the_cavity() {
        let Some(mut s) = crate::water::tests::frames::Scene::new(64, 48) else {
            eprintln!("no GPU adapter available, skipping the_gbuffer_carries_the_roughness");
            return;
        };
        let layer = |rgb: [u8; 3], alpha: u8| -> Vec<u8> {
            rgb.iter()
                .chain(&[alpha])
                .copied()
                .cycle()
                .take(4 * 4 * 4)
                .collect()
        };
        let textures = MaterialTextures {
            size: 4,
            layers: vec![
                layer([255, 0, 255], 255),
                layer([150, 150, 145], 255),
                layer([120, 80, 50], 102),
            ],
            roughness: vec![1.0, 0.8, 0.15],
        };
        let prepared = prepare(&textures).expect("textures");
        s.passes
            .terrain
            .set_material_textures(&s.device, &s.queue, &prepared);
        let frame = crate::atmosphere::tests::frame_input(
            600_000.0,
            2.0,
            glam::Vec3::new(0.0, 0.7, 0.7),
            glam::Vec3::new(0.0, -0.5, -1.0),
            s.width,
            s.height,
        );
        s.flat(glam::Vec3::new(-64.0, -5.0, -42.0), 64.0, 1);
        s.flat(glam::Vec3::new(0.0, -5.0, -42.0), 64.0, 2);
        s.render(&frame, 1);
        let cy = s.height / 2;
        for (x, material, roughness, cavity) in [
            (s.width / 4, 1, 0.8f32, 0.0f32),
            (3 * s.width / 4, 2, 0.15, 1.0 - 0.4),
        ] {
            let [albedo, normal] = read_gbuffer(&s, x, cy);
            assert!(
                (albedo[3] - roughness).abs() < 1.5 / 255.0,
                "material {material}: roughness {} for {roughness}",
                albedo[3]
            );
            assert!(
                (normal[3] - cavity).abs() < 1.0e-2,
                "material {material}: cavity {} for {cavity}",
                normal[3]
            );
            assert!(normal[1] > 0.99, "the floor faces up: {normal:?}");
        }
    }
}
