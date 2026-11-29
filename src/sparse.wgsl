// Dimension constants (VIRTUAL_SIZE, PAGE_RESOLUTION, POOL_SLOTS_U, BRICK_CAPACITY_U, POOL_SIZE_F)
// are prepended automatically from src/sparse.ts so changing grid/pool scale is a single-file edit.
// Each slot is a 10³ block: texel 0 and texel 9 are the 1-voxel apron, 1..8 are the 8³ core.
const EMPTY_BRICK: u32 = 0xFFFFFFFFu;
const NEW_BRICK_FLAG: u32 = 0x80000000u;
const AGE_MASK: u32 = 0x7FFFFFFFu;

fn brick_slot(brick_id: u32) -> vec3<u32> {
  let s = POOL_SLOTS_U;
  return vec3<u32>(brick_id % s, (brick_id / s) % s, brick_id / (s * s));
}

fn pool_origin(brick_id: u32) -> vec3<u32> {
  return brick_slot(brick_id) * 10u;
}

// local_pos is an interior voxel in 0..7.
fn interior_texel(brick_id: u32, local_pos: vec3<u32>) -> vec3<u32> {
  return pool_origin(brick_id) + local_pos + vec3<u32>(1u);
}

fn page_flat_index(page: vec3<u32>) -> u32 {
  return page.x + page.y * PAGE_RESOLUTION_U + page.z * (PAGE_RESOLUTION_U * PAGE_RESOLUTION_U);
}

// local_f in [0, 8] maps into the brick's core + 0.5-texel apron span [1, 9] / POOL_SIZE_F.
fn pool_uvw_in_brick(brick_id: u32, local_f: vec3<f32>) -> vec3<f32> {
  return (vec3<f32>(pool_origin(brick_id)) + 1.0 + local_f) / POOL_SIZE_F;
}

// Trilinear sample in virtual [0, VIRTUAL_SIZE_F]³ coordinates (voxel g has center g + 0.5).
fn sample_sparse_pool(
  pool: texture_3d<f32>,
  samp: sampler,
  pages: texture_3d<u32>,
  vpos: vec3<f32>,
) -> vec4<f32> {
  let clamped = clamp(vpos, vec3<f32>(0.0), vec3<f32>(VIRTUAL_SIZE_F - 0.01));
  let page = min(vec3<i32>(floor(clamped * 0.125)), vec3<i32>(PAGE_RESOLUTION - 1));
  let brick_id = textureLoad(pages, page, 0).r;
  if (brick_id == EMPTY_BRICK) {
    return vec4<f32>(0.0);
  }
  let local_f = clamped - vec3<f32>(page * 8);
  return textureSampleLevel(pool, samp, pool_uvw_in_brick(brick_id, local_f), 0.0);
}

struct FreeBricks {
  free_count: atomic<u32>,
  available: u32,
  claim_index: atomic<u32>,
  pad0: u32,
  ids: array<u32, BRICK_CAPACITY_U>,
}

struct ActiveBricks {
  ids: array<u32, BRICK_CAPACITY_U>,
}

struct BrickCoords {
  coord: array<vec4<u32>, BRICK_CAPACITY_U>,
}

struct IndirectArgs {
  active_count: atomic<u32>,
  groups_y: u32,
  groups_z: u32,
}

struct NewBricks {
  count: atomic<u32>,
  groups_y: u32,
  groups_z: u32,
  pad0: u32,
  ids: array<u32, BRICK_CAPACITY_U>,
}

struct Emitter {
  center: vec3<f32>,
  radius: f32,
  inject: vec3<f32>,
  dose: f32,
  color: vec3<f32>,
  painting: f32,
  burst_center: vec3<f32>,
  burst_radius: f32,
  burst_color: vec3<f32>,
  expansion_rate: f32,
  burst_dose: f32,
  time: f32,
  pad0: f32,
  pad1: f32,
  prev_center: vec3<f32>,
  pad2: f32,
}
