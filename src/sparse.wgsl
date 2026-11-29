// 512³ virtual grid, 64³ pages of 8³ cores. The pool is 16³ slots (4096 bricks).
// Each slot is a 10³ block: texel 0 and texel 9 are the apron, 1..8 are the core.
const EMPTY_BRICK: u32 = 0xFFFFFFFFu;
const NEW_BRICK_FLAG: u32 = 0x80000000u;
const AGE_MASK: u32 = 0x7FFFFFFFu;

const VIRTUAL_SIZE: i32 = 512;
const VIRTUAL_SIZE_U: u32 = 512u;
const VIRTUAL_SIZE_F: f32 = 512.0;
const PAGE_RESOLUTION: i32 = 64;
const PAGE_RESOLUTION_U: u32 = 64u;
const PAGE_RESOLUTION_F: f32 = 64.0;
const POOL_SIZE_F: f32 = 160.0;

fn brick_slot(brick_id: u32) -> vec3<u32> {
  return vec3<u32>(brick_id % 16u, (brick_id / 16u) % 16u, brick_id / 256u);
}

fn pool_origin(brick_id: u32) -> vec3<u32> {
  return brick_slot(brick_id) * 10u;
}

// local_pos is an interior voxel in 0..7.
fn interior_texel(brick_id: u32, local_pos: vec3<u32>) -> vec3<u32> {
  return pool_origin(brick_id) + local_pos + vec3<u32>(1u);
}

fn page_flat_index(page: vec3<u32>) -> u32 {
  return page.x + page.y * 64u + page.z * 4096u;
}

// local_f in [0, 8] maps into the brick's core + 0.5-texel apron span [1, 9] / 160.
fn pool_uvw_in_brick(brick_id: u32, local_f: vec3<f32>) -> vec3<f32> {
  return (vec3<f32>(pool_origin(brick_id)) + 1.0 + local_f) / POOL_SIZE_F;
}

// Trilinear sample in virtual [0, 512]³ coordinates (voxel g has center g + 0.5).
fn sample_sparse_pool(
  pool: texture_3d<f32>,
  samp: sampler,
  pages: texture_3d<u32>,
  vpos: vec3<f32>,
) -> vec4<f32> {
  let clamped = clamp(vpos, vec3<f32>(0.0), vec3<f32>(511.9995));
  let page = vec3<i32>(floor(clamped * 0.125));
  let brick_id = textureLoad(pages, page, 0).r;
  if (brick_id == EMPTY_BRICK) {
    return vec4<f32>(0.0);
  }
  let local_f = clamped - vec3<f32>(page * 8);
  return textureSampleLevel(pool, samp, pool_uvw_in_brick(brick_id, local_f), 0.0);
}

// Free-list stack: Recycle pushes at ids[atomicAdd(&free_count, 1u)].
// Allocate snapshots available = free_count and claims ids[available - 1u - atomicAdd(&claim_index, 1u)].
struct FreeBricks {
  free_count: atomic<u32>,
  available: u32,
  claim_index: atomic<u32>,
  pad0: u32,
  ids: array<u32, 4096>,
}

// Packed allocated brick ids. workgroup_id.x indexes this list.
struct ActiveBricks {
  ids: array<u32, 4096>,
}

// Reverse lookup by brick id. xyz is the page coordinate (0..63), w is empty age | NEW_BRICK_FLAG.
struct BrickCoords {
  coord: array<vec4<u32>, 4096>,
}

// x is the live brick count. y and z stay 1 so this buffer drives dispatchWorkgroupsIndirect.
struct IndirectArgs {
  active_count: atomic<u32>,
  groups_y: u32,
  groups_z: u32,
}

// Header doubles as dispatchWorkgroupsIndirect args (count, 1, 1) for clearing newly claimed bricks.
struct NewBricks {
  count: atomic<u32>,
  groups_y: u32,
  groups_z: u32,
  pad0: u32,
  ids: array<u32, 4096>,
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
  pad0: f32,
  pad1: f32,
  pad2: f32,
}
