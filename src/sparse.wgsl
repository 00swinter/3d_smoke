// 512³ virtual grid, 64³ pages of 8³ cores. The pool is 16³ slots (4096 bricks).
// Each slot is a 10³ block: texel 0 and texel 9 are the apron, 1..8 are the core.
const EMPTY_BRICK: u32 = 0xFFFFFFFFu;
const PAGE_RESOLUTION: i32 = 64;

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

// Stack: free_count is the number of ids still available. Pop reads ids[free_count - 1].
struct FreeBricks {
  free_count: atomic<u32>,
  ids: array<u32, 4096>,
}

// Packed allocated brick ids. workgroup_id.x indexes this list.
struct ActiveBricks {
  ids: array<u32, 4096>,
}

// Reverse lookup by brick id. xyz is the page coordinate, w is age.
struct BrickCoords {
  coord: array<vec4<u32>, 4096>,
}

// x is the live brick count. y and z stay 1 so this buffer can drive dispatchWorkgroupsIndirect.
struct IndirectArgs {
  active_count: atomic<u32>,
  groups_y: u32,
  groups_z: u32,
}
