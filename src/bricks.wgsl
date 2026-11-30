const DENSITY_EPS = 0.001;
const VELOCITY_EPS = 0.08;

struct BrickParams {
  center: vec3<f32>,
  radius: f32,
  painting: f32,
  force_shell: u32,
  dim: u32,
}

struct MarkInfo {
  scalar_dim: u32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
}

struct OccParams {
  dim: u32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
}

fn brick_of(index: u32, dim: u32) -> vec3<u32> {
  let x = index % dim;
  let y = (index / dim) % dim;
  return vec3<u32>(x, y, index / (dim * dim));
}

fn brick_index(b: vec3<u32>, dim: u32) -> u32 {
  return b.x + dim * (b.y + dim * b.z);
}

@group(0) @binding(0) var scalar_density: texture_3d<f32>;
@group(0) @binding(1) var<storage, read_write> scalar_mask: array<u32>;
@group(0) @binding(2) var<storage, read_write> occupancy: array<atomic<u32>>;

// One thread per 8³ scalar brick. Density above the visible threshold marks the
// brick and the 32³ occupancy cell that contains it.
@compute @workgroup_size(64)
fn mark_scalar(@builtin(global_invocation_id) id: vec3<u32>) {
  let grid = textureDimensions(scalar_density).x;
  let dim = grid / 8u;
  if (id.x >= dim * dim * dim) {
    return;
  }
  let origin = vec3<i32>(brick_of(id.x, dim)) * 8;
  var density_hit = false;
  for (var z = 0; z < 8; z++) {
    for (var y = 0; y < 8; y++) {
      for (var x = 0; x < 8; x++) {
        if (textureLoad(scalar_density, origin + vec3(x, y, z), 0).r > DENSITY_EPS) {
          density_hit = true;
        }
      }
    }
  }
  scalar_mask[id.x] = select(0u, 1u, density_hit);
  if (density_hit) {
    let occ_dim = grid / 32u;
    let cell = brick_of(id.x, dim) / 4u;
    atomicStore(&occupancy[brick_index(cell, occ_dim)], 1u);
  }
}

@group(0) @binding(0) var velocity_in: texture_3d<f32>;
@group(0) @binding(1) var<storage, read> scalar_mask_in: array<u32>;
@group(0) @binding(2) var<storage, read_write> velocity_mask: array<u32>;
@group(0) @binding(3) var<uniform> mark_info: MarkInfo;

fn scalar_bricks_active(velocity_brick: vec3<u32>, vel_size: u32) -> bool {
  let scalar_dim = mark_info.scalar_dim;
  let start = vec3<f32>(velocity_brick * 8u) / f32(vel_size) * f32(scalar_dim);
  let end = vec3<f32>((velocity_brick + 1u) * 8u) / f32(vel_size) * f32(scalar_dim);
  let s0 = vec3<u32>(clamp(floor(start), vec3<f32>(0.0), vec3<f32>(f32(scalar_dim) - 1.0)));
  let s1 = vec3<u32>(clamp(ceil(end) - 1.0, vec3<f32>(0.0), vec3<f32>(f32(scalar_dim) - 1.0)));
  for (var z = s0.z; z <= s1.z; z++) {
    for (var y = s0.y; y <= s1.y; y++) {
      for (var x = s0.x; x <= s1.x; x++) {
        if (scalar_mask_in[brick_index(vec3<u32>(x, y, z), scalar_dim)] != 0u) {
          return true;
        }
      }
    }
  }
  return false;
}

// Velocity bricks stay live where the flow is real, or where a scalar brick of smoke overlaps them.
@compute @workgroup_size(64)
fn mark_velocity(@builtin(global_invocation_id) id: vec3<u32>) {
  let vel_size = textureDimensions(velocity_in).x;
  let dim = vel_size / 8u;
  if (id.x >= dim * dim * dim) {
    return;
  }
  let brick = brick_of(id.x, dim);
  let origin = vec3<i32>(brick) * 8;
  var live = scalar_bricks_active(brick, vel_size);
  if (!live) {
    let limit = VELOCITY_EPS * VELOCITY_EPS;
    for (var z = 0; z < 8; z++) {
      for (var y = 0; y < 8; y++) {
        for (var x = 0; x < 8; x++) {
          let vel = textureLoad(velocity_in, origin + vec3(x, y, z), 0).xyz;
          if (dot(vel, vel) > limit) {
            live = true;
          }
        }
      }
    }
  }
  velocity_mask[id.x] = select(0u, 1u, live);
}

@group(0) @binding(0) var<storage, read> mask_in: array<u32>;
@group(0) @binding(1) var<storage, read_write> dilated_out: array<u32>;
@group(0) @binding(2) var<uniform> params: BrickParams;

fn brush_covers(b: vec3<i32>) -> bool {
  if (params.painting <= 0.5) {
    return false;
  }
  let center = (vec3<f32>(b) + 0.5) * 8.0;
  return distance(center, params.center) <= params.radius + 8.0;
}

// 3x3x3 dilation is the 1-brick apron. The brush is included before dilation so
// a stroke into empty air has neighbor bricks ready. The velocity shell is forced
// without a second dilation, so empty faces still get the outflow rule.
@compute @workgroup_size(64)
fn dilate(@builtin(global_invocation_id) id: vec3<u32>) {
  let dim = params.dim;
  if (id.x >= dim * dim * dim) {
    return;
  }
  let b = vec3<i32>(brick_of(id.x, dim));
  var on = 0u;
  if (params.force_shell != 0u) {
    let u = vec3<u32>(b);
    if (u.x == 0u || u.y == 0u || u.z == 0u || u.x + 1u == dim || u.y + 1u == dim || u.z + 1u == dim) {
      on = 1u;
    }
  }
  let dim_i = i32(dim);
  for (var z = -1; z <= 1; z++) {
    for (var y = -1; y <= 1; y++) {
      for (var x = -1; x <= 1; x++) {
        let n = b + vec3<i32>(x, y, z);
        if (any(n < vec3<i32>(0)) || any(n >= vec3<i32>(dim_i))) {
          continue;
        }
        if (mask_in[brick_index(vec3<u32>(n), dim)] != 0u || brush_covers(n)) {
          on = 1u;
        }
      }
    }
  }
  dilated_out[id.x] = on;
}

@group(0) @binding(0) var<storage, read> dilated_in: array<u32>;
@group(0) @binding(1) var<storage, read_write> counter: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> brick_list: array<u32>;
@group(0) @binding(3) var<uniform> compact_params: BrickParams;

@compute @workgroup_size(64)
fn compact(@builtin(global_invocation_id) id: vec3<u32>) {
  let dim = compact_params.dim;
  if (id.x >= dim * dim * dim) {
    return;
  }
  if (dilated_in[id.x] == 0u) {
    return;
  }
  let slot = atomicAdd(&counter[0], 1u);
  let origin = brick_of(id.x, dim) * 8u;
  brick_list[slot] = origin.x | (origin.y << 10u) | (origin.z << 20u);
}

@group(0) @binding(0) var<storage, read_write> counter_in: array<atomic<u32>>;
@group(0) @binding(1) var<storage, read_write> indirect_out: array<u32>;

// (brickCount, 2, 1). The extra y workgroup is the upper 4 slices of the 8³ brick.
@compute @workgroup_size(1)
fn write_indirect() {
  indirect_out[0] = atomicLoad(&counter_in[0]);
  indirect_out[1] = 2u;
  indirect_out[2] = 1u;
}

@group(0) @binding(0) var<storage, read_write> occ_in: array<atomic<u32>>;
@group(0) @binding(1) var<storage, read_write> occ_out: array<u32>;
@group(0) @binding(2) var<uniform> occ_params: OccParams;

// One-cell apron so the raymarch starts fine steps before it hits filtered smoke.
@compute @workgroup_size(64)
fn dilate_occupancy(@builtin(global_invocation_id) id: vec3<u32>) {
  let dim = occ_params.dim;
  if (id.x >= dim * dim * dim) {
    return;
  }
  let b = vec3<i32>(brick_of(id.x, dim));
  var on = 0u;
  let dim_i = i32(dim);
  for (var z = -1; z <= 1; z++) {
    for (var y = -1; y <= 1; y++) {
      for (var x = -1; x <= 1; x++) {
        let n = b + vec3<i32>(x, y, z);
        if (any(n < vec3<i32>(0)) || any(n >= vec3<i32>(dim_i))) {
          continue;
        }
        if (atomicLoad(&occ_in[brick_index(vec3<u32>(n), dim)]) != 0u) {
          on = 1u;
        }
      }
    }
  }
  occ_out[id.x] = on;
}
