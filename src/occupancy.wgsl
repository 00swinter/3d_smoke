// Appended to sparse.wgsl. Pure-GPU dynamic brick allocation, density-driven dilation, and recycling.
// Rule: Allocate and retain bricks ONLY where density > 0.005 (faint velocity in empty air is ignored).

@group(0) @binding(0) var page_table_write: texture_storage_3d<r32uint, write>;
@group(0) @binding(1) var<storage, read_write> free_bricks: FreeBricks;
@group(0) @binding(2) var<storage, read> active_in: ActiveBricks;
@group(0) @binding(3) var<storage, read_write> active_out: ActiveBricks;
@group(0) @binding(4) var<storage, read_write> brick_coords: BrickCoords;
@group(0) @binding(5) var<storage, read_write> page_claimed: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> dilate_masks: array<u32>;
@group(0) @binding(7) var<storage, read_write> indirect: IndirectArgs;
@group(0) @binding(8) var scalars_pool: texture_3d<f32>;
@group(0) @binding(9) var velocity_pool: texture_3d<f32>;
@group(0) @binding(10) var<storage, read_write> survivor_indirect: IndirectArgs;
@group(0) @binding(11) var<storage, read_write> new_bricks: NewBricks;

struct NewBricksRead {
  count: u32,
  groups_y: u32,
  groups_z: u32,
  pad0: u32,
  ids: array<u32, BRICK_CAPACITY_U>,
}

@group(0) @binding(12) var<uniform> emitter: Emitter;
@group(0) @binding(13) var clear_pool_out: texture_storage_3d<rgba16float, write>;
@group(0) @binding(14) var<storage, read> new_bricks_read: NewBricksRead;

const DENSITY_ALLOC: f32 = 0.005;
const ADVECT_DT: f32 = 0.5;
const GRACE_FRAMES: u32 = 8u;

var<workgroup> wg_occupied: atomic<u32>;
var<workgroup> wg_dilate: atomic<u32>;

@compute @workgroup_size(8, 8, 8)
fn evaluate_and_recycle(
  @builtin(workgroup_id) workgroup_id: vec3<u32>,
  @builtin(local_invocation_id) local_pos: vec3<u32>,
  @builtin(local_invocation_index) local_index: u32,
) {
  if (local_index == 0u) {
    atomicStore(&wg_occupied, 0u);
    atomicStore(&wg_dilate, 0u);
  }
  workgroupBarrier();

  let brick_id = active_in.ids[workgroup_id.x];
  let texel = vec3<i32>(interior_texel(brick_id, local_pos));
  let dens = textureLoad(scalars_pool, texel, 0).r;

  // Strict density > 0.005 occupancy & dilation rule (faint velocity alone never allocates/retains bricks).
  if (dens > DENSITY_ALLOC) {
    atomicStore(&wg_occupied, 1u);

    let vel = textureLoad(velocity_pool, texel, 0).xyz;
    let next_local = vec3<f32>(local_pos) + vec3<f32>(0.5) + ADVECT_DT * vel;

    let rx_lo = local_pos.x == 0u || next_local.x < 0.25;
    let rx_hi = local_pos.x == 7u || next_local.x > 7.75;
    let ry_lo = local_pos.y == 0u || next_local.y < 0.25;
    let ry_hi = local_pos.y == 7u || next_local.y > 7.75;
    let rz_lo = local_pos.z == 0u || next_local.z < 0.25;
    let rz_hi = local_pos.z == 7u || next_local.z > 7.75;

    var mask = 0u;
    for (var dz = -1; dz <= 1; dz++) {
      let z_ok = dz == 0 || (dz == -1 && rz_lo) || (dz == 1 && rz_hi);
      if (!z_ok) {
        continue;
      }
      for (var dy = -1; dy <= 1; dy++) {
        let y_ok = dy == 0 || (dy == -1 && ry_lo) || (dy == 1 && ry_hi);
        if (!y_ok) {
          continue;
        }
        for (var dx = -1; dx <= 1; dx++) {
          let x_ok = dx == 0 || (dx == -1 && rx_lo) || (dx == 1 && rx_hi);
          if (!x_ok) {
            continue;
          }
          let bit = u32(dx + 1) + u32(dy + 1) * 3u + u32(dz + 1) * 9u;
          if (bit != 13u) {
            mask |= (1u << bit);
          }
        }
      }
    }
    if (mask != 0u) {
      atomicOr(&wg_dilate, mask);
    }
  }

  workgroupBarrier();

  if (local_index == 0u) {
    let info = brick_coords.coord[brick_id];
    let page = info.xyz;
    let prev_age = info.w & AGE_MASK;
    let occupied = atomicLoad(&wg_occupied) != 0u;

    if (occupied) {
      let slot = atomicAdd(&indirect.active_count, 1u);
      active_out.ids[slot] = brick_id;
      dilate_masks[slot] = atomicLoad(&wg_dilate);
      brick_coords.coord[brick_id] = vec4<u32>(page, 0u);
    } else {
      let next_age = prev_age + 1u;
      if (next_age < GRACE_FRAMES) {
        let slot = atomicAdd(&indirect.active_count, 1u);
        active_out.ids[slot] = brick_id;
        dilate_masks[slot] = 0u;
        brick_coords.coord[brick_id] = vec4<u32>(page, next_age);
      } else {
        let push_idx = atomicAdd(&free_bricks.free_count, 1u);
        free_bricks.ids[push_idx] = brick_id;
        atomicStore(&page_claimed[page_flat_index(page)], 0u);
        textureStore(page_table_write, vec3<i32>(page), vec4<u32>(EMPTY_BRICK, 0u, 0u, 0u));
      }
    }
  }
}

@compute @workgroup_size(1)
fn begin_allocate() {
  let survivors = atomicLoad(&indirect.active_count);
  atomicStore(&survivor_indirect.active_count, survivors);
  survivor_indirect.groups_y = 1u;
  survivor_indirect.groups_z = 1u;

  free_bricks.available = atomicLoad(&free_bricks.free_count);
  atomicStore(&free_bricks.claim_index, 0u);

  atomicStore(&new_bricks.count, 0u);
  new_bricks.groups_y = 1u;
  new_bricks.groups_z = 1u;
}

fn try_claim_page(target_page: vec3<i32>) {
  if (any(target_page < vec3<i32>(0)) || any(target_page >= vec3<i32>(PAGE_RESOLUTION))) {
    return;
  }
  let page_u = vec3<u32>(target_page);
  let flat_idx = page_flat_index(page_u);
  if (atomicLoad(&page_claimed[flat_idx]) != 0u) {
    return;
  }
  if (atomicExchange(&page_claimed[flat_idx], 1u) != 0u) {
    return;
  }

  let claim = atomicAdd(&free_bricks.claim_index, 1u);
  if (claim >= free_bricks.available) {
    atomicStore(&page_claimed[flat_idx], 0u);
    return;
  }

  let brick_id = free_bricks.ids[free_bricks.available - 1u - claim];
  let active_slot = atomicAdd(&indirect.active_count, 1u);
  active_out.ids[active_slot] = brick_id;

  let new_slot = atomicAdd(&new_bricks.count, 1u);
  new_bricks.ids[new_slot] = brick_id;

  brick_coords.coord[brick_id] = vec4<u32>(page_u, NEW_BRICK_FLAG);
  textureStore(page_table_write, target_page, vec4<u32>(brick_id, 0u, 0u, 0u));
}

@compute @workgroup_size(32)
fn dilate_bricks(
  @builtin(workgroup_id) workgroup_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>,
) {
  let idx = local_id.x;
  if (idx >= 27u || idx == 13u) {
    return;
  }
  let mask = dilate_masks[workgroup_id.x];
  if ((mask & (1u << idx)) == 0u) {
    return;
  }

  let brick_id = active_out.ids[workgroup_id.x];
  let page = vec3<i32>(brick_coords.coord[brick_id].xyz);
  let dx = i32(idx % 3u) - 1;
  let dy = i32((idx / 3u) % 3u) - 1;
  let dz = i32(idx / 9u) - 1;
  try_claim_page(page + vec3<i32>(dx, dy, dz));
}

@compute @workgroup_size(4, 4, 4)
fn seed_emitter_bricks(@builtin(global_invocation_id) page: vec3<u32>) {
  if (any(page >= vec3<u32>(PAGE_RESOLUTION_U))) {
    return;
  }

  let box_min = vec3<f32>(page * 8u);
  let box_max = box_min + vec3<f32>(8.0);
  let box_center = box_min + vec3<f32>(4.0);
  var needed = false;

  // Allocate emitter bricks only when injecting density > 0.005 (ignore velocity-only motion).
  if (emitter.painting > 0.5 && emitter.dose > DENSITY_ALLOC) {
    let ab = emitter.center - emitter.prev_center;
    let len2 = dot(ab, ab);
    var seg_pt = emitter.center;
    if (len2 > 1e-4) {
      let h = clamp(dot(box_center - emitter.prev_center, ab) / len2, 0.0, 1.0);
      seg_pt = emitter.prev_center + ab * h;
    }
    let closest = clamp(seg_pt, box_min, box_max);
    let diff = closest - seg_pt;
    let reach = emitter.radius + 3.0;
    if (dot(diff, diff) <= reach * reach) {
      needed = true;
    }
  }

  if (!needed && emitter.burst_dose > DENSITY_ALLOC) {
    let closest = clamp(emitter.burst_center, box_min, box_max);
    let diff = closest - emitter.burst_center;
    let reach = emitter.burst_radius + 4.0;
    if (dot(diff, diff) <= reach * reach) {
      needed = true;
    }
  }

  if (needed) {
    try_claim_page(vec3<i32>(page));
  }
}

@compute @workgroup_size(1)
fn finish_allocate() {
  let claimed = min(atomicLoad(&free_bricks.claim_index), free_bricks.available);
  atomicStore(&free_bricks.free_count, free_bricks.available - claimed);
}

@compute @workgroup_size(10, 10, 10)
fn clear_new_bricks(
  @builtin(workgroup_id) workgroup_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>,
) {
  let brick_id = new_bricks_read.ids[workgroup_id.x];
  textureStore(clear_pool_out, vec3<i32>(pool_origin(brick_id) + local_id), vec4<f32>(0.0));
}
