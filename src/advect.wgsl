// Appended to sparse.wgsl. Indirect MacCormack scalar advection and semi-Lagrangian velocity advection.

const DT: f32 = 0.5;
const VELOCITY_DRAG: f32 = 0.992;
const DISSIPATION: f32 = 0.025;
const LINEAR_EVAPORATION: f32 = 0.0014;
const MAX_ADVECT_SPEED: f32 = 14.5;

struct Bounds4 {
  lo: vec4<f32>,
  hi: vec4<f32>,
}

// Backtrace outside the 5 open faces is clean ambient air. Floor (y < 0) is solid and clamped.
fn departure_outside(vpos: vec3<f32>) -> bool {
  return vpos.x < 0.0 || vpos.x > VIRTUAL_SIZE_F || vpos.z < 0.0 || vpos.z > VIRTUAL_SIZE_F || vpos.y > VIRTUAL_SIZE_F;
}

// Min/max of the 8 surrounding texels inside dep_brick's synchronized 10³ slot (0..9).
fn sparse_bounds4(pool: texture_3d<f32>, dep_brick: u32, local_f: vec3<f32>) -> Bounds4 {
  let slot_p = clamp(local_f + vec3<f32>(0.5), vec3<f32>(0.0), vec3<f32>(9.0));
  let i0 = vec3<u32>(floor(slot_p));
  let i1 = select(i0, min(i0 + vec3<u32>(1u), vec3<u32>(9u)), fract(slot_p) > vec3<f32>(0.0));
  let base = pool_origin(dep_brick);

  let c000 = textureLoad(pool, vec3<i32>(base + vec3<u32>(i0.x, i0.y, i0.z)), 0);
  let c100 = textureLoad(pool, vec3<i32>(base + vec3<u32>(i1.x, i0.y, i0.z)), 0);
  let c010 = textureLoad(pool, vec3<i32>(base + vec3<u32>(i0.x, i1.y, i0.z)), 0);
  let c110 = textureLoad(pool, vec3<i32>(base + vec3<u32>(i1.x, i1.y, i0.z)), 0);
  let c001 = textureLoad(pool, vec3<i32>(base + vec3<u32>(i0.x, i0.y, i1.z)), 0);
  let c101 = textureLoad(pool, vec3<i32>(base + vec3<u32>(i1.x, i0.y, i1.z)), 0);
  let c011 = textureLoad(pool, vec3<i32>(base + vec3<u32>(i0.x, i1.y, i1.z)), 0);
  let c111 = textureLoad(pool, vec3<i32>(base + vec3<u32>(i1.x, i1.y, i1.z)), 0);

  return Bounds4(
    min(min(min(c000, c100), min(c010, c110)), min(min(c001, c101), min(c011, c111))),
    max(max(max(c000, c100), max(c010, c110)), max(max(c001, c101), max(c011, c111))),
  );
}

@group(0) @binding(0) var page_table: texture_3d<u32>;
@group(0) @binding(1) var<storage, read> active_bricks: ActiveBricks;
@group(0) @binding(2) var<storage, read> brick_coords: BrickCoords;
@group(0) @binding(3) var linear_sampler: sampler;
@group(0) @binding(4) var scalar_read: texture_3d<f32>;
@group(0) @binding(5) var velocity_read: texture_3d<f32>;
@group(0) @binding(6) var scalar_hat_write: texture_storage_3d<rgba16float, write>;
@group(0) @binding(7) var velocity_write: texture_storage_3d<rgba16float, write>;
@group(0) @binding(8) var scalar_hat_read: texture_3d<f32>;
@group(0) @binding(9) var scalar_write: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(8, 8, 8)
fn advect_velocity(
  @builtin(workgroup_id) workgroup_id: vec3<u32>,
  @builtin(local_invocation_id) local_pos: vec3<u32>,
) {
  let brick_id = active_bricks.ids[workgroup_id.x];
  let page = brick_coords.coord[brick_id].xyz;
  let global_voxel = page * 8u + local_pos;
  let texel = vec3<i32>(interior_texel(brick_id, local_pos));
  let vpos = vec3<f32>(global_voxel) + vec3<f32>(0.5);

  let vel = textureLoad(velocity_read, texel, 0).xyz;
  let back_pos = vpos - DT * vel;
  var advected = vec3<f32>(0.0);
  if (!departure_outside(back_pos)) {
    advected = sample_sparse_pool(velocity_read, linear_sampler, page_table, back_pos).xyz * VELOCITY_DRAG;
  }
  let speed = length(advected);
  if (speed > MAX_ADVECT_SPEED) {
    advected *= MAX_ADVECT_SPEED / speed;
  }
  textureStore(velocity_write, texel, vec4<f32>(advected, 0.0));
}

// MacCormack predictor: hat(pos) = scalars(pos - dt * vel).
@compute @workgroup_size(8, 8, 8)
fn advect_scalar(
  @builtin(workgroup_id) workgroup_id: vec3<u32>,
  @builtin(local_invocation_id) local_pos: vec3<u32>,
) {
  let brick_id = active_bricks.ids[workgroup_id.x];
  let page = brick_coords.coord[brick_id].xyz;
  let global_voxel = page * 8u + local_pos;
  let texel = vec3<i32>(interior_texel(brick_id, local_pos));
  let vpos = vec3<f32>(global_voxel) + vec3<f32>(0.5);

  let vel = textureLoad(velocity_read, texel, 0).xyz;
  let back_pos = vpos - DT * vel;
  var advected = vec4<f32>(0.0);
  if (!departure_outside(back_pos)) {
    advected = sample_sparse_pool(scalar_read, linear_sampler, page_table, back_pos);
  }
  textureStore(scalar_hat_write, texel, advected);
}

// MacCormack corrector with 8-texel min/max clamping and Semi-Lagrangian fallback
// near domain boundaries, unallocated bricks, or newly allocated bricks.
@compute @workgroup_size(8, 8, 8)
fn maccormack(
  @builtin(workgroup_id) workgroup_id: vec3<u32>,
  @builtin(local_invocation_id) local_pos: vec3<u32>,
) {
  let brick_id = active_bricks.ids[workgroup_id.x];
  let info = brick_coords.coord[brick_id];
  let page = info.xyz;
  let global_voxel = page * 8u + local_pos;
  let texel = vec3<i32>(interior_texel(brick_id, local_pos));
  let vpos = vec3<f32>(global_voxel) + vec3<f32>(0.5);

  let vel = textureLoad(velocity_read, texel, 0).xyz;
  let back_pos = vpos - DT * vel;
  if (departure_outside(back_pos)) {
    textureStore(scalar_write, texel, vec4<f32>(0.0));
    return;
  }

  let predicted = textureLoad(scalar_hat_read, texel, 0);
  let fwd_pos = vpos + DT * vel;
  let near_boundary =
    any(back_pos < vec3<f32>(1.5)) || any(back_pos > vec3<f32>(VIRTUAL_SIZE_F - 1.5)) ||
    any(fwd_pos < vec3<f32>(1.5)) || any(fwd_pos > vec3<f32>(VIRTUAL_SIZE_F - 1.5));

  let max_coord = vec3<f32>(VIRTUAL_SIZE_F - 0.01);
  let max_page = vec3<i32>(PAGE_RESOLUTION - 1);

  let dep_clamped = clamp(back_pos, vec3<f32>(0.0), max_coord);
  let dep_page = min(vec3<i32>(floor(dep_clamped * 0.125)), max_page);
  let dep_brick = textureLoad(page_table, dep_page, 0).r;

  let fwd_clamped = clamp(fwd_pos, vec3<f32>(0.0), max_coord);
  let fwd_page = min(vec3<i32>(floor(fwd_clamped * 0.125)), max_page);
  let fwd_brick = textureLoad(page_table, fwd_page, 0).r;

  var fallback = near_boundary ||
    ((info.w & NEW_BRICK_FLAG) != 0u) ||
    (dep_brick == EMPTY_BRICK) ||
    (fwd_brick == EMPTY_BRICK);

  if (!fallback) {
    let dep_new = (brick_coords.coord[dep_brick].w & NEW_BRICK_FLAG) != 0u;
    let fwd_new = (brick_coords.coord[fwd_brick].w & NEW_BRICK_FLAG) != 0u;
    fallback = dep_new || fwd_new;
  }

  var advected = predicted;
  if (!fallback) {
    let backward = sample_sparse_pool(scalar_hat_read, linear_sampler, page_table, fwd_pos);
    let corrected = predicted + 0.5 * (textureLoad(scalar_read, texel, 0) - backward);
    let bounds = sparse_bounds4(scalar_read, dep_brick, dep_clamped - vec3<f32>(dep_page * 8));
    let overshoot = (corrected < bounds.lo) | (corrected > bounds.hi);
    advected = select(corrected, predicted, overshoot);
  }

  advected = max(advected, vec4<f32>(0.0));
  let prev_d = advected.r;
  if (prev_d > 1e-5) {
    let next_d = max(prev_d * exp(-DISSIPATION * DT) - LINEAR_EVAPORATION * DT, 0.0);
    advected *= (next_d / prev_d);
  } else {
    advected = vec4<f32>(0.0);
  }
  textureStore(scalar_write, texel, advected);
}
