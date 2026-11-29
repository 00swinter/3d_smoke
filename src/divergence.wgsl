// Appended to sparse.wgsl. Indirect central-difference divergence + thermal explosion expansion RHS.

@group(0) @binding(0) var<storage, read> active_bricks: ActiveBricks;
@group(0) @binding(1) var<storage, read> brick_coords: BrickCoords;
@group(0) @binding(2) var velocity_in: texture_3d<f32>;
@group(0) @binding(3) var<uniform> emitter: Emitter;
@group(0) @binding(4) var divergence_out: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(8, 8, 8)
fn divergence(
  @builtin(workgroup_id) workgroup_id: vec3<u32>,
  @builtin(local_invocation_id) local_pos: vec3<u32>,
) {
  let brick_id = active_bricks.ids[workgroup_id.x];
  let page = brick_coords.coord[brick_id].xyz;
  let global_voxel = page * 8u + local_pos;
  let texel = vec3<i32>(interior_texel(brick_id, local_pos));

  let left = textureLoad(velocity_in, texel - vec3<i32>(1, 0, 0), 0).x;
  let right = textureLoad(velocity_in, texel + vec3<i32>(1, 0, 0), 0).x;
  let down = textureLoad(velocity_in, texel - vec3<i32>(0, 1, 0), 0).y;
  let up = textureLoad(velocity_in, texel + vec3<i32>(0, 1, 0), 0).y;
  let back = textureLoad(velocity_in, texel - vec3<i32>(0, 0, 1), 0).z;
  let front = textureLoad(velocity_in, texel + vec3<i32>(0, 0, 1), 0).z;

  var div = 0.5 * ((right - left) + (up - down) + (front - back));

  // Active bursts inject positive outward expansion into the Poisson RHS (div -= expansionRate).
  if (emitter.expansion_rate > 0.0) {
    let vpos = vec3<f32>(global_voxel) + vec3<f32>(0.5);
    let dist = length(vpos - emitter.burst_center);
    if (dist <= emitter.burst_radius) {
      let sigma = max(emitter.burst_radius * 0.42, 1e-3);
      let gain = emitter.expansion_rate / max(emitter.burst_radius * 0.26, 1.0);
      let expansion_rate = gain * exp(-0.5 * dist * dist / (sigma * sigma));
      div -= expansion_rate;
    }
  }

  textureStore(divergence_out, texel, vec4<f32>(div, 0.0, 0.0, 0.0));
}
